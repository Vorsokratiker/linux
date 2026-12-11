// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! GPU kernel object allocator.
//!
//! This kernel driver needs to manage a large number of GPU objects, in both firmware/kernel
//! address space and user address space. This module implements a simple grow-only heap allocator
//! based on the DRM MM range allocator, and a debug allocator that allocates each object as a
//! separate GEM object.
//!
//! Allocations may optionally have debugging enabled, which adds preambles that store metadata
//! about the allocation. This is useful for live debugging using the hypervisor or postmortem
//! debugging with a GPU memory snapshot, since it makes it easier to identify use-after-free and
//! caching issues.

use kernel::{
    drm::mm,
    error::Result,
    prelude::*,
    str::CString,
    sync::{Arc, Mutex}, //
};

use crate::debug::*;
use crate::driver::{
    AsahiDevRef,
    AsahiDevice, //
};
use crate::fw::types::Zeroable;
use crate::mmu;
use crate::object::{
    GpuArray,
    GpuObject,
    GpuOnlyArray,
    GpuStruct,
    GpuWeakPointer, //
};
use crate::util::RangeExt;

use core::cmp::Ordering;
use core::fmt;
use core::fmt::{
    Debug,
    Formatter, //
};
use core::marker::PhantomData;
use core::mem;
use core::ops::Range;
use core::ptr::NonNull;

const DEBUG_CLASS: DebugFlags = DebugFlags::Alloc;

#[cfg(not(CONFIG_DRM_ASAHI_DEBUG_ALLOCATOR))]
/// The driver-global allocator type
pub(crate) type DefaultAllocator = HeapAllocator;

#[cfg(not(CONFIG_DRM_ASAHI_DEBUG_ALLOCATOR))]
/// The driver-global allocation type
pub(crate) type DefaultAllocation = HeapAllocation;

#[cfg(CONFIG_DRM_ASAHI_DEBUG_ALLOCATOR)]
/// The driver-global allocator type
pub(crate) type DefaultAllocator = SimpleAllocator;

#[cfg(CONFIG_DRM_ASAHI_DEBUG_ALLOCATOR)]
/// The driver-global allocation type
pub(crate) type DefaultAllocation = SimpleAllocation;

/// Represents a raw allocation (without any type information).
pub(crate) trait RawAllocation {
    /// Returns the CPU-side pointer (if CPU mapping is enabled) as a byte non-null pointer.
    fn ptr(&self) -> Option<NonNull<u8>>;
    /// Returns the GPU VA pointer as a u64.
    fn gpu_ptr(&self) -> u64;
    /// Returns the AsahiDevice that owns this allocation.
    fn device(&self) -> &AsahiDevice;
}

/// Represents a typed allocation.
pub(crate) trait Allocation<T>: Debug {
    /// Returns the typed CPU-side pointer (if CPU mapping is enabled).
    fn ptr(&self) -> Option<NonNull<T>>;
    /// Returns the GPU VA pointer as a u64.
    fn gpu_ptr(&self) -> u64;
    /// Returns the size of the allocation in bytes.
    fn size(&self) -> usize;
    /// Returns the AsahiDevice that owns this allocation.
    fn device(&self) -> &AsahiDevice;
}

/// A generic typed allocation wrapping a RawAllocation.
///
/// This is currently the only Allocation implementation, since it is shared by all allocators.
///
/// # Invariants
/// The alloaction at `alloc` must have a size equal or greater than `alloc_size` plus `debug_offset` plus `padding`.
pub(crate) struct GenericAlloc<T, U: RawAllocation> {
    alloc: U,
    alloc_size: usize,
    debug_offset: usize,
    padding: usize,
    tag: u32,
    pad_word: u32,
    _p: PhantomData<T>,
}

impl<T, U: RawAllocation> Allocation<T> for GenericAlloc<T, U> {
    /// Returns a pointer to the inner (usable) part of the allocation.
    fn ptr(&self) -> Option<NonNull<T>> {
        // SAFETY: self.debug_offset is always within the allocation per the invariant, so is safe to add
        // to the base pointer.
        unsafe { self.alloc.ptr().map(|p| p.add(self.debug_offset).cast()) }
    }
    /// Returns the GPU pointer to the inner (usable) part of the allocation.
    fn gpu_ptr(&self) -> u64 {
        self.alloc.gpu_ptr() + self.debug_offset as u64
    }
    /// Returns the size of the inner (usable) part of the allocation.
    fn size(&self) -> usize {
        self.alloc_size
    }
    fn device(&self) -> &AsahiDevice {
        self.alloc.device()
    }
}

impl<T, U: RawAllocation> Debug for GenericAlloc<T, U> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct(core::any::type_name::<GenericAlloc<T, U>>())
            .field("ptr", &format_args!("{:?}", self.ptr()))
            .field("gpu_ptr", &format_args!("{:#X?}", self.gpu_ptr()))
            .field("size", &format_args!("{:#X?}", self.size()))
            .finish()
    }
}

/// Debugging data associated with an allocation, when debugging is enabled.
#[repr(C)]
struct AllocDebugData {
    state: u32,
    tag: u32,
    size: u64,
    base_gpuva: u64,
    obj_gpuva: u64,
    name: [u8; 0x20],
}

/// Magic flag indicating a live allocation.
const STATE_LIVE: u32 = u32::from_le_bytes(*b"LIVE");
/// Magic flag indicating a freed allocation.
const STATE_DEAD: u32 = u32::from_le_bytes(*b"DEAD");

/// Marker byte to identify when firmware/GPU write beyond the end of an allocation.
const GUARD_MARKER: u32 = 0x93939393;

impl<T, U: RawAllocation> Drop for GenericAlloc<T, U> {
    fn drop(&mut self) {
        let debug_len = mem::size_of::<AllocDebugData>();
        if self.debug_offset >= debug_len {
            if let Some(p) = self.alloc.ptr() {
                // SAFETY: self.debug_offset is always greater than the alloc size per
                // the invariant, and greater than debug_len as checked above.
                unsafe {
                    let p = p.as_ptr().add(self.debug_offset - debug_len);
                    (p as *mut u32).write(STATE_DEAD);
                }
            }
        }
        if debug_enabled(DebugFlags::FillAllocations) {
            if let Some(p) = self.ptr() {
                // SAFETY: Writing to our inner base pointer with our known inner size is safe.
                unsafe { (p.as_ptr() as *mut u8).write_bytes(0xde, self.size()) };
            }
        }
        if self.padding != 0 {
            if let Some(p) = self.ptr() {
                // SAFETY: Per the invariant, we have at least `self.padding` bytes trailing
                // the inner base pointer, after `size()` bytes.
                let guard = unsafe {
                    core::slice::from_raw_parts(
                        (p.as_ptr() as *mut u8 as *const u8).add(self.size()),
                        self.padding,
                    )
                };
                let mut first_err = None;
                let mut last_err = 0;
                for (i, p) in guard.iter().enumerate() {
                    if *p != (self.pad_word >> (8 * (i & 3))) as u8 {
                        if first_err.is_none() {
                            first_err = Some(i);
                        }
                        last_err = i;
                    }
                }
                if let Some(start) = first_err {
                    dev_warn!(
                        self.device().as_ref(),
                        "Allocator: Corruption after object of type {}/{:#x} at {:#x}:{:#x} + {:#x}..={:#x}\n",
                        core::any::type_name::<T>(),
                        self.tag,
                        self.gpu_ptr(),
                        self.size(),
                        start,
                        last_err,
                    );
                }
            }
        }
    }
}

static_assert!(mem::size_of::<AllocDebugData>() == 0x40);

/// A trait representing an allocator.
pub(crate) trait Allocator {
    /// The raw allocation type used by this allocator.
    type Raw: RawAllocation;
    // TODO: Needs associated_type_defaults
    // type Allocation<T> = GenericAlloc<T, Self::Raw>;

    /// Returns whether CPU-side mapping is enabled.
    fn cpu_maps(&self) -> bool;
    /// Returns the minimum alignment for allocations.
    fn min_align(&self) -> usize;
    /// Allocate an object of the given size in bytes with the given alignment.
    fn alloc(&mut self, size: usize, align: usize) -> Result<Self::Raw>;

    /// Returns a tuple of (count, size) of how much garbage (freed but not yet reusable objects)
    /// exists in this allocator. Optional.
    fn garbage(&self) -> (usize, usize) {
        (0, 0)
    }
    /// Collect garbage for this allocator, up to the given object count. Optional.
    fn collect_garbage(&mut self, _count: usize) {}

    /// Allocate a new GpuStruct object. See [`GpuObject::new`].
    #[inline(never)]
    fn new_object<T: GpuStruct>(
        &mut self,
        inner: T,
        callback: impl for<'a> FnOnce(&'a T) -> T::Raw<'a>,
    ) -> Result<GpuObject<T, GenericAlloc<T, Self::Raw>>> {
        GpuObject::<T, GenericAlloc<T, Self::Raw>>::new(self.alloc_object()?, inner, callback)
    }

    /// Allocate a new GpuStruct object. See [`GpuObject::new_default`].
    #[inline(never)]
    fn new_default<T: GpuStruct + Default>(
        &mut self,
    ) -> Result<GpuObject<T, GenericAlloc<T, Self::Raw>>>
    where
        for<'a> <T as GpuStruct>::Raw<'a>: Default + Zeroable,
    {
        GpuObject::<T, GenericAlloc<T, Self::Raw>>::new_default(self.alloc_object()?)
    }

    /// Allocate a new GpuStruct object. See [`GpuObject::new_init`].
    #[inline(never)]
    fn new_init<'a, T: GpuStruct, R: PinInit<T::Raw<'a>, F>, E, F>(
        &mut self,
        inner_init: impl Init<T, E>,
        raw_init: impl FnOnce(&'a T, GpuWeakPointer<T>) -> R,
    ) -> Result<GpuObject<T, GenericAlloc<T, Self::Raw>>>
    where
        kernel::error::Error: core::convert::From<E>,
        kernel::error::Error: core::convert::From<F>,
    {
        GpuObject::<T, GenericAlloc<T, Self::Raw>>::new_init_prealloc(
            self.alloc_object()?,
            |_p| inner_init,
            raw_init,
        )
    }

    /// Allocate a generic buffer of the given size and alignment, applying the debug features if
    /// enabled to tag it and detect overflows.
    fn alloc_generic<T>(
        &mut self,
        size: usize,
        align: usize,
        tag: Option<u32>,
    ) -> Result<GenericAlloc<T, Self::Raw>> {
        let padding = if debug_enabled(DebugFlags::DetectOverflows) {
            size
        } else {
            0
        };

        let ret: GenericAlloc<T, Self::Raw> =
            if self.cpu_maps() && debug_enabled(debug::DebugFlags::DebugAllocations) {
                let debug_align = self.min_align().max(align);
                let debug_len = mem::size_of::<AllocDebugData>();
                let debug_offset = (debug_len * 2 + debug_align - 1) & !(debug_align - 1);

                let alloc = self.alloc(size + debug_offset + padding, align)?;

                let mut debug = AllocDebugData {
                    state: STATE_LIVE,
                    tag: tag.unwrap_or(0),
                    size: size as u64,
                    base_gpuva: alloc.gpu_ptr(),
                    obj_gpuva: alloc.gpu_ptr() + debug_offset as u64,
                    name: [0; 0x20],
                };

                let name = core::any::type_name::<T>().as_bytes();
                let len = name.len().min(debug.name.len() - 1);
                debug.name[..len].copy_from_slice(&name[..len]);

                if let Some(p) = alloc.ptr() {
                    // SAFETY: Per the size calculations above, this pointer math and the
                    // writes never exceed the allocation size.
                    unsafe {
                        let p = p.as_ptr();
                        p.write_bytes(0x42, debug_offset - 2 * debug_len);
                        let cur = p.add(debug_offset - debug_len) as *mut AllocDebugData;
                        let prev = p.add(debug_offset - 2 * debug_len) as *mut AllocDebugData;
                        prev.copy_from(cur, 1);
                        cur.copy_from(&debug, 1);
                    };
                }

                GenericAlloc {
                    alloc,
                    alloc_size: size,
                    debug_offset,
                    tag: tag.unwrap_or(0),
                    pad_word: tag.unwrap_or(GUARD_MARKER) | 0x81818181,
                    padding,
                    _p: PhantomData,
                }
            } else {
                GenericAlloc {
                    alloc: self.alloc(size + padding, align)?,
                    alloc_size: size,
                    debug_offset: 0,
                    tag: tag.unwrap_or(0),
                    pad_word: tag.unwrap_or(GUARD_MARKER) | 0x81818181,
                    padding,
                    _p: PhantomData,
                }
            };

        if debug_enabled(DebugFlags::FillAllocations) {
            if let Some(p) = ret.ptr() {
                // SAFETY: Writing to our inner base pointer with our known inner size is safe.
                unsafe { (p.as_ptr() as *mut u8).write_bytes(0xaa, ret.size()) };
            }
        }

        if padding != 0 {
            if let Some(p) = ret.ptr() {
                // SAFETY: Per the invariant, we have at least `self.padding` bytes trailing
                // the inner base pointer, after `size()` bytes.
                let guard = unsafe {
                    core::slice::from_raw_parts_mut(
                        (p.as_ptr() as *mut u8).add(ret.size()),
                        padding,
                    )
                };
                for (i, p) in guard.iter_mut().enumerate() {
                    *p = (ret.pad_word >> (8 * (i & 3))) as u8;
                }
            }
        }

        Ok(ret)
    }

    /// Allocate an object of a given type, without actually initializing the allocation.
    ///
    /// This is useful to directly call [`GpuObject::new_*`], without borrowing a reference to the
    /// allocator for the entire duration (e.g. if further allocations need to happen inside the
    /// callbacks).
    fn alloc_object<T: GpuStruct>(&mut self) -> Result<GenericAlloc<T, Self::Raw>> {
        let size = mem::size_of::<T::Raw<'static>>();
        let align = mem::align_of::<T::Raw<'static>>();

        self.alloc_generic(size, align, None)
    }

    /// Allocate an empty `GpuArray` of a given type and length.
    fn array_empty<T: Sized + Default>(
        &mut self,
        count: usize,
    ) -> Result<GpuArray<T, GenericAlloc<T, Self::Raw>>> {
        let size = mem::size_of::<T>() * count;
        let align = mem::align_of::<T>();

        let alloc = self.alloc_generic(size, align, None)?;
        GpuArray::<T, GenericAlloc<T, Self::Raw>>::empty(alloc, count)
    }

    /// Allocate an empty `GpuArray` of a given type and length.
    fn array_empty_tagged<T: Sized + Default>(
        &mut self,
        count: usize,
        tag: &[u8; 4],
    ) -> Result<GpuArray<T, GenericAlloc<T, Self::Raw>>> {
        let size = mem::size_of::<T>() * count;
        let align = mem::align_of::<T>();

        crate::debug::g15_trace(format_args!(
            "array_empty_tagged {}: {:#x} bytes; alloc next",
            core::str::from_utf8(tag).unwrap_or("?"), size
        ));
        let alloc = self.alloc_generic(size, align, Some(u32::from_le_bytes(*tag)))?;
        crate::debug::g15_trace(format_args!(
            "array_empty_tagged: allocated at {:#x}; zero fill next",
            alloc.gpu_ptr()
        ));
        let arr = GpuArray::<T, GenericAlloc<T, Self::Raw>>::empty(alloc, count);
        crate::debug::g15_trace(format_args!("array_empty_tagged: zero fill done"));
        arr
    }

    /// Allocate an empty `GpuOnlyArray` of a given type and length.
    fn array_gpuonly<T: Sized + Default>(
        &mut self,
        count: usize,
    ) -> Result<GpuOnlyArray<T, GenericAlloc<T, Self::Raw>>> {
        let size = mem::size_of::<T>() * count;
        let align = mem::align_of::<T>();

        let alloc = self.alloc_generic(size, align, None)?;
        GpuOnlyArray::<T, GenericAlloc<T, Self::Raw>>::new(alloc, count)
    }
}

/// Raw allocation mapped through G15's accelerator-shared UAT bank 1.
pub(crate) struct G15SharedBank1Allocation {
    dev: AsahiDevRef,
    ptr: Option<NonNull<u8>>,
    gpu_ptr: u64,
    _mapping: mmu::G15SharedBank1Mapping,
    obj: crate::gem::ObjectRef,
}

unsafe impl Send for G15SharedBank1Allocation {}
unsafe impl Sync for G15SharedBank1Allocation {}

impl Drop for G15SharedBank1Allocation {
    fn drop(&mut self) {
        if debug_enabled(DebugFlags::FillAllocations) {
            if let Ok(mut vmap) = self.obj.vmap() {
                vmap.memset(0x42);
            }
        }
    }
}

impl RawAllocation for G15SharedBank1Allocation {
    fn ptr(&self) -> Option<NonNull<u8>> { self.ptr }
    fn gpu_ptr(&self) -> u64 { self.gpu_ptr }
    fn device(&self) -> &AsahiDevice { &self.dev }
}

pub(crate) type G15SharedGpuObject<T> =
    GpuObject<T, GenericAlloc<T, G15SharedBank1Allocation>>;
pub(crate) type G15SharedGpuArray<T> =
    GpuArray<T, GenericAlloc<T, G15SharedBank1Allocation>>;

/// Small-object allocator for the firmware-owned/shared G15 bank-1 aperture.
pub(crate) struct G15SharedBank1Allocator {
    dev: AsahiDevRef,
    bank1: mmu::G15SharedBank1,
    aperture: mmu::G15SharedBank1Aperture,
    prot: mmu::Prot,
    min_align: usize,
    cpu_maps: bool,
    notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    notify_mode: mmu::G15MappingNotifyMode,
}

impl G15SharedBank1Allocator {
    /// Allocate one exact Apple-style shared-data array at the mapping page
    /// base. Unlike the generic allocator helpers this deliberately omits debug
    /// headers/trailing overflow padding, because either would change the FWVA
    /// of the ABI object. The complete rounded backing is zeroed, matching
    /// AGXFirmware::allocateSharedData().
    #[allow(dead_code)]
    pub(crate) fn array_empty_shared_data<T: Sized + Default>(
        &mut self,
        count: usize,
    ) -> Result<G15SharedGpuArray<T>> {
        let size = mem::size_of::<T>() * count;
        let rounded = (size + mmu::UAT_PGSZ - 1) & !mmu::UAT_PGMSK;
        let raw = self.alloc(size, mmu::UAT_PGSZ)?;

        if let Some(p) = raw.ptr() {
            // SAFETY: G15SharedBank1Allocator::alloc() rounds the backing to
            // `rounded` bytes and page alignment above forces its logical
            // offset to zero, so the whole mapped backing is writable here.
            unsafe { p.as_ptr().write_bytes(0, rounded) };
        } else {
            return Err(EINVAL);
        }

        let alloc = GenericAlloc {
            alloc: raw,
            alloc_size: size,
            debug_offset: 0,
            padding: 0,
            tag: 0,
            pad_word: GUARD_MARKER | 0x81818181,
            _p: PhantomData,
        };
        GpuArray::<T, GenericAlloc<T, G15SharedBank1Allocation>>::empty(alloc, count)
    }

    pub(crate) fn new(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        prot: mmu::Prot,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7,
            prot,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated normal eGartRange-7 allocator for exact G15 command-buffer
    /// stamp/shared-event storage. E092 proves this is the compact-0x007 /
    /// 0x...0447 class, distinct from the FList FW-Uncached 0x...044b class.
    #[allow(dead_code)]
    pub(crate) fn new_range7_event(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7,
            prot: mmu::PROT_G15_RANGE7_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated normal eGartRange-7 allocator for G15 timestamp-queue
    /// resource-stack backings. The early native write1337 capture maps the
    /// selected state through a compact 0x00b / 0x...044b leaf.
    #[allow(dead_code)]
    pub(crate) fn new_range7_timestamp_queue(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7QueueState,
            prot: mmu::PROT_G15_RANGE7_QUEUE_STATE,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated normal eGartRange-7 allocator for G15 firmware channel-memory
    /// resource-stack backings. The early native write1337 capture maps the
    /// selected state through a compact 0x00b / 0x...044b leaf.
    #[allow(dead_code)]
    pub(crate) fn new_range7_channel_memory(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7QueueState,
            prot: mmu::PROT_G15_RANGE7_QUEUE_STATE,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated eGartRange-7 allocator for the exact 8-byte AGXUMAFList
    /// FW-Uncached-State object. It shares the collision-safe range-7 VA arena
    /// with PM/q22 but fixes the distinct compact-0x00b protection class.
    #[allow(dead_code)]
    pub(crate) fn new_range7_flist(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7FList,
            prot: mmu::PROT_G15_RANGE7_FLIST_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated eGartRange-7 allocator for exact G15 UMA HWMetrics. E097
    /// proves compact SecureGart option 0x30b and leaf 0x...040b, bit-identical
    /// to the existing firmware/GPU shared uncached R/W protection shape.
    #[allow(dead_code)]
    pub(crate) fn new_range7_hwmetrics(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range7HWMetrics,
            prot: mmu::PROT_GPU_FW_SHARED_RW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated special eGartRange-8 allocator for exact G15
    /// `_AGFIChannelState` resource-stack backings. E116 proves compact option
    /// 0x003 / leaf 0x...0443, with a distinct semantic ownership boundary
    /// from FList Page-Pool-State despite the bit-identical protection shape.
    #[allow(dead_code)]
    pub(crate) fn new_range8_channel_state(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range8,
            prot: mmu::PROT_G15_RANGE8_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated special eGartRange-8 allocator for exact G15 cached
    /// firmware channel-memory resource-stack backings. E122 proves compact
    /// option 0x003 / leaf 0x...0443, identical to the established range-8
    /// protection shape but with a separate semantic ownership boundary.
    #[allow(dead_code)]
    pub(crate) fn new_range8_channel_memory(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range8,
            prot: mmu::PROT_G15_RANGE8_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated exact G15 `_AGFISchedulerState` range-8 allocator. E126
    /// proves the command-queue scheduler-state resource stack uses ordinary
    /// special range 8: compact option 0x003 / leaf 0x...0443. Keeping this
    /// semantic constructor separate prevents accidental use of range 7.
    #[allow(dead_code)]
    pub(crate) fn new_range8_scheduler_state(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range8,
            prot: mmu::PROT_G15_RANGE8_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Dedicated eGartRange-8 allocator for G15 FList Page-Pool State objects.
    /// The protection class is fixed by the exact E075 leaf proof rather than
    /// supplied by callers, keeping PM/range-7 attributes impossible here.
    #[allow(dead_code)]
    pub(crate) fn new_range8(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        min_align: usize,
        mut cpu_maps: bool,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    ) -> Self {
        if debug_enabled(DebugFlags::ForceCPUMaps) { cpu_maps = true; }
        Self {
            dev: dev.into(),
            bank1,
            aperture: mmu::G15SharedBank1Aperture::Range8,
            prot: mmu::PROT_G15_RANGE8_FW,
            min_align,
            cpu_maps,
            notifier,
            notify_mode: mmu::G15MappingNotifyMode::Immediate,
        }
    }

    /// Exact 23J220 bootstrap resource policy: the PTE exists before the q22
    /// producer gate is enabled, so the initial map is intentionally silent.
    /// Once the shared notifier is activated, later growth and eventual
    /// teardown use ordinary q22 map/unmap publication.
    #[allow(dead_code)]
    pub(crate) fn after_q22_activation(mut self) -> Self {
        self.notify_mode = mmu::G15MappingNotifyMode::AfterActivation;
        self
    }
}

impl Allocator for G15SharedBank1Allocator {
    type Raw = G15SharedBank1Allocation;
    fn cpu_maps(&self) -> bool { self.cpu_maps }
    fn min_align(&self) -> usize { self.min_align }

    fn alloc(&mut self, size: usize, align: usize) -> Result<Self::Raw> {
        let size_aligned = (size + mmu::UAT_PGSZ - 1) & !mmu::UAT_PGMSK;
        let align = self.min_align.max(align);
        let offset = (size_aligned - size) & !(align - 1);
        let mut obj = crate::gem::new_kernel_object(&self.dev, size_aligned)?;
        let p = obj.vmap()?.as_mut_ptr() as *mut u8;
        if debug_enabled(DebugFlags::FillAllocations) { obj.vmap()?.memset(0xde); }
        let mapping = self.bank1.map(
            self.aperture,
            &obj.gem,
            size_aligned,
            self.min_align.max(mmu::UAT_PGSZ) as u64,
            self.prot,
            true,
            self.notifier.clone(),
            self.notify_mode,
        )?;
        let iova = mapping.iova();
        let ptr = unsafe { p.add(offset) };
        Ok(G15SharedBank1Allocation {
            dev: self.dev.clone(),
            ptr: NonNull::new(ptr),
            gpu_ptr: iova + offset as u64,
            _mapping: mapping,
            obj,
        })
    }
}

/// A simple allocation backed by a separate GEM object.
///
/// # Invariants
/// `ptr` is either None or a valid, non-null pointer to the CPU view of the object.
/// `gpu_ptr` is the GPU-side VA of the object.
pub(crate) struct SimpleAllocation {
    dev: AsahiDevRef,
    ptr: Option<NonNull<u8>>,
    gpu_ptr: u64,
    _mapping: mmu::KernelMapping,
    obj: crate::gem::ObjectRef,
}

/// SAFETY: `SimpleAllocation` just points to raw memory and should be safe to send across threads.
unsafe impl Send for SimpleAllocation {}
/// SAFETY: `SimpleAllocation` just points to raw memory and should be safe to share across threads.
unsafe impl Sync for SimpleAllocation {}

impl Drop for SimpleAllocation {
    fn drop(&mut self) {
        mod_dev_dbg!(
            self.device(),
            "SimpleAllocator: drop object @ {:#x}\n",
            self.gpu_ptr()
        );
        if debug_enabled(DebugFlags::FillAllocations) {
            if let Ok(mut vmap) = self.obj.vmap() {
                vmap.memset(0x42);
            }
        }
    }
}

impl RawAllocation for SimpleAllocation {
    fn ptr(&self) -> Option<NonNull<u8>> {
        self.ptr
    }
    fn gpu_ptr(&self) -> u64 {
        self.gpu_ptr
    }
    fn device(&self) -> &AsahiDevice {
        &self.dev
    }
}

/// A simple allocator that allocates each object as its own GEM object, aligned to the end of a
/// page.
///
/// This is very slow, but it has the advantage that over-reads by the firmware or GPU will fault on
/// the guard page after the allocation, which can be useful to validate that the firmware's or
/// GPU's idea of object size what we expect.
pub(crate) struct SimpleAllocator {
    dev: AsahiDevRef,
    range: Range<u64>,
    prot: mmu::Prot,
    vm: mmu::Vm,
    min_align: usize,
    cpu_maps: bool,
}

impl SimpleAllocator {
    /// Create a new `SimpleAllocator` for a given address range and `Vm`.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        dev: &AsahiDevice,
        vm: &mmu::Vm,
        range: Range<u64>,
        min_align: usize,
        prot: mmu::Prot,
        _block_size: usize,
        mut cpu_maps: bool,
        _name: fmt::Arguments<'_>,
        _keep_garbage: bool,
    ) -> Result<SimpleAllocator> {
        if debug_enabled(DebugFlags::ForceCPUMaps) {
            cpu_maps = true;
        }
        Ok(SimpleAllocator {
            dev: dev.into(),
            vm: vm.clone(),
            range,
            prot,
            min_align,
            cpu_maps,
        })
    }
}

impl Allocator for SimpleAllocator {
    type Raw = SimpleAllocation;

    fn cpu_maps(&self) -> bool {
        self.cpu_maps
    }

    fn min_align(&self) -> usize {
        self.min_align
    }

    #[inline(never)]
    fn alloc(&mut self, size: usize, align: usize) -> Result<SimpleAllocation> {
        let size_aligned = (size + mmu::UAT_PGSZ - 1) & !mmu::UAT_PGMSK;
        let align = self.min_align.max(align);
        let offset = (size_aligned - size) & !(align - 1);

        mod_dev_dbg!(
            &self.dev,
            "SimpleAllocator::new: size={:#x} size_al={:#x} al={:#x} off={:#x}\n",
            size,
            size_aligned,
            align,
            offset
        );

        let mut obj = crate::gem::new_kernel_object(&self.dev, size_aligned)?;
        let p = obj.vmap()?.as_mut_ptr() as *mut u8;
        if debug_enabled(DebugFlags::FillAllocations) {
            obj.vmap()?.memset(0xde);
        }
        let mapping = obj.map_into_range(
            &self.vm,
            self.range.clone(),
            self.min_align.max(mmu::UAT_PGSZ) as u64,
            self.prot,
            true,
        )?;

        let iova = mapping.iova();

        // SAFETY: Per the math above to calculate `size_aligned`, this can never overflow.
        let ptr = unsafe { p.add(offset) };
        let gpu_ptr = iova + offset as u64;

        mod_dev_dbg!(
            &self.dev,
            "SimpleAllocator::new -> {:#?} / {:#?} | {:#x} / {:#x}\n",
            p,
            ptr,
            iova,
            gpu_ptr
        );

        Ok(SimpleAllocation {
            dev: self.dev.clone(),
            ptr: NonNull::new(ptr),
            gpu_ptr,
            _mapping: mapping,
            obj,
        })
    }
}

/// Inner data for an allocation from the heap allocator.
///
/// This is wrapped in an `mm::Node`.
pub(crate) struct HeapAllocationInner {
    dev: AsahiDevRef,
    ptr: Option<NonNull<u8>>,
    real_size: usize,
}

/// SAFETY: `HeapAllocationInner` just points to raw memory and should be safe to send across threads.
unsafe impl Send for HeapAllocationInner {}
/// SAFETY: `HeapAllocationInner` just points to raw memory and should be safe to share between threads.
unsafe impl Sync for HeapAllocationInner {}

/// Outer view of a heap allocation.
///
/// This uses an Option<> so we can move the internal `Node` into the garbage pool when it gets
/// dropped.
///
/// # Invariants
/// The `Option` must always be `Some(...)` while this object is alive.
pub(crate) struct HeapAllocation(Option<mm::Node<HeapAllocatorInner, HeapAllocationInner>>);

impl Drop for HeapAllocation {
    fn drop(&mut self) {
        let node = self.0.take().unwrap();
        let size = node.size();
        let alloc = node.alloc_ref();

        alloc.with(|a| {
            if let Some(garbage) = a.garbage.as_mut() {
                if garbage.push(node, GFP_KERNEL).is_err() {
                    dev_err!(
                        &a.dev.as_ref(),
                        "HeapAllocation[{}]::drop: Failed to keep garbage\n",
                        &*a.name,
                    );
                }
                a.total_garbage += size as usize;
                None
            } else {
                // We need to ensure node survives this scope, since dropping it
                // will try to take the mm lock and deadlock us
                Some(node)
            }
        });
    }
}

/// A heap range reserved at a fixed VA with its own PTE class
/// ([`HeapAllocator::reserve_fixed`]). Dropping it restores the heap's class
/// on the range and then releases the reservation. Drop it only after every
/// GPU user of the range has retired.
pub(crate) struct HeapFixedRange {
    vm: mmu::Vm,
    range: Range<u64>,
    heap_prot: mmu::Prot,
    ptr: NonNull<u8>,
    // Keeps the heap (and with it the backing block) alive.
    node: Option<mm::Node<HeapAllocatorInner, HeapAllocationInner>>,
}

// SAFETY: like `HeapAllocationInner`, this only points to raw memory.
unsafe impl Send for HeapFixedRange {}
// SAFETY: as above.
unsafe impl Sync for HeapFixedRange {}

impl HeapFixedRange {
    /// First GPUVA (the requested fixed VA).
    pub(crate) fn gpu_va(&self) -> u64 {
        self.range.start
    }

    /// Size in bytes.
    pub(crate) fn len(&self) -> usize {
        (self.range.end - self.range.start) as usize
    }

    /// CPU view of the range.
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` covers `len()` bytes of a live, CPU-mapped heap
        // block that is reserved for this object.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
    }

    /// Mutable CPU view of the range.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_slice`, and `&mut self` is exclusive.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) }
    }
}

impl Drop for HeapFixedRange {
    fn drop(&mut self) {
        crate::debug::g15_trace(format_args!(
            "HeapFixedRange drop {:#x}..{:#x}: restoring heap class {:#x}",
            self.range.start,
            self.range.end,
            self.heap_prot.as_pte()
        ));
        if let Err(e) = self.vm.g15_reprot_range(self.range.clone(), self.heap_prot) {
            // Keep the range reserved: handing it out with the fixed class
            // would give a later heap object the wrong permissions.
            pr_err!(
                "HeapFixedRange: restoring {:#x}..{:#x} failed ({:?}); range stays reserved\n",
                self.range.start,
                self.range.end,
                e
            );
            core::mem::forget(self.node.take());
            return;
        }
        core::mem::drop(self.node.take());
        crate::debug::g15_trace(format_args!(
            "HeapFixedRange drop {:#x}..{:#x}: restored and released",
            self.range.start,
            self.range.end
        ));
    }
}

impl mm::AllocInner<HeapAllocationInner> for HeapAllocatorInner {
    fn drop_object(
        &mut self,
        start: u64,
        _size: u64,
        _color: usize,
        obj: &mut HeapAllocationInner,
    ) {
        /* real_size == 0 means it's a guard node */
        if obj.real_size > 0 {
            mod_dev_dbg!(
                obj.dev,
                "HeapAllocator[{}]: drop object @ {:#x} ({} bytes)\n",
                &*self.name,
                start,
                obj.real_size,
            );
            self.allocated -= obj.real_size;
        }
    }
}

impl RawAllocation for HeapAllocation {
    // SAFETY: This function must always return a valid pointer.
    // Since the HeapAllocation contains a reference to the
    // backing_objects array that contains the object backing this pointer,
    // and objects are only ever added to it, this pointer is guaranteed to
    // remain valid for the lifetime of the HeapAllocation.
    fn ptr(&self) -> Option<NonNull<u8>> {
        self.0.as_ref().unwrap().ptr
    }
    // SAFETY: This function must always return a valid GPU pointer.
    // See the explanation in ptr().
    fn gpu_ptr(&self) -> u64 {
        self.0.as_ref().unwrap().start()
    }
    fn device(&self) -> &AsahiDevice {
        &self.0.as_ref().unwrap().dev
    }
}

/// Inner data for a heap allocator which uses the DRM MM range allocator to manage the heap.
///
/// This is wrapped by an `mm::Allocator`.
struct HeapAllocatorInner {
    dev: AsahiDevRef,
    allocated: usize,
    backing_objects: KVec<(crate::gem::ObjectRef, mmu::KernelMapping, u64)>,
    garbage: Option<KVec<mm::Node<HeapAllocatorInner, HeapAllocationInner>>>,
    total_garbage: usize,
    name: CString,
}

/// A heap allocator which uses the DRM MM range allocator to manage its objects.
///
/// The heap is composed of a series of GEM objects. This implementation only ever grows the heap,
/// never shrinks it.
pub(crate) struct HeapAllocator {
    dev: AsahiDevRef,
    range: Range<u64>,
    top: u64,
    prot: mmu::Prot,
    vm: mmu::Vm,
    min_align: usize,
    block_size: usize,
    cpu_maps: bool,
    guard_nodes: KVec<mm::Node<HeapAllocatorInner, HeapAllocationInner>>,
    mm: mm::Allocator<HeapAllocatorInner, HeapAllocationInner>,
    name: CString,
    garbage: Option<KVec<mm::Node<HeapAllocatorInner, HeapAllocationInner>>>,
}

impl HeapAllocator {
    /// Bytes of allocations not yet released, garbage included (collect the
    /// garbage first to count only live allocations).
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.mm.with_inner(|inner| inner.allocated)
    }

    /// Create a new HeapAllocator for a given `Vm` and address range.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        dev: &AsahiDevice,
        vm: &mmu::Vm,
        range: Range<u64>,
        min_align: usize,
        prot: mmu::Prot,
        block_size: usize,
        mut cpu_maps: bool,
        name: fmt::Arguments<'_>,
        keep_garbage: bool,
    ) -> Result<HeapAllocator> {
        if !min_align.is_power_of_two() {
            return Err(EINVAL);
        }
        if debug_enabled(DebugFlags::ForceCPUMaps) {
            cpu_maps = true;
        }

        let name = CString::try_from_fmt(name)?;

        let inner = HeapAllocatorInner {
            dev: dev.into(),
            allocated: 0,
            backing_objects: KVec::new(),
            // TODO: This clearly needs a try_clone() or similar
            name: CString::try_from_fmt(fmt!("{}", &*name))?,
            garbage: if keep_garbage {
                Some(KVec::new())
            } else {
                None
            },
            total_garbage: 0,
        };

        let mm = mm::Allocator::new(range.start, range.range(), inner)?;

        Ok(HeapAllocator {
            dev: dev.into(),
            vm: vm.clone(),
            top: range.start,
            range,
            prot,
            min_align,
            block_size: block_size.max(min_align),
            cpu_maps,
            guard_nodes: KVec::new(),
            mm,
            name,
            garbage: if keep_garbage {
                Some({
                    let mut v = KVec::new();
                    v.reserve(128, GFP_KERNEL)?;
                    v
                })
            } else {
                None
            },
        })
    }

    /// Add a new backing block of the given size to this heap, at its top.
    ///
    /// If CPU mapping is enabled, this also adds a guard node to the range allocator to ensure that
    /// objects cannot straddle backing block boundaries, since we cannot easily create a contiguous
    /// CPU VA mapping for them. This can create some fragmentation. If CPU mapping is disabled, we
    /// skip the guard blocks, since the GPU view of the heap is always contiguous.
    ///
    /// The block never extends past the heap's range end: the G15 range-5
    /// arenas are adjacent in one Vm, so a block (or its Vm guard page) past
    /// the end would overlap the next arena's mappings. A block that would
    /// leave less than a guard before the end takes the rest of the range
    /// instead, and a block that ends exactly at the range end gets no guard,
    /// neither the guard node nor the Vm guard page: no later block can
    /// follow it, so no object can straddle it. ENOSPC if `size` does not
    /// fit.
    #[inline(never)]
    fn add_block(&mut self, size: usize) -> Result {
        let mut size_aligned = (size + mmu::UAT_PGSZ - 1) & !mmu::UAT_PGMSK;
        let rest = self.range.end.saturating_sub(self.top);
        let guard_size = if self.cpu_maps {
            self.min_align.max(mmu::UAT_PGSZ) as u64
        } else {
            0
        };

        mod_dev_dbg!(
            &self.dev,
            "HeapAllocator[{}]::add_block: size={:#x} size_al={:#x}\n",
            &*self.name,
            size,
            size_aligned,
        );

        if size_aligned as u64 > rest {
            dev_err!(
                self.dev.as_ref(),
                "HeapAllocator[{}]::add_block: Exhausted VA space: top={:#x} size={:#x} range end={:#x}\n",
                &*self.name,
                self.top,
                size_aligned,
                self.range.end,
            );
            return Err(ENOSPC);
        }
        if size_aligned as u64 + guard_size > rest {
            size_aligned = rest as usize;
        }
        let guarded = self.cpu_maps && self.top + size_aligned as u64 != self.range.end;
        crate::debug::g15_trace(format_args!(
            "add_block[{:?}]: top {:#x} size {:#x} guarded {} prot {:#x}; gem object next",
            &*self.name, self.top, size_aligned, guarded, self.prot.as_pte()
        ));

        let mut obj = crate::gem::new_kernel_object(&self.dev, size_aligned)?;
        crate::debug::g15_trace(format_args!("add_block: gem object made; map_at next"));
        if self.cpu_maps && debug_enabled(DebugFlags::FillAllocations) {
            obj.vmap()?.memset(0xde);
        }

        let gpu_ptr = self.top;
        let mapping = obj
            .map_at(&self.vm, gpu_ptr, self.prot, guarded)
            .inspect_err(|err| {
                dev_err!(
                    self.dev.as_ref(),
                    "HeapAllocator[{}]::add_block: Failed to map {:#x}..{:#x} (Vm guard page {}, heap range {:#x}..{:#x}) ({:?})\n",
                    &*self.name,
                    gpu_ptr,
                    gpu_ptr + size_aligned as u64,
                    guarded,
                    self.range.start,
                    self.range.end,
                    err
                );
            })?;
        crate::debug::g15_trace(format_args!("add_block: map_at done; vmap next"));

        if self.cpu_maps {
            // Create virtual mapping here ahead of time so that the vmap() in
            // alloc_inner() does not take the the object's dma_resv lock while
            // the mm lock is locked. mmu::Vm requires the opposite lock order.
            obj.vmap()?;
        }
        crate::debug::g15_trace(format_args!("add_block: vmap done"));

        self.mm
            .with_inner(|inner| inner.backing_objects.reserve(1, GFP_KERNEL))?;

        let mut new_top = self.top + size_aligned as u64;
        if guarded {
            let guard = guard_size as usize;
            mod_dev_dbg!(
                self.dev,
                "HeapAllocator[{}]::add_block: Adding guard node {:#x}:{:#x}\n",
                &*self.name,
                new_top,
                guard
            );

            let inner = HeapAllocationInner {
                dev: self.dev.clone(),
                ptr: None,
                real_size: 0,
            };

            let node = match self.mm.reserve_node(inner, new_top, guard as u64, 0) {
                Ok(a) => a,
                Err(a) => {
                    dev_err!(
                        self.dev.as_ref(),
                        "HeapAllocator[{}]::add_block: Failed to reserve guard node {:#x}:{:#x}: {:?}\n",
                        &*self.name,
                        new_top,
                        guard,
                        a
                    );
                    return Err(EIO);
                }
            };

            self.guard_nodes.push(node, GFP_KERNEL)?;

            new_top += guard as u64;
        }
        mod_dev_dbg!(
            &self.dev,
            "HeapAllocator[{}]::add_block: top={:#x}\n",
            &*self.name,
            new_top
        );

        self.mm.with_inner(|inner| {
            inner
                .backing_objects
                .push((obj, mapping, gpu_ptr), GFP_KERNEL)
        })?;

        self.top = new_top;

        cls_dev_dbg!(
            MemStats,
            &self.dev,
            "{} Heap: grow to {} bytes\n",
            &*self.name,
            self.top - self.range.start
        );

        Ok(())
    }

    /// Find the backing object index that backs a given GPU address.
    fn find_obj(&mut self, addr: u64) -> Result<usize> {
        self.mm.with_inner(|inner| {
            inner
                .backing_objects
                .binary_search_by(|obj| {
                    let start = obj.2;
                    let end = obj.2 + obj.0.size() as u64;
                    if start > addr {
                        Ordering::Greater
                    } else if end <= addr {
                        Ordering::Less
                    } else {
                        Ordering::Equal
                    }
                })
                .or(Err(ENOENT))
        })
    }

    /// Log why `[va, end)` could not be reserved in this heap's range
    /// allocator: the first page that is taken (bisected with probe
    /// reservations, dropped at once), and whether it is a block guard.
    fn report_busy(&mut self, va: u64, end: u64, err: Error) {
        let pg = mmu::UAT_PGSZ as u64;
        let pages = end.saturating_sub(va) / pg;
        let dev = self.dev.clone();
        let mut busy = |n: u64| {
            let probe = HeapAllocationInner {
                dev: dev.clone(),
                ptr: None,
                real_size: 0,
            };
            self.mm.reserve_node(probe, va, n * pg, 0).is_err()
        };
        let first = if pages > 0 && busy(pages) {
            let (mut lo, mut hi) = (0, pages);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if busy(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            Some(va + (hi - 1) * pg)
        } else {
            None
        };
        let guard = first.and_then(|p| {
            self.guard_nodes
                .iter()
                .find(|g| g.start() <= p && p < g.start() + g.size())
                .map(|g| g.start())
        });
        dev_err!(
            self.dev.as_ref(),
            "HeapAllocator[{}]::reserve_fixed: {:#x}..{:#x} busy ({:?}); first taken page {:x?}{}; top={:#x} range {:#x}..{:#x}\n",
            &*self.name,
            va,
            end,
            err,
            first,
            match (first, guard) {
                (None, _) => "",
                (Some(_), Some(_)) => " (block guard node)",
                (Some(_), None) => " (heap object or fixed range)",
            },
            self.top,
            self.range.start,
            self.range.end,
        );
    }

    /// Reserve `[va, va + size)` in this heap for a G15 fixed native mapping
    /// with its own PTE class `prot` (I04 W8b).
    ///
    /// The range is reserved in the heap's range allocator, so the heap
    /// never hands it out while the returned [`HeapFixedRange`] lives. The
    /// backing is the heap's own block memory: a range above the mapped top
    /// grows the heap to cover it (the block from the old top up to `va`
    /// stays ordinary free heap memory), and a range below the top uses the
    /// already mapped block. The range's PTEs are then rewritten in place to
    /// `prot`; release restores the heap class before the range becomes
    /// allocatable again.
    ///
    /// A range may end exactly at the heap's range end (a G15 section that
    /// continues into the next arena): the block grown for it then has no
    /// guard node and no Vm guard page ([`Self::add_block`]), so the next
    /// arena's piece can be mapped right at that end.
    ///
    /// Objects the heap already handed out keep their addresses. EBUSY only
    /// if the range overlaps a live object or a block guard (after one
    /// garbage collection on `keep_garbage` heaps). EINVAL outside the heap,
    /// when not UAT-page aligned, or when the heap has no CPU mapping.
    pub(crate) fn reserve_fixed(
        &mut self,
        va: u64,
        size: usize,
        prot: mmu::Prot,
    ) -> Result<HeapFixedRange> {
        let page = mmu::UAT_PGSZ as u64;
        let end = va.checked_add(size as u64).ok_or(EINVAL)?;
        if size == 0
            || va % page != 0
            || size as u64 % page != 0
            || va < self.range.start
            || end > self.range.end
            || !self.cpu_maps
        {
            return Err(EINVAL);
        }
        let hole = |dev: &AsahiDevRef| HeapAllocationInner {
            dev: dev.clone(),
            ptr: None,
            // Zero: not counted as allocated (see drop_object).
            real_size: 0,
        };
        let mut node = self.mm.reserve_node(hole(&self.dev), va, size as u64, 0);
        if node.is_err() {
            // A dropped object may still sit in the garbage list
            // (keep_garbage heaps); its job retired before the drop.
            let (count, _) = self.garbage();
            if count != 0 {
                self.collect_garbage(count);
                node = self.mm.reserve_node(hole(&self.dev), va, size as u64, 0);
            }
        }
        let node = match node {
            Ok(node) => node,
            Err(e) => {
                self.report_busy(va, end, e);
                return Err(EBUSY);
            }
        };
        crate::debug::g15_stage(format_args!(
            "reserve_fixed [{:?}] {:#x}..{:#x}: range reserved (top {:#x})",
            &*self.name, va, end, self.top
        ))?;
        if end > self.top {
            // A block ending below the range end ends in a reserved guard
            // node, and one ending at the range end leaves no room above the
            // top, so a range that starts below the top and ends above it
            // already failed the reservation. Keep the check for clarity.
            if va < self.top {
                return Err(EBUSY);
            }
            self.add_block((end - self.top) as usize)?;
            crate::debug::g15_stage(format_args!(
                "reserve_fixed [{:?}] {:#x}..{:#x}: block added (top {:#x})",
                &*self.name, va, end, self.top
            ))?;
        }
        let idx = self.find_obj(va).map_err(|_| EBUSY)?;
        let (obj_start, obj_size, p) = self.mm.with_inner(|inner| -> Result<_> {
            let obj = &mut inner.backing_objects[idx];
            Ok((obj.2, obj.0.size(), obj.0.vmap()?.as_mut_ptr() as *mut u8))
        })?;
        if obj_start > va || obj_start + (obj_size as u64) < end {
            return Err(EBUSY);
        }
        // SAFETY: [va, end) lies inside this backing object, which the heap
        // keeps mapped for its whole lifetime; `node` keeps the heap alive.
        let ptr = NonNull::new(unsafe { p.add((va - obj_start) as usize) }).ok_or(EIO)?;
        crate::debug::g15_stage(format_args!(
            "reserve_fixed [{:?}] {:#x}..{:#x}: cpu ptr {:p} (block {:#x}+{:#x}); reprot next",
            &*self.name, va, end, ptr.as_ptr(), obj_start, obj_size
        ))?;
        self.vm.g15_reprot_range(va..end, prot)?;
        let fixed = HeapFixedRange {
            vm: self.vm.clone(),
            range: va..end,
            heap_prot: self.prot,
            ptr,
            node: Some(node),
        };
        // A stop from here on drops `fixed`, which restores the heap class.
        crate::debug::g15_stage(format_args!(
            "reserve_fixed [{:?}] {:#x}..{:#x}: reprot to {:#x} applied; zeroing next",
            &*self.name, va, end, prot.as_pte()
        ))?;
        // SAFETY: `ptr` is valid for `size` bytes (checked above) and nothing
        // else references the reserved range.
        unsafe { core::ptr::write_bytes(fixed.ptr.as_ptr(), 0, size) };
        crate::debug::g15_stage(format_args!(
            "reserve_fixed [{:?}] {:#x}..{:#x}: zeroed",
            &*self.name, va, end
        ))?;
        Ok(fixed)
    }

    fn alloc_inner(&mut self, size: usize, align: usize) -> Result<HeapAllocation> {
        if align != 0 && !align.is_power_of_two() {
            return Err(EINVAL);
        }
        let align = self.min_align.max(align);
        let size_aligned = (size + align - 1) & !(align - 1);

        mod_dev_dbg!(
            &self.dev,
            "HeapAllocator[{}]::new: size={:#x} size_al={:#x}\n",
            &*self.name,
            size,
            size_aligned,
        );

        let inner = HeapAllocationInner {
            dev: self.dev.clone(),
            ptr: None,
            real_size: size,
        };
        crate::debug::g15_trace(format_args!(
            "alloc_inner[{:?}]: size {:#x} align {:#x} top {:#x} range {:#x}..{:#x}; mm insert next",
            &*self.name, size_aligned, align, self.top, self.range.start, self.range.end
        ));

        let mut node = match self.mm.insert_node_generic(
            inner,
            size_aligned as u64,
            align as u64,
            0,
            mm::InsertMode::Best,
        ) {
            Ok(a) => a,
            Err(a) => {
                // G15 render windows fall back to the next window routinely.
                if !self.name.to_bytes().starts_with(b"G15 render window") || crate::debug::g15_verbose() {
                dev_err!(
                    &self.dev.as_ref(),
                    "HeapAllocator[{}]::new: Failed to insert node of size {:#x} / align {:#x}: {:?}\n",
                    &*self.name, size_aligned, align, a
                );
                }
                return Err(a);
            }
        };

        crate::debug::g15_trace(format_args!(
            "alloc_inner: node {:#x}+{:#x}; accounting next",
            node.start(), node.size()
        ));
        self.mm.with_inner(|inner| inner.allocated += size);

        let mut new_object = false;
        let start = node.start();
        let end = start + node.size();
        if end > self.top {
            if start > self.top {
                dev_warn!(
                    self.dev.as_ref(),
                    "HeapAllocator[{}]::alloc: top={:#x}, start={:#x}\n",
                    &*self.name,
                    self.top,
                    start
                );
            }
            // Never past the range end (add_block refuses that).
            let block_size = self
                .block_size
                .max((end - self.top) as usize)
                .min((self.range.end - self.top) as usize);
            self.add_block(block_size)?;
            new_object = true;
        }
        assert!(end <= self.top);

        if self.cpu_maps {
            mod_dev_dbg!(
                self.dev,
                "HeapAllocator[{}]::alloc: mapping to CPU\n",
                &*self.name
            );

            let idx = if new_object {
                None
            } else {
                Some(match self.find_obj(start) {
                    Ok(a) => a,
                    Err(_) => {
                        dev_warn!(
                            self.dev.as_ref(),
                            "HeapAllocator[{}]::alloc: Failed to find object at {:#x}\n",
                            &*self.name,
                            start
                        );
                        return Err(EIO);
                    }
                })
            };
            crate::debug::g15_trace(format_args!(
                "alloc_inner: new block {}; backing vmap next", new_object
            ));
            let (obj_start, obj_size, p) = self.mm.with_inner(|inner| -> Result<_> {
                let idx = idx.unwrap_or(inner.backing_objects.len() - 1);
                let obj = &mut inner.backing_objects[idx];
                let p = obj.0.vmap()?.as_mut_ptr() as *mut u8;
                Ok((obj.2, obj.0.size(), p))
            })?;
            assert!(obj_start <= start);
            assert!(obj_start + obj_size as u64 >= end);
            node.as_mut().inner_mut().ptr =
                // SAFETY: Per the asserts above, this offset is always within the allocation.
                NonNull::new(unsafe { p.add((start - obj_start) as usize) });
            mod_dev_dbg!(
                self.dev,
                "HeapAllocator[{}]::alloc: CPU pointer = {:?}\n",
                &*self.name,
                node.ptr
            );
        }

        mod_dev_dbg!(
            self.dev,
            "HeapAllocator[{}]::alloc: Allocated {:#x} bytes @ {:#x}\n",
            &*self.name,
            end - start,
            start
        );

        Ok(HeapAllocation(Some(node)))
    }
}

impl Allocator for HeapAllocator {
    type Raw = HeapAllocation;

    fn cpu_maps(&self) -> bool {
        self.cpu_maps
    }

    fn min_align(&self) -> usize {
        self.min_align
    }

    fn alloc(&mut self, size: usize, align: usize) -> Result<HeapAllocation> {
        let ret = self.alloc_inner(size, align);

        if ret.is_err() {
            // G15 render windows fall back to the next window routinely.
                if !self.name.to_bytes().starts_with(b"G15 render window") || crate::debug::g15_verbose() {
                dev_warn!(
                self.dev.as_ref(),
                "HeapAllocator[{}]::alloc: Allocation of {:#x}({:#x}) size object failed\n",
                &*self.name,
                size,
                align
            );
                }
        }
        ret
    }

    fn garbage(&self) -> (usize, usize) {
        self.mm.with_inner(|inner| {
            if let Some(g) = inner.garbage.as_ref() {
                (g.len(), inner.total_garbage)
            } else {
                (0, 0)
            }
        })
    }

    fn collect_garbage(&mut self, mut count: usize) {
        if let Some(garbage) = self.garbage.as_mut() {
            garbage.clear();

            while count > 0 {
                let block = count.min(garbage.capacity());
                assert!(block > 0);

                // Take the garbage out of the inner block, so we can safely drop it without deadlocking
                self.mm.with_inner(|inner| {
                    if let Some(g) = inner.garbage.as_mut() {
                        for node in g.drain(0..block) {
                            inner.total_garbage -= node.size() as usize;
                            garbage
                                .push(node, GFP_KERNEL)
                                .expect("push() failed after reserve()");
                        }
                    }
                });

                count -= block;
                // Now drop it
                garbage.clear();
            }
        }
    }
}

impl Drop for HeapAllocatorInner {
    fn drop(&mut self) {
        mod_dev_dbg!(
            self.dev,
            "HeapAllocator[{}]: dropping allocator\n",
            &*self.name
        );
        if self.allocated > 0 {
            // This should never happen
            dev_crit!(
                self.dev.as_ref(),
                "HeapAllocator[{}]: dropping with {} bytes allocated\n",
                &*self.name,
                self.allocated
            );
        }
    }
}
