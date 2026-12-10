// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Tiled Vertex Buffer management
//!
//! This module manages the Tiled Vertex Buffer, also known as the Parameter Buffer (in imgtec
//! parlance) or the tiler heap (on other architectures). This buffer holds transformed primitive
//! data between the vertex/tiling stage and the fragment stage.
//!
//! On AGX, the buffer is a heap of 128K blocks split into 32K pages (which must be aligned to a
//! multiple of 32K in VA space). The buffer can be shared between multiple render jobs, and each
//! will allocate pages from it during vertex processing and return them during fragment processing.
//!
//! If the buffer runs out of free pages, the vertex pass stops and a partial fragment pass occurs,
//! spilling the intermediate render target state to RAM (a partial render). This is all managed
//! transparently by the firmware. Since partial renders are less efficient, the kernel must grow
//! the heap in response to feedback from the firmware to avoid partial renders in the future.
//! Currently, we only ever grow the heap, and never shrink it.
//!
//! AGX also supports memoryless render targets, which can be used for intermediate results within
//! a render pass. To support partial renders, it seems the GPU/firmware has the ability to borrow
//! pages from the TVB buffer as a temporary render target buffer. Since this happens during a
//! partial render itself, if the buffer runs out of space, it requires synchronous growth in
//! response to a firmware interrupt. This is not currently supported, but may be in the future,
//! though it is unclear whether it is worth the effort.
//!
//! This module is also in charge of managing the temporary objects associated with a single render
//! pass, which includes the top-level tile array, the tail pointer cache, preemption buffers, and
//! other miscellaneous structures collectively managed as a "scene".
//!
//! To avoid runaway memory usage, there is a maximum size for buffers (at that point it's unlikely
//! that partial renders will incur much overhead over the buffer data access itself). This is
//! different depending on whether memoryless render targets are in use, and is currently hardcoded.
//! to the most common value used by macOS.

use crate::debug::*;
use crate::driver::{AsahiDevRef, AsahiDevice};
use crate::fw::buffer;
use crate::fw::types::*;
use crate::util::*;
use crate::{
    alloc,
    fw,
    gpu,
    hw,
    mem,
    mmu,
    slotalloc, //
};
use core::sync::atomic::Ordering;
use kernel::new_mutex;
use kernel::prelude::*;
use kernel::sync::{
    Arc,
    Mutex, //
};
use kernel::{
    c_str,
    static_lock_class, //
};

const DEBUG_CLASS: DebugFlags = DebugFlags::Buffer;

/// There are 127 GPU/firmware-side buffer manager slots (yes, 127, not 128).
const NUM_BUFFERS: u32 = 127;

/// Page size bits for buffer pages (32K). VAs must be aligned to this size.
pub(crate) const PAGE_SHIFT: usize = 15;
/// Page size for buffer pages.
pub(crate) const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
/// Number of pages in a buffer block, which should be contiguous in VA space.
pub(crate) const PAGES_PER_BLOCK: usize = 4;
/// Size of a buffer block.
pub(crate) const BLOCK_SIZE: usize = PAGE_SIZE * PAGES_PER_BLOCK;

/// Exact J615/G15G ContextSwitcherGen3 render scratch allocation. Apple
/// publishes its 32-byte-aligned base and base + 0x280 to the TA command.
pub(crate) const G15_RENDER_CTXSWITCH_BYTES: usize = 0x8e0;

/// Exact G15 AGXHardwareBufferIDManager capacity. Apple G15/G15G start()
/// initializes this manager with 0x100 entries; RTKit reuses the assigned ID
/// directly as the UMA Page-Pool descriptor-table index.
pub(crate) const G15_HARDWARE_BUFFER_ID_COUNT: usize = 0x100;
const G15_HARDWARE_BUFFER_ID_NONE: u32 = u32::MAX;
const G15_HARDWARE_BUFFER_BITMAP_WORDS: usize = G15_HARDWARE_BUFFER_ID_COUNT / 64;

const fn g15_hardware_buffer_initial_free_stack() -> [u16; G15_HARDWARE_BUFFER_ID_COUNT] {
    let mut stack = [0u16; G15_HARDWARE_BUFFER_ID_COUNT];
    let mut i = 0;
    while i < G15_HARDWARE_BUFFER_ID_COUNT {
        stack[i] = (G15_HARDWARE_BUFFER_ID_COUNT - 1 - i) as u16;
        i += 1;
    }
    stack
}

const G15_HARDWARE_BUFFER_INITIAL_FREE_STACK: [u16; G15_HARDWARE_BUFFER_ID_COUNT] =
    g15_hardware_buffer_initial_free_stack();
const _: [(); 0xff] = [(); G15_HARDWARE_BUFFER_INITIAL_FREE_STACK[0] as usize];
const _: [(); 0x00] = [(); G15_HARDWARE_BUFFER_INITIAL_FREE_STACK[0xff] as usize];

/// Per-FList sticky HardwareBuffer-ID state. Apple stores the sticky ID at
/// AGXHardwareBufferBase +0x10; when an inactive ID is stolen, the old object
/// keeps that stale value until its next allocation detects the owner mismatch.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15HardwareBufferBinding {
    owner_cookie: u64,
    hardware_buffer_id: u32,
}

#[allow(dead_code)]
impl G15HardwareBufferBinding {
    pub(crate) fn new(owner_cookie: u64) -> Result<Self> {
        if owner_cookie == 0 {
            return Err(EINVAL);
        }
        Ok(Self {
            owner_cookie,
            hardware_buffer_id: G15_HARDWARE_BUFFER_ID_NONE,
        })
    }

    pub(crate) fn hardware_buffer_id(&self) -> Option<u32> {
        (self.hardware_buffer_id != G15_HARDWARE_BUFFER_ID_NONE)
            .then_some(self.hardware_buffer_id)
    }
}

/// Row 15: coherency epochs advanced while another command of the pool was
/// still in flight (g15_accounting `uma_epoch_inflight`).
pub(crate) static G15_UMA_EPOCH_INFLIGHT: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Result of one HardwareBuffer-ID reference acquisition. `first_reference`
/// matches Apple's bool out-parameter and the argument passed to
/// AGXHardwareBufferBase::prepareBufferResources(): it is true exactly on the
/// transition from zero references to one.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15HardwareBufferLease {
    pub(crate) hardware_buffer_id: u32,
    pub(crate) first_reference: bool,
}

/// Compile-only reconstruction of AGXHardwareBufferIDManager's exact G15 state
/// machine. Callers must provide external synchronization before this becomes
/// runtime-active; E079 deliberately does not instantiate or lock this object.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct G15HardwareBufferIdState {
    owners: [u64; G15_HARDWARE_BUFFER_ID_COUNT],
    refs: [u32; G15_HARDWARE_BUFFER_ID_COUNT],
    free_bitmap: [u64; G15_HARDWARE_BUFFER_BITMAP_WORDS],
    free_stack: [u16; G15_HARDWARE_BUFFER_ID_COUNT],
    free_top: i16,
}

#[allow(dead_code)]
impl G15HardwareBufferIdState {
    pub(crate) fn new() -> Self {
        Self {
            owners: [0; G15_HARDWARE_BUFFER_ID_COUNT],
            refs: [0; G15_HARDWARE_BUFFER_ID_COUNT],
            free_bitmap: [u64::MAX; G15_HARDWARE_BUFFER_BITMAP_WORDS],
            free_stack: G15_HARDWARE_BUFFER_INITIAL_FREE_STACK,
            free_top: (G15_HARDWARE_BUFFER_ID_COUNT - 1) as i16,
        }
    }

    fn set_free(&mut self, id: usize, free: bool) {
        let word = id >> 6;
        let bit = 1u64 << (id & 63);
        if free {
            self.free_bitmap[word] |= bit;
        } else {
            self.free_bitmap[word] &= !bit;
        }
    }

    fn pop_free_id(&mut self) -> Option<u32> {
        if self.free_top >= 0 {
            let top = self.free_top as usize;
            let id = self.free_stack[top] as u32;
            self.free_top -= 1;
            return Some(id);
        }

        for (word_index, word) in self.free_bitmap.iter().copied().enumerate() {
            if word != 0 {
                let bit = word.trailing_zeros() as usize;
                return Some((word_index * 64 + bit) as u32);
            }
        }
        None
    }

    fn push_free_id(&mut self, id: u32) -> Result {
        let next = self.free_top as i32 + 1;
        if next < 0 || next as usize >= G15_HARDWARE_BUFFER_ID_COUNT {
            return Err(EOVERFLOW);
        }
        self.free_top = next as i16;
        self.free_stack[next as usize] = id as u16;
        Ok(())
    }

    /// Mirrors AGXHardwareBufferIDManager::alloc(). Sticky reuse succeeds when
    /// binding ID and manager owner still match. Otherwise an unowned LIFO ID
    /// is used first; after that initial stack is exhausted, the lowest set bit
    /// in the zero-reference bitmap may steal a dormant sticky ID.
    pub(crate) fn acquire(
        &mut self,
        binding: &mut G15HardwareBufferBinding,
    ) -> Result<G15HardwareBufferLease> {
        if binding.owner_cookie == 0 {
            return Err(EINVAL);
        }

        if let Some(id) = binding.hardware_buffer_id() {
            let idx = id as usize;
            if idx < G15_HARDWARE_BUFFER_ID_COUNT && self.owners[idx] == binding.owner_cookie {
                self.refs[idx] = self.refs[idx].checked_add(1).ok_or(EOVERFLOW)?;
                self.set_free(idx, false);
                return Ok(G15HardwareBufferLease {
                    hardware_buffer_id: id,
                    first_reference: self.refs[idx] == 1,
                });
            }
        }

        let id = self.pop_free_id().ok_or(ENOSPC)?;
        let idx = id as usize;
        if idx >= G15_HARDWARE_BUFFER_ID_COUNT || self.refs[idx] != 0 {
            return Err(EIO);
        }
        self.refs[idx] = 1;
        self.set_free(idx, false);
        self.owners[idx] = binding.owner_cookie;
        binding.hardware_buffer_id = id;
        Ok(G15HardwareBufferLease {
            hardware_buffer_id: id,
            first_reference: true,
        })
    }

    /// Mirrors AGXHardwareBufferIDManager::complete(). The return value is true
    /// exactly when the reference count is zero after completion and therefore
    /// the caller must run completeBufferResources(). A normally sticky owner
    /// retains its ID/owner entry; a mismatched stale owner releases the slot to
    /// the LIFO stack after clearing the manager's owner entry.
    pub(crate) fn complete(
        &mut self,
        binding: &G15HardwareBufferBinding,
        hardware_buffer_id: u32,
    ) -> Result<bool> {
        let idx = hardware_buffer_id as usize;
        if idx >= G15_HARDWARE_BUFFER_ID_COUNT {
            return Err(EINVAL);
        }

        if self.refs[idx] != 0 {
            self.refs[idx] -= 1;
        }
        if self.refs[idx] != 0 {
            return Ok(false);
        }

        self.set_free(idx, true);
        if binding.hardware_buffer_id != hardware_buffer_id {
            self.owners[idx] = 0;
            self.push_free_id(hardware_buffer_id)?;
        }
        Ok(true)
    }
}

/// Synchronized owner for the exact G15 HardwareBuffer-ID state machine.
/// E080 defines the lock/Arc lifetime but deliberately does not instantiate this
/// manager in GpuManager, InitData, a queue, or any FList runtime object.
#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct G15HardwareBufferIdManager(Arc<Mutex<G15HardwareBufferIdState>>);

#[allow(dead_code)]
impl G15HardwareBufferIdManager {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(Arc::pin_init(
            new_mutex!(G15HardwareBufferIdState::new(), "g15_hardware_buffer_ids"),
            GFP_KERNEL,
        )?))
    }

    pub(crate) fn acquire(
        &self,
        binding: &mut G15HardwareBufferBinding,
    ) -> Result<G15HardwareBufferLease> {
        self.0.lock().acquire(binding)
    }

    pub(crate) fn complete(
        &self,
        binding: &G15HardwareBufferBinding,
        hardware_buffer_id: u32,
    ) -> Result<bool> {
        self.0.lock().complete(binding, hardware_buffer_id)
    }

    /// Run `f` under the manager lock if `binding` still owns
    /// `hardware_buffer_id`. Returns whether `f` ran: false if the ID was
    /// stolen by another owner. EBUSY if the ID is still owned and
    /// referenced. Holding the lock keeps a concurrent steal, and so the new
    /// owner's descriptor write, after `f`.
    pub(crate) fn with_dormant_owner(
        &self,
        binding: &G15HardwareBufferBinding,
        hardware_buffer_id: u32,
        f: impl FnOnce() -> Result,
    ) -> Result<bool> {
        let state = self.0.lock();
        let idx = hardware_buffer_id as usize;
        if idx >= G15_HARDWARE_BUFFER_ID_COUNT
            || binding.hardware_buffer_id() != Some(hardware_buffer_id)
            || state.owners[idx] != binding.owner_cookie
        {
            return Ok(false);
        }
        if state.refs[idx] != 0 {
            return Err(EBUSY);
        }
        f()?;
        Ok(true)
    }
}

/// Accelerator/device-global UMA ownership state recovered from exact 23J220.
///
/// E135 proves G15 initializes exactly one 0x100-entry `UMAPool`
/// AGXHardwareBufferIDManager at accelerator +0x2a08. The independent pool-ID
/// source is also global: AGXUMAPool::init() increments one zero-initialized
/// qword and stores the incremented value into pool +0x80. Keep those two
/// namespaces together here so a future live owner cannot accidentally create
/// one manager/counter per Queue.
///
/// E138 places this host-only state once in the G15 `GpuManager`, matching the
/// accelerator-global lifetime without allocating a UMAPool or consuming a pool
/// ID. No caller may treat the pool-ID sequence as Compute-only: eventual
/// TA/3D/CL pool creation must all consume this same sequence.
#[allow(dead_code)]
pub(crate) struct G15DeviceUmaOwnerState {
    hardware_buffer_ids: G15HardwareBufferIdManager,
    next_pool_id: u64,
}

/// Exact 23J220 firmware resource-stack global index ceiling.
///
/// E147 closes the shared template bookkeeping at 0x800 global elements per
/// stack. E150-E152 attach the exact mapped range-7/range-8 backing owners; E153
/// additionally mutates selected elements through this same global lifetime.
const G15_FIRMWARE_RESOURCE_MAX_SLOTS: u32 = 0x800;
const G15_FIRMWARE_RESOURCE_INNER_BITS: u32 = 32;
const G15_FIRMWARE_RESOURCE_OUTER_WORDS: usize =
    G15_FIRMWARE_RESOURCE_MAX_SLOTS as usize / G15_FIRMWARE_RESOURCE_INNER_BITS as usize;

/// Exact target stack identity used by both mapped backing construction and
/// E153 selected-element initialization. The identity fixes the proven range /
/// protection class and element geometry for each global stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum G15FirmwareResourceKind {
    TimestampQueue,
    SchedulerState,
    ChannelState,
    UncachedChannelMemory,
    CachedChannelMemory,
}

#[allow(dead_code)]
impl G15FirmwareResourceKind {
    const fn elements_per_backing(self) -> u32 {
        match self {
            Self::TimestampQueue => fw::workqueue::G15_TIMESTAMP_QUEUE_STATES_PER_BACKING as u32,
            Self::SchedulerState => fw::workqueue::G15_SCHEDULER_STATES_PER_BACKING as u32,
            Self::ChannelState => fw::workqueue::G15_CHANNEL_STATE_SLOTS_PER_BACKING as u32,
            Self::UncachedChannelMemory | Self::CachedChannelMemory => {
                fw::workqueue::G15_J615_CHANNEL_MEMORY_SLOTS_PER_BACKING as u32
            }
        }
    }

    const fn element_bytes(self) -> usize {
        match self {
            Self::TimestampQueue => fw::workqueue::G15_TIMESTAMP_QUEUE_STATE_BYTES,
            Self::SchedulerState => fw::workqueue::G15_SCHEDULER_STATE_BYTES,
            Self::ChannelState => fw::workqueue::G15_CHANNEL_STATE_BYTES,
            Self::UncachedChannelMemory | Self::CachedChannelMemory => {
                fw::workqueue::G15_J615_CHANNEL_MEMORY_BYTES
            }
        }
    }

    const fn backing_bytes(self) -> usize {
        match self {
            Self::TimestampQueue => fw::workqueue::G15_TIMESTAMP_QUEUE_BACKING_BYTES,
            Self::SchedulerState => fw::workqueue::G15_SCHEDULER_STATE_BACKING_BYTES,
            Self::ChannelState => fw::workqueue::G15_CHANNEL_STATE_BACKING_BYTES,
            Self::UncachedChannelMemory | Self::CachedChannelMemory => {
                fw::workqueue::G15_J615_CHANNEL_MEMORY_BACKING_BYTES
            }
        }
    }
}

/// Inputs retained by a future mapped device-global resource stack. E125/E126/
/// E122/E116 already close each range/protection class and exact block geometry.
/// E150 type-connects those proven allocators to E149's dynamic backing slots.
/// E151 additionally marks these exact firmware-resource allocations as
/// pre-q22 bootstrap mappings: initial PTEs are silent until the producer gate
/// becomes active, while post-activation growth/teardown remains q22-visible.
/// No current `GpuManager` constructor calls this factory.
#[allow(dead_code)]
struct G15FirmwareResourceBackingFactory {
    dev: AsahiDevRef,
    bank1: mmu::G15SharedBank1,
    mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    kind: G15FirmwareResourceKind,
}

#[allow(dead_code)]
impl G15FirmwareResourceBackingFactory {
    fn new(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
        kind: G15FirmwareResourceKind,
    ) -> Self {
        Self {
            dev: dev.into(),
            bank1,
            mapping_notifier,
            kind,
        }
    }

    fn allocate(&self) -> Result<alloc::G15SharedGpuArray<u8>> {
        let notifier = Some(self.mapping_notifier.clone());
        let mut allocator = match self.kind {
            G15FirmwareResourceKind::TimestampQueue => {
                alloc::G15SharedBank1Allocator::new_range7_timestamp_queue(
                    &self.dev,
                    self.bank1.clone(),
                    mmu::UAT_PGSZ,
                    true,
                    notifier,
                )
            }
            G15FirmwareResourceKind::SchedulerState => {
                alloc::G15SharedBank1Allocator::new_range8_scheduler_state(
                    &self.dev,
                    self.bank1.clone(),
                    mmu::UAT_PGSZ,
                    true,
                    notifier,
                )
            }
            G15FirmwareResourceKind::ChannelState => {
                alloc::G15SharedBank1Allocator::new_range8_channel_state(
                    &self.dev,
                    self.bank1.clone(),
                    mmu::UAT_PGSZ,
                    true,
                    notifier,
                )
            }
            G15FirmwareResourceKind::UncachedChannelMemory => {
                alloc::G15SharedBank1Allocator::new_range7_channel_memory(
                    &self.dev,
                    self.bank1.clone(),
                    mmu::UAT_PGSZ,
                    true,
                    notifier,
                )
            }
            G15FirmwareResourceKind::CachedChannelMemory => {
                alloc::G15SharedBank1Allocator::new_range8_channel_memory(
                    &self.dev,
                    self.bank1.clone(),
                    mmu::UAT_PGSZ,
                    true,
                    notifier,
                )
            }
        }
        .after_q22_activation();
        let backing = allocator.array_empty_shared_data::<u8>(self.kind.backing_bytes())?;
        let base: u64 = backing.weak_pointer().into();
        if backing.len() != self.kind.backing_bytes()
            || base == 0
            || base & (mmu::UAT_PGSZ as u64 - 1) != 0
        {
            return Err(EIO);
        }
        Ok(backing)
    }
}

/// One logical backing slot plus its optional real mapped owner. E149's live
/// host-only bookkeeping keeps `backing=None`; E150's dormant mapped constructor
/// stores the exact page-base range-7/range-8 allocation here so last-use mode-0
/// reclamation drops both the logical slot and GPU mapping atomically.
#[allow(dead_code)]
struct G15FirmwareResourceBackingSlot {
    live: u32,
    backing: Option<alloc::G15SharedGpuArray<u8>>,
}

/// Host-side exact bitmap/use-count state for one 23J220 firmware resource
/// stack. Apple owns one instance per resource type under AGXFirmware.
///
/// E149 closes the target shrink mode as zero. Every backing therefore starts
/// with allocation use-count zero, selection increments it, and releasing the
/// last selected element immediately removes that backing from the stack. The
/// fixed host vector below represents Apple's growable backing-pointer array;
/// `None` entries are exact logical holes and never contribute free indices.
#[allow(dead_code)]
struct G15FirmwareResourceStackState {
    elements_per_backing: u32,
    outer_free: u64,
    inner_free: [u32; G15_FIRMWARE_RESOURCE_OUTER_WORDS],
    blocks: KVec<Option<G15FirmwareResourceBackingSlot>>,
    backing_factory: Option<G15FirmwareResourceBackingFactory>,
}

#[allow(dead_code)]
impl G15FirmwareResourceStackState {
    fn new(elements_per_backing: u32) -> Result<Self> {
        Self::new_inner(elements_per_backing, None)
    }

    fn new_mapped(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
        kind: G15FirmwareResourceKind,
    ) -> Result<Self> {
        Self::new_inner(
            kind.elements_per_backing(),
            Some(G15FirmwareResourceBackingFactory::new(
                dev,
                bank1,
                mapping_notifier,
                kind,
            )),
        )
    }

    fn new_inner(
        elements_per_backing: u32,
        backing_factory: Option<G15FirmwareResourceBackingFactory>,
    ) -> Result<Self> {
        if elements_per_backing == 0 || elements_per_backing > G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }

        let max_backings = (G15_FIRMWARE_RESOURCE_MAX_SLOTS as usize)
            .div_ceil(elements_per_backing as usize);
        let mut blocks = KVec::with_capacity(max_backings, GFP_KERNEL)?;
        for _ in 0..max_backings {
            blocks.push(None, GFP_KERNEL)?;
        }

        let mut state = Self {
            elements_per_backing,
            outer_free: 0,
            inner_free: [0; G15_FIRMWARE_RESOURCE_OUTER_WORDS],
            blocks,
            backing_factory,
        };
        // Exact createInitialBacking(): the first backing exists eagerly even
        // though mode 0 seeds its allocation use-count at zero. The mapped E150
        // constructor performs the proven GPU allocation here; the current live
        // E149 constructor remains host-only.
        state.create_logical_backing(0)?;
        Ok(state)
    }

    fn block_range(&self, block: usize) -> Result<(u32, u32)> {
        let block = u32::try_from(block).map_err(|_| EOVERFLOW)?;
        let start = block
            .checked_mul(self.elements_per_backing)
            .ok_or(EOVERFLOW)?;
        if start >= G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }
        let count = self
            .elements_per_backing
            .min(G15_FIRMWARE_RESOURCE_MAX_SLOTS - start);
        Ok((start, count))
    }

    /// Borrow the exact mapped element owned by one live global selection.
    /// E153 makes the resource-stack lease, rather than an independent proof
    /// backing/index, the sole authority for selected-state mutation.
    fn selected_mapped_element(
        &mut self,
        index: u32,
        expected_kind: G15FirmwareResourceKind,
    ) -> Result<(u64, &mut [u8])> {
        if index >= G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }
        let factory = self.backing_factory.as_ref().ok_or(EINVAL)?;
        if factory.kind != expected_kind {
            return Err(EINVAL);
        }
        let element_bytes = expected_kind.element_bytes();
        let block = index / self.elements_per_backing;
        let element = index % self.elements_per_backing;
        let slot = self
            .blocks
            .get_mut(block as usize)
            .ok_or(EIO)?
            .as_mut()
            .ok_or(EIO)?;
        if slot.live == 0 {
            return Err(EIO);
        }
        let backing = slot.backing.as_mut().ok_or(EIO)?;
        let offset = (element as usize)
            .checked_mul(element_bytes)
            .ok_or(EOVERFLOW)?;
        let end = offset.checked_add(element_bytes).ok_or(EOVERFLOW)?;
        let base: u64 = backing.weak_pointer().into();
        let fwva = base.checked_add(offset as u64).ok_or(EOVERFLOW)?;
        if fwva == 0 {
            return Err(EIO);
        }
        let element = backing.as_mut_slice().get_mut(offset..end).ok_or(EIO)?;
        Ok((fwva, element))
    }

    fn mark_free_range(&mut self, start: u32, count: u32) -> Result {
        let end = start.checked_add(count).ok_or(EOVERFLOW)?;
        if end > G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }

        for index in start..end {
            let outer = (index / G15_FIRMWARE_RESOURCE_INNER_BITS) as usize;
            let inner = index % G15_FIRMWARE_RESOURCE_INNER_BITS;
            let mask = 1u32 << inner;
            let word = self.inner_free.get_mut(outer).ok_or(EIO)?;
            if *word & mask != 0 {
                return Err(EIO);
            }
            *word |= mask;
            self.outer_free |= 1u64 << outer;
        }
        Ok(())
    }

    fn clear_free_range(&mut self, start: u32, count: u32) -> Result {
        let end = start.checked_add(count).ok_or(EOVERFLOW)?;
        if end > G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }

        // A zero-use mode-0 backing must have every element free. Validate the
        // complete range first so an invariant failure cannot partially mutate
        // the two-level availability map.
        for index in start..end {
            let outer = (index / G15_FIRMWARE_RESOURCE_INNER_BITS) as usize;
            let inner = index % G15_FIRMWARE_RESOURCE_INNER_BITS;
            let mask = 1u32 << inner;
            if self.inner_free.get(outer).ok_or(EIO)? & mask == 0 {
                return Err(EIO);
            }
        }

        for index in start..end {
            let outer = (index / G15_FIRMWARE_RESOURCE_INNER_BITS) as usize;
            let inner = index % G15_FIRMWARE_RESOURCE_INNER_BITS;
            self.inner_free[outer] &= !(1u32 << inner);
            if self.inner_free[outer] == 0 {
                self.outer_free &= !(1u64 << outer);
            }
        }
        Ok(())
    }

    fn create_logical_backing(&mut self, block: usize) -> Result {
        if self.blocks.get(block).ok_or(EINVAL)?.is_some() {
            return Err(EIO);
        }
        // Exact grow ordering allocates the backing before publishing its slot
        // and free bits. Any allocation failure therefore leaves the selector
        // namespace unchanged.
        let backing = match self.backing_factory.as_ref() {
            Some(factory) => Some(factory.allocate()?),
            None => None,
        };
        let (start, count) = self.block_range(block)?;
        self.mark_free_range(start, count)?;
        // Exact allocateNewBlock() stores `(shrink_mode != 0)` at allocation
        // +0x00. All five target stacks use shrink mode 0, hence zero here.
        self.blocks[block] = Some(G15FirmwareResourceBackingSlot {
            live: 0,
            backing,
        });
        Ok(())
    }

    /// Exact grow ordering at the bookkeeping layer. Apple reuses the lowest
    /// empty backing-pointer slot before expanding its pointer array, then marks
    /// only that backing's global element range free.
    fn grow_logical_backing(&mut self) -> Result {
        for block in 0..self.blocks.len() {
            if self.blocks[block].is_none() {
                return self.create_logical_backing(block);
            }
        }
        Err(ENOSPC)
    }

    /// E147 exact two-level lowest-free selector. `trailing_zeros()` is the
    /// direct semantic equivalent of Apple's rbit/clz sequence.
    fn select(&mut self) -> Result<(u32, Option<u64>)> {
        if self.outer_free == 0 {
            self.grow_logical_backing()?;
        }

        let outer = self.outer_free.trailing_zeros();
        if outer as usize >= G15_FIRMWARE_RESOURCE_OUTER_WORDS {
            return Err(EIO);
        }
        let inner_word = self.inner_free[outer as usize];
        if inner_word == 0 {
            return Err(EIO);
        }
        let inner = inner_word.trailing_zeros();
        let index = outer
            .checked_mul(G15_FIRMWARE_RESOURCE_INNER_BITS)
            .and_then(|v| v.checked_add(inner))
            .ok_or(EOVERFLOW)?;
        if index >= G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EIO);
        }

        let block = index / self.elements_per_backing;
        let element = index % self.elements_per_backing;
        let element_bytes = self
            .backing_factory
            .as_ref()
            .map(|factory| factory.kind.element_bytes());
        let slot = self
            .blocks
            .get_mut(block as usize)
            .ok_or(EIO)?
            .as_mut()
            .ok_or(EIO)?;
        let fwva = match (&slot.backing, element_bytes) {
            (Some(backing), Some(element_bytes)) => {
                let base: u64 = backing.weak_pointer().into();
                let offset = (element as usize)
                    .checked_mul(element_bytes)
                    .ok_or(EOVERFLOW)?;
                Some(base.checked_add(offset as u64).ok_or(EOVERFLOW)?)
            }
            (None, None) => None,
            _ => return Err(EIO),
        };
        // Commit the selection only after all mapped-address arithmetic has
        // succeeded, so an impossible geometry error cannot consume a live
        // reference while leaving the availability bit set.
        slot.live = slot.live.checked_add(1).ok_or(EOVERFLOW)?;

        let mask = 1u32 << inner;
        self.inner_free[outer as usize] &= !mask;
        if self.inner_free[outer as usize] == 0 {
            self.outer_free &= !(1u64 << outer);
        }
        Ok((index, fwva))
    }

    /// Exact mode-0 release transaction. Apple first returns the selected bit
    /// and decrements the backing use-count. If that count reaches zero,
    /// `releaseAllocationBlockIfPossible(..., false)` removes the entire
    /// backing and clears all of its availability bits. A later grow may reuse
    /// the resulting backing-slot hole, but not until the remaining present
    /// backings have no free elements.
    fn release(&mut self, index: u32) -> Result {
        if index >= G15_FIRMWARE_RESOURCE_MAX_SLOTS {
            return Err(EINVAL);
        }
        let outer = (index / G15_FIRMWARE_RESOURCE_INNER_BITS) as usize;
        let inner = index % G15_FIRMWARE_RESOURCE_INNER_BITS;
        let mask = 1u32 << inner;
        if self.inner_free.get(outer).ok_or(EIO)? & mask != 0 {
            return Err(EINVAL);
        }

        let block = index / self.elements_per_backing;
        let block_usize = block as usize;
        let becomes_zero = {
            let slot = self
                .blocks
                .get_mut(block_usize)
                .ok_or(EIO)?
                .as_mut()
                .ok_or(EINVAL)?;
            if slot.live == 0 {
                return Err(EIO);
            }
            slot.live -= 1;
            slot.live == 0
        };

        self.inner_free[outer] |= mask;
        self.outer_free |= 1u64 << outer;

        if becomes_zero {
            let (start, count) = self.block_range(block_usize)?;
            self.clear_free_range(start, count)?;
            // Dropping the slot also drops the mapped backing in E150's
            // dormant mapped mode, matching exact mode-0 freeAllocationBlock().
            self.blocks[block_usize] = None;
        }
        Ok(())
    }
}

/// One independently locked device-global firmware resource stack. A lease is
/// the only public result of selection and returns its exact global index on
/// drop, preventing future callers from forgetting the release transaction.
#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct G15FirmwareResourceStackManager(
    Arc<Mutex<G15FirmwareResourceStackState>>,
);

#[allow(dead_code)]
impl G15FirmwareResourceStackManager {
    fn select(&self) -> Result<G15FirmwareResourceLease> {
        let (index, fwva) = self.0.lock().select()?;
        Ok(G15FirmwareResourceLease {
            manager: self.clone(),
            index,
            fwva,
        })
    }
}

#[allow(dead_code)]
pub(crate) struct G15FirmwareResourceLease {
    manager: G15FirmwareResourceStackManager,
    index: u32,
    fwva: Option<u64>,
}

#[allow(dead_code)]
impl G15FirmwareResourceLease {
    pub(crate) fn index(&self) -> u32 {
        self.index
    }

    /// E150 maps each global selection onto the exact element FWVA from its
    /// real range-7/range-8 backing. E152 makes this present for every live G15
    /// resource lease.
    pub(crate) fn mapped_fwva(&self) -> Result<u64> {
        self.fwva.ok_or(EINVAL)
    }

    fn put_u16(slot: &mut [u8], offset: usize, value: u16) -> Result {
        let end = offset.checked_add(2).ok_or(EOVERFLOW)?;
        slot.get_mut(offset..end)
            .ok_or(EINVAL)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn put_u32(slot: &mut [u8], offset: usize, value: u32) -> Result {
        let end = offset.checked_add(4).ok_or(EOVERFLOW)?;
        slot.get_mut(offset..end)
            .ok_or(EINVAL)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn get_u32(slot: &[u8], offset: usize) -> Result<u32> {
        let end = offset.checked_add(4).ok_or(EOVERFLOW)?;
        let bytes: [u8; 4] = slot
            .get(offset..end)
            .ok_or(EINVAL)?
            .try_into()
            .map_err(|_| EINVAL)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn get_u32_volatile(slot: &[u8], offset: usize) -> Result<u32> {
        let end = offset.checked_add(4).ok_or(EOVERFLOW)?;
        slot.get(offset..end).ok_or(EINVAL)?;
        let ptr = slot.as_ptr();
        // SAFETY: The range check above covers all four byte loads. Byte reads
        // avoid alignment requirements while forcing fresh observations of
        // firmware-written shared memory.
        let bytes = unsafe {
            [
                ptr.add(offset).read_volatile(),
                ptr.add(offset + 1).read_volatile(),
                ptr.add(offset + 2).read_volatile(),
                ptr.add(offset + 3).read_volatile(),
            ]
        };
        Ok(u32::from_le_bytes(bytes))
    }

    fn get_u64_volatile(slot: &[u8], offset: usize) -> Result<u64> {
        let end = offset.checked_add(8).ok_or(EOVERFLOW)?;
        slot.get(offset..end).ok_or(EINVAL)?;
        let ptr = slot.as_ptr();
        // SAFETY: The range check above covers all eight byte loads. Byte
        // reads avoid alignment requirements and observe the firmware-shared
        // ring slot without touching GPU MMIO.
        let bytes = unsafe {
            [
                ptr.add(offset).read_volatile(),
                ptr.add(offset + 1).read_volatile(),
                ptr.add(offset + 2).read_volatile(),
                ptr.add(offset + 3).read_volatile(),
                ptr.add(offset + 4).read_volatile(),
                ptr.add(offset + 5).read_volatile(),
                ptr.add(offset + 6).read_volatile(),
                ptr.add(offset + 7).read_volatile(),
            ]
        };
        Ok(u64::from_le_bytes(bytes))
    }

    fn put_u64(slot: &mut [u8], offset: usize, value: u64) -> Result {
        let end = offset.checked_add(8).ok_or(EOVERFLOW)?;
        slot.get_mut(offset..end)
            .ok_or(EINVAL)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    /// Exact ordinary-J615 `AGXTimeStampQueue::resetTimeStampQueueState()`.
    /// E153 closes the stock producer: the ordinary Metal command queue has
    /// OpenGL/qos flag false, so setUpdateMode(false) leaves state +0x10 zero.
    fn reset_timestamp_queue_j615_stock(&self) -> Result<u64> {
        let mut state = self.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::TimestampQueue,
        )?;
        for byte in slot.iter_mut() {
            *byte = 0;
        }
        Self::put_u64(slot, 0x08, fwva)?;
        Self::put_u32(slot, 0x10, 0)?;
        Ok(fwva)
    }

    /// Exact normal-J615 `AGXCommandQueue::init()` scheduler-state reset. Apple
    /// clears only the first 0x38 bytes and preserves the final eight bytes.
    fn reset_scheduler_state_j615(&self) -> Result<u64> {
        let mut state = self.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::SchedulerState,
        )?;
        let reset = slot
            .get_mut(..fw::workqueue::G15_SCHEDULER_STATE_HOST_RESET_BYTES)
            .ok_or(EIO)?;
        for byte in reset.iter_mut() {
            *byte = 0;
        }
        Self::put_u16(slot, 0x00, u16::MAX)?;
        slot[0x05] = 1;
        slot[0x22] = 0xff;
        Self::put_u32(slot, 0x23, 0)?;
        slot[0x27] = fw::workqueue::G15_J615_SCHEDULER_SHARED_BYTE_27;
        Ok(fwva)
    }

    /// Exact J615 CL reset of one selected uncached channel-memory element.
    /// Apple writes only these six u32 locations and does not bulk-clear 0x2860.
    fn reset_uncached_channel_memory_j615_cl(&self) -> Result<u64> {
        self.reset_uncached_channel_memory_j615(
            fw::workqueue::G15_J615_CL_UNCACHED_CHANNEL_VALUE_50,
        )
    }

    /// Pipe-generic form of the reset above: the same six u32 writes in the
    /// same order, with the +0x50 ring size supplied by the caller.
    fn reset_uncached_channel_memory_j615(&self, ring_size_50: u32) -> Result<u64> {
        let mut state = self.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::UncachedChannelMemory,
        )?;
        Self::put_u32(slot, 0x00, 0)?;
        Self::put_u32(slot, 0x10, 0)?;
        Self::put_u32(slot, 0x20, 0)?;
        Self::put_u32(slot, 0x30, 0)?;
        Self::put_u32(slot, 0x40, 0)?;
        Self::put_u32(slot, 0x50, ring_size_50)?;
        Ok(fwva)
    }

    fn cached_channel_memory_fwva(&self) -> Result<u64> {
        let mut state = self.manager.0.lock();
        let (fwva, _slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::CachedChannelMemory,
        )?;
        Ok(fwva)
    }

    #[allow(clippy::too_many_arguments)]
    fn reset_channel_state_j615_cl(
        &self,
        uncached_channel_fwva: u64,
        cached_channel_fwva: u64,
        timestamp_queue_state_fwva: u64,
        channel_4c_value: u32,
        scheduler_state_fwva: u64,
        effective_priority: u32,
        queue_qos: u32,
        transport_priority: u32,
    ) -> Result<u64> {
        if uncached_channel_fwva == 0
            || cached_channel_fwva == 0
            || timestamp_queue_state_fwva == 0
            || scheduler_state_fwva == 0
        {
            return Err(EINVAL);
        }
        let priority = fw::workqueue::g15_j615_cl_priority_image(effective_priority, queue_qos)
            .ok_or(EINVAL)?;
        let mut state = self.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::ChannelState,
        )?;
        Self::write_channel_state_header(
            fwva,
            slot,
            uncached_channel_fwva,
            cached_channel_fwva,
            timestamp_queue_state_fwva,
            channel_4c_value,
            scheduler_state_fwva,
            fw::workqueue::G15_J615_CDM_BACKOFF_TIMEOUT,
        )?;

        // R26 has two traced queue roles. The CL0 prelude uses Apple's
        // priority-0 image, while the write1337 CL2 queue retains R3's exact
        // priority-2 image. Reject every other transport priority here.
        let _ = priority;
        let image = match transport_priority {
            0 => (0, 0, 0xffff_ffff_ffff_0000, 1, 0, 1),
            2 => (2, 2, 0xffff_0000_0000_0000, 0, 0, 2),
            _ => return Err(EINVAL),
        };
        Self::write_channel_priority_words(
            slot,
            &G15ChannelPriorityWords {
                word_30: image.0,
                word_34: image.1,
                mask_38: image.2,
                word_40: image.3,
                word_44: image.4,
                word_48: image.5,
            },
        )?;
        Ok(fwva)
    }

    /// Pipe-generic channel-state reset for TA/3D channels. Same header and
    /// write order as `reset_channel_state_j615_cl`, with every CL-specific
    /// constant taken from `image` instead.
    fn reset_channel_state_j615_pipe(
        &self,
        uncached_channel_fwva: u64,
        cached_channel_fwva: u64,
        timestamp_queue_state_fwva: u64,
        scheduler_state_fwva: u64,
        image: &G15PipeChannelStateImage,
    ) -> Result<u64> {
        if uncached_channel_fwva == 0
            || cached_channel_fwva == 0
            || timestamp_queue_state_fwva == 0
            || scheduler_state_fwva == 0
        {
            return Err(EINVAL);
        }
        let mut state = self.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            self.index,
            G15FirmwareResourceKind::ChannelState,
        )?;
        Self::write_channel_state_header(
            fwva,
            slot,
            uncached_channel_fwva,
            cached_channel_fwva,
            timestamp_queue_state_fwva,
            image.owner_pid_50,
            scheduler_state_fwva,
            image.byte_ac,
        )?;
        crate::debug::g15_stage(format_args!(
            "init pipe: channel state {:#x} header written (pid {} +0xac {})",
            fwva, image.owner_pid_50, image.byte_ac
        ))?;
        // Apple's priority-0 image for render pipes (and priority-0 queues)
        // was negative in G2.
        Self::write_channel_priority_words(slot, &image.priority)?;
        crate::debug::g15_stage(format_args!(
            "init pipe: channel state priority words written"
        ))?;
        Ok(fwva)
    }

    /// Zero one selected channel-state element and write its pointer header.
    #[allow(clippy::too_many_arguments)]
    fn write_channel_state_header(
        fwva: u64,
        slot: &mut [u8],
        uncached_channel_fwva: u64,
        cached_channel_fwva: u64,
        timestamp_queue_state_fwva: u64,
        channel_4c_value: u32,
        scheduler_state_fwva: u64,
        byte_ac: u8,
    ) -> Result {
        let gpu_buf_fwva = fwva
            .checked_add(fw::workqueue::G15_CHANNEL_STATE_GPU_BUF_OFFSET as u64)
            .ok_or(EOVERFLOW)?;
        if gpu_buf_fwva == 0 {
            return Err(EIO);
        }

        for byte in slot.iter_mut() {
            *byte = 0;
        }
        Self::put_u64(slot, 0x00, uncached_channel_fwva)?;
        Self::put_u64(slot, 0x08, cached_channel_fwva)?;
        Self::put_u64(slot, 0x10, timestamp_queue_state_fwva)?;
        Self::put_u64(slot, 0x18, gpu_buf_fwva)?;
        Self::put_u32(slot, 0x2c, u32::MAX)?;
        Self::put_u32(slot, 0x30, 4)?;
        Self::put_u32(slot, 0x4c, u32::MAX)?;
        Self::put_u32(slot, 0x50, channel_4c_value)?;
        Self::put_u64(slot, 0xa4, scheduler_state_fwva)?;
        slot[0xac] = byte_ac;
        Ok(())
    }

    fn write_channel_priority_words(slot: &mut [u8], words: &G15ChannelPriorityWords) -> Result {
        Self::put_u32(slot, 0x30, words.word_30)?;
        Self::put_u32(slot, 0x34, words.word_34)?;
        Self::put_u64(slot, 0x38, words.mask_38)?;
        Self::put_u32(slot, 0x40, words.word_40)?;
        Self::put_u32(slot, 0x44, words.word_44)?;
        Self::put_u32(slot, 0x48, words.word_48)?;
        Ok(())
    }
}

/// QueueInfo `+0x30..+0x4b` priority words, in write order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15ChannelPriorityWords {
    pub(crate) word_30: u32,
    pub(crate) word_34: u32,
    pub(crate) mask_38: u64,
    pub(crate) word_40: u32,
    pub(crate) word_44: u32,
    pub(crate) word_48: u32,
}

/// Channel-state values that `initialize_j615_cl` hardcodes for the CL
/// channel. A TA/3D channel supplies them explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15PipeChannelStateImage {
    /// QueueInfo `+0x50` process identity (CL: 0x120, R36).
    pub(crate) owner_pid_50: u32,
    /// Channel-state byte `+0xac` (CL: CDM backoff timeout 4).
    pub(crate) byte_ac: u8,
    /// QueueInfo `+0x30..+0x4b` (CL: chosen by transport priority).
    pub(crate) priority: G15ChannelPriorityWords,
    /// Uncached channel memory `+0x50`, the command-ring entry count
    /// (CL: 0x500).
    pub(crate) ring_size_50: u32,
}

/// Exact identity consumed by G15 DeviceControl opcode 0x11 when releasing
/// one selected `_AGFISchedulerState` at command-queue teardown.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15SchedulerReleaseInfo {
    pub(crate) fwva: u64,
    pub(crate) ctx_27: u8,
    pub(crate) ctx_0: u8,
    pub(crate) ctx_1: u8,
    pub(crate) ctx_4: u8,
}

/// Exact command-queue-lifetime resource selections. E147 proves the scheduler
/// and timestamp namespaces are independent even though both are acquired by
/// AGXCommandQueue construction.
#[allow(dead_code)]
pub(crate) struct G15FirmwareCommandQueueResourceLeases {
    timestamp_queue: G15FirmwareResourceLease,
    scheduler_state: G15FirmwareResourceLease,
}

#[allow(dead_code)]
impl G15FirmwareCommandQueueResourceLeases {
    /// Queue-lifetime initialization of the two exact global selections. This
    /// replaces E127's per-command local backing resets.
    pub(crate) fn initialize_j615_stock(&self) -> Result {
        self.timestamp_queue.reset_timestamp_queue_j615_stock()?;
        self.scheduler_state.reset_scheduler_state_j615()?;
        Ok(())
    }

    fn timestamp_queue_fwva(&self) -> Result<u64> {
        self.timestamp_queue.mapped_fwva()
    }

    fn scheduler_state_fwva(&self) -> Result<u64> {
        self.scheduler_state.mapped_fwva()
    }

    /// E188 exact `AGXCommandQueue::free()` source: selected scheduler FWVA
    /// plus bytes +0x27/+0x00/+0x01/+0x04, captured before the selection is
    /// returned to firmware resource stack +0xdb8.
    pub(crate) fn scheduler_release_info(&self) -> Result<G15SchedulerReleaseInfo> {
        let lease = &self.scheduler_state;
        let mut state = lease.manager.0.lock();
        let (fwva, slot) = state.selected_mapped_element(
            lease.index,
            G15FirmwareResourceKind::SchedulerState,
        )?;
        if fwva == 0 || Some(fwva) != lease.fwva {
            return Err(EIO);
        }
        Ok(G15SchedulerReleaseInfo {
            fwva,
            ctx_27: *slot.get(0x27).ok_or(EIO)?,
            ctx_0: *slot.first().ok_or(EIO)?,
            ctx_1: *slot.get(0x01).ok_or(EIO)?,
            ctx_4: *slot.get(0x04).ok_or(EIO)?,
        })
    }
}

/// Proven initialized view of one selected J615 CL channel-state resource.
/// The actual lifetime remains owned by `G15FirmwareChannelResourceLeases`;
/// this token only carries the exact FWVA across the dormant channel owner
/// graph without reopening a raw-address input boundary.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15ChannelTransportState {
    pub(crate) doneptr: u32,
    pub(crate) wptr: u32,
    pub(crate) ring_size: u32,
}

/// CPU-visible selected-channel state used to distinguish host publication,
/// firmware fetch, scheduler admission, and final retirement. Every field is
/// read from coherent shared backing; this snapshot performs no GPU MMIO.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15ChannelExecutionState {
    pub(crate) transport: G15ChannelTransportState,
    pub(crate) unk_10: u32,
    pub(crate) unk_20: u32,
    pub(crate) gpu_rptr: u32,
    pub(crate) published_command_0: u64,
    pub(crate) queue_gpu_rptr1: u32,
    pub(crate) queue_gpu_rptr2: u32,
    pub(crate) queue_gpu_rptr3: u32,
    pub(crate) queue_event_id: u32,
    pub(crate) queue_busy: u32,
    pub(crate) queue_unk_80: u32,
    pub(crate) queue_has_commands: u32,
    pub(crate) queue_unk_88: u32,
    pub(crate) queue_unk_8c: u32,
    pub(crate) queue_unk_90: u32,
    pub(crate) queue_unk_94: u32,
    pub(crate) queue_inflight_commands: u32,
    pub(crate) queue_unk_9c: u32,
    pub(crate) queue_unk_a0: u32,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15InitializedFirmwareChannelResources {
    channel_state_fwva: u64,
}

#[allow(dead_code)]
impl G15InitializedFirmwareChannelResources {
    pub(crate) fn channel_state_fwva(self) -> u64 {
        self.channel_state_fwva
    }
}

/// Exact AGXChannel-lifetime selections from the three shared channel resource
/// stacks. E153 initializes these mapped global elements directly and removes
/// E127's duplicate local backing/index layer.
#[allow(dead_code)]
pub(crate) struct G15FirmwareChannelResourceLeases {
    channel_state: G15FirmwareResourceLease,
    uncached_channel_memory: G15FirmwareResourceLease,
    cached_channel_memory: G15FirmwareResourceLease,
    // Ring entry count written to uncached +0x50 at initialization. Starts at
    // the CL value, which `initialize_j615_cl` writes; only
    // `initialize_j615_pipe` changes it.
    ring_size_50: core::sync::atomic::AtomicU32,
}

#[allow(dead_code)]
impl G15FirmwareChannelResourceLeases {
    pub(crate) fn initialize_j615_cl(
        &self,
        queue: &G15FirmwareCommandQueueResourceLeases,
        channel_4c_value: u32,
        effective_priority: u32,
        queue_qos: u32,
        transport_priority: u32,
    ) -> Result<G15InitializedFirmwareChannelResources> {
        let timestamp_queue_state_fwva = queue.timestamp_queue_fwva()?;
        let scheduler_state_fwva = queue.scheduler_state_fwva()?;
        let uncached_channel_fwva = self
            .uncached_channel_memory
            .reset_uncached_channel_memory_j615_cl()?;
        let cached_channel_fwva = self.cached_channel_memory.cached_channel_memory_fwva()?;
        let channel_state_fwva = self.channel_state.reset_channel_state_j615_cl(
            uncached_channel_fwva,
            cached_channel_fwva,
            timestamp_queue_state_fwva,
            channel_4c_value,
            scheduler_state_fwva,
            effective_priority,
            queue_qos,
            transport_priority,
        )?;
        Ok(G15InitializedFirmwareChannelResources {
            channel_state_fwva,
        })
    }

    /// TA/3D counterpart of `initialize_j615_cl`: same selections and reset
    /// order, with the CL constants replaced by `image`.
    pub(crate) fn initialize_j615_pipe(
        &self,
        queue: &G15FirmwareCommandQueueResourceLeases,
        image: &G15PipeChannelStateImage,
    ) -> Result<G15InitializedFirmwareChannelResources> {
        let ring_bytes = (image.ring_size_50 as usize)
            .checked_mul(core::mem::size_of::<u64>())
            .ok_or(EOVERFLOW)?;
        if image.ring_size_50 < 2 || ring_bytes > fw::workqueue::G15_J615_CHANNEL_MEMORY_BYTES {
            return Err(EINVAL);
        }
        let timestamp_queue_state_fwva = queue.timestamp_queue_fwva()?;
        let scheduler_state_fwva = queue.scheduler_state_fwva()?;
        let uncached_channel_fwva = self
            .uncached_channel_memory
            .reset_uncached_channel_memory_j615(image.ring_size_50)?;
        self.ring_size_50
            .store(image.ring_size_50, Ordering::Release);
        crate::debug::g15_stage(format_args!(
            "init pipe: uncached channel memory {:#x} reset (ring {})",
            uncached_channel_fwva, image.ring_size_50
        ))?;
        let cached_channel_fwva = self.cached_channel_memory.cached_channel_memory_fwva()?;
        let channel_state_fwva = self.channel_state.reset_channel_state_j615_pipe(
            uncached_channel_fwva,
            cached_channel_fwva,
            timestamp_queue_state_fwva,
            scheduler_state_fwva,
            image,
        )?;
        Ok(G15InitializedFirmwareChannelResources {
            channel_state_fwva,
        })
    }

    /// Exact E184 firmware-facing QueueInfo pointer: AGXChannel +0x90 is the
    /// selected `_AGFIChannelState` base, whose first 0xb0 bytes are QueueInfo.
    pub(crate) fn transport_queue_info_fwva(&self) -> Result<u64> {
        let fwva = self.channel_state.mapped_fwva()?;
        if fwva == 0 {
            return Err(EIO);
        }
        Ok(fwva)
    }

    /// Read the three exact E184 ring-state words from selected uncached
    /// channel memory. These are independent of the generic WorkQueue RingState.
    pub(crate) fn transport_state(&self) -> Result<G15ChannelTransportState> {
        let mut state = self.uncached_channel_memory.manager.0.lock();
        let (_fwva, slot) = state.selected_mapped_element(
            self.uncached_channel_memory.index,
            G15FirmwareResourceKind::UncachedChannelMemory,
        )?;
        let doneptr = G15FirmwareResourceLease::get_u32(slot, 0x00)?;
        let wptr = G15FirmwareResourceLease::get_u32(slot, 0x40)?;
        let ring_size = G15FirmwareResourceLease::get_u32(slot, 0x50)?;
        if ring_size != self.ring_size_50.load(Ordering::Acquire)
            || doneptr >= ring_size
            || wptr >= ring_size
        {
            return Err(EIO);
        }
        Ok(G15ChannelTransportState {
            doneptr,
            wptr,
            ring_size,
        })
    }

    /// Read all known progress-bearing fields for the selected CL channel.
    /// This is diagnostic only and does not mutate the command, ring, or
    /// scheduler state.
    pub(crate) fn execution_state(&self) -> Result<G15ChannelExecutionState> {
        let transport = self.transport_state()?;
        let (unk_10, unk_20, gpu_rptr) = {
            let mut state = self.uncached_channel_memory.manager.0.lock();
            let (_fwva, slot) = state.selected_mapped_element(
                self.uncached_channel_memory.index,
                G15FirmwareResourceKind::UncachedChannelMemory,
            )?;
            (
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x10)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x20)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x30)?,
            )
        };
        let published_command_0 = {
            let mut state = self.cached_channel_memory.manager.0.lock();
            let (_fwva, slot) = state.selected_mapped_element(
                self.cached_channel_memory.index,
                G15FirmwareResourceKind::CachedChannelMemory,
            )?;
            G15FirmwareResourceLease::get_u64_volatile(slot, 0x00)?
        };
        let (
            queue_gpu_rptr1,
            queue_gpu_rptr2,
            queue_gpu_rptr3,
            queue_event_id,
            queue_busy,
            queue_unk_80,
            queue_has_commands,
            queue_unk_88,
            queue_unk_8c,
            queue_unk_90,
            queue_unk_94,
            queue_inflight_commands,
            queue_unk_9c,
            queue_unk_a0,
        ) = {
            let mut state = self.channel_state.manager.0.lock();
            let (_fwva, slot) = state.selected_mapped_element(
                self.channel_state.index,
                G15FirmwareResourceKind::ChannelState,
            )?;
            (
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x20)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x24)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x28)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x2c)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x60)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x80)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x84)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x88)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x8c)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x90)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x94)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x98)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0x9c)?,
                G15FirmwareResourceLease::get_u32_volatile(slot, 0xa0)?,
            )
        };

        Ok(G15ChannelExecutionState {
            transport,
            unk_10,
            unk_20,
            gpu_rptr,
            published_command_0,
            queue_gpu_rptr1,
            queue_gpu_rptr2,
            queue_gpu_rptr3,
            queue_event_id,
            queue_busy,
            queue_unk_80,
            queue_has_commands,
            queue_unk_88,
            queue_unk_8c,
            queue_unk_90,
            queue_unk_94,
            queue_inflight_commands,
            queue_unk_9c,
            queue_unk_a0,
        })
    }

    /// Nonblocking Linux form of exact E184 `writeChannelCommandPointer()`.
    /// The future WorkQueue caller already serializes command insertion; return
    /// EBUSY rather than spinning if firmware still owns the next slot.
    pub(crate) fn transport_write_command(&self, command_fwva: u64) -> Result<u32> {
        if command_fwva == 0 {
            return Err(EINVAL);
        }
        let before = self.transport_state()?;
        let next = (before.wptr + 1) % before.ring_size;
        if next == before.doneptr {
            return Err(EBUSY);
        }

        {
            let mut state = self.cached_channel_memory.manager.0.lock();
            let (_fwva, slot) = state.selected_mapped_element(
                self.cached_channel_memory.index,
                G15FirmwareResourceKind::CachedChannelMemory,
            )?;
            let offset = (before.wptr as usize)
                .checked_mul(core::mem::size_of::<u64>())
                .ok_or(EOVERFLOW)?;
            G15FirmwareResourceLease::put_u64(slot, offset, command_fwva)?;
        }

        // Exact host ordering is command pointer -> dmb ish -> CPU wptr.
        mem::sync();

        {
            let mut state = self.uncached_channel_memory.manager.0.lock();
            let (_fwva, slot) = state.selected_mapped_element(
                self.uncached_channel_memory.index,
                G15FirmwareResourceKind::UncachedChannelMemory,
            )?;
            let current = G15FirmwareResourceLease::get_u32(slot, 0x40)?;
            let ring_size = G15FirmwareResourceLease::get_u32(slot, 0x50)?;
            if current != before.wptr || ring_size != before.ring_size {
                return Err(EBUSY);
            }
            G15FirmwareResourceLease::put_u32(slot, 0x40, next)?;
        }
        Ok(next)
    }
}

#[allow(dead_code)]
impl Drop for G15FirmwareResourceLease {
    fn drop(&mut self) {
        // A lease can only be constructed by a successful selection. Failure
        // here therefore indicates an internal bookkeeping invariant violation.
        // Keep Drop infallible; E152 may own a mapped backing, but failed release
        // must not fabricate a free index or tear down an address still leased.
        let _ = self.manager.0.lock().release(self.index);
    }
}

/// Accelerator/device-global placement of the five exact 23J220 firmware
/// resource stacks recovered by E147. E152 gives the manager graph their exact
/// mapped eager backings, but still creates no QueueInfo/WorkQueue/RunCompute
/// writer and exposes selected FWVAs only through explicit resource leases.
///
/// Each manager is constructed at a distinct `new_mutex!` callsite so lockdep
/// keeps the five independent Apple stack locks as distinct classes.
#[allow(dead_code)]
pub(crate) struct G15DeviceFirmwareResourceState {
    timestamp_queue: G15FirmwareResourceStackManager,
    scheduler_state: G15FirmwareResourceStackManager,
    channel_state: G15FirmwareResourceStackManager,
    uncached_channel_memory: G15FirmwareResourceStackManager,
    cached_channel_memory: G15FirmwareResourceStackManager,
}

#[allow(dead_code)]
impl G15DeviceFirmwareResourceState {
    pub(crate) fn new_device_global() -> Result<Self> {
        let timestamp_queue = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new(
                    fw::workqueue::G15_TIMESTAMP_QUEUE_STATES_PER_BACKING as u32,
                )?,
                "g15_fw_timestamp_queue"
            ),
            GFP_KERNEL,
        )?);
        let scheduler_state = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new(
                    fw::workqueue::G15_SCHEDULER_STATES_PER_BACKING as u32,
                )?,
                "g15_fw_scheduler_state"
            ),
            GFP_KERNEL,
        )?);
        let channel_state = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new(
                    fw::workqueue::G15_CHANNEL_STATE_SLOTS_PER_BACKING as u32,
                )?,
                "g15_fw_channel_state"
            ),
            GFP_KERNEL,
        )?);
        let uncached_channel_memory = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new(
                    fw::workqueue::G15_J615_CHANNEL_MEMORY_SLOTS_PER_BACKING as u32,
                )?,
                "g15_fw_uncached_channel_memory"
            ),
            GFP_KERNEL,
        )?);
        let cached_channel_memory = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new(
                    fw::workqueue::G15_J615_CHANNEL_MEMORY_SLOTS_PER_BACKING as u32,
                )?,
                "g15_fw_cached_channel_memory"
            ),
            GFP_KERNEL,
        )?);

        Ok(Self {
            timestamp_queue,
            scheduler_state,
            channel_state,
            uncached_channel_memory,
            cached_channel_memory,
        })
    }

    /// E150/E152 mapped device-global variant. It eagerly allocates one exact
    /// first backing for each stack, and later growth/release owns real mapped
    /// blocks behind E149's mode-0 slot transaction. E151 marks those eager
    /// mappings bootstrap-silent; E152 installs this constructor in the G15
    /// pre-RTKit manager graph and activates q22 only after firmware_ready.
    pub(crate) fn new_mapped_device_global(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    ) -> Result<Self> {
        let timestamp_queue = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new_mapped(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                    G15FirmwareResourceKind::TimestampQueue,
                )?,
                "g15_fw_timestamp_queue_mapped"
            ),
            GFP_KERNEL,
        )?);
        let scheduler_state = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new_mapped(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                    G15FirmwareResourceKind::SchedulerState,
                )?,
                "g15_fw_scheduler_state_mapped"
            ),
            GFP_KERNEL,
        )?);
        let channel_state = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new_mapped(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                    G15FirmwareResourceKind::ChannelState,
                )?,
                "g15_fw_channel_state_mapped"
            ),
            GFP_KERNEL,
        )?);
        let uncached_channel_memory = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new_mapped(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                    G15FirmwareResourceKind::UncachedChannelMemory,
                )?,
                "g15_fw_uncached_channel_memory_mapped"
            ),
            GFP_KERNEL,
        )?);
        let cached_channel_memory = G15FirmwareResourceStackManager(Arc::pin_init(
            new_mutex!(
                G15FirmwareResourceStackState::new_mapped(
                    dev,
                    bank1,
                    mapping_notifier,
                    G15FirmwareResourceKind::CachedChannelMemory,
                )?,
                "g15_fw_cached_channel_memory_mapped"
            ),
            GFP_KERNEL,
        )?);

        Ok(Self {
            timestamp_queue,
            scheduler_state,
            channel_state,
            uncached_channel_memory,
            cached_channel_memory,
        })
    }

    pub(crate) fn select_timestamp_queue(&self) -> Result<G15FirmwareResourceLease> {
        self.timestamp_queue.select()
    }

    pub(crate) fn select_scheduler_state(&self) -> Result<G15FirmwareResourceLease> {
        self.scheduler_state.select()
    }

    pub(crate) fn select_channel_state(&self) -> Result<G15FirmwareResourceLease> {
        self.channel_state.select()
    }

    pub(crate) fn select_uncached_channel_memory(&self) -> Result<G15FirmwareResourceLease> {
        self.uncached_channel_memory.select()
    }

    pub(crate) fn select_cached_channel_memory(&self) -> Result<G15FirmwareResourceLease> {
        self.cached_channel_memory.select()
    }

    pub(crate) fn select_command_queue_resources(
        &self,
    ) -> Result<G15FirmwareCommandQueueResourceLeases> {
        let timestamp_queue = self.select_timestamp_queue()?;
        let scheduler_state = self.select_scheduler_state()?;
        Ok(G15FirmwareCommandQueueResourceLeases {
            timestamp_queue,
            scheduler_state,
        })
    }

    pub(crate) fn select_channel_resources(&self) -> Result<G15FirmwareChannelResourceLeases> {
        let channel_state = self.select_channel_state()?;
        crate::debug::g15_stage(format_args!(
            "fw res: channel state index {} at {:#x}",
            channel_state.index,
            channel_state.fwva.unwrap_or(0)
        ))?;
        let uncached_channel_memory = self.select_uncached_channel_memory()?;
        crate::debug::g15_stage(format_args!(
            "fw res: uncached channel memory index {} at {:#x}",
            uncached_channel_memory.index,
            uncached_channel_memory.fwva.unwrap_or(0)
        ))?;
        let cached_channel_memory = self.select_cached_channel_memory()?;
        crate::debug::g15_stage(format_args!(
            "fw res: cached channel memory index {} at {:#x}",
            cached_channel_memory.index,
            cached_channel_memory.fwva.unwrap_or(0)
        ))?;
        Ok(G15FirmwareChannelResourceLeases {
            channel_state,
            uncached_channel_memory,
            cached_channel_memory,
            ring_size_50: core::sync::atomic::AtomicU32::new(
                fw::workqueue::G15_J615_CL_UNCACHED_CHANNEL_VALUE_50,
            ),
        })
    }
}

/// Exact normal-J615 shared Compute UMAPool priority class.
///
/// AGXChannel::init() derives the shared-pool class as 0 only for context
/// priority types 0 or 5 and as 1 otherwise. Exact IOGPU command-queue state
/// starts at type 3 and the ordinary runtime branches select types 1 or 2, so
/// the normal CL/Compute path always selects class 1.
pub(crate) const G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS: u32 = 1;

/// W8f: the `_AGFIUMAPoolPriorityType` the host writes to the 0x70
/// Page-Pool State `+0x10` at first population, for the Compute and the
/// render pool alike. capture-triangle-1's render pool state (one object for
/// TA +0x8d6 and 3D +0xc1e, `sections/uma_pool_state_{ta,frag}.bin`) has
/// `+0x10` = 1, `+0x0c` async 1, `+0x08` HW ID 0, `+0x58` 0 (`+0x04` is the
/// high half of the pool ID). It is not the client-container slot a PIPE
/// profile's `uma_priority_class` names: a render pool may sit in slot 0 and
/// is still populated with priority 1. The Compute pool has slot 1 and
/// priority 1, which is why one value used to serve both.
pub(crate) const G15_J615_UMA_POOL_STATE_PRIORITY: u32 = 1;

/// Exact J615 `AGXShared` command-buffer-state sequence geometry.
///
/// `AGXAccelerator::configureDevice()` copies the exact qword
/// `0x0000003f00000040` to accelerator `+0x680`. `AGXShared::init()` copies
/// those two u32 values to `+0x164/+0x168`, so the shared host event ring has
/// 0x40 entries and index 0x3f is the reserved entry skipped by
/// `AGXCommandBuffer::nextCommandBufferState()`.
pub(crate) const G15_J615_SHARED_STATE_EVENT_COUNT: u32 = 0x40;
pub(crate) const G15_J615_SHARED_STATE_RESERVED_INDEX: u32 = 0x3f;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct G15UmaPoolIdentity(u64);

#[allow(dead_code)]
impl G15UmaPoolIdentity {
    fn value(self) -> u64 {
        self.0
    }
}

/// One logically weak shared-pool slot in the client-address-space container.
///
/// E142 stores the Rust pool owner only as implementation backing for an
/// explicit lifetime state machine: the slot itself contributes no logical pool
/// reference, and the owner is removed/dropped as soon as the modeled direct +
/// active references reach zero. This is not a strong `Option<Pool>` lifetime.
#[allow(dead_code)]
struct G15ClientUmaPoolSlotState {
    pool: Option<G15SharedComputeUmaPoolOwner>,
    direct_refs: u32,
    active_channels: u32,
}

#[allow(dead_code)]
impl G15ClientUmaPoolSlotState {
    const fn empty() -> Self {
        Self {
            pool: None,
            direct_refs: 0,
            active_channels: 0,
        }
    }

    fn identity(&self) -> Option<G15UmaPoolIdentity> {
        self.pool.as_ref().map(|pool| pool.pool_identity)
    }

    fn is_live(&self) -> bool {
        self.pool.is_some() && self.direct_refs != 0 && self.active_channels != 0
    }

    fn is_empty(&self) -> bool {
        self.pool.is_none() && self.direct_refs == 0 && self.active_channels == 0
    }
}

/// Client-address-space-scoped shared UMAPool selection state recovered from
/// exact J615/23J220 `AGXUMASharedPoolContainer` ownership.
///
/// E139/E140 place this object at client-VM lifetime. E141 closes the safe
/// identity-only nonzero-promotion/reference state. E142 couples that state to
/// the actual shared Compute pool owner without giving the slot an independent
/// logical retain: pool construction/replacement happens while this mutex is
/// held, and final logical release removes the owner before the slot can be
/// reused.
///
/// The object remains unreachable from Queue creation in E142, so none of these
/// methods can allocate a pool in the live driver yet.
#[allow(dead_code)]
pub(crate) struct G15ClientUmaPoolContainerState {
    // Linux's client-address-space analogue already carries the weak
    // AGXShared-owned UMAPool slots. E173 co-locates the separate AGXShared
    // +0x160 command-buffer-state sequence here so all Queues sharing this
    // client address space observe one unmasked sequence. This is host-only;
    // no firmware-visible object is added.
    command_buffer_state_sequence: u32,
    slots: [G15ClientUmaPoolSlotState; 4],
}

/// Host-only direct-channel reference to one logically live shared Compute
/// UMAPool. The reference owns the client-container `Arc`, matching Apple's
/// requirement that a live shared pool cannot outlive its container. Pool access
/// is available only after identity validation under the same container mutex.
#[allow(dead_code)]
pub(crate) struct G15ClientUmaComputeChannelRef {
    container: Arc<Mutex<G15ClientUmaPoolContainerState>>,
    slot_index: usize,
    identity: G15UmaPoolIdentity,
    /// Set by [`Self::release`], which already dropped this reference.
    released: bool,
}

#[allow(dead_code)]
impl G15ClientUmaComputeChannelRef {
    pub(crate) fn pool_id(&self) -> u64 {
        self.identity.value()
    }

    pub(crate) fn with_pool<R>(
        &self,
        f: impl FnOnce(&mut G15SharedComputeUmaPoolOwner) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.container.lock();
        let slot = guard.slots.get_mut(self.slot_index).ok_or(EINVAL)?;
        if slot.identity() != Some(self.identity) || !slot.is_live() {
            return Err(EINVAL);
        }
        f(slot.pool.as_mut().ok_or(EINVAL)?)
    }

    /// Drop this reference now and hand back the pool if it was the last
    /// one (the pool is then retired from its slot), so the caller can undo
    /// the pool's firmware-visible state before the pool drops. Dropping
    /// the reference instead drops a retired pool directly.
    pub(crate) fn release(mut self) -> Option<G15SharedComputeUmaPoolOwner> {
        self.released = true;
        let retired = self
            .container
            .lock()
            .release_compute_channel(self.slot_index, self.identity);
        retired
    }

    /// Return the next dependency-free stock-empty command-buffer-state
    /// sequence after validating that this channel still names the live pool.
    ///
    /// Exact Apple can skip additional sequence values when its separate
    /// AGXShared 0x40-event ring still carries dependencies. Linux deliberately
    /// represents command retirement with the E096 JobFence guards instead of
    /// reproducing that raw IOGPU event ring. For the dormant stock-empty path
    /// there are no such shared-ring dependencies, so the exact remaining rule
    /// is to advance monotonically while skipping reserved low-six-bit index
    /// 0x3f. The unmasked value is what event-control `+0x08` receives.
    pub(crate) fn next_stock_empty_state_sequence(&self) -> Result<u32> {
        let mut guard = self.container.lock();
        {
            let slot = guard.slots.get(self.slot_index).ok_or(EINVAL)?;
            if slot.identity() != Some(self.identity) || !slot.is_live() {
                return Err(EINVAL);
            }
        }
        Ok(guard.next_stock_empty_state_sequence())
    }
}

#[allow(dead_code)]
impl Drop for G15ClientUmaComputeChannelRef {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let retired_pool = {
            self.container
                .lock()
                .release_compute_channel(self.slot_index, self.identity)
        };
        crate::debug::g15_trace(format_args!(
            "uma channel ref drop: slot {} pool {} released; dropping retired owner next",
            self.slot_index,
            self.identity.value()
        ));
        // Do not run FList/GPU-allocation destructors while holding the
        // client-container selection mutex.
        core::mem::drop(retired_pool);
        crate::debug::g15_trace(format_args!(
            "uma channel ref drop: slot {} retired owner dropped",
            self.slot_index
        ));
    }
}

#[allow(dead_code)]
impl G15ClientUmaPoolContainerState {
    pub(crate) fn new_client_address_space() -> Self {
        Self {
            command_buffer_state_sequence: 0,
            slots: [
                G15ClientUmaPoolSlotState::empty(),
                G15ClientUmaPoolSlotState::empty(),
                G15ClientUmaPoolSlotState::empty(),
                G15ClientUmaPoolSlotState::empty(),
            ],
        }
    }

    /// Container-level form of `G15ClientUmaComputeChannelRef::
    /// next_stock_empty_state_sequence`, for a channel that holds no Compute
    /// pool reference. Advances the same AGXShared +0x160 sequence.
    pub(crate) fn next_command_buffer_state_sequence(container: &Arc<Mutex<Self>>) -> u32 {
        container.lock().next_stock_empty_state_sequence()
    }

    fn next_stock_empty_state_sequence(&mut self) -> u32 {
        loop {
            let sequence = self.command_buffer_state_sequence;
            self.command_buffer_state_sequence = sequence.wrapping_add(1);
            if sequence & (G15_J615_SHARED_STATE_EVENT_COUNT - 1)
                != G15_J615_SHARED_STATE_RESERVED_INDEX
            {
                return sequence;
            }
        }
    }

    fn compute_slot_index(priority_class: u32) -> Result<usize> {
        if priority_class > 1 {
            return Err(EINVAL);
        }
        Ok(2 + priority_class as usize)
    }

    /// Select/promote an existing Compute pool or create its replacement under
    /// one client-container transaction.
    ///
    /// Exact AGXChannel::init() keeps `AGXUMASharedPoolContainer +0x40` locked
    /// across failed try-retain, `halNewUMAPool()`, UMAPool initialization,
    /// accelerator-list insertion and weak-slot publication. Calling `create`
    /// while this Rust mutex guard is held preserves that serialization and
    /// prevents two racing callers from consuming independent global pool IDs.
    pub(crate) fn select_or_create_compute_channel<F>(
        container: &Arc<Mutex<Self>>,
        priority_class: u32,
        create: F,
    ) -> Result<G15ClientUmaComputeChannelRef>
    where
        F: FnOnce() -> Result<G15SharedComputeUmaPoolOwner>,
    {
        let slot_index = Self::compute_slot_index(priority_class)?;
        Self::select_or_create_in_slot(container, slot_index, priority_class, None, create)
    }

    /// Select or create the render UMA pool in container slot
    /// `priority_class` (0 or 1; Compute uses slots 2 and 3), shared by the
    /// queue's TA and 3D channels. A live pool with another population
    /// fails with EBUSY.
    pub(crate) fn select_or_create_render_channel<F>(
        container: &Arc<Mutex<Self>>,
        priority_class: u32,
        population: G15UmaPoolPopulation,
        create: F,
    ) -> Result<G15ClientUmaComputeChannelRef>
    where
        F: FnOnce() -> Result<G15SharedComputeUmaPoolOwner>,
    {
        if priority_class > 1 || population.shared_compute {
            return Err(EINVAL);
        }
        Self::select_or_create_in_slot(
            container,
            priority_class as usize,
            priority_class,
            Some(population),
            create,
        )
    }

    fn select_or_create_in_slot<F>(
        container: &Arc<Mutex<Self>>,
        slot_index: usize,
        priority_class: u32,
        population: Option<G15UmaPoolPopulation>,
        create: F,
    ) -> Result<G15ClientUmaComputeChannelRef>
    where
        F: FnOnce() -> Result<G15SharedComputeUmaPoolOwner>,
    {
        let identity = {
            let mut guard = container.lock();
            let slot = &mut guard.slots[slot_index];
            crate::debug::g15_stage(format_args!(
                "uma container slot {} (class {}): {}",
                slot_index,
                priority_class,
                if slot.is_live() { "live, reusing" } else { "empty, creating pool" }
            ))?;

            if slot.is_live() {
                let identity = slot.identity().ok_or(EINVAL)?;
                if let (Some(want), Some(pool)) = (population, slot.pool.as_ref()) {
                    if pool.population() != want {
                        return Err(EBUSY);
                    }
                }
                let direct_refs = slot.direct_refs.checked_add(1).ok_or(EOVERFLOW)?;
                let active_channels = slot.active_channels.checked_add(1).ok_or(EOVERFLOW)?;
                slot.direct_refs = direct_refs;
                slot.active_channels = active_channels;
                identity
            } else {
                // A dead owner must have been removed by final release. Refuse
                // to paper over a broken internal lifetime invariant.
                if !slot.is_empty() {
                    return Err(EINVAL);
                }

                // Deliberately execute pool/FList construction with the
                // container transaction still held, matching the exact host.
                let pool = create()?;
                if pool.priority_class != priority_class {
                    return Err(EINVAL);
                }
                let identity = pool.pool_identity;
                crate::debug::g15_stage(format_args!(
                    "uma container slot {}: pool {} constructed; publishing in slot",
                    slot_index,
                    identity.value()
                ))?;
                slot.pool = Some(pool);
                // The construction reference becomes the first channel-direct
                // reference; 0 -> 1 active_channels represents the separate
                // aggregate active-epoch retain.
                slot.direct_refs = 1;
                slot.active_channels = 1;
                identity
            }
        };

        Ok(G15ClientUmaComputeChannelRef {
            container: container.clone(),
            slot_index,
            identity,
            released: false,
        })
    }

    fn release_compute_channel(
        &mut self,
        slot_index: usize,
        identity: G15UmaPoolIdentity,
    ) -> Option<G15SharedComputeUmaPoolOwner> {
        let slot = self.slots.get_mut(slot_index)?;
        if slot.identity() != Some(identity) || slot.direct_refs == 0 || slot.active_channels == 0 {
            return None;
        }

        // Apple removes the accelerator-active contribution before dropping the
        // channel's direct +0x188 reference.
        slot.active_channels -= 1;
        slot.direct_refs -= 1;

        if slot.direct_refs == 0 && slot.active_channels == 0 && slot.identity() == Some(identity) {
            // Taking the owner here makes physical Rust ownership follow the
            // modeled last-reference boundary. The returned pool is dropped by
            // the caller only after the container mutex has been released.
            slot.pool.take()
        } else {
            None
        }
    }
}

#[allow(dead_code)]
impl G15DeviceUmaOwnerState {
    pub(crate) fn new_device_global() -> Result<Self> {
        Ok(Self {
            hardware_buffer_ids: G15HardwareBufferIdManager::new()?,
            // Exact kernel-image initial value of the global pool-ID counter.
            next_pool_id: 0,
        })
    }

    /// Exact AGXUMAPool::init() creation-order transition: increment globally,
    /// then publish the new value as pool +0x80. A failed later pool/FList
    /// construction may therefore consume an ID, matching the Apple ordering.
    fn allocate_pool_identity(&mut self) -> Result<G15UmaPoolIdentity> {
        let id = self.next_pool_id.checked_add(1).ok_or(EOVERFLOW)?;
        self.next_pool_id = id;
        Ok(G15UmaPoolIdentity(id))
    }

    fn hardware_buffer_ids(&self) -> G15HardwareBufferIdManager {
        self.hardware_buffer_ids.clone()
    }
}

/// FList-side sticky HardwareBuffer ownership. This is the host object boundary
/// corresponding to AGXHardwareBufferBase +0x10: it retains the binding across
/// zero-reference periods so the manager can reuse the same dormant ID until it
/// is stolen. `prepare_reference()` / `complete_reference()` return the exact
/// callback transition booleans; E080 does not execute those callbacks itself.
#[allow(dead_code)]
pub(crate) struct G15FListHardwareBufferOwner {
    manager: G15HardwareBufferIdManager,
    binding: G15HardwareBufferBinding,
}

#[allow(dead_code)]
impl G15FListHardwareBufferOwner {
    pub(crate) fn new(manager: G15HardwareBufferIdManager, owner_cookie: u64) -> Result<Self> {
        Ok(Self {
            manager,
            binding: G15HardwareBufferBinding::new(owner_cookie)?,
        })
    }

    pub(crate) fn sticky_id(&self) -> Option<u32> {
        self.binding.hardware_buffer_id()
    }

    pub(crate) fn prepare_reference(&mut self) -> Result<G15HardwareBufferLease> {
        self.manager.acquire(&mut self.binding)
    }

    pub(crate) fn complete_reference(&self, hardware_buffer_id: u32) -> Result<bool> {
        self.manager.complete(&self.binding, hardware_buffer_id)
    }

    pub(crate) fn with_dormant_owner(
        &self,
        hardware_buffer_id: u32,
        f: impl FnOnce() -> Result,
    ) -> Result<bool> {
        self.manager.with_dormant_owner(&self.binding, hardware_buffer_id, f)
    }
}

/// Exact AGXUMAFList persistent-resource geometry recovered from 23J220.
///
/// `max_pool_bytes` is Apple AGXUMAPool +0x48 (`M`), `block_bytes` is +0x50
/// (`B`), and `host_page_bytes` is the host page size (`P`). E077 proved the
/// formulas below but did not mechanically close J615's override-sensitive M/B
/// values, so this type requires them from a future proven producer instead of
/// baking in the 2-GiB/4-MiB fallback values.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15FListGeometry {
    pub(crate) max_pool_bytes: u64,
    pub(crate) block_bytes: u64,
    pub(crate) host_page_bytes: u64,
    pub(crate) page_pool_list_bytes: u64,
    pub(crate) page_pool_list_entries: u32,
    pub(crate) backup_page_list_bytes: u64,
}

#[allow(dead_code)]
impl G15FListGeometry {
    /// Exact 23J220 J615 defaults. E083 proves the accelerator override fields
    /// +0x1e80/+0x1e78 remain allocation-zero, so the G15G getters return
    /// these fallback values on the target machine.
    pub(crate) const J615_MAX_POOL_BYTES: u64 = 0x8000_0000;
    pub(crate) const J615_BLOCK_BYTES: u64 = 0x0040_0000;
    pub(crate) const J615_HOST_PAGE_BYTES: u64 = mmu::UAT_PGSZ as u64;
    pub(crate) const J615_PAGE_POOL_LIST_BYTES: u64 = 0x0040_0000;
    pub(crate) const J615_PAGE_POOL_LIST_ENTRIES: u32 = 0x0008_0000;
    pub(crate) const J615_BACKUP_PAGE_LIST_BYTES: u64 = 0x0000_8000;

    pub(crate) const PAGE_POOL_LIST_ENTRY_BYTES: u64 = 8;
    pub(crate) const BACKUP_PAGE_LIST_ENTRY_BYTES: u64 = 8;
    pub(crate) const PAGE_POOL_STATE_BYTES: usize =
        core::mem::size_of::<buffer::raw::G15UMAPagePoolState>();
    pub(crate) const FW_UNCACHED_STATE_BYTES: usize =
        core::mem::size_of::<buffer::raw::G15UMAFWUncachedState>();

    fn align_up(value: u64, align: u64) -> Result<u64> {
        if align == 0 || !align.is_power_of_two() {
            return Err(EINVAL);
        }
        Ok(value
            .checked_add(align - 1)
            .ok_or(EOVERFLOW)?
            & !(align - 1))
    }

    /// Exact target geometry for J615 / G15G on 23J220.
    pub(crate) fn j615() -> Result<Self> {
        let geometry = Self::new(
            Self::J615_MAX_POOL_BYTES,
            Self::J615_BLOCK_BYTES,
            Self::J615_HOST_PAGE_BYTES,
        )?;
        if geometry.page_pool_list_bytes != Self::J615_PAGE_POOL_LIST_BYTES
            || geometry.page_pool_list_entries != Self::J615_PAGE_POOL_LIST_ENTRIES
            || geometry.backup_page_list_bytes != Self::J615_BACKUP_PAGE_LIST_BYTES
        {
            return Err(EIO);
        }
        Ok(geometry)
    }

    pub(crate) fn new(max_pool_bytes: u64, block_bytes: u64, host_page_bytes: u64) -> Result<Self> {
        if max_pool_bytes == 0 || block_bytes == 0 {
            return Err(EINVAL);
        }

        // Exact AGXUMAFList::init(): align_up(M >> 9, P).
        let page_pool_list_bytes = Self::align_up(max_pool_bytes >> 9, host_page_bytes)?;
        if page_pool_list_bytes == 0
            || page_pool_list_bytes % Self::PAGE_POOL_LIST_ENTRY_BYTES != 0
        {
            return Err(EINVAL);
        }
        let page_pool_list_entries_u64 =
            page_pool_list_bytes / Self::PAGE_POOL_LIST_ENTRY_BYTES;
        let page_pool_list_entries: u32 = page_pool_list_entries_u64
            .try_into()
            .map_err(|_| EOVERFLOW)?;

        // Exact AGXUMAFList::init(): align_up((M / B) * 64, P).
        let backup_unaligned = max_pool_bytes
            .checked_div(block_bytes)
            .ok_or(EINVAL)?
            .checked_mul(64)
            .ok_or(EOVERFLOW)?;
        let backup_page_list_bytes = Self::align_up(backup_unaligned, host_page_bytes)?;
        if backup_page_list_bytes == 0
            || backup_page_list_bytes % Self::BACKUP_PAGE_LIST_ENTRY_BYTES != 0
        {
            return Err(EINVAL);
        }

        Ok(Self {
            max_pool_bytes,
            block_bytes,
            host_page_bytes,
            page_pool_list_bytes,
            page_pool_list_entries,
            backup_page_list_bytes,
        })
    }
}

const _: [(); 0x70] = [(); G15FListGeometry::PAGE_POOL_STATE_BYTES];
const _: [(); 0x08] = [(); G15FListGeometry::FW_UNCACHED_STATE_BYTES];
const _: [(); G15_HARDWARE_BUFFER_ID_COUNT] = [(); 0x100];
const _: [(); 0x4000] = [(); G15FListGeometry::J615_HOST_PAGE_BYTES as usize];
const _: [(); 0x400000] = [(); (G15FListGeometry::J615_MAX_POOL_BYTES >> 9) as usize];
const _: [(); 0x80000] = [(); (G15FListGeometry::J615_PAGE_POOL_LIST_BYTES
    / G15FListGeometry::PAGE_POOL_LIST_ENTRY_BYTES) as usize];
const _: [(); 0x8000] = [(); ((G15FListGeometry::J615_MAX_POOL_BYTES
    / G15FListGeometry::J615_BLOCK_BYTES) * 64) as usize];

/// Complete host-side *plan* for one G15 FList's persistent ownership. This
/// combines the exact symbolic resource geometry with the synchronized sticky
/// HardwareBuffer owner but deliberately owns no GPU allocation object.
///
/// E082 closes the Page/Backup List mapping class as exact range-5 compact
/// option 0x300 (`PROT_G15_RANGE5_FLIST_LIST`). E083 closes J615's exact M/B/P
/// producers and therefore the 4-MiB / 32-KiB list geometry. The plan still
/// owns no allocator/GPU object, does not call any range allocator, and cannot
/// publish Page-Pool State to RunCompute.
#[allow(dead_code)]
pub(crate) struct G15FListResourcePlan {
    geometry: G15FListGeometry,
    hardware: G15FListHardwareBufferOwner,
}

#[allow(dead_code)]
impl G15FListResourcePlan {
    /// Side-effect-free exact J615 plan. This still creates no GPU allocation.
    pub(crate) fn new_j615(
        manager: G15HardwareBufferIdManager,
        owner_cookie: u64,
    ) -> Result<Self> {
        Ok(Self {
            geometry: G15FListGeometry::j615()?,
            hardware: G15FListHardwareBufferOwner::new(manager, owner_cookie)?,
        })
    }

    pub(crate) fn new(
        manager: G15HardwareBufferIdManager,
        owner_cookie: u64,
        max_pool_bytes: u64,
        block_bytes: u64,
        host_page_bytes: u64,
    ) -> Result<Self> {
        Ok(Self {
            geometry: G15FListGeometry::new(max_pool_bytes, block_bytes, host_page_bytes)?,
            hardware: G15FListHardwareBufferOwner::new(manager, owner_cookie)?,
        })
    }

    pub(crate) fn geometry(&self) -> G15FListGeometry {
        self.geometry
    }

    /// Exact 23J220 PTE class for both persistent range-5 list backings.
    pub(crate) fn range5_list_prot(&self) -> mmu::Prot {
        mmu::PROT_G15_RANGE5_FLIST_LIST
    }

    pub(crate) fn sticky_hardware_buffer_id(&self) -> Option<u32> {
        self.hardware.sticky_id()
    }

    pub(crate) fn prepare_reference(&mut self) -> Result<G15HardwareBufferLease> {
        self.hardware.prepare_reference()
    }

    pub(crate) fn complete_reference(&self, hardware_buffer_id: u32) -> Result<bool> {
        self.hardware.complete_reference(hardware_buffer_id)
    }

    pub(crate) fn with_dormant_owner(
        &self,
        hardware_buffer_id: u32,
        f: impl FnOnce() -> Result,
    ) -> Result<bool> {
        self.hardware.with_dormant_owner(hardware_buffer_id, f)
    }
}

/// Dynamic host inputs consumed by the first exact FList firmware-state
/// population. Every field below has a proven 23J220 producer; values that are
/// workload/pool dependent stay explicit instead of being guessed for J615.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15FListPopulationInputs {
    /// AGXUMAPool +0xa2.
    pub(crate) async_grow_enabled: bool,
    /// AGXUMAPool +0xa4 (_AGFIUMAPoolPriorityType).
    pub(crate) priority: u32,
    /// FList +0x68 before populatePagePool(); must be 4-KiB-page aligned.
    pub(crate) current_allocated_bytes: u64,
    /// FList +0xc0 compact Backup Page List entry count, rounded to 8.
    pub(crate) backup_page_list_entry_count: u32,
    /// Exact pool+a0 ? pool+a1 : 0 result; nonzero only for shared CL pools.
    pub(crate) shared_compute_pool: bool,
}

/// W8f: when a UMA reference's uncached-state coherency epoch is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15UmaEpochTiming {
    /// While the reference is taken (Compute: one command, published right
    /// after its reference).
    AtReference,
    /// By `publish_coherency_epoch`, immediately before the command's own
    /// publication. Render takes both TA and 3D references before either
    /// is published; writing the epoch at reference time showed the 3D
    /// publication the TA value (2 instead of 1) and advanced it on dry
    /// runs that never publish.
    AtPublication,
}

/// How one FList's page pool is populated before its first publication.
///
/// `blocks` 4-MiB backing extents are mapped and listed (page list and one
/// 64-byte backup record each); the first `admitted_blocks` of them are
/// what the 0x70 Page-Pool State admits (page count and cursors). The
/// remaining extents are what a DeviceControl 0x1b async-grow request
/// (not sent by Linux) would admit later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct G15UmaPoolPopulation {
    pub(crate) blocks: u32,
    pub(crate) admitted_blocks: u32,
    /// Page-Pool State +0x58: a reusable shared CL/Compute pool.
    pub(crate) shared_compute: bool,
    /// Whether the driver writes this pool's UMA descriptor-table entry
    /// (all `blocks`) itself before the first publication.
    pub(crate) host_descriptor: bool,
}

#[allow(dead_code)]
impl G15UmaPoolPopulation {
    /// The R30/R47 Compute pool: ten extents, all admitted. The firmware
    /// fills the descriptor from the state.
    pub(crate) const J615_COMPUTE: Self = Self {
        blocks: 10,
        admitted_blocks: 10,
        shared_compute: true,
        host_descriptor: false,
    };

    /// The native render pool of capture-triangle-1 (one pool shared by TA
    /// and 3D): 25 extents (100 MiB) mapped and listed, the descriptor
    /// counting all 25600 pages, the state shadow admitting the first ten
    /// (10240 pages), backup list 200 qwords.
    pub(crate) const fn render(blocks: u32, admitted_blocks: u32) -> Self {
        Self {
            blocks,
            admitted_blocks,
            shared_compute: false,
            host_descriptor: true,
        }
    }

    const PAGES_PER_BLOCK: u32 =
        (G15FListGeometry::J615_BLOCK_BYTES / G15_UMA_PAGE_BYTES) as u32;

    pub(crate) fn validate(&self) -> Result {
        let max_blocks = G15FListGeometry::J615_MAX_POOL_BYTES / G15FListGeometry::J615_BLOCK_BYTES;
        let pages = u64::from(self.blocks) * u64::from(Self::PAGES_PER_BLOCK);
        if self.admitted_blocks == 0
            || self.admitted_blocks > self.blocks
            || u64::from(self.blocks) > max_blocks
            || pages >= (1 << 22)
            || pages > u64::from(G15FListGeometry::J615_PAGE_POOL_LIST_ENTRIES)
        {
            return Err(EINVAL);
        }
        Ok(())
    }
}

/// UMA allocation unit (Page-Pool State counts 4-KiB pages).
const G15_UMA_PAGE_BYTES: u64 = 0x1000;
const _: [(); 1024] = [(); G15UmaPoolPopulation::PAGES_PER_BLOCK as usize];

/// Persistent backing allocations owned by one exact J615/G15 FList.
///
/// E086 created the four objects at the AGXUMAFList::init() boundary. E099 adds
/// only the exact HardwareBuffer-reference and post-populatePagePool firmware-
/// state population boundary. The object remains compile-only/unreachable and
/// exposes no Page-Pool-State FWVA to a work command.
///
/// The actual Page Pool List / Backup Page List contents and chained backing
/// mappings remain a separate activation prerequisite; this type must not be
/// wired into Queue/GpuManager until that producer is represented exactly.
#[allow(dead_code)]
pub(crate) struct G15FListResourceOwner {
    plan: G15FListResourcePlan,
    // Rust drops struct fields in declaration order. Match exact 23J220
    // AGXUMAFList::free(): Page-Pool State (+0x1c0), FW-Uncached State
    // (+0x1b0), Page Pool List (+0x50), then Backup Page List (+0xb0).
    // Construction still uses the already-created locals below, so this changes
    // teardown ordering only and does not alter allocation/publication order.
    page_pool_state: alloc::G15SharedGpuArray<buffer::raw::G15UMAPagePoolState>,
    fw_uncached_state: alloc::G15SharedGpuArray<buffer::raw::G15UMAFWUncachedState>,
    page_pool_list: GpuArray<U64>,
    backup_page_list: GpuArray<U64>,
    page_pool_backing: KVec<GpuArray<u8>>,
    firmware_state_initialized: bool,
    population: G15UmaPoolPopulation,
    /// HardwareBuffer ID whose descriptor-table entry the driver wrote
    /// (`host_descriptor` pools only).
    descriptor_written: Option<u32>,
}

#[allow(dead_code)]
impl G15FListResourceOwner {
    /// Built in place in a box (~570 bytes, so the pool owner stays small on
    /// the submit path's stack). A failure drops what was allocated in
    /// reverse order, as locals would.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_j615_unprepared(
        dev: &crate::driver::AsahiDevice,
        manager: G15HardwareBufferIdManager,
        owner_cookie: u64,
        pool_id: u64,
        range5_list_alloc: &mut alloc::DefaultAllocator,
        bank1: mmu::G15SharedBank1,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
        population: G15UmaPoolPopulation,
    ) -> Result<KBox<Self>> {
        population.validate()?;
        // Side-effect free, as is the geometry below (a u64 entry count
        // always fits usize here); the box is allocated next, before any
        // object.
        let plan = G15FListResourcePlan::new_j615(manager, owner_cookie)?;
        let geometry = plan.geometry();
        let backup_entries: usize = (geometry.backup_page_list_bytes
            / G15FListGeometry::BACKUP_PAGE_LIST_ENTRY_BYTES)
            .try_into()
            .map_err(|_| EOVERFLOW)?;

        KBox::try_init(
            try_init!(Self {
                plan,
                // Exact range-5 persistent list backings. The supplied per-VM
                // allocator must be the cached/FList class
                // (PROT_G15_RANGE5_FLIST_LIST); E082 proves that class is
                // bit-identical to the existing cached range-5 arena while
                // retaining distinct FList semantics here.
                _: {
                    crate::debug::g15_stage(format_args!(
                        "flist {}: plan made; page pool list (UPPL, range 5 cached) next",
                        pool_id
                    ))?;
                },
                page_pool_list: range5_list_alloc.array_empty_tagged::<U64>(
                    geometry.page_pool_list_entries as usize,
                    b"UPPL",
                )?,
                _: {
                    if crate::debug::g15_verbose() {
                        pr_info!(
                            "G15 UMA pool {}: page pool list at {:#x}\n",
                            pool_id,
                            page_pool_list.gpu_va().get()
                        );
                    }
                    crate::debug::g15_stage(format_args!(
                        "flist: UPPL at {:#x} ({} entries); backup list next",
                        page_pool_list.gpu_va().get(),
                        page_pool_list.len()
                    ))?;
                },
                backup_page_list: range5_list_alloc
                    .array_empty_tagged::<U64>(backup_entries, b"UBPL")?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "flist: UBPL at {:#x} ({} entries); FW uncached state (range 7, q22 map) next",
                        backup_page_list.gpu_va().get(),
                        backup_entries
                    ))?;
                },
                // Exact fixed FList objects in accelerator-shared bank 1.
                // Their constructors hard-wire the independently proven
                // range-7 FList and range-8 Page-Pool-State protection
                // classes. E085 makes the shared q22 notifier encode range-8
                // map/unmap as special-aperture 3/2.
                fw_uncached_state: {
                    let mut fw_uncached_alloc = alloc::G15SharedBank1Allocator::new_range7_flist(
                        dev,
                        bank1.clone(),
                        mmu::UAT_PGSZ,
                        true,
                        notifier.clone(),
                    );
                    fw_uncached_alloc
                        .array_empty_tagged::<buffer::raw::G15UMAFWUncachedState>(1, b"UFUS")?
                },
                _: {
                    crate::debug::g15_stage(format_args!(
                        "flist: UFUS (range 7) at {:#x}; page pool state (range 8, q22 map) next",
                        fw_uncached_state.gpu_va().get()
                    ))?;
                },
                page_pool_state: {
                    let mut page_pool_state_alloc = alloc::G15SharedBank1Allocator::new_range8(
                        dev,
                        bank1,
                        mmu::UAT_PGSZ,
                        true,
                        notifier,
                    );
                    page_pool_state_alloc
                        .array_empty_tagged::<buffer::raw::G15UMAPagePoolState>(1, b"UPPS")?
                },
                _: {
                    crate::debug::g15_stage(format_args!(
                        "flist: UPPS (range 8) at {:#x}; seed next",
                        page_pool_state.gpu_va().get()
                    ))?;

                    // Exact AGXUMAFList::init() seed. The rest remains zero
                    // until the future prepareBufferResources()/
                    // populateFirmwareState() boundary.
                    let state = &mut page_pool_state.as_mut_slice()[0];
                    state.pool_id = U64(pool_id);
                    state.hardware_buffer_id = U32(u32::MAX);
                    crate::debug::g15_stage(format_args!(
                        "flist: UPPS seeded (pool id {})",
                        pool_id
                    ))?;

                    // Keep compile-time/resource-size assertions local to the
                    // ownership point so a future ABI edit cannot silently
                    // change the allocations.
                    if page_pool_list.len()
                        != G15FListGeometry::J615_PAGE_POOL_LIST_ENTRIES as usize
                        || backup_page_list.len()
                            != (G15FListGeometry::J615_BACKUP_PAGE_LIST_BYTES
                                / G15FListGeometry::BACKUP_PAGE_LIST_ENTRY_BYTES) as usize
                        || fw_uncached_state.len() != 1
                        || page_pool_state.len() != 1
                    {
                        return Err(EIO);
                    }
                },
                page_pool_backing: KVec::new(),
                firmware_state_initialized: false,
                population,
                descriptor_written: None,
            }),
            GFP_KERNEL,
        )
    }

    /// Acquire one exact HardwareBuffer reference. The returned transition bit
    /// is Apple's prepareBufferResources(bool) argument; this method performs
    /// no state population or command publication by itself.
    fn prepare_reference(&mut self) -> Result<G15HardwareBufferLease> {
        self.plan.prepare_reference()
    }

    /// Populate the exact 0x70 firmware image after the caller has completed
    /// the separately-gated populatePagePool() backing-list work for the first
    /// initialized epoch. This intentionally accepts a previously acquired
    /// lease instead of allocating an ID internally, so failure cannot hide a
    /// HardwareBuffer reference transition.
    fn populate_first_initialized_epoch(
        &mut self,
        lease: G15HardwareBufferLease,
        inputs: G15FListPopulationInputs,
    ) -> Result {
        if self.firmware_state_initialized || !lease.first_reference {
            return Err(EINVAL);
        }
        if lease.hardware_buffer_id as usize >= G15_HARDWARE_BUFFER_ID_COUNT
            || self.plan.sticky_hardware_buffer_id() != Some(lease.hardware_buffer_id)
        {
            return Err(EINVAL);
        }
        if inputs.current_allocated_bytes & 0xfff != 0
            || inputs.current_allocated_bytes > self.plan.geometry().max_pool_bytes
        {
            return Err(EINVAL);
        }

        let page_count_u64 = inputs.current_allocated_bytes >> 12;
        let page_count: u32 = page_count_u64.try_into().map_err(|_| EOVERFLOW)?;
        let capacity = self.plan.geometry().page_pool_list_entries;
        if capacity == 0 || page_count > capacity || page_count >= (1 << 22) {
            return Err(EINVAL);
        }

        let backup_capacity: u32 = self
            .backup_page_list
            .len()
            .try_into()
            .map_err(|_| EOVERFLOW)?;
        if inputs.backup_page_list_entry_count > backup_capacity
            || inputs.backup_page_list_entry_count & 7 != 0
        {
            return Err(EINVAL);
        }

        let page_pool_list_fwva: u64 = self.page_pool_list.weak_pointer().into();
        let backup_page_list_fwva: u64 = self.backup_page_list.weak_pointer().into();
        let fw_uncached_state_fwva: u64 = self.fw_uncached_state.weak_item_pointer(0).into();
        let fw_uncached_mirror = self.fw_uncached_state[0].coherency_value;

        // Exact populateFirmwareState() host writes. +0x3c remains untouched
        // and therefore stays construction-zero. The page-list contents are a
        // separate prerequisite and this helper exposes no Page-Pool-State FWVA.
        let state = &mut self.page_pool_state.as_mut_slice()[0];
        state.hardware_buffer_id = U32(lease.hardware_buffer_id);
        state.async_grow_enabled = U32(inputs.async_grow_enabled as u32);
        state.priority = U32(inputs.priority);
        state.page_pool_list_fwva = U64(page_pool_list_fwva);
        state.page_pool_list_capacity = U32(capacity);
        state.ring_cursor_20 = U32(0);
        state.ring_cursor_24 = U32(page_count % capacity);
        state.ring_state_bit_28 = U32(0);
        state.page_count = U32(page_count);
        state.lifecycle_state_30 = U32(0);
        state.backup_page_list_fwva = U64(backup_page_list_fwva);
        state.backup_page_list_entry_count = U32(inputs.backup_page_list_entry_count);
        state.fw_uncached_state_fwva = U64(fw_uncached_state_fwva);
        state.fw_uncached_state_mirror = fw_uncached_mirror;
        state.shared_compute_pool = U32(inputs.shared_compute_pool as u32);
        state.shared_compute_dispatch_seq_5c = U32(0);
        state.host_zero_60 = U64(0);
        state.host_zero_68 = U64(0);
        self.firmware_state_initialized = true;
        Ok(())
    }

    /// R30: measured early native write1337 pool, captured before publication.
    /// `population.blocks` zeroed 4-MiB GPU-shared-RW allocations (ten for
    /// Compute, 25 for the native render pool) supply 1024 4-KiB pages each,
    /// all listed in the page list. The backup image has one measured
    /// descriptor per eight-qword record.
    fn populate_native_write1337_backing(
        &mut self,
        backing_alloc: &mut alloc::DefaultAllocator,
    ) -> Result {
        if self.firmware_state_initialized || !self.page_pool_backing.is_empty()
            || self.page_pool_list.as_slice().iter().any(|entry| entry.0 != 0)
            || self.backup_page_list.as_slice().iter().any(|entry| entry.0 != 0)
        {
            return Err(EBUSY);
        }
        let blocks = self.population.blocks as usize;
        self.page_pool_backing.reserve(blocks, GFP_KERNEL)?;
        crate::debug::g15_stage(format_args!(
            "uma backing: {} x 4 MiB blocks next",
            blocks
        ))?;
        for block in 0..blocks {
            let backing = backing_alloc.array_empty_tagged::<u8>(0x400000, b"UBAK")?;
            let base = backing.gpu_va().get();
            crate::debug::g15_stage(format_args!(
                "uma backing block {}/{}: allocated at {:#x}",
                block, blocks, base
            ))?;
            if base & 0x3fff != 0 || base >> 48 != 0 {
                return Err(EINVAL);
            }
            for page in 0..1024usize {
                self.page_pool_list.as_mut_slice()[block * 1024 + page] =
                    U64(base + (page as u64) * 0x1000);
            }
            self.backup_page_list.as_mut_slice()[block * 8] =
                U64(base | 0x4000_0000_0000_0000);
            self.page_pool_backing.push(backing, GFP_KERNEL)?;
            crate::debug::g15_stage(format_args!(
                "uma backing block {}/{}: listed",
                block, blocks
            ))?;
        }
        crate::debug::g15_stage(format_args!("uma backing: all {} blocks listed", blocks))?;
        Ok(())
    }

    fn populate_native_write1337_first_epoch(
        &mut self,
        lease: G15HardwareBufferLease,
        priority: u32,
        epoch: G15UmaEpochTiming,
    ) -> Result {
        let p = self.population;
        if priority != G15_J615_UMA_POOL_STATE_PRIORITY
            || self.page_pool_backing.len() != p.blocks as usize
        {
            return Err(EINVAL);
        }
        // Compute: 0x2800000 bytes and 80 backup qwords (10 of 10 blocks).
        // Native render pool: 10 of 25 blocks admitted (0x2800000 bytes) and
        // all 200 backup qwords, as capture-triangle-1's state shadow.
        self.populate_first_initialized_epoch(
            lease,
            G15FListPopulationInputs {
                async_grow_enabled: true,
                priority,
                current_allocated_bytes: u64::from(p.admitted_blocks)
                    * G15FListGeometry::J615_BLOCK_BYTES,
                backup_page_list_entry_count: p.blocks * 8,
                shared_compute_pool: p.shared_compute,
            },
        )?;
        // Native has +0x48 -> 1 while the pool's +0x50 mirror remains zero
        // at first publication. Firmware advances that mirror on completion.
        // A deferred epoch leaves +0x48 at 0: the first
        // `publish_coherency_epoch` derives the same 1 from the zero mirror.
        if epoch == G15UmaEpochTiming::AtReference {
            self.fw_uncached_state.as_mut_slice()[0].coherency_value = U64(1);
            core::sync::atomic::fence(Ordering::SeqCst);
        }
        Ok(())
    }

    /// R47: write the uncached-state coherency value for one more command
    /// on this pool and return `(previous, written)`. Before each job native
    /// publishes uncached-state = pool mirror (+0x50) + 1: 1/0, 2/1, 3/2 in
    /// capture-1. Firmware copies the value into the mirror on completion.
    /// Deriving it from the mirror keeps it right even if a submission
    /// failed before running.
    ///
    /// Row 15: `in_flight` (another command still holds a reference, so the
    /// firmware has not copied the previous value into the mirror yet) takes
    /// the next value after the current one, as for a render pass's two
    /// commands; `mirror + 1` would repeat the running command's value.
    fn advance_coherency_epoch(&mut self, in_flight: bool) -> (u64, u64) {
        // SAFETY: the page-pool state is a live firmware-shared object; the
        // field is read volatile because the firmware writes it.
        let mirror = unsafe {
            core::ptr::addr_of!(self.page_pool_state.as_slice()[0].fw_uncached_state_mirror)
                .read_volatile()
                .0
        };
        // Render (TA + 3D on one pool): both commands of a pass hold a
        // reference before either completes. Native writes 1 before the
        // 3D publication and 2 before the TA one (mirror still 0), so
        // advance from the current value as well.
        let current = self.fw_uncached_state.as_slice()[0].coherency_value.0;
        let next = if self.population.shared_compute && !in_flight {
            mirror.wrapping_add(1)
        } else {
            mirror.max(current).wrapping_add(1)
        };
        self.fw_uncached_state.as_mut_slice()[0].coherency_value = U64(next);
        core::sync::atomic::fence(Ordering::SeqCst);
        if crate::debug::g15_verbose() {
            pr_info!("T8122 G15 R47 UMA coherency epoch -> {} (mirror {})\n", next, mirror);
        }
        (current, next)
    }

    /// W8f: the epoch write for a reference taken with
    /// [`G15UmaEpochTiming::AtPublication`]. Call immediately before that
    /// command's publication, once per command, in publication order.
    pub(crate) fn publish_coherency_epoch(&mut self) -> Result<(u64, u64)> {
        if !self.firmware_state_initialized {
            return Err(EINVAL);
        }
        Ok(self.advance_coherency_epoch(false))
    }

    /// W8f: undo a `publish_coherency_epoch` whose command never reached
    /// the firmware. Leaves the value alone if anything advanced it since.
    pub(crate) fn rollback_coherency_epoch(&mut self, previous: u64, written: u64) {
        let state = &mut self.fw_uncached_state.as_mut_slice()[0];
        if state.coherency_value.0 == written {
            state.coherency_value = U64(previous);
            core::sync::atomic::fence(Ordering::SeqCst);
            pr_info!("T8122 G15 UMA coherency epoch {} rolled back -> {}\n", written, previous);
        }
    }

    /// Acquire one stock-empty command reference and initialize the firmware
    /// state on the first-ever active epoch. If first-epoch population fails,
    /// drop the just-acquired manager reference before returning the error.
    ///
    /// `epoch` says whether the coherency epoch is written here
    /// ([`G15UmaEpochTiming::AtReference`], the Compute path, which
    /// publishes its one command right after) or left to
    /// `publish_coherency_epoch` at the command's publication.
    pub(crate) fn prepare_native_write1337_reference(
        &mut self,
        priority: u32,
        epoch: G15UmaEpochTiming,
    ) -> Result<G15HardwareBufferLease> {
        let lease = self.prepare_reference()?;
        if self.firmware_state_initialized && epoch == G15UmaEpochTiming::AtReference {
            if !lease.first_reference {
                G15_UMA_EPOCH_INFLIGHT.fetch_add(1, Ordering::Relaxed);
            }
            self.advance_coherency_epoch(!lease.first_reference);
        }
        if !self.firmware_state_initialized {
            if !lease.first_reference {
                let _ = self.complete_reference(lease.hardware_buffer_id);
                return Err(EIO);
            }
            if let Err(err) = self.populate_native_write1337_first_epoch(lease, priority, epoch) {
                let final_reference = self.complete_reference(lease.hardware_buffer_id)?;
                if !final_reference {
                    return Err(EIO);
                }
                return Err(err);
            }
        }
        Ok(lease)
    }

    /// FWVA is usable only after the first exact firmware-state population.
    /// E109 keeps this accessor definition-only and returns it solely into an
    /// unpublished command-assets token, never directly to RunCompute.
    pub(crate) fn initialized_page_pool_state_fwva(&self) -> Result<u64> {
        if !self.firmware_state_initialized {
            return Err(EINVAL);
        }
        Ok(self.page_pool_state.weak_item_pointer(0).into())
    }

    pub(crate) fn complete_reference(&self, hardware_buffer_id: u32) -> Result<bool> {
        self.plan.complete_reference(hardware_buffer_id)
    }

    /// The UMA descriptor-table entry the driver still has to write for
    /// this pool, as `(HardwareBuffer ID, record)`, or `None` if the pool's
    /// descriptor is firmware-filled or already written for the current ID.
    ///
    /// Record (capture-triangle-1, both pre-publication boundaries):
    /// q0 = capacity << 41 | page-list FWVA >> 7 (0x1000000200010c00),
    /// q1 = cursor24 << 33 | cursor20 << 5 | ring bit << 61 with cursors
    /// 0 / all pages (0xc80000000000 for 25600), q2 = all pages (0x6400),
    /// q3 = 0. The firmware copies the descriptor cursors back into the
    /// state after completion. A pool whose sticky ID changed after the
    /// entry was written fails with EIO (rewriting would rewind cursors the
    /// firmware already advanced).
    pub(crate) fn pending_uma_descriptor(
        &self,
    ) -> Result<Option<(u32, fw::initdata::raw::G15UMAPagePoolDescriptor)>> {
        if !self.population.host_descriptor {
            return Ok(None);
        }
        let id = match self.plan.sticky_hardware_buffer_id() {
            Some(id) if self.firmware_state_initialized => id,
            _ => return Err(EINVAL),
        };
        match self.descriptor_written {
            Some(w) if w == id => return Ok(None),
            Some(_) => return Err(EIO),
            None => {}
        }
        let list: u64 = self.page_pool_list.weak_pointer().into();
        let capacity = u64::from(self.plan.geometry().page_pool_list_entries);
        let pages = u64::from(self.population.blocks) * u64::from(G15UmaPoolPopulation::PAGES_PER_BLOCK);
        if list & 0x7f != 0 || list >> 48 != 0 || capacity >= (1 << 23) || pages >= (1 << 22) {
            return Err(EINVAL);
        }
        Ok(Some((
            id,
            fw::initdata::raw::G15UMAPagePoolDescriptor {
                page_pool_list: U64((capacity << 41) | (list >> 7)),
                dynamic_state: U64(pages << 33),
                page_count: U64(pages),
                unk_18: U64(0),
            },
        )))
    }

    /// Record that the entry from `pending_uma_descriptor` was written.
    pub(crate) fn mark_uma_descriptor_written(&mut self, hardware_buffer_id: u32) {
        self.descriptor_written = Some(hardware_buffer_id);
    }

    /// Teardown of a retired pool: if this pool wrote its descriptor-table
    /// entry and still owns that HardwareBuffer ID, run `clear(id)` under
    /// the ID manager lock (so a pool that steals the ID afterwards writes
    /// its own entry after the clear). Returns whether the entry was
    /// cleared. A stolen ID's entry belongs to its new owner and is left
    /// alone. EBUSY if the ID still has a reference: the firmware may use
    /// the pool, so the caller must keep it.
    pub(crate) fn clear_uma_descriptor(&mut self, clear: impl FnOnce(u32) -> Result) -> Result<bool> {
        let Some(id) = self.descriptor_written else {
            return Ok(false);
        };
        let cleared = self.plan.with_dormant_owner(id, || clear(id))?;
        self.descriptor_written = None;
        Ok(cleared)
    }

    pub(crate) fn population(&self) -> G15UmaPoolPopulation {
        self.population
    }
}

/// One reusable J615 shared Compute UMAPool/FList owner.
///
/// E135 proves normal CL channels do not own a unique FList. They select one of
/// two Compute slots in AGXUMASharedPoolContainer by priority class, retain that
/// pool, and share the accelerator-global UMAPool HardwareBuffer-ID namespace.
/// This type represents the pool-side lifetime only; event-control, HWMetrics,
/// channel-state, SKU and command resources deliberately remain elsewhere.
///
/// Construction is definition-only and can only allocate its firmware-visible
/// pool identity through `G15DeviceUmaOwnerState`, preserving the global
/// creation-order boundary rather than accepting an arbitrary raw pool ID.
#[allow(dead_code)]
pub(crate) struct G15SharedComputeUmaPoolOwner {
    priority_class: u32,
    pool_identity: G15UmaPoolIdentity,
    flist: KBox<G15FListResourceOwner>,
}

#[allow(dead_code)]
impl G15SharedComputeUmaPoolOwner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_j615_unprepared(
        dev: &crate::driver::AsahiDevice,
        device_uma: &mut G15DeviceUmaOwnerState,
        priority_class: u32,
        range5_list_alloc: &mut alloc::DefaultAllocator,
        range5_backing_alloc: &mut alloc::DefaultAllocator,
        bank1: mmu::G15SharedBank1,
        notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
        population: G15UmaPoolPopulation,
    ) -> Result<Self> {
        if priority_class > 1 {
            return Err(EINVAL);
        }
        population.validate()?;

        // Apple assigns pool +0x80 before constructing/initializing the FList.
        // Do not roll this counter back if a later allocation fails.
        let pool_identity = device_uma.allocate_pool_identity()?;
        crate::debug::g15_stage(format_args!(
            "uma pool: identity {} allocated (class {}, {:?}); FList next",
            pool_identity.value(),
            priority_class,
            population
        ))?;
        // `owner_cookie` is Linux-only sticky-ID bookkeeping, not Apple ABI.
        // The globally ordered pool identity is already unique/nonzero and is
        // therefore the exact lifetime identity to reuse for this host cookie.
        let mut flist = G15FListResourceOwner::new_j615_unprepared(
            dev,
            device_uma.hardware_buffer_ids(),
            pool_identity.value(),
            pool_identity.value(),
            range5_list_alloc,
            bank1,
            notifier,
            population,
        )?;

        crate::debug::g15_stage(format_args!("uma pool: FList built; backing population next"))?;
        flist.populate_native_write1337_backing(range5_backing_alloc)?;

        Ok(Self {
            priority_class,
            pool_identity,
            flist,
        })
    }

    /// `container_slot` is the client-container slot the caller selected
    /// this pool from (Compute 1; render: the PIPE profile's
    /// `uma_priority_class`); it must be this pool's. The pool state is
    /// populated with the native priority
    /// [`G15_J615_UMA_POOL_STATE_PRIORITY`], never with the slot.
    pub(crate) fn prepare_native_write1337_reference(
        &mut self,
        container_slot: u32,
        epoch: G15UmaEpochTiming,
    ) -> Result<G15HardwareBufferLease> {
        if container_slot != self.priority_class {
            return Err(EINVAL);
        }
        self.flist
            .prepare_native_write1337_reference(G15_J615_UMA_POOL_STATE_PRIORITY, epoch)
    }

    pub(crate) fn publish_coherency_epoch(&mut self) -> Result<(u64, u64)> {
        self.flist.publish_coherency_epoch()
    }

    pub(crate) fn rollback_coherency_epoch(&mut self, previous: u64, written: u64) {
        self.flist.rollback_coherency_epoch(previous, written)
    }

    pub(crate) fn initialized_page_pool_state_fwva(&self) -> Result<u64> {
        self.flist.initialized_page_pool_state_fwva()
    }

    pub(crate) fn complete_reference(&self, hardware_buffer_id: u32) -> Result<bool> {
        self.flist.complete_reference(hardware_buffer_id)
    }

    pub(crate) fn pool_id(&self) -> u64 {
        self.pool_identity.value()
    }

    pub(crate) fn population(&self) -> G15UmaPoolPopulation {
        self.flist.population()
    }

    pub(crate) fn pending_uma_descriptor(
        &self,
    ) -> Result<Option<(u32, fw::initdata::raw::G15UMAPagePoolDescriptor)>> {
        self.flist.pending_uma_descriptor()
    }

    pub(crate) fn mark_uma_descriptor_written(&mut self, hardware_buffer_id: u32) {
        self.flist.mark_uma_descriptor_written(hardware_buffer_id)
    }

    /// See [`G15FListResourceOwner::clear_uma_descriptor`].
    pub(crate) fn clear_uma_descriptor(&mut self, clear: impl FnOnce(u32) -> Result) -> Result<bool> {
        self.flist.clear_uma_descriptor(clear)
    }
}

/// Apple G15 parameter-management device configuration recovered from
/// `AGXAcceleratorG15::halGetPMConfig()`.
///
/// This is deliberately kept separate from the firmware-visible parameter-buffer
/// ABI above.  The values control host-side PM bookkeeping/allocation geometry;
/// they do not justify enabling G15 PM register emission by themselves.
struct G15PmDeviceConfig {
    usage_page_granule: usize,
    scene_pages_per_entry: usize,
    scene_header_bytes: usize,
    scene_entry_bytes: usize,
    scene_alignment: usize,
}

const G15_PM_DEVICE_CONFIG: G15PmDeviceConfig = G15PmDeviceConfig {
    usage_page_granule: 4,
    scene_pages_per_entry: 0x1800,
    scene_header_bytes: 8,
    scene_entry_bytes: 8,
    scene_alignment: 0x10,
};

/// J615 has one MGPU, so Apple's multi-MGPU extra-entry term is absent from
/// `AGXParameterManagementVirtual::setupSceneState()`.
///
/// Base `AGXAccelerator::configureDevice()` writes the packed dword pair
/// `{0x24, 0x24}` at accelerator +0x678/+0x67c. G15 overwrites only +0x678
/// with 0x50, so the normal J615 PM record count is 80 and scene group count
/// remains 36. The optional +0x2420/+0x2424 overrides stay zero in the
/// analyzed normal path.
pub(crate) const G15_J615_PM_RECORD_COUNT: usize = 0x50;
const G15_J615_PM_SCENE_GROUP_COUNT: usize = 0x24;
/// G15G/C0 sets accelerator +0x1dd8, so Apple reserves one additional
/// shared scene slice after the 36 modulo-selected per-record slices.
const G15_J615_PM_EXTRA_SCENE_SLICES: usize = 1;

/// Blocks the G15 BufferInfo page and block lists are allocated for: an
/// upper bound on the profile's Info max_blocks (capture 5: 0x26cd) and
/// page_list_size (`4 * PAGES_PER_BLOCK` bytes per block). A host
/// allocation bound, not a native value.
pub(crate) const G15_INFO_LIST_CAPACITY_BLOCKS: usize = 0x4000;

/// Total J615 Parameter Scene Allocations backing: 36 modulo-selected 0x30
/// slices plus the one G15G/C0 common slice. Apple allocates this in
/// eGartRange 5. Exact AGXGart::returnGartRange() places that range above the
/// current Linux 39-bit user aperture, so allocation stays blocked until the
/// G15 VA contract is implemented.
pub(crate) const G15_J615_PM_SCENE_ALLOC_BYTES: usize =
    (G15_J615_PM_SCENE_GROUP_COUNT + G15_J615_PM_EXTRA_SCENE_SLICES) * 0x30;

/// G15 TA-channel object-payload resource geometry. Apple's
/// `AGXTAChannelG15::getObjectPayloadBufferSize()` computes
/// `q = (num_gps << 17) / num_mgpus`, returns `num_mgpus * q` bytes, and
/// stores `q >> 10` in the channel for register 0x1ca48. J615 has four GPS
/// and one MGPU, so the exact allocation is 0x80000 bytes and the packed
/// high field is 0x200. The resource is a normal eGartRange-5, option-0x3
/// kernel resource and therefore uses the uncached G15 range-5 PTE class.
const fn g15_ta_object_payload_bytes(num_gps: usize, num_mgpus: usize) -> usize {
    let q = (num_gps << 17) / num_mgpus;
    num_mgpus * q
}

const fn g15_ta_object_payload_units(num_gps: u64, num_mgpus: u64) -> u64 {
    ((num_gps << 17) / num_mgpus) >> 10
}

pub(crate) const G15_J615_TA_OBJECT_PAYLOAD_BYTES: usize =
    g15_ta_object_payload_bytes(4, 1);
pub(crate) const G15_J615_TA_OBJECT_PAYLOAD_UNITS: u64 =
    g15_ta_object_payload_units(4, 1);

/// Exact G15 TA 0x1ca48 value. `bindAndRetainMeshRenderingBuffers()` uses the
/// mapped kernel-resource base plus AGXResource +0x48. For `newKernelResource`
/// the inherited placement wrapper forces that field to zero, so J615 uses the
/// allocation GPUVA directly. The low 10 bits are discarded and the channel's
/// payload-unit field is inserted at bit 48.
pub(crate) const fn g15_ta_object_payload_reg_1ca48(gpuva: u64, units: u64) -> u64 {
    (gpuva & !0x3ff) | (units << 48)
}

/// Host-side G15 parameter-management record layout. Apple allocates these at
/// an exact 0x80-byte stride and publishes one record pointer per PM slot.
///
/// Only mechanically proven fields are named. In particular, +0x30 points to
/// the same extra scene-allocation slice for every record when accelerator
/// +0x1dd8 is set; no stronger semantic role is assumed here.
#[repr(C)]
pub(crate) struct G15PmRecord {
    page_metrics_gpuva: u64,
    page_metrics_fwva: u64,
    // setupSceneState() initially zeroes these qwords, but normal Fragment
    // completion later consumes the low dwords at +0x10 and +0x18. Keep the
    // names direction-neutral until their producer is recovered.
    completion_stat_10: u32,
    opaque_14: u32,
    completion_stat_18: u32,
    opaque_1c: u32,
    zero_20: u64,
    scene_slice_gpuva: u64,
    shared_scene_slice_gpuva: u64,
    opaque_38: u64,
    scene_stats_fwva: u64,
    // RTKit adds +0x10 + +0x18 into this persistent low-dword accumulator on
    // every normal Fragment completion, then max-tracks it in scene statistics.
    completion_accumulator_48: u32,
    opaque_4c: [u8; 0x34],
}

/// The upper 0x40-byte half of Apple's exact 0x80-byte
/// "Firmware Page List Entries, Parameter Scene statistics" resource.
/// Normal Fragment completion accesses it through G15PmRecord +0x40.
#[repr(C)]
struct G15PmSceneStats {
    max_record_accumulator_00: u32,
    max_info_completion_stat_04: u32,
    reset_cleared_08: u32,
    reset_cleared_0c: u32,
    opaque_10: [u8; 0x10],
    // A nonzero value causes RTKit to clear +0/+4/+8/+0xc and this field
    // before applying the current completion update.
    reset_request_20: u32,
    opaque_24: [u8; 0x1c],
}

impl Default for G15PmRecord {
    fn default() -> Self {
        Self {
            page_metrics_gpuva: 0,
            page_metrics_fwva: 0,
            completion_stat_10: 0,
            opaque_14: 0,
            completion_stat_18: 0,
            opaque_1c: 0,
            zero_20: 0,
            scene_slice_gpuva: 0,
            shared_scene_slice_gpuva: 0,
            opaque_38: 0,
            scene_stats_fwva: 0,
            completion_accumulator_48: 0,
            opaque_4c: [0; 0x34],
        }
    }
}

impl G15PmRecord {
    /// Construct one J615 GPU-facing PM record from the mechanically proven
    /// range-5 scene pointers and range-7 PM resources. Apple initializes the
    /// remaining completion/tail fields to zero here; their later producers
    /// remain independently unresolved.
    pub(crate) fn new_with_resources(
        scene_slice_gpuva: u64,
        shared_scene_slice_gpuva: u64,
        page_metrics_gpuva: u64,
        scene_stats_fwva: u64,
    ) -> Self {
        Self {
            page_metrics_gpuva,
            page_metrics_fwva: page_metrics_gpuva,
            scene_slice_gpuva,
            shared_scene_slice_gpuva,
            scene_stats_fwva,
            ..Default::default()
        }
    }

    /// Construct record `index` of a G15 render PM pool. Its scene words
    /// come from `scene` (profile values, see [`G15PmSceneGeometry`]);
    /// `+0x00/+0x08` are relocated against the page-metrics array
    /// (`metrics_base + 4 * index`) and `+0x40` against the scene-statistics
    /// object (`stats_fwva`, its `+0x40` half). Capture 5: metrics array
    /// 0xfffffc20000b0000, stats 0xfffffc2000108000 (+0x40).
    pub(crate) fn new_render(
        scene: &G15PmSceneGeometry,
        index: u32,
        metrics_base: u64,
        stats_fwva: u64,
    ) -> Result<Self> {
        let metrics = metrics_base
            .checked_add(g15_j615_pm_page_metrics_slot_offset(index) as u64)
            .ok_or(EINVAL)?;
        Ok(Self {
            page_metrics_gpuva: metrics,
            page_metrics_fwva: metrics,
            scene_slice_gpuva: scene.slice(index)?,
            shared_scene_slice_gpuva: scene.shared()?,
            scene_stats_fwva: stats_fwva,
            ..Default::default()
        })
    }
}

/// Scene words of the G15 render PM records, from the kernel profile.
///
/// Capture 5 (all 80 records): `+0x28 = 0x220000 + 0x40 * (i % 36)` and
/// `+0x30 = 0x220900`, i.e. a 0x40-byte per-scene stride (the host-derived
/// [`g15_j615_pm_scene_slice_offset`] stride is 0x30), 36 modulo-selected
/// slots and one shared slot after them. The words are offsets from the
/// parameter-buffer base (the TVB page-ID base, eGartRange-1
/// 0x10_0000_0000), so the scene page itself sits at that base plus
/// `offset` (0x10_0022_0000).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15PmSceneGeometry {
    /// Record `+0x28` of slot 0 (native 0x220000).
    pub(crate) offset: u64,
    /// Bytes per scene slot (native 0x40).
    pub(crate) stride: u64,
    /// Modulo-selected slots (native 36); the shared slot follows them.
    pub(crate) slots: u32,
}

impl G15PmSceneGeometry {
    /// Reject a geometry the records cannot express: the slot count must be
    /// 1..=80, the stride a nonzero multiple of the 0x10 scene alignment.
    pub(crate) fn validate(&self) -> Result {
        let align = G15_PM_DEVICE_CONFIG.scene_alignment as u64;
        if self.slots == 0
            || self.slots as usize > G15_J615_PM_RECORD_COUNT
            || self.stride == 0
            || self.stride % align != 0
        {
            return Err(EINVAL);
        }
        self.offset.checked_add(self.bytes()? as u64).ok_or(EINVAL)?;
        Ok(())
    }

    /// Bytes from slot 0 to the end of the shared slot.
    pub(crate) fn bytes(&self) -> Result<usize> {
        let n = u64::from(self.slots) + 1;
        usize::try_from(self.stride.checked_mul(n).ok_or(EINVAL)?).map_err(|_| EINVAL)
    }

    /// Record `+0x28` of record `index`.
    pub(crate) fn slice(&self, index: u32) -> Result<u64> {
        let slot = u64::from(index % self.slots.max(1));
        self.offset
            .checked_add(slot.checked_mul(self.stride).ok_or(EINVAL)?)
            .ok_or(EINVAL)
    }

    /// Record `+0x30` (the shared slot after the modulo-selected ones).
    pub(crate) fn shared(&self) -> Result<u64> {
        self.offset
            .checked_add(u64::from(self.slots).checked_mul(self.stride).ok_or(EINVAL)?)
            .ok_or(EINVAL)
    }
}

const _: [(); 0x80] = [(); core::mem::size_of::<G15PmRecord>()];
const _: [(); 0x00] = [(); core::mem::offset_of!(G15PmRecord, page_metrics_gpuva)];
const _: [(); 0x08] = [(); core::mem::offset_of!(G15PmRecord, page_metrics_fwva)];
const _: [(); 0x10] = [(); core::mem::offset_of!(G15PmRecord, completion_stat_10)];
const _: [(); 0x18] = [(); core::mem::offset_of!(G15PmRecord, completion_stat_18)];
const _: [(); 0x20] = [(); core::mem::offset_of!(G15PmRecord, zero_20)];
const _: [(); 0x28] = [(); core::mem::offset_of!(G15PmRecord, scene_slice_gpuva)];
const _: [(); 0x30] = [(); core::mem::offset_of!(G15PmRecord, shared_scene_slice_gpuva)];
const _: [(); 0x40] = [(); core::mem::offset_of!(G15PmRecord, scene_stats_fwva)];
const _: [(); 0x48] = [(); core::mem::offset_of!(G15PmRecord, completion_accumulator_48)];
const _: [(); 0x40] = [(); core::mem::size_of::<G15PmSceneStats>()];
const _: [(); 0x00] = [(); core::mem::offset_of!(G15PmSceneStats, max_record_accumulator_00)];
const _: [(); 0x04] = [(); core::mem::offset_of!(G15PmSceneStats, max_info_completion_stat_04)];
const _: [(); 0x20] = [(); core::mem::offset_of!(G15PmSceneStats, reset_request_20)];

/// `AGXParameterManagement::init()` allocates the record pool as
/// `(record_count * 0x80) | 0x40`. Since every record starts on a 0x80
/// boundary, the final OR reserves one trailing 0x40-byte state region. The
/// GPUVA immediately after the records is retained at PM +0xb8 and exported
/// through the G15 3D work-command header at +0x38. J615 also
/// allocates a separate eight-byte-per-record "Firmware Page List Entries"
/// resource and an exact 0x80-byte
/// "Firmware Page List Entries, Parameter Scene statistics" resource.
/// Record +0x40 is the FWVA of the latter resource at offset +0x40, i.e. the
/// Parameter Scene statistics half. These remain allocation geometry only.
const G15_PM_RECORD_BYTES: usize = 0x80;
/// Exact GPU-facing range-5 PM record resource: 80 records at a 0x80 stride.
/// This deliberately excludes the separate 0x40 PM tail/state bookkeeping.
pub(crate) const G15_J615_PM_GPU_RECORD_BYTES: usize =
    G15_J615_PM_RECORD_COUNT * G15_PM_RECORD_BYTES;
const G15_PM_STATE_BYTES: usize = 0x40;
const G15_PM_FW_PAGE_LIST_ENTRY_BYTES: usize = 8;
pub(crate) const G15_PM_PAGE_LIST_STATS_BYTES: usize = 0x80;
const G15_PM_SCENE_STATS_OFFSET: usize = 0x40;

const fn g15_pm_state_offset(record_count: usize) -> usize {
    record_count * G15_PM_RECORD_BYTES
}

const fn g15_pm_record_pool_bytes(record_count: usize) -> usize {
    g15_pm_state_offset(record_count) | G15_PM_STATE_BYTES
}

const fn g15_pm_fw_page_list_bytes(record_count: usize) -> usize {
    record_count * G15_PM_FW_PAGE_LIST_ENTRY_BYTES
}

/// Apple keeps the selected PM record index at AGXParameterManagement +0x2c.
/// processRenderSetup() increments it before loading the command descriptor and
/// wraps it modulo the configured record count (0x50 on J615).  The PM object
/// itself is owned by AGX3DWorkQueue (+0x1f8) and may be explicitly shared by
/// another work queue, so this index is queue/PM state rather than a TVB slot.
pub(crate) const fn g15_j615_pm_next_record_index(current: u32) -> u32 {
    let next = current + 1;
    if next >= G15_J615_PM_RECORD_COUNT as u32 {
        0
    } else {
        next
    }
}

/// setupSceneState() precomputes record[i]+0x28 as scene_base +
/// 0x30 * (i % 36) on J615.  This returns only the mechanically proven offset;
/// allocation/base-address wiring remains deliberately separate.
pub(crate) const fn g15_j615_pm_scene_slice_offset(record_index: u32) -> usize {
    (record_index as usize % G15_J615_PM_SCENE_GROUP_COUNT)
        * g15_j615_pm_scene_stride(0x3366_0000)
}

/// Common G15G/C0 scene slice shared by every PM record.
pub(crate) const fn g15_j615_pm_shared_scene_slice_offset() -> usize {
    G15_J615_PM_SCENE_GROUP_COUNT * g15_j615_pm_scene_stride(0x3366_0000)
}

/// Selected GPU record offset inside the exact 0x2800 range-5 record backing.
pub(crate) const fn g15_j615_pm_record_offset(record_index: u32) -> usize {
    (record_index as usize % G15_J615_PM_RECORD_COUNT) * G15_PM_RECORD_BYTES
}

/// `AGXArmFirmware::allocFirmwareData()` sizes one PMPageMetricsBuffer resource
/// element as `align(record_count * 4, 0x40)`. Each PM record then receives a
/// distinct four-byte slot within that element at `base + 4 * record_index`.
/// Linux now models one requested element directly in shared bank 1; Apple's
/// resource-stack backing/growth policy remains a separate pooling detail.
const G15_PM_PAGE_METRICS_SLOT_BYTES: usize = 4;
const G15_PM_PAGE_METRICS_ALIGNMENT: usize = 0x40;

const fn g15_pm_page_metrics_bytes(record_count: usize) -> usize {
    let bytes = record_count * G15_PM_PAGE_METRICS_SLOT_BYTES;
    (bytes + G15_PM_PAGE_METRICS_ALIGNMENT - 1) & !(G15_PM_PAGE_METRICS_ALIGNMENT - 1)
}

/// Exact J615 PMPageMetricsBuffer resource element size.
pub(crate) const G15_J615_PM_PAGE_METRICS_BYTES: usize =
    g15_pm_page_metrics_bytes(G15_J615_PM_RECORD_COUNT);

/// Offset of one record's four-byte PMPageMetricsBuffer slot.
pub(crate) const fn g15_j615_pm_page_metrics_slot_offset(record_index: u32) -> usize {
    (record_index as usize % G15_J615_PM_RECORD_COUNT) * G15_PM_PAGE_METRICS_SLOT_BYTES
}

/// Exact G15 TA register 0x1c910 encoding of a selected PMPageMetricsBuffer
/// slot GPUVA. Apple places this resource in eGartRange 7. The transform folds
/// source address bit 42 into result bit 39 and sets bit 0 as the enable bit.
/// RegisterArray emission remains fail-closed with the rest of the G15 list,
/// but the value is now fully constructible from the compile-only resource.
pub(crate) const fn g15_pm_page_metrics_reg_1c910(gpuva: u64) -> u64 {
    let prefix = if gpuva & 0x400_0000_0000 != 0 {
        0
    } else {
        0x70_0000_0000
    };

    ((gpuva >> 3) & 0x80_0000_0000) | ((prefix + gpuva) & 0x7f_ffff_fffe) | 1
}

const fn g15_j615_pm_scene_stride(pb_max_size: usize) -> usize {
    let pages = (pb_max_size + PAGE_SIZE - 1) / PAGE_SIZE;
    let entries = (pages + G15_PM_DEVICE_CONFIG.scene_pages_per_entry - 1)
        / G15_PM_DEVICE_CONFIG.scene_pages_per_entry;
    let bytes = G15_PM_DEVICE_CONFIG.scene_header_bytes
        + entries * G15_PM_DEVICE_CONFIG.scene_entry_bytes;
    (bytes + G15_PM_DEVICE_CONFIG.scene_alignment - 1)
        & !(G15_PM_DEVICE_CONFIG.scene_alignment - 1)
}

// Apple G15's device config is {4, 0x1800, 8, 8, 0x10}.  Linux's existing
// 16-GiB-class PB maximum is exactly Apple's 0x33660000 default, giving five
// 0x1800-page groups and therefore a 0x30-byte per-scene PM slice.
const _: [(); 4] = [(); G15_PM_DEVICE_CONFIG.usage_page_granule];
const _: [(); 0x80000] = [(); G15_J615_TA_OBJECT_PAYLOAD_BYTES];
const _: [(); 0x200] = [(); G15_J615_TA_OBJECT_PAYLOAD_UNITS as usize];
const _: [(); 0x0200] = [();
    (g15_ta_object_payload_reg_1ca48(0, G15_J615_TA_OBJECT_PAYLOAD_UNITS) >> 48) as usize
];
const _: [(); 0x50] = [(); G15_J615_PM_RECORD_COUNT];
const _: [(); 0x24] = [(); G15_J615_PM_SCENE_GROUP_COUNT];
const _: [(); 0x2800] = [(); g15_pm_state_offset(G15_J615_PM_RECORD_COUNT)];
const _: [(); 0x2800] = [(); G15_J615_PM_GPU_RECORD_BYTES];
const _: [(); 0x2840] = [(); g15_pm_record_pool_bytes(G15_J615_PM_RECORD_COUNT)];
const _: [(); 0x280] = [(); g15_pm_fw_page_list_bytes(G15_J615_PM_RECORD_COUNT)];
const _: [(); 0x80] = [(); G15_PM_PAGE_LIST_STATS_BYTES];
const _: [(); 0x40] = [(); G15_PM_SCENE_STATS_OFFSET];
const _: [(); 0x140] = [(); G15_J615_PM_PAGE_METRICS_BYTES];
const _: [(); 0] = [(); g15_j615_pm_page_metrics_slot_offset(0)];
const _: [(); 0x13c] = [(); g15_j615_pm_page_metrics_slot_offset(79)];
const _: [(); 0] = [(); g15_j615_pm_page_metrics_slot_offset(80)];
const _: [(); 0xa0] = [(); (g15_pm_page_metrics_reg_1c910(0xffff_fc20_0000_0000) >> 32) as usize];
const _: [(); 0x4001] = [(); (g15_pm_page_metrics_reg_1c910(0xffff_fc20_0000_4000) & 0xffff) as usize];
const _: [(); 0x30] = [(); g15_j615_pm_scene_stride(0x3366_0000)];
const _: [(); 0x6c0] = [(); G15_J615_PM_SCENE_GROUP_COUNT
    * g15_j615_pm_scene_stride(0x3366_0000)];
const _: [(); 0x6f0] = [(); G15_J615_PM_SCENE_ALLOC_BYTES];
const _: [(); 0x6f0] = [(); (G15_J615_PM_SCENE_GROUP_COUNT
    + G15_J615_PM_EXTRA_SCENE_SLICES)
    * g15_j615_pm_scene_stride(0x3366_0000)];
// PM +0x2c starts at zero, but processRenderSetup() advances before
// descriptor selection, so the first ordinary record is index 1.
const _: [(); 1] = [(); g15_j615_pm_next_record_index(0) as usize];
const _: [(); 0] = [(); g15_j615_pm_next_record_index(0x4f) as usize];
const _: [(); 0x30] = [(); g15_j615_pm_scene_slice_offset(1)];
const _: [(); 0] = [(); g15_j615_pm_scene_slice_offset(36)];
const _: [(); 0x150] = [(); g15_j615_pm_scene_slice_offset(79)];
const _: [(); 0x6c0] = [(); g15_j615_pm_shared_scene_slice_offset()];
const _: [(); 0x80] = [(); g15_j615_pm_record_offset(1)];
const _: [(); 0x2780] = [(); g15_j615_pm_record_offset(79)];
const _: [(); 0] = [(); g15_j615_pm_record_offset(80)];

/// Metadata about the tiling configuration for a scene. This is computed in the `render` module.
/// based on dimensions, tile size, and other info.
pub(crate) struct TileInfo {
    /// Tile count in the X dimension. Tiles are always 32x32.
    pub(crate) tiles_x: u32,
    /// Tile count in the Y dimension. Tiles are always 32x32.
    pub(crate) tiles_y: u32,
    /// Total tile count.
    pub(crate) tiles: u32,
    /// Micro-tile width (16 or 32).
    pub(crate) utile_width: u32,
    /// Micro-tile height (16 or 32).
    pub(crate) utile_height: u32,
    // Macro-tiles in the X dimension. Always 4.
    //pub(crate) mtiles_x: u32,
    // Macro-tiles in the Y dimension. Always 4.
    //pub(crate) mtiles_y: u32,
    /// Tiles per macro-tile in the X dimension.
    pub(crate) tiles_per_mtile_x: u32,
    /// Tiles per macro-tile in the Y dimension.
    pub(crate) tiles_per_mtile_y: u32,
    // Total tiles per macro-tile.
    //pub(crate) tiles_per_mtile: u32,
    /// Micro-tiles per macro-tile in the X dimension.
    pub(crate) utiles_per_mtile_x: u32,
    /// Micro-tiles per macro-tile in the Y dimension.
    pub(crate) utiles_per_mtile_y: u32,
    // Total micro-tiles per macro-tile.
    //pub(crate) utiles_per_mtile: u32,
    /// Size of the top-level tilemap, in bytes (for all layers, one cluster).
    pub(crate) tilemap_size: usize,
    /// Size of the Tail Pointer Cache, in bytes (for all layers * clusters).
    pub(crate) tpc_size: usize,
    /// Number of blocks in the clustering meta buffer (for clustering) per layer.
    pub(crate) meta1_layer_stride: u32,
    /// Number of blocks in the clustering meta buffer (for clustering).
    pub(crate) meta1_blocks: u32,
    /// Layering metadata size.
    pub(crate) layermeta_size: usize,
    /// Minimum number of TVB blocks for this render.
    pub(crate) min_tvb_blocks: usize,
    /// Tiling parameter structure passed to firmware.
    pub(crate) params: fw::vertex::raw::TilingParameters,
}

/// A single scene, representing a render pass and its required buffers.
#[versions(AGX)]
#[derive(Debug)]
pub(crate) struct Scene {
    object: GpuObject<buffer::Scene::ver>,
    slot: u32,
    rebind: bool,
    // Host-owned lifetime anchor for the G15 ContextSwitcherGen3 render scratch
    // allocation. Older generations keep this as None.
    #[allow(dead_code)]
    g15_ctxswitch: Option<GpuArray<u8>>,
    preempt2_off: usize,
    preempt3_off: usize,
    // Note: these are dead code only on some version variants.
    // It's easier to do this than to propagate the version conditionals everywhere.
    #[allow(dead_code)]
    meta1_off: usize,
    #[allow(dead_code)]
    meta2_off: usize,
    #[allow(dead_code)]
    meta3_off: usize,
    #[allow(dead_code)]
    meta4_off: usize,
}

#[versions(AGX)]
impl Scene::ver {
    /// Returns true if the buffer was bound to a fresh manager slot, and therefore needs an init
    /// command before a render.
    pub(crate) fn rebind(&self) -> bool {
        self.rebind
    }

    /// Returns the buffer manager slot this scene's buffer was bound to.
    pub(crate) fn slot(&self) -> u32 {
        self.slot
    }

    /// Returns the GPU pointer to the [`buffer::Scene::ver`].
    pub(crate) fn gpu_pointer(&self) -> GpuPointer<'_, buffer::Scene::ver> {
        self.object.gpu_pointer()
    }

    /// Returns the GPU weak pointer to the [`buffer::Scene::ver`].
    pub(crate) fn weak_pointer(&self) -> GpuWeakPointer<buffer::Scene::ver> {
        self.object.weak_pointer()
    }

    /// Returns the GPU weak pointer to the kernel-side temp buffer.
    /// (purpose unknown...)
    // Only legacy RunVertex +0x34 reads it; G15 stores the PM state there.
    #[allow(dead_code)]
    pub(crate) fn kernel_buffer_pointer(&self) -> GpuWeakPointer<[u8]> {
        self.object.buffer.inner.lock().kernel_buffer.weak_pointer()
    }

    /// Returns the GPU pointer to the `buffer::Info::ver` object associated with this Scene.
    pub(crate) fn buffer_pointer(&self) -> GpuPointer<'_, buffer::Info::ver> {
        // SAFETY: We can't return the strong pointer directly since its lifetime crosses a lock,
        // but we know its lifetime will be valid as long as &self since we hold a reference to the
        // buffer, so just construct the strong pointer with the right lifetime here.
        unsafe { self.weak_buffer_pointer().upgrade() }
    }

    /// Returns the GPU weak pointer to the `buffer::Info::ver` object associated with this Scene.
    pub(crate) fn weak_buffer_pointer(&self) -> GpuWeakPointer<buffer::Info::ver> {
        self.object.buffer.inner.lock().info.weak_pointer()
    }

    /// Returns the GPU pointer to the TVB heap metadata buffer.
    pub(crate) fn tvb_heapmeta_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object.tvb_heapmeta.gpu_pointer()
    }

    /// Returns the GPU pointer to the layer metadata buffer.
    pub(crate) fn tvb_layermeta_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object.tvb_heapmeta.gpu_offset_pointer(0x200)
    }

    /// Returns the GPU pointer to the top-level TVB tilemap buffer.
    pub(crate) fn tvb_tilemap_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object.tvb_tilemap.gpu_pointer()
    }

    /// Returns the GPU pointer to the Tail Pointer Cache buffer.
    pub(crate) fn tpc_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object.tpc.gpu_pointer()
    }

    /// Returns the GPU pointer to the G15 ContextSwitcherGen3 render scratch region.
    #[allow(dead_code)]
    pub(crate) fn g15_ctxswitch_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.g15_ctxswitch.as_ref().map(|buf| buf.gpu_pointer())
    }

    /// Returns the GPU pointer to the first preemption scratch buffer.
    pub(crate) fn preempt_buf_1_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object.preempt_buf.gpu_pointer()
    }

    /// Returns the GPU pointer to the second preemption scratch buffer.
    pub(crate) fn preempt_buf_2_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object
            .preempt_buf
            .gpu_offset_pointer(self.preempt2_off)
    }

    /// Returns the GPU pointer to the third preemption scratch buffer.
    pub(crate) fn preempt_buf_3_pointer(&self) -> GpuPointer<'_, &'_ [u8]> {
        self.object
            .preempt_buf
            .gpu_offset_pointer(self.preempt3_off)
    }

    /// Returns the GPU pointer to the per-cluster tilemap buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn cluster_tilemaps_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.tilemaps.gpu_pointer())
    }

    /// Returns the GPU pointer to the clustering layer metadata buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn tvb_cluster_layermeta_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.meta.gpu_pointer())
    }

    /// Returns the GPU pointer to the clustering metadata 1 buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn meta_1_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.meta.gpu_offset_pointer(self.meta1_off))
    }

    /// Returns the GPU pointer to the clustering metadata 2 buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn meta_2_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.meta.gpu_offset_pointer(self.meta2_off))
    }

    /// Returns the GPU pointer to the clustering metadata 3 buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn meta_3_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.meta.gpu_offset_pointer(self.meta3_off))
    }

    /// Returns the GPU pointer to the clustering metadata 4 buffer, if clustering is enabled.
    #[allow(dead_code)]
    pub(crate) fn meta_4_pointer(&self) -> Option<GpuPointer<'_, &'_ [u8]>> {
        self.object
            .clustering
            .as_ref()
            .map(|c| c.meta.gpu_offset_pointer(self.meta4_off))
    }
}

#[versions(AGX)]
impl Drop for Scene::ver {
    fn drop(&mut self) {
        let mut inner = self.object.buffer.inner.lock();
        assert_ne!(inner.active_scenes, 0);
        inner.active_scenes -= 1;

        if inner.active_scenes == 0 {
            mod_pr_debug!(
                "Buffer: no scenes left, dropping slot {}",
                inner.active_slot.take().unwrap().slot()
            );
            inner.active_slot = None;
        }
    }
}

/// Inner data for a single TVB buffer object.
#[versions(AGX)]
struct BufferInner {
    info: GpuObject<buffer::Info::ver>,
    ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
    ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
    blocks: KVec<GpuOnlyArray<u8>>,
    max_blocks: usize,
    max_blocks_nomemless: usize,
    mgr: BufferManager::ver,
    active_scenes: usize,
    active_slot: Option<slotalloc::Guard<BufferSlotInner::ver>>,
    last_token: Option<slotalloc::SlotToken>,
    tpc: Option<Arc<GpuArray<u8>>>,
    #[allow(dead_code)]
    kernel_buffer: GpuArray<u8>,
    stats: GpuObject<buffer::Stats>,
    cfg: &'static hw::HwConfig,
    preempt1_size: usize,
    preempt2_size: usize,
    preempt3_size: usize,
    num_clusters: usize,
}

/// Locked and reference counted TVB buffer.
#[versions(AGX)]
pub(crate) struct Buffer {
    inner: Arc<Mutex<BufferInner::ver>>,
}

#[versions(AGX)]
impl Buffer::ver {
    /// G15 (`g15_pb_unmap`): the Info's own block list `(GPU VA, bytes)`.
    pub(crate) fn g15_block_list_range(&self) -> (u64, u64) {
        let inner = self.inner.lock();
        let bl = &inner.info.block_list;
        (bl.gpu_va().get(), (bl.as_slice().len() * 4) as u64)
    }

    /// FWVA of the buffer Info object (TA `+0x24` / 3D `+0x28`, PB descriptor).
    /// G15 render only.
    #[allow(dead_code)]
    pub(crate) fn info_fwva(&self) -> u64 {
        self.inner.lock().info.gpu_va().get()
    }

    /// Create a new Buffer for a given VM, given the per-VM allocators.
    pub(crate) fn new(
        gpu: &dyn gpu::GpuManager,
        alloc: &mut gpu::KernelAllocators,
        ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
        ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
        mgr: &BufferManager::ver,
    ) -> Result<Buffer::ver> {
        // These are the typical max numbers on macOS.
        // 8GB machines have this halved.
        let max_size: usize = 862_322_688; // bytes
        let max_size_nomemless = max_size / 3;

        let max_blocks = max_size / BLOCK_SIZE;
        let max_blocks_nomemless = max_size_nomemless / BLOCK_SIZE;
        let max_pages = max_blocks * PAGES_PER_BLOCK;
        let max_pages_nomemless = max_blocks_nomemless * PAGES_PER_BLOCK;

        // Entries the Info page/block lists are allocated for. G15 render
        // writes the profile's max_blocks/page_list_size into the Info
        // later (`g15_install_native_blocks`), so its lists are sized for
        // the largest value the kernel accepts there.
        #[allow(unused_mut)]
        let mut list_blocks = max_blocks;
        #[ver(G == G15)]
        {
            list_blocks = list_blocks.max(G15_INFO_LIST_CAPACITY_BLOCKS);
        }

        let num_clusters = gpu.get_dyncfg().id.num_clusters as usize;
        let num_clusters_adj = if num_clusters > 1 {
            num_clusters + 1
        } else {
            1
        };

        let preempt1_size = num_clusters_adj * gpu.get_cfg().preempt1_size;
        let preempt2_size = num_clusters_adj * gpu.get_cfg().preempt2_size;
        let preempt3_size = num_clusters_adj * gpu.get_cfg().preempt3_size;

        let shared = &mut alloc.shared;
        let info = alloc.private.new_init(
            {
                let ualloc_priv = &ualloc_priv;
                try_init!(buffer::Info::ver {
                    block_ctl: shared.new_default::<buffer::BlockControl>()?,
                    counter: shared.new_default::<buffer::Counter::ver>()?,
                    page_list: ualloc_priv
                        .lock()
                        .array_empty_tagged(list_blocks * PAGES_PER_BLOCK, b"PLST")?,
                    block_list: ualloc_priv
                        .lock()
                        .array_empty_tagged(list_blocks * 2, b"BLST")?,
                })
            },
            |inner, _p| {
                try_init!(buffer::raw::Info::ver {
                    gpu_counter: 0x0,
                    unk_4: 0,
                    last_id: 0x0,
                    // Native G15 BufferInfo starts at 0 (R9 capture).
                    #[ver(G == G15)]
                    cur_id: 0,
                    #[ver(G != G15)]
                    cur_id: -1,
                    unk_10: 0x0,
                    gpu_counter2: 0x0,
                    unk_18: 0x0,
                    #[ver(V < V13_0B4 || G >= G14X)]
                    unk_1c: 0x0,
                    #[ver(G != G15)]
                    page_list: inner.page_list.gpu_pointer(),
                    #[ver(G == G15)]
                    page_list: U64(inner.page_list.gpu_pointer().into()),
                    page_list_size: (4 * max_pages).try_into()?,
                    page_count: AtomicU32::new(0),
                    max_blocks: max_blocks.try_into()?,
                    block_count: AtomicU32::new(0),
                    unk_38: 0x0,
                    #[ver(G != G15)]
                    block_list: inner.block_list.gpu_pointer(),
                    #[ver(G == G15)]
                    block_list: U64(inner.block_list.gpu_pointer().into()),
                    #[ver(G != G15)]
                    block_ctl: inner.block_ctl.gpu_pointer(),
                    #[ver(G == G15)]
                    block_ctl: U64(inner.block_ctl.gpu_pointer().into()),
                    last_page: AtomicU32::new(0),
                    #[ver(G == G15)]
                    block_bytes_4c: BLOCK_SIZE.try_into()?,
                    #[ver(G == G15)]
                    g15_completion_stat_50: U64(0),
                    #[ver(G == G15)]
                    counter: U64(inner.counter.gpu_pointer().into()),
                    #[ver(G == G15)]
                    g15_unk_60: U64(0),
                    #[ver(G == G15)]
                    g15_unk_68: U64(0),
                    #[ver(G == G15)]
                    max_pages_70: max_pages.try_into()?,
                    #[ver(G == G15)]
                    max_pages_nomemless_74: max_pages_nomemless.try_into()?,
                    #[ver(G == G15)]
                    g15_unk_78: U64(0),
                    #[ver(G == G15)]
                    _lifetime: core::marker::PhantomData,
                    #[ver(G != G15)]
                    gpu_page_ptr1: 0x0,
                    #[ver(G != G15)]
                    gpu_page_ptr2: 0x0,
                    #[ver(G != G15)]
                    unk_58: 0x0,
                    #[ver(G != G15)]
                    block_size: BLOCK_SIZE as u32,
                    #[ver(G != G15)]
                    unk_60: U64(0x0),
                    #[ver(G != G15)]
                    counter: inner.counter.gpu_pointer(),
                    #[ver(G != G15)]
                    unk_70: 0x0,
                    #[ver(G != G15)]
                    unk_74: 0x0,
                    #[ver(G != G15)]
                    unk_78: 0x0,
                    #[ver(G != G15)]
                    unk_7c: 0x0,
                    #[ver(G != G15)]
                    unk_80: 0x1,
                    #[ver(G != G15)]
                    max_pages: max_pages.try_into()?,
                    #[ver(G != G15)]
                    max_pages_nomemless: max_pages_nomemless.try_into()?,
                    #[ver(G != G15)]
                    unk_8c: 0x0,
                    #[ver(G != G15)]
                    unk_90: Default::default(),
                })
            },
        )?;

        // Technically similar to Scene below, let's play it safe.
        let kernel_buffer = alloc.shared.array_empty_tagged(0x40, b"KBUF")?;
        let stats = alloc
            .shared
            .new_object(Default::default(), |_inner| buffer::raw::Stats {
                reset: AtomicU32::from(1),
                ..Default::default()
            })?;

        Ok(Buffer::ver {
            inner: Arc::pin_init(
                new_mutex!(BufferInner::ver {
                    info,
                    ualloc,
                    ualloc_priv,
                    blocks: KVec::new(),
                    max_blocks,
                    max_blocks_nomemless,
                    mgr: mgr.clone(),
                    active_scenes: 0,
                    active_slot: None,
                    last_token: None,
                    tpc: None,
                    kernel_buffer,
                    stats,
                    cfg: gpu.get_cfg(),
                    preempt1_size,
                    preempt2_size,
                    preempt3_size,
                    num_clusters,
                }),
                GFP_KERNEL,
            )?,
        })
    }

    /// Returns the total block count allocated to this Buffer.
    pub(crate) fn block_count(&self) -> u32 {
        self.inner.lock().blocks.len() as u32
    }

    /// Automatically grow the Buffer based on feedback from the statistics.
    pub(crate) fn auto_grow(&self) -> Result<bool> {
        let inner = self.inner.lock();

        let used_pages = inner.stats.with(|raw, _inner| {
            let used = raw.max_pages.load(Ordering::Relaxed);
            raw.reset.store(1, Ordering::Release);
            used as usize
        });

        let need_blocks = (used_pages * 2)
            .div_ceil(PAGES_PER_BLOCK)
            .min(inner.max_blocks_nomemless);
        let want_blocks = (used_pages * 3)
            .div_ceil(PAGES_PER_BLOCK)
            .min(inner.max_blocks_nomemless);

        let cur_count = inner.blocks.len();

        if need_blocks <= cur_count {
            Ok(false)
        } else {
            // Grow to 3x requested size (same logic as macOS)
            core::mem::drop(inner);
            self.ensure_blocks(want_blocks)?;
            Ok(true)
        }
    }

    /// Synchronously grow the Buffer.
    pub(crate) fn sync_grow(&self) {
        let inner = self.inner.lock();

        let cur_count = inner.blocks.len();
        core::mem::drop(inner);
        if self.ensure_blocks(cur_count + 10).is_err() {
            pr_err!("BufferManager: Failed to grow buffer synchronously\n");
        }
    }

    /// Ensure that the buffer has at least a certain minimum size in blocks.
    pub(crate) fn ensure_blocks(&self, min_blocks: usize) -> Result<bool> {
        let mut inner = self.inner.lock();

        let cur_count = inner.blocks.len();
        if cur_count >= min_blocks {
            return Ok(false);
        }
        if min_blocks > inner.max_blocks {
            return Err(ENOMEM);
        }

        let add_blocks = min_blocks - cur_count;
        let new_count = min_blocks;

        let mut new_blocks: KVec<GpuOnlyArray<u8>> = KVec::new();

        // Allocate the new blocks first, so if it fails they will be dropped
        let mut ualloc = inner.ualloc.lock();
        for _i in 0..add_blocks {
            new_blocks.push(ualloc.array_gpuonly(BLOCK_SIZE)?, GFP_KERNEL)?;
        }
        core::mem::drop(ualloc);

        // Then actually commit them
        inner.blocks.reserve(add_blocks, GFP_KERNEL)?;

        for (i, block) in new_blocks.into_iter().enumerate() {
            let page_num = (block.gpu_va().get() >> PAGE_SHIFT) as u32;

            inner
                .blocks
                .push(block, GFP_KERNEL)
                .expect("push() failed after reserve()");
            inner.info.block_list[2 * (cur_count + i)] = page_num;
            for j in 0..PAGES_PER_BLOCK {
                inner.info.page_list[(cur_count + i) * PAGES_PER_BLOCK + j] = page_num + j as u32;
            }
        }

        inner.info.block_ctl.with(|raw, _inner| {
            raw.total.store(new_count as u32, Ordering::SeqCst);
            raw.wptr.store(new_count as u32, Ordering::SeqCst);
        });

        /* Only do this update if the buffer manager is idle (which means we own it) */
        if inner.active_scenes == 0 {
            let page_count = (new_count * PAGES_PER_BLOCK) as u32;
            inner.info.with(|raw, _inner| {
                raw.page_count.store(page_count, Ordering::Relaxed);
                raw.block_count.store(new_count as u32, Ordering::Relaxed);
                raw.last_page.store(page_count - 1, Ordering::Relaxed);
            });
        }

        Ok(true)
    }

    /// G15 render: describe the native TVB blocks (W6 `G15TvbBlocks`, mapped
    /// at `window base + (id << PAGE_SHIFT)`) in this buffer's Info, by
    /// hardware page ID, as capture-triangle-1's BufferInfo does: block
    /// list `+0x38` holds `(first page ID, 0)` per block, page list `+0x1c`
    /// every block's `PAGES_PER_BLOCK` consecutive IDs, and the counts match.
    /// The block-control and count updates mirror `ensure_blocks`. Only for
    /// a buffer that has no legacy blocks and no active scene, before the
    /// Info is first published.
    ///
    /// `max_blocks` (Info `+0x2c`) and `page_list_size` (Info `+0x24`,
    /// bytes) are the profile's native values (capture 5: max_blocks
    /// 0x26cd), written verbatim instead of the legacy macOS-size formula.
    /// Both must fit the lists this buffer allocated, and the installed
    /// blocks must fit both.
    ///
    /// `page_list` is the queue's own TVB page list object `(GPUVA, bytes)`
    /// (W6 `G15TvbBlocks::page_list`, profile RESOURCE 12 class), already
    /// filled with the same page IDs. When given, Info `+0x1c` points at it
    /// instead of this buffer's list, and `page_list_size` must fit it. The
    /// caller keeps it alive while any pass can use this Info. `None` (an
    /// evidence-only profile without RESOURCE 12) keeps the Info's own list.
    #[allow(dead_code)]
    pub(crate) fn g15_install_native_blocks(
        &self,
        ids: impl Iterator<Item = u32>,
        max_blocks: u32,
        page_list_size: u32,
        page_list: Option<(u64, usize)>,
    ) -> Result {
        #[ver(G != G15)]
        if page_list.is_some() {
            return Err(EINVAL);
        }
        let mut inner = self.inner.lock();
        if !inner.blocks.is_empty() || inner.active_scenes != 0 {
            return Err(EBUSY);
        }
        let max = max_blocks as usize;
        let list_bytes = page_list_size as usize;
        let list_capacity = match page_list {
            Some((_, bytes)) => bytes / 4,
            None => inner.info.page_list.len(),
        };
        if max == 0
            || max.checked_mul(2).ok_or(EINVAL)? > inner.info.block_list.len()
            || list_bytes % 4 != 0
            || list_bytes / 4 > list_capacity
            || page_list.is_some_and(|(va, _)| va == 0 || va % 4 != 0)
        {
            pr_err!(
                "Buffer: G15 Info max_blocks {:#x} / page_list_size {:#x} exceed the lists ({} blocks, {} pages)\n",
                max_blocks,
                page_list_size,
                inner.info.block_list.len() / 2,
                list_capacity
            );
            return Err(EINVAL);
        }
        let mut count = 0usize;
        for id in ids {
            if count >= max || (count + 1) * PAGES_PER_BLOCK * 4 > list_bytes {
                return Err(ENOMEM);
            }
            inner.info.block_list[2 * count] = id;
            inner.info.block_list[2 * count + 1] = 0;
            if page_list.is_none() {
                for j in 0..PAGES_PER_BLOCK {
                    inner.info.page_list[count * PAGES_PER_BLOCK + j] =
                        id.checked_add(j as u32).ok_or(EINVAL)?;
                }
            }
            count += 1;
        }
        if count == 0 {
            return Err(EINVAL);
        }
        inner.info.block_ctl.with(|raw, _inner| {
            raw.total.store(count as u32, Ordering::SeqCst);
            raw.wptr.store(count as u32, Ordering::SeqCst);
        });
        let page_count = (count * PAGES_PER_BLOCK) as u32;
        inner.info.with_mut(|raw, _inner| {
            #[ver(G == G15)]
            if let Some((va, _)) = page_list {
                raw.page_list = U64(va);
            }
            raw.page_list_size = page_list_size;
            raw.max_blocks = max_blocks;
            // The page limits follow max_blocks as natively (0x9b34 and
            // 0x33bc for max_blocks 0x26cd).
            #[ver(G == G15)]
            {
                raw.max_pages_70 = raw.max_blocks * PAGES_PER_BLOCK as u32;
                raw.max_pages_nomemless_74 = raw.max_blocks / 3 * PAGES_PER_BLOCK as u32;
            }
            raw.page_count.store(page_count, Ordering::Relaxed);
            raw.block_count.store(count as u32, Ordering::Relaxed);
            raw.last_page.store(page_count - 1, Ordering::Relaxed);
        });
        #[ver(G == G15)]
        if *crate::module_parameters::g15_pb_bind.value() & 1 != 0 {
            drop(inner);
            self.g15_set_last_id(-1);
        }
        Ok(())
    }

    /// `g15_pb_bind` bit0: BufferInfo +0x8 (`last_id`). macOS writes the PB
    /// descriptor slot before each job and -1 after its completion.
    pub(crate) fn g15_set_last_id(&self, id: i32) {
        let inner = self.inner.lock();
        inner.info.with(|raw, _inner| {
            let p = core::ptr::addr_of!(raw.last_id) as *mut i32;
            // SAFETY: `raw` is the live Info object; the firmware reads this
            // word, nothing holds a Rust reference to it.
            unsafe { core::ptr::write_volatile(p, id) };
        });
        crate::mem::sync();
    }

    /// Diagnostic: the first 32 words of the Info object as the GPU sees
    /// it (G15 BufferInfo is 0x80 bytes).
    pub(crate) fn g15_info_words(&self) -> [u32; 32] {
        let inner = self.inner.lock();
        let mut out = [0u32; 32];
        inner.info.with(|raw, _inner| {
            let p = raw as *const _ as *const u32;
            let n = (core::mem::size_of_val(raw) / 4).min(32);
            for (i, w) in out.iter_mut().enumerate().take(n) {
                // SAFETY: `raw` is a live, readable firmware object of at
                // least `n` words.
                *w = unsafe { core::ptr::read_volatile(p.add(i)) };
            }
        });
        out
    }

    /// Create a new [`Scene::ver`] (render pass) using this buffer.
    pub(crate) fn new_scene(
        &self,
        alloc: &mut gpu::KernelAllocators,
        tile_info: &TileInfo,
    ) -> Result<Scene::ver> {
        let mut inner = self.inner.lock();

        let tilemap_size = tile_info.tilemap_size;
        let tpc_size = tile_info.tpc_size;

        // TODO: what is this exactly?
        mod_pr_debug!("Buffer: Allocating TVB buffers\n");

        // This seems to be a list, with 4x2 bytes of headers and 8 bytes per entry.
        // On single-cluster devices, the used length always seems to be 1.
        // On M1 Ultra, it can grow and usually doesn't exceed 64 entries.
        // macOS allocates a whole 64K * 0x80 for this, so let's go with
        // that to be safe...
        let user_buffer = inner.ualloc.lock().array_empty_tagged(
            if inner.num_clusters > 1 {
                0x10080
            } else {
                0x80
            },
            b"UBUF",
        )?;

        let tvb_heapmeta = inner
            .ualloc
            .lock()
            .array_empty_tagged(0x200 + tile_info.layermeta_size, b"HMTA")?;
        let tvb_tilemap = inner
            .ualloc
            .lock()
            .array_empty_tagged(tilemap_size, b"TMAP")?;

        mod_pr_debug!("Buffer: Allocating misc buffers\n");
        let preempt_buf = inner.ualloc.lock().array_empty_tagged(
            inner.preempt1_size + inner.preempt2_size + inner.preempt3_size,
            b"PRMT",
        )?;

        // ContextSwitcherGen3::setupRenderCommand() allocates exactly 0x8e0
        // bytes for G15 TA context switching. Keep it Scene-owned so both the
        // register list and command body can reference one allocation for the
        // full render-job lifetime.
        #[ver(G == G15)]
        let g15_ctxswitch = inner
            .ualloc
            .lock()
            .array_empty_tagged(G15_RENDER_CTXSWITCH_BYTES, b"CTSW")?;

        let tpc = match inner.tpc.as_ref() {
            Some(buf) if buf.len() >= tpc_size => buf.clone(),
            _ => {
                // MacOS allocates this as shared GPU+FW, but
                // priv seems to work and might be faster?
                // Needs to be FW-writable anyway, so ualloc
                // won't work.
                let buf = Arc::new(
                    inner.ualloc_priv.lock().array_empty_tagged(
                        (tpc_size + mmu::UAT_PGMSK) & !mmu::UAT_PGMSK,
                        b"TPC ",
                    )?,
                    GFP_KERNEL,
                )?;
                inner.tpc = Some(buf.clone());
                buf
            }
        };

        let mut clmeta_size = 0;
        let mut meta1_size = 0;
        let mut meta2_size = 0;
        let mut meta3_size = 0;

        let clustering = if inner.num_clusters > 1 {
            let cfg = inner.cfg.clustering.as_ref().unwrap();

            clmeta_size = tile_info.layermeta_size * cfg.max_splits;
            // Maybe: (4x4 macro tiles + 1 global page)*n, 32bit each (17*4*n)
            // Unused on t602x?
            meta1_size = align(tile_info.meta1_blocks as usize * cfg.meta1_blocksize, 0x80);
            meta2_size = align(cfg.meta2_size, 0x80);
            meta3_size = align(cfg.meta3_size, 0x80);
            let meta4_size = cfg.meta4_size;

            let meta_size = clmeta_size + meta1_size + meta2_size + meta3_size + meta4_size;

            mod_pr_debug!("Buffer: Allocating clustering buffers\n");
            let tilemaps = inner
                .ualloc
                .lock()
                .array_empty_tagged(cfg.max_splits * tilemap_size, b"CTMP")?;
            let meta = inner.ualloc.lock().array_empty_tagged(meta_size, b"CMTA")?;
            Some(buffer::ClusterBuffers { tilemaps, meta })
        } else {
            None
        };

        // Could be made strong, but we wind up with a deadlock if we try to grab the
        // pointer through the inner.buffer path inside the closure.
        let stats_pointer = inner.stats.weak_pointer();

        let _gpu = &mut alloc.gpu;

        // macOS allocates this as private. However, the firmware does not
        // DC CIVAC this before reading it (like it does most other things),
        // which causes odd cache incoherency bugs when combined with
        // speculation on the firmware side (maybe). This doesn't happen
        // on macOS because these structs are a circular pool that is mapped
        // already initialized. Just mark this shared for now.
        let scene = alloc.shared.new_init(
            try_init!(buffer::Scene::ver {
                user_buffer: user_buffer,
                buffer: self.clone(),
                tvb_heapmeta: tvb_heapmeta,
                tvb_tilemap: tvb_tilemap,
                tpc: tpc,
                clustering: clustering,
                preempt_buf: preempt_buf,
                #[ver(G >= G14X || G == G15)]
                control_word: _gpu.array_empty_tagged(1, b"CWRD")?,
            }),
            |inner, _p| {
                try_init!(buffer::raw::Scene::ver {
                    #[ver(G >= G14X || G == G15)]
                    control_word: inner.control_word.gpu_pointer(),
                    #[ver(G >= G14X || G == G15)]
                    control_word2: inner.control_word.gpu_pointer(),
                    pass_page_count: AtomicU32::new(0),
                    unk_4: 0,
                    unk_8: U64(0),
                    unk_10: U64(0),
                    user_buffer: inner.user_buffer.gpu_pointer(),
                    unk_20: 0,
                    #[ver(G == G15)]
                    g15_unk_34: 0,
                    #[ver(V >= V13_3)]
                    unk_28: U64(0),
                    stats: stats_pointer,
                    total_page_count: AtomicU32::new(0),
                    #[ver(G < G14X && G != G15)]
                    unk_30: U64(0),
                    #[ver(G < G14X && G != G15)]
                    unk_38: U64(0),
                    #[ver(G == G15)]
                    g15_tail: Default::default(),
                })
            },
        )?;

        let mut rebind = false;

        if inner.active_slot.is_none() {
            assert_eq!(inner.active_scenes, 0);

            let slot = inner.mgr.0.get_inner(inner.last_token, |inner, mgr| {
                inner.owners[mgr.slot() as usize] = Some(self.clone());
                Ok(())
            })?;
            rebind = slot.changed();

            mod_pr_debug!("Buffer: assigning slot {} (rebind={})", slot.slot(), rebind);

            inner.last_token = Some(slot.token());
            inner.active_slot = Some(slot);
        }

        inner.active_scenes += 1;

        Ok(Scene::ver {
            object: scene,
            slot: inner.active_slot.as_ref().unwrap().slot(),
            rebind,
            #[ver(G == G15)]
            g15_ctxswitch: Some(g15_ctxswitch),
            #[ver(G != G15)]
            g15_ctxswitch: None,
            preempt2_off: inner.preempt1_size,
            preempt3_off: inner.preempt1_size + inner.preempt2_size,
            meta1_off: clmeta_size,
            meta2_off: clmeta_size + meta1_size,
            meta3_off: clmeta_size + meta1_size + meta2_size,
            meta4_off: clmeta_size + meta1_size + meta2_size + meta3_size,
        })
    }

    /// Increment the buffer manager usage count. Should we done once we know the Scene is ready
    /// to be committed and used in commands submitted to the GPU.
    pub(crate) fn increment(&self) {
        let inner = self.inner.lock();
        inner.info.counter.with(|raw, _inner| {
            // We could use fetch_add, but the non-LSE atomic
            // sequence Rust produces confuses the hypervisor.
            // We have inner locked anyway, so this is not racy.
            let v = raw.count.load(Ordering::Relaxed);
            raw.count.store(v + 1, Ordering::Relaxed);
        });
    }

    pub(crate) fn any_ref(&self) -> Arc<dyn core::any::Any + Send + Sync> {
        self.inner.clone()
    }
}

#[versions(AGX)]
impl Clone for Buffer::ver {
    fn clone(&self) -> Self {
        Buffer::ver {
            inner: self.inner.clone(),
        }
    }
}

#[versions(AGX)]
struct BufferSlotInner();

#[versions(AGX)]
impl slotalloc::SlotItem for BufferSlotInner::ver {
    type Data = BufferManagerInner::ver;

    fn release(&mut self, data: &mut Self::Data, slot: u32) {
        mod_pr_debug!("BufferManager: Released slot {}\n", slot);
        data.owners[slot as usize] = None;
    }
}

/// Inner data for the buffer manager, to be protected by the SlotAllocator lock.
#[versions(AGX)]
pub(crate) struct BufferManagerInner {
    owners: KVec<Option<Buffer::ver>>,
}

/// The GPU-global buffer manager, used to allocate and release buffer slots from the pool.
#[versions(AGX)]
pub(crate) struct BufferManager(slotalloc::SlotAllocator<BufferSlotInner::ver>);

#[versions(AGX)]
impl BufferManager::ver {
    pub(crate) fn new() -> Result<BufferManager::ver> {
        let mut owners = KVec::new();
        for _i in 0..(NUM_BUFFERS as usize) {
            owners.push(None, GFP_KERNEL)?;
        }
        Ok(BufferManager::ver(slotalloc::SlotAllocator::new(
            NUM_BUFFERS,
            BufferManagerInner::ver { owners },
            |_inner, _slot| Some(BufferSlotInner::ver()),
            c_str!("BufferManager::SlotAllocator"),
            static_lock_class!(),
            static_lock_class!(),
        )?))
    }

    /// Signals a Buffer to synchronously grow.
    pub(crate) fn grow(&self, slot: u32) {
        match self
            .0
            .with_inner(|inner| inner.owners[slot as usize].as_ref().cloned())
        {
            Some(owner) => {
                pr_err!(
                    "BufferManager: Unexpected grow request for slot {}. This might deadlock. Please report this bug.\n",
                    slot
                );
                owner.sync_grow();
            }
            None => {
                pr_err!(
                    "BufferManager: Received grow request for empty slot {}\n",
                    slot
                );
            }
        }
    }
}

#[versions(AGX)]
impl Clone for BufferManager::ver {
    fn clone(&self) -> Self {
        BufferManager::ver(self.0.clone())
    }
}
