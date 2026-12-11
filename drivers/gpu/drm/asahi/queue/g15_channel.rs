// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! G15 per-pipe channel transport and pools.
//!
//! The R47 Compute channel owns a selected firmware channel (channel state,
//! uncached and cached channel memory), 36 event-control states with their
//! stamps, a rotating SKU slot pool, a HWMetrics ring, an optional
//! channel-command resource and a UMA (FList) lease. This module holds those
//! pieces in pipe-generic form, parameterized by a [`G15PipeProfile`].
//!
//! The Compute channel in `mod.rs` is built from these same pieces with
//! [`G15PipeProfile::J615_COMPUTE`], which carries the exact values the
//! Compute path used before this split. TA (Vertex) and 3D (Fragment)
//! channels use [`G15RenderChannel`], whose profile values come from the
//! native render capture (I03) and are not known yet.

use kernel::dma_fence::*;
use kernel::prelude::*;
use kernel::{
    new_mutex,
    sync::{
        Arc,
        Mutex, //
    },
};

use crate::driver::{AsahiDevRef, AsahiDevice};
use crate::fw::types::*;
use crate::{
    alloc,
    buffer,
    channel::PipeType,
    fw,
    gpu,
    mmu,
    workqueue, //
};

use core::num::NonZeroU64;
use core::sync::atomic::Ordering;

/// Where a channel's UMA (FList) lease comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum G15PipeUmaSource {
    /// No UMA lease. The command's UMA and page-pool-state fields stay zero.
    None,
    /// A reference on this client's shared Compute UMAPool, selected or
    /// created exactly as the CL channel does it. Its first use populates
    /// the pool with the Compute FList inputs.
    SharedComputePool,
    /// The client's dedicated render pool, shared by the queue's TA and 3D
    /// channels (natively TA +0x8d6 == 3D +0xc1e), in client-container slot
    /// `slot` (0 or 1, equal to `uma_priority_class`). Distinct from the
    /// Compute pool: its state has +0x58 == 0. `blocks`/`admitted_blocks`
    /// are the population (`buffer::G15UmaPoolPopulation::render`).
    RenderPool {
        slot: u8,
        blocks: u32,
        admitted_blocks: u32,
    },
}

impl G15PipeUmaSource {
    /// Population of a render pool.
    pub(crate) fn render_population(&self) -> Option<buffer::G15UmaPoolPopulation> {
        match *self {
            G15PipeUmaSource::RenderPool {
                blocks,
                admitted_blocks,
                ..
            } => Some(buffer::G15UmaPoolPopulation::render(blocks, admitted_blocks)),
            _ => None,
        }
    }
}

/// Which manager-owned statistics slice the SKU stream's firmware-state
/// pointer names (Apple AGXFirmware +0x268 for Compute).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum G15FirmwareStateSlice {
    Vertex,
    Fragment,
    Compute,
}

/// How the selected channel-state element is initialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum G15PipeChannelInit {
    /// The exact CL constructor, `initialize_j615_cl`, with process identity
    /// 0x120, the non-foreground priority/QoS pair and the queue's transport
    /// priority. Valid only for Compute.
    J615Cl,
    /// Every channel-state constant given explicitly (TA/3D).
    Explicit(buffer::G15PipeChannelStateImage),
}

/// Per-pipe constructor values for one G15 channel.
///
/// For TA/3D every field below marked `TODO(I03 capture)` must come from the
/// native render capture. Do not fill them from the Compute values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15PipeProfile {
    pub(crate) pipe: PipeType,
    /// Channel-state image: process identity (+0x50), priority words
    /// (+0x30..+0x4b), byte +0xac and ring size (uncached +0x50).
    // TODO(I03 capture): TA/3D values for all four.
    pub(crate) channel: G15PipeChannelInit,
    /// AGXChannel +0x38, written to JobMeta `evctl_index`.
    // TODO(I03 capture): TA/3D value.
    pub(crate) evctl_index: u32,
    /// Event-control `+0x10` written when a state is reseeded.
    // TODO(I03 capture): TA/3D value.
    pub(crate) evctl_effective_record_count: u32,
    /// SKU encoder slot count.
    // TODO(I03 capture): TA/3D value.
    pub(crate) sku_slot_count: usize,
    /// SKU slot stride; the largest stream the slot can hold. G16 uses 0x300
    /// for TA and 0x380 for 3D.
    // TODO(I03 capture): TA/3D value.
    pub(crate) sku_slot_stride: usize,
    /// Channel-command resource in range-5 uncached memory: size in bytes and
    /// allocation tag. `None` if the channel has none.
    // TODO(I03 capture): whether TA/3D have one, and its size.
    pub(crate) command_resource: Option<(usize, [u8; 4])>,
    // TODO(I03 capture): whether TA and 3D take a UMA lease, and whether it
    // is the Compute pool, one shared render pool or one pool each.
    pub(crate) uma: G15PipeUmaSource,
    /// Priority class passed to the UMA pool. Must be the normal Compute
    /// class when `uma` is `SharedComputePool`.
    pub(crate) uma_priority_class: u32,
    /// Command UMA min/ideal pool sizes (Compute `+0x847/+0x84f`).
    // TODO(I03 capture): TA `+0x8d6..` and 3D `+0xc1e..` values.
    pub(crate) uma_pool_sizes: (u64, u64),
    // TODO(I03 capture): confirm TA -> Vertex and 3D -> Fragment.
    pub(crate) firmware_state: G15FirmwareStateSlice,
}

impl G15PipeProfile {
    /// The exact constructor values of the R47 Compute channel.
    pub(crate) const J615_COMPUTE: Self = Self {
        pipe: PipeType::Compute,
        channel: G15PipeChannelInit::J615Cl,
        evctl_index: fw::workqueue::G15_J615_FIRST_CL_EVCTL_INDEX,
        evctl_effective_record_count: fw::event::G15_EVENT_CONTROL_J615_EFFECTIVE_RECORD_COUNT,
        sku_slot_count: fw::compute::G15_SKU_SLOT_COUNT,
        sku_slot_stride: fw::compute::G15_SKU_SLOT_STRIDE,
        command_resource: Some((fw::compute::G15_J615_CL_COMMAND_RESOURCE_BYTES, *b"CLCR")),
        uma: G15PipeUmaSource::SharedComputePool,
        uma_priority_class: buffer::G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS,
        uma_pool_sizes: (
            super::G15_NATIVE_UMA_MIN_POOL_SIZE,
            super::G15_NATIVE_UMA_IDEAL_POOL_SIZE,
        ),
        firmware_state: G15FirmwareStateSlice::Compute,
    };

    /// Reject inconsistent or unimplemented profiles before any allocation.
    pub(crate) fn validate(&self) -> Result {
        let render = match self.pipe {
            PipeType::Compute => false,
            PipeType::Vertex | PipeType::Fragment => true,
        };
        match self.channel {
            G15PipeChannelInit::J615Cl if render => return Err(EINVAL),
            G15PipeChannelInit::Explicit(_) if !render => return Err(EINVAL),
            _ => {}
        }
        if self.sku_slot_count == 0
            || self.sku_slot_count > u16::MAX as usize
            || self.sku_slot_stride == 0
            || self.sku_slot_stride % 0x40 != 0
        {
            return Err(EINVAL);
        }
        self.sku_slot_count
            .checked_mul(self.sku_slot_stride)
            .ok_or(EOVERFLOW)?;
        if let Some((bytes, _tag)) = self.command_resource {
            if bytes == 0 {
                return Err(EINVAL);
            }
        }
        match self.uma {
            G15PipeUmaSource::None => {}
            G15PipeUmaSource::SharedComputePool => {
                if self.uma_priority_class != buffer::G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS {
                    return Err(EINVAL);
                }
            }
            G15PipeUmaSource::RenderPool { slot, .. } => {
                if !render || self.uma_priority_class > 1 || u32::from(slot) != self.uma_priority_class {
                    return Err(EINVAL);
                }
                self.uma.render_population().ok_or(EINVAL)?.validate()?;
            }
        }
        Ok(())
    }
}

/// UMA HWMetrics ring for one channel.
///
/// E097 proves one page-base 0x4000-byte range-7 mapping using compact UAT
/// option 0x30b / leaf 0x00e000000000040b. The backing is zeroed once at
/// channel construction and contains 0x100 records of 0x40 bytes. Apple keeps
/// this mapping prepared for the channel lifetime.
#[allow(dead_code)]
pub(super) struct G15HWMetricsBacking {
    _page: alloc::G15SharedGpuArray<u8>,
    record_offset: u32,
}

#[allow(dead_code)]
impl G15HWMetricsBacking {
    const PAGE_BYTES: usize = 0x4000;
    const RECORD_BYTES: u32 = 0x40;
    const RECORD_COUNT: usize = Self::PAGE_BYTES / Self::RECORD_BYTES as usize;

    // Not inlined: keeps its allocator temporaries out of the owners frame.
    #[inline(never)]
    fn new(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    ) -> Result<Self> {
        let mut metrics_alloc = alloc::G15SharedBank1Allocator::new_range7_hwmetrics(
            dev,
            bank1,
            mmu::UAT_PGSZ,
            true,
            Some(mapping_notifier),
        );
        let page = metrics_alloc.array_empty_shared_data::<u8>(Self::PAGE_BYTES)?;
        if page.len() != Self::PAGE_BYTES
            || Self::PAGE_BYTES != mmu::UAT_PGSZ
            || Self::RECORD_COUNT != 0x100
        {
            return Err(EIO);
        }
        Ok(Self {
            _page: page,
            record_offset: 0,
        })
    }

    /// Exact host ring update from AGXUMAFList::updateSubmitInfo(): return the
    /// current record offset, then advance by 0x40 modulo one 0x4000 page.
    fn take_record_offset(&mut self) -> u32 {
        let current = self.record_offset;
        self.record_offset = (self.record_offset + Self::RECORD_BYTES) % Self::PAGE_BYTES as u32;
        current
    }

    fn take_record_fwva(&mut self) -> Result<u64> {
        let base: u64 = self._page.weak_pointer().into();
        let offset = self.take_record_offset() as u64;
        base.checked_add(offset).ok_or(EOVERFLOW)
    }
}

const _: [(); 0x100] = [(); G15HWMetricsBacking::RECORD_COUNT];

// The generic SKU backing allocates exactly the E103 Compute size for the
// Compute profile.
const _: [(); fw::compute::G15_SKU_BACKING_BYTES] = [();
    (G15PipeProfile::J615_COMPUTE.sku_slot_count * G15PipeProfile::J615_COMPUTE.sku_slot_stride
        + mmu::UAT_PGSZ
        - 1)
        & !mmu::UAT_PGMSK];

/// One command-buffer stamp alone in a 64-byte cache line.
///
/// F2: macOS packs the 36 stamps four bytes apart, but the CPU maps them
/// write-back cached, so reseeding stamp n+1 could write a stale copy of
/// stamp n back over the firmware's late write to it (false sharing). Each
/// control points at its own stamp, so the stride is the driver's choice.
#[derive(Debug, Default)]
#[repr(C, align(64))]
pub(super) struct G15LineStamp(Stamp);

const _: [(); 64] = [(); core::mem::size_of::<G15LineStamp>()];

/// Command-buffer stamps and event-control blocks for one channel.
///
/// E092 proves two page-based mappings with logical data at page offset zero:
/// 36 four-byte stamps (one per 64-byte line, F2) in normal range 7 and 36 0xc0-byte controls in range 8.
/// E094 seeds a selected state only after its prior event has retired.
#[allow(dead_code)]
pub(super) struct G15EventControlBacking {
    _stamps: alloc::G15SharedGpuArray<G15LineStamp>,
    _controls: alloc::G15SharedGpuArray<fw::event::raw::G15EventControlBlock>,
    _selector: fw::event::G15EventControlSelector,
    effective_record_count: u32,
}

#[allow(dead_code)]
impl G15EventControlBacking {
    // Not inlined: keeps its allocator temporaries out of the owners frame.
    #[inline(never)]
    fn new(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
        effective_record_count: u32,
    ) -> Result<Self> {
        // Apple shared-data logical addresses are page-base addresses. A page
        // minimum alignment forces G15SharedBank1Allocator's sub-page offset to
        // zero instead of packing these small objects at the end of a page.
        let mut stamp_alloc = alloc::G15SharedBank1Allocator::new_range7_event(
            dev,
            bank1.clone(),
            mmu::UAT_PGSZ,
            true,
            Some(mapping_notifier.clone()),
        );
        let stamps = stamp_alloc.array_empty_shared_data::<G15LineStamp>(
            fw::event::G15_EVENT_CONTROL_STATE_COUNT,
        )?;
        crate::debug::g15_stage(format_args!(
            "evctl: stamps (range 7) at {:#x}; controls (range 8) next",
            stamps.gpu_va().get()
        ))?;

        let mut control_alloc = alloc::G15SharedBank1Allocator::new_range8(
            dev,
            bank1,
            mmu::UAT_PGSZ,
            true,
            Some(mapping_notifier),
        );
        let mut controls = control_alloc
            .array_empty_shared_data::<fw::event::raw::G15EventControlBlock>(
                fw::event::G15_EVENT_CONTROL_STATE_COUNT,
            )?;
        crate::debug::g15_stage(format_args!(
            "evctl: controls at {:#x}; stamp pointers next",
            controls.gpu_va().get()
        ))?;

        // Exact AGXCommandBuffer::init() construction boundary: all controls
        // are zero except +0x00, which points at the corresponding stamp FWVA.
        // G15 GPUVA->FWVA conversion is identity on the exact target.
        for index in 0..fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            controls[index].stamp_fwva = U64(stamps.weak_item_pointer(index).into());
        }
        crate::debug::g15_stage(format_args!("evctl: control stamp pointers written"))?;

        Ok(Self {
            _stamps: stamps,
            _controls: controls,
            _selector: Default::default(),
            effective_record_count,
        })
    }

    /// Seed one already-selected state after the previous event occupying that
    /// slot has been retired. This is deliberately not a complete
    /// `nextCommandBufferState()` implementation: the exact IOGPU finish-event
    /// operation must happen before this reset and is not modeled here yet.
    fn seed_selected_after_event_finish(
        &mut self,
        index: usize,
        state_sequence: u32,
        count: u32,
    ) -> Result {
        if index >= fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            return Err(EINVAL);
        }

        // F2 diagnostic (`g15_evctl_trace`): what the firmware left in this
        // state, read from memory twice 20 us apart, for the first 80 seeds.
        if *crate::module_parameters::g15_evctl_trace.value() != 0 {
            static SEEDS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            if SEEDS.fetch_add(1, Ordering::Relaxed) < 80 {
                let base = &self._controls[index] as *const _ as usize;
                let stamp = &self._stamps[index] as *const _ as usize;
                let read = || {
                    super::g15_resources::g15_clean_to_poc(base, 0xc0);
                    super::g15_resources::g15_clean_to_poc(stamp, 4);
                    let w = |o: usize| {
                        // SAFETY: inside the CPU-mapped 0xc0 control block.
                        unsafe { core::ptr::read_volatile((base + o) as *const u32) }
                    };
                    // SAFETY: the CPU-mapped stamp.
                    let s = unsafe { core::ptr::read_volatile(stamp as *const u32) };
                    [s, w(0x0c), w(0x24), w(0xa0), w(0xa4), w(0xb0), w(0xb4), w(0xb8)]
                };
                let a = read();
                kernel::time::delay::udelay(kernel::time::Delta::from_micros(20));
                let b = read();
                pr_info!("G15 evctl seed state={} seq={} before {:x?} +20us {:x?}\n", index, state_sequence, a, b);
            }
        }
        // Exact 23J220 rotation boundary: clear the selected 0xc0 control and
        // matching four-byte stamp, then restore the per-state fields.
        self._stamps[index].0 .0.store(0, Ordering::Relaxed);
        let stamp_fwva: u64 = self._stamps.weak_item_pointer(index).into();
        self._controls[index] = Default::default();
        self._controls[index].stamp_fwva = U64(stamp_fwva);
        self._controls[index].state_sequence_08 = state_sequence;
        self._controls[index].effective_record_count_10 = self.effective_record_count;
        self._controls[index].sentinel_a8 = U64(u64::MAX);
        // F2 (`g15_evctl_clean`): the CPU view is write-back cached and the
        // firmware reads these uncached, so push the reseeded stamp and
        // control to the point of coherency (clean only: neighbouring states
        // in the same lines are live). Without it the first reuse of a state
        // (job 38) can leave the firmware on stale values.
        if *crate::module_parameters::g15_evctl_clean.value() != 0 {
            let stamp = &self._stamps[index] as *const _ as usize;
            let control = &self._controls[index] as *const _ as usize;
            super::g15_resources::g15_clean_only_to_poc(stamp, 4);
            super::g15_resources::g15_clean_only_to_poc(control, 0xc0);
        }

        // F2 (`g15_evctl_count`): macOS, after filling the control, raises the
        // stamp once per command it queues on this state (read, add 1, write)
        // before the kick; the firmware then counts the control's +0x0c up to
        // it. Each Linux command has its own state, so the count is 1. Pushed
        // to the point of coherency: the stamp has its own line (G15LineStamp).
        if count != 0 {
            core::sync::atomic::fence(Ordering::SeqCst);
            self._stamps[index].0 .0.store(count, Ordering::Release);
            let stamp = &self._stamps[index] as *const _ as usize;
            super::g15_resources::g15_clean_only_to_poc(stamp, 4);
        }

        Ok(())
    }

    fn control_fwva(&self, index: usize) -> Result<u64> {
        if index >= fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            return Err(EINVAL);
        }
        Ok(self._controls.weak_item_pointer(index).into())
    }

    fn stamp_fwva(&self, index: usize) -> Result<u64> {
        if index >= fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            return Err(EINVAL);
        }
        Ok(self._stamps.weak_item_pointer(index).into())
    }

    fn next_index(&self) -> usize {
        (self._selector.current() + 1) % fw::event::G15_EVENT_CONTROL_STATE_COUNT
    }

    fn advance_index(&mut self) -> usize {
        self._selector.advance()
    }
}

/// Persistent channel-command resource in range-5 uncached memory. E114 proves
/// J615's CL channel owns one normal option-3 eGartRange-5 resource of logical
/// size 0x1f400; the profile gives the size for other pipes.
#[derive(Debug)]
#[allow(dead_code)]
pub(super) struct G15PipeCommandResource {
    backing: GpuArray<u8>,
}

#[allow(dead_code)]
impl G15PipeCommandResource {
    fn new(
        range5_uncached_alloc: &mut alloc::DefaultAllocator,
        bytes: usize,
        tag: &[u8; 4],
    ) -> Result<Self> {
        let backing = range5_uncached_alloc.array_empty_tagged::<u8>(bytes, tag)?;
        let base: u64 = backing.weak_pointer().into();
        if backing.len() != bytes || base == 0 || base & 0x3ff != 0 {
            return Err(EIO);
        }
        Ok(Self { backing })
    }

    fn base_fwva(&self) -> Result<u64> {
        let base: u64 = self.backing.weak_pointer().into();
        if base == 0 || base & 0x3ff != 0 {
            return Err(EIO);
        }
        Ok(base)
    }
}

/// One selected SKU slot whose address is known before its bytes are written.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(super) struct G15PipeSkuSlot {
    index: u16,
    fwva: u64,
}

#[allow(dead_code)]
impl G15PipeSkuSlot {
    pub(super) fn index(&self) -> usize {
        self.index as usize
    }

    pub(super) fn fwva(&self) -> u64 {
        self.fwva
    }
}

/// One SKU slot after its stream was written.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(super) struct G15PipeSkuWritten {
    fwva: u64,
    size: u32,
}

#[allow(dead_code)]
impl G15PipeSkuWritten {
    pub(super) fn fwva(&self) -> u64 {
        self.fwva
    }

    pub(super) fn size(&self) -> u32 {
        self.size
    }
}

/// SKU stream slots for one channel: one special-range-8 mapping of
/// `slot_count * slot_stride` bytes rounded up to the 16-KiB page (E103:
/// 0xf0 x 0x300 -> 0x30000 for Compute).
#[allow(dead_code)]
pub(super) struct G15PipeSkuBacking {
    backing: alloc::G15SharedGpuArray<u8>,
    slot_count: usize,
    slot_stride: usize,
}

#[allow(dead_code)]
impl G15PipeSkuBacking {
    fn new(
        dev: &AsahiDevice,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
        slot_count: usize,
        slot_stride: usize,
    ) -> Result<Self> {
        let bytes = slot_count
            .checked_mul(slot_stride)
            .and_then(|bytes| bytes.checked_add(mmu::UAT_PGSZ - 1))
            .ok_or(EOVERFLOW)?
            & !mmu::UAT_PGMSK;
        let mut allocator = alloc::G15SharedBank1Allocator::new_range8(
            dev,
            bank1,
            mmu::UAT_PGSZ,
            true,
            Some(mapping_notifier),
        );
        let backing = allocator.array_empty_shared_data::<u8>(bytes)?;
        let base: u64 = backing.weak_pointer().into();
        if backing.len() != bytes || base & mmu::UAT_PGMSK as u64 != 0 {
            return Err(EIO);
        }
        if backing.as_slice().iter().any(|byte| *byte != 0) {
            return Err(EIO);
        }

        Ok(Self {
            backing,
            slot_count,
            slot_stride,
        })
    }

    /// Resolve one already-retired slot address without writing the backing.
    fn reserve_retired_slot(&self, index: usize) -> Result<G15PipeSkuSlot> {
        if index >= self.slot_count {
            return Err(EINVAL);
        }
        let start = index.checked_mul(self.slot_stride).ok_or(EOVERFLOW)?;
        let end = start.checked_add(self.slot_stride).ok_or(EOVERFLOW)?;
        if end > self.backing.len() {
            return Err(EIO);
        }
        let base: u64 = self.backing.weak_pointer().into();
        let fwva = base.checked_add(start as u64).ok_or(EOVERFLOW)?;
        Ok(G15PipeSkuSlot {
            index: index.try_into().map_err(|_| EOVERFLOW)?,
            fwva,
        })
    }

    /// Copy a finalized stream into a previously reserved slot. The
    /// reservation is re-derived first so an index/FWVA mismatch fails closed,
    /// and the whole slot is cleared before the copy.
    fn write_reserved_slot(
        &mut self,
        reserved: G15PipeSkuSlot,
        stream: &[u8],
    ) -> Result<G15PipeSkuWritten> {
        if stream.is_empty() || stream.len() > self.slot_stride {
            return Err(EINVAL);
        }
        let expected = self.reserve_retired_slot(reserved.index())?;
        if expected.fwva() != reserved.fwva() {
            return Err(EIO);
        }
        let start = reserved
            .index()
            .checked_mul(self.slot_stride)
            .ok_or(EOVERFLOW)?;
        let end = start.checked_add(self.slot_stride).ok_or(EOVERFLOW)?;
        let slot = &mut self.backing.as_mut_slice()[start..end];
        for byte in slot.iter_mut() {
            *byte = 0;
        }
        slot[..stream.len()].copy_from_slice(stream);
        if slot[stream.len()..].iter().any(|byte| *byte != 0) {
            return Err(EIO);
        }
        // F2 experiment (`g15_sku_clean`): push the slot to the point of
        // coherency before the firmware may read it.
        if *crate::module_parameters::g15_sku_clean.value() != 0 {
            super::g15_resources::g15_clean_to_poc(slot.as_ptr() as usize, slot.len());
        }
        Ok(G15PipeSkuWritten {
            fwva: reserved.fwva(),
            size: stream.len().try_into().map_err(|_| EOVERFLOW)?,
        })
    }
}

/// Channel-lifetime resources of one G15 channel, in construction order.
/// Field order is drop order and matches the Compute owner it replaced.
#[allow(dead_code)]
pub(super) struct G15PipeChannelOwners {
    firmware_state_fwva: u64,
    event_control: G15EventControlBacking,
    hwmetrics: G15HWMetricsBacking,
    channel_resources: buffer::G15InitializedFirmwareChannelResources,
    command_resource: Option<G15PipeCommandResource>,
    sku: G15PipeSkuBacking,
    profile: G15PipeProfile,
}

#[allow(dead_code)]
impl G15PipeChannelOwners {
    /// Allocate in the order the Compute channel always has: event control
    /// (range-7 stamps, range-8 controls), HWMetrics (range 7), command
    /// resource (range-5 uncached), SKU slots (range 8).
    ///
    /// Built in place in a box (~900 bytes; the owners travel through
    /// several frames of the submit path) that is allocated first. A
    /// failure drops what was allocated in reverse order, as locals would.
    fn new(
        dev: &AsahiDevice,
        profile: &G15PipeProfile,
        firmware_state_fwva: u64,
        channel_resources: buffer::G15InitializedFirmwareChannelResources,
        range5_uncached_alloc: &mut alloc::DefaultAllocator,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    ) -> Result<KBox<Self>> {
        KBox::try_init(
            try_init!(Self {
                _: {
                    crate::debug::g15_stage(format_args!(
                        "owners {:?}: event control next (records {:#x})",
                        profile.pipe, profile.evctl_effective_record_count
                    ))?;
                },
                event_control: G15EventControlBacking::new(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                    profile.evctl_effective_record_count,
                )?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "owners {:?}: event control built; HWMetrics (range 7) next",
                        profile.pipe
                    ))?;
                },
                hwmetrics: G15HWMetricsBacking::new(
                    dev,
                    bank1.clone(),
                    mapping_notifier.clone(),
                )?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "owners {:?}: HWMetrics at {:#x}; command resource next",
                        profile.pipe,
                        hwmetrics._page.gpu_va().get()
                    ))?;
                },
                command_resource: match profile.command_resource {
                    Some((bytes, tag)) => Some(G15PipeCommandResource::new(
                        range5_uncached_alloc,
                        bytes,
                        &tag,
                    )?),
                    None => None,
                },
                _: {
                    crate::debug::g15_stage(format_args!(
                        "owners {:?}: command resource {:?} at {:#x}; SKU ({} x {:#x}, range 8) next",
                        profile.pipe,
                        profile.command_resource.map(|(bytes, _)| bytes),
                        match command_resource.as_ref() {
                            Some(c) => c.base_fwva()?,
                            None => 0,
                        },
                        profile.sku_slot_count,
                        profile.sku_slot_stride
                    ))?;
                },
                sku: G15PipeSkuBacking::new(
                    dev,
                    bank1,
                    mapping_notifier,
                    profile.sku_slot_count,
                    profile.sku_slot_stride,
                )?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "owners {:?}: SKU backing at {:#x}+{:#x}",
                        profile.pipe,
                        sku.backing.gpu_va().get(),
                        sku.backing.len()
                    ))?;
                },
                firmware_state_fwva,
                channel_resources,
                profile: *profile,
            }),
            GFP_KERNEL,
        )
    }

    pub(super) fn profile(&self) -> &G15PipeProfile {
        &self.profile
    }

    pub(super) fn firmware_state_fwva(&self) -> u64 {
        self.firmware_state_fwva
    }

    pub(super) fn command_resource_fwva(&self) -> Result<u64> {
        self.command_resource.as_ref().ok_or(ENODEV)?.base_fwva()
    }

    /// First half of phase 1, after both retirement guards are bound: check
    /// the channel state, seed the selected event-control state and reserve
    /// (but do not write) the SKU slot. Returns
    /// `(channel_state_fwva, event_control_fwva, sku)`.
    pub(super) fn select_event_and_sku(
        &mut self,
        event_index: usize,
        state_sequence: u32,
        sku_index: usize,
        count: u32,
    ) -> Result<(u64, u64, G15PipeSkuSlot)> {
        let channel_state_fwva = self.channel_resources.channel_state_fwva();
        if channel_state_fwva == 0 {
            return Err(EIO);
        }

        self.event_control
            .seed_selected_after_event_finish(event_index, state_sequence, count)?;
        let event_control_fwva = self.event_control.control_fwva(event_index)?;
        let sku = self.sku.reserve_retired_slot(sku_index)?;
        if event_control_fwva == 0 || sku.fwva() == 0 {
            return Err(EIO);
        }
        Ok((channel_state_fwva, event_control_fwva, sku))
    }

    /// Second half of phase 1: take a UMA reference (activating the FList
    /// epoch, or leaving it to the publication: `epoch`) and reserve the
    /// HWMetrics record. Releases the UMA reference on every error. Returns
    /// `(page_pool_state_fwva, hwmetrics_fwva, hardware_buffer_id)`.
    /// `container_slot` is the client-container slot of `uma_pool`, not the
    /// pool-state priority (`buffer::G15_J615_UMA_POOL_STATE_PRIORITY`).
    pub(super) fn lease_uma_and_hwmetrics(
        &mut self,
        uma_pool: &mut buffer::G15SharedComputeUmaPoolOwner,
        container_slot: u32,
        epoch: buffer::G15UmaEpochTiming,
    ) -> Result<(u64, u64, u32)> {
        crate::debug::g15_stage(format_args!(
            "lease {:?}: UMA reference (slot {}, first-epoch population) next",
            self.profile.pipe, container_slot
        ))?;
        let lease = uma_pool.prepare_native_write1337_reference(container_slot, epoch)?;
        if let Err(err) = crate::debug::g15_stage(format_args!(
            "lease {:?}: UMA reference taken (HW ID {}); pool state populated",
            self.profile.pipe, lease.hardware_buffer_id
        )) {
            let _ = uma_pool.complete_reference(lease.hardware_buffer_id);
            return Err(err);
        }
        let page_pool_state_fwva = match uma_pool.initialized_page_pool_state_fwva() {
            Ok(fwva) => fwva,
            Err(err) => {
                let _ = uma_pool.complete_reference(lease.hardware_buffer_id);
                return Err(err);
            }
        };
        let hwmetrics_fwva = match self.hwmetrics.take_record_fwva() {
            Ok(fwva) => fwva,
            Err(err) => {
                let _ = uma_pool.complete_reference(lease.hardware_buffer_id);
                return Err(err);
            }
        };
        if page_pool_state_fwva == 0 || hwmetrics_fwva == 0 {
            let _ = uma_pool.complete_reference(lease.hardware_buffer_id);
            return Err(EIO);
        }
        Ok((page_pool_state_fwva, hwmetrics_fwva, lease.hardware_buffer_id))
    }

    /// Phase-1 HWMetrics reservation for a channel without a UMA lease.
    fn take_hwmetrics_fwva(&mut self) -> Result<u64> {
        let fwva = self.hwmetrics.take_record_fwva()?;
        if fwva == 0 {
            return Err(EIO);
        }
        Ok(fwva)
    }

    fn evctl_stamp_fwva(&self, event_index: usize) -> Result<u64> {
        self.event_control.stamp_fwva(event_index)
    }

    /// Phase 2: write a serialized stream into the reserved slot.
    pub(super) fn write_sku(
        &mut self,
        reserved: G15PipeSkuSlot,
        stream: &[u8],
    ) -> Result<G15PipeSkuWritten> {
        self.sku.write_reserved_slot(reserved, stream)
    }
}

/// Host-only reuse guards for the 36 exact G15 command-buffer states.
///
/// E095 proves Apple finishes the selected host event before resetting the
/// corresponding GPU-visible stamp/control state. Linux does not need to copy
/// that IOGPUEvent layout: retaining the submission fence expresses the same
/// lifetime. Reuse is fail-closed while any command covered by the fence is
/// still pending.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15EventControlRetirementGuards {
    slots: KVec<Option<UserFence<super::JobFence::ver>>>,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15EventControlRetirementGuards::ver {
    fn new() -> Result<Self> {
        let mut slots = KVec::with_capacity(
            fw::event::G15_EVENT_CONTROL_STATE_COUNT,
            GFP_KERNEL,
        )?;
        for _ in 0..fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            slots.push(None, GFP_KERNEL)?;
        }
        Ok(Self { slots })
    }

    /// Bind a selected state only after the submission has acquired at least
    /// one command reference. This prevents a not-yet-armed fence from being
    /// mistaken for an already-retired slot.
    fn bind_inflight(
        &mut self,
        index: usize,
        fence: &UserFence<super::JobFence::ver>,
    ) -> Result {
        if index >= fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            return Err(EINVAL);
        }
        if self.slots[index].is_some() {
            return Err(EBUSY);
        }
        if fence.pending.load(Ordering::Acquire) == 0 {
            return Err(EINVAL);
        }
        self.slots[index] = Some(fence.clone());
        Ok(())
    }

    /// Nonblocking Linux equivalent of the E095 reuse barrier. A caller may
    /// clear/reseed the GPU-visible state only after this returns true.
    fn try_finish(&mut self, index: usize) -> Result<bool> {
        if index >= fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            return Err(EINVAL);
        }
        let done = match self.slots[index].as_ref() {
            Some(fence) => fence.pending.load(Ordering::Acquire) == 0,
            None => true,
        };
        if done {
            self.slots[index] = None;
        }
        Ok(done)
    }

    fn rollback_bound(&mut self, index: usize) {
        if index < fw::event::G15_EVENT_CONTROL_STATE_COUNT {
            self.slots[index] = None;
        }
    }
}

/// Conservative Linux retirement guards for one channel's SKU slots. E105
/// proves Apple scans from the next slot, tests the per-slot host event, and
/// copies the new command event into the selected guard before writing the
/// slot. A whole-submission JobFence is stronger than Apple's per-command
/// event but cannot permit premature slot overwrite.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15SkuRetirementGuards {
    slots: KVec<Option<UserFence<super::JobFence::ver>>>,
    current: u32,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15SkuRetirementGuards::ver {
    fn new(slot_count: usize) -> Result<Self> {
        let mut slots = KVec::with_capacity(slot_count, GFP_KERNEL)?;
        for _ in 0..slot_count {
            slots.push(None, GFP_KERNEL)?;
        }
        Ok(Self {
            slots,
            // Exact encoder initialization uses -1 so the first candidate is 0.
            current: u32::MAX,
        })
    }

    /// Exact selection order with a conservative Linux completion predicate:
    /// `(current + 1) % count`, then scan at most `count` candidates. The
    /// selected slot is bound to the new fence before being returned.
    fn select_and_bind(&mut self, fence: &UserFence<super::JobFence::ver>) -> Result<usize> {
        if fence.pending.load(Ordering::Acquire) == 0 {
            return Err(EINVAL);
        }

        let count = self.slots.len() as u32;
        let mut candidate = self.current.wrapping_add(1) % count;
        for _ in 0..self.slots.len() {
            let index = candidate as usize;
            let reusable = match self.slots[index].as_ref() {
                Some(prior) => prior.pending.load(Ordering::Acquire) == 0,
                None => true,
            };
            if reusable {
                self.slots[index] = Some(fence.clone());
                self.current = candidate;
                return Ok(index);
            }
            candidate = (candidate + 1) % count;
        }
        Err(ENOSPC)
    }

    /// Host-only analogue of AGXSKUEncoder::scrubEvents(): discard completed
    /// retirement guards without changing the next-slot rotation point.
    fn scrub_completed(&mut self) {
        for slot in self.slots.iter_mut() {
            let complete = slot
                .as_ref()
                .map(|fence| fence.pending.load(Ordering::Acquire) == 0)
                .unwrap_or(false);
            if complete {
                *slot = None;
            }
        }
    }

    fn rollback_bound(&mut self, index: usize) {
        if index < self.slots.len() {
            self.slots[index] = None;
        }
    }
}

/// Event-control and SKU retirement guards for one channel.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15PipeGuards {
    event: G15EventControlRetirementGuards::ver,
    sku: G15SkuRetirementGuards::ver,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15PipeGuards::ver {
    fn new(profile: &G15PipeProfile) -> Result<Self> {
        Ok(Self {
            event: G15EventControlRetirementGuards::ver::new()?,
            sku: G15SkuRetirementGuards::ver::new(profile.sku_slot_count)?,
        })
    }

    /// Acquire the command fence reference first, then bind the next
    /// event-control state and a retired SKU slot to it. Apple selects exactly
    /// the next command-buffer state and waits for it to finish; it does not
    /// skip a busy event-control slot. Every error drops the arm after
    /// rolling back what was bound. Returns `(arm, event_index, sku_index)`.
    pub(super) fn bind_phase1(
        &mut self,
        owners: &mut G15PipeChannelOwners,
        fence: &UserFence<super::JobFence::ver>,
    ) -> Result<(super::G15CommandFenceArm::ver, usize, usize)> {
        let arm = super::G15CommandFenceArm::ver::new(fence);

        let event_index = owners.event_control.next_index();
        if !self.event.try_finish(event_index)? {
            return Err(EBUSY);
        }
        if owners.event_control.advance_index() != event_index {
            return Err(EIO);
        }
        self.event.bind_inflight(event_index, arm.fence())?;

        let sku_index = match self.sku.select_and_bind(arm.fence()) {
            Ok(index) => index,
            Err(err) => {
                self.event.rollback_bound(event_index);
                return Err(err);
            }
        };

        Ok((arm, event_index, sku_index))
    }

    /// Release both bindings of a command that never reached firmware.
    pub(super) fn rollback(&mut self, event_index: usize, sku_index: usize) {
        self.event.rollback_bound(event_index);
        self.sku.rollback_bound(sku_index);
    }

    pub(super) fn scrub_completed(&mut self) {
        self.sku.scrub_completed();
    }
}

/// One assembled channel before it is wrapped as a Compute or render channel.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15PipeChannelParts {
    pub(super) owners: KBox<G15PipeChannelOwners>,
    pub(super) guards: G15PipeGuards::ver,
    pub(super) fw_channel_resources: buffer::G15FirmwareChannelResourceLeases,
    pub(super) pool: Option<buffer::G15ClientUmaComputeChannelRef>,
}

#[versions(AGX)]
#[allow(dead_code)]
impl super::QueueInner::ver {
    /// Assemble one channel for `profile`, in the Compute channel's order:
    /// UMA pool selection, global channel-resource selection, channel-state
    /// initialization, channel owners, retirement guards.
    ///
    /// `render_uma_backing` is the VM's render UMA pool heap; required for
    /// a `RenderPool` profile, `None` otherwise.
    pub(super) fn g15_assemble_pipe_channel(
        &self,
        gpu: &gpu::GpuManager::ver,
        profile: &G15PipeProfile,
        render_uma_backing: Option<&Arc<Mutex<alloc::DefaultAllocator>>>,
    ) -> Result<G15PipeChannelParts::ver> {
        #[ver(G != G15)]
        {
            let _ = (gpu, profile, render_uma_backing);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            profile.validate()?;
            let container = self._g15_uma_shared_pools.as_ref().ok_or(EINVAL)?;
            let range5_cached = self._g15_range5_cached.as_ref().ok_or(EINVAL)?;
            // Row 8: the compute pool's backing comes from the VM's own
            // compute pool heap, clear of the render fixed sections.
            let compute_pool_heap = self
                .g15_render_windows
                .as_ref()
                .and_then(|w| w.lock().compute_pool_heap());
            let compute_lists_heap = self
                .g15_render_windows
                .as_ref()
                .and_then(|w| w.lock().compute_lists_heap());
            let compute_lists = match compute_lists_heap.as_ref() {
                Some(h) => h,
                None => range5_cached,
            };
            let range5_backing = match compute_pool_heap.as_ref() {
                Some(h) => h,
                None => self._g15_range5_prime_ppl308.as_ref().ok_or(EINVAL)?,
            };
            let range5_uncached = self._g15_range5_uncached.as_ref().ok_or(EINVAL)?;
            let bank1 = self._g15_shared_bank1.as_ref().ok_or(EINVAL)?.clone();
            let mapping_notifier = self
                ._g15_mapping_notifier
                .as_ref()
                .ok_or(EINVAL)?
                .clone();
            crate::debug::g15_stage(format_args!(
                "assemble {:?}: profile validated, arenas resolved; UMA pool select/create next",
                profile.pipe
            ))?;

            // Pool selection/replacement is one client-container transaction.
            // A reused pool consumes no new identity; a replacement consumes the
            // next device-global identity before FList construction, as Apple.
            let pool = match profile.uma {
                G15PipeUmaSource::SharedComputePool => Some(gpu.g15_select_or_create_compute_pool(
                    container,
                    compute_lists,
                    range5_backing,
                    bank1.clone(),
                    mapping_notifier.clone(),
                )?),
                G15PipeUmaSource::None => None,
                G15PipeUmaSource::RenderPool { .. } => Some(gpu.g15_select_or_create_render_pool(
                    container,
                    profile.uma_priority_class,
                    profile.uma.render_population().ok_or(EINVAL)?,
                    range5_cached,
                    render_uma_backing.ok_or(EINVAL)?,
                    bank1.clone(),
                    mapping_notifier.clone(),
                )?),
            };
            crate::debug::g15_stage(format_args!(
                "assemble {:?}: UMA pool selected/created ({})",
                profile.pipe,
                pool.is_some()
            ))?;

            // Exact AGXChannel::init() releases the shared-container selection
            // lock before continuing with channel-local resources. `pool` now
            // owns the modeled direct/active reference while this allocation
            // proceeds independently. E153 acquires and initializes the three
            // real accelerator-global selected resources here, at channel
            // lifetime, using the already-initialized Queue timestamp/scheduler
            // leases. Any later failure drops all three selections.
            let fw_channel_resources = gpu.g15_select_channel_resources()?;
            crate::debug::g15_stage(format_args!(
                "assemble {:?}: fw channel resources selected",
                profile.pipe
            ))?;
            let queue_resources = self._g15_fw_queue_resources.as_ref().ok_or(EIO)?;
            let initialized_channel_resources = match profile.channel {
                // E154: QueueInfo +0x50 is the owning process identity and the
                // normal non-foreground updatePriority() branch selects
                // effective type 2, for which chooseCLWorkQueue() supplies
                // literal QoS 2. Linux has no IOGPU foreground entitlement
                // model, so this stays fail-closed to that profile.
                // R36 controlled replay: the successful early-native capture
                // publishes process identity 0x120 in the selected QueueInfo.
                G15PipeChannelInit::J615Cl => fw_channel_resources.initialize_j615_cl(
                    queue_resources,
                    0x120,
                    fw::workqueue::G15_J615_NONFOREGROUND_EFFECTIVE_PRIORITY,
                    fw::workqueue::G15_J615_NONFOREGROUND_CL_QOS_ARGUMENT,
                    self.g15_transport_priority,
                )?,
                G15PipeChannelInit::Explicit(image) => {
                    crate::debug::g15_stage(format_args!(
                        "assemble {:?}: channel image pid {} +0xac {} ring {} prio {:x?}",
                        profile.pipe,
                        self._g15_owner_pid,
                        image.byte_ac,
                        image.ring_size_50,
                        image.priority
                    ))?;
                    // Channel-state +0x50 is the owning process identity
                    // (Apple: IOGPUDevice +0x60, proc_pid). The profile's
                    // value is the native client's pid (282 in
                    // capture-triangle-1), evidence only; Linux derives it
                    // from this client, captured at DRM file open.
                    let mut image = image;
                    image.owner_pid_50 = self._g15_owner_pid;
                    fw_channel_resources.initialize_j615_pipe(queue_resources, &image)?
                }
            };
            crate::debug::g15_stage(format_args!(
                "assemble {:?}: channel resources initialized",
                profile.pipe
            ))?;
            let firmware_state_fwva: u64 = match profile.firmware_state {
                G15FirmwareStateSlice::Vertex => {
                    gpu.initdata.runtime_pointers.g15_stats_vtx.weak_pointer().into()
                }
                G15FirmwareStateSlice::Fragment => {
                    gpu.initdata.runtime_pointers.g15_stats_frag.weak_pointer().into()
                }
                G15FirmwareStateSlice::Compute => {
                    gpu.initdata.runtime_pointers.g15_stats_comp.weak_pointer().into()
                }
            };
            let owners = {
                let mut range5_uncached = range5_uncached.lock();
                G15PipeChannelOwners::new(
                    &self.dev,
                    profile,
                    firmware_state_fwva,
                    initialized_channel_resources,
                    &mut range5_uncached,
                    bank1,
                    mapping_notifier,
                )?
            };
            crate::debug::g15_stage(format_args!("assemble {:?}: owners built", profile.pipe))?;
            let guards = G15PipeGuards::ver::new(profile)?;
            crate::debug::g15_stage(format_args!("assemble {:?}: guards built", profile.pipe))?;

            Ok(G15PipeChannelParts::ver {
                owners,
                guards,
                fw_channel_resources,
                pool,
            })
        }
    }
}

/// UMA command fields for one TA/3D command.
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub(crate) struct G15UmaSnapshot {
    /// FList Page-Pool State FWVA, or 0 when the channel has no UMA lease.
    pub(crate) page_pool_state_fwva: u64,
    pub(crate) prepared: bool,
    pub(crate) min_pool_size: u64,
    pub(crate) ideal_pool_size: u64,
}

/// Addresses and indices a TA/3D command builder takes from its channel for
/// one command. The WorkQueue-owned values (fw stamp, stamp value and slot,
/// event sequence) are not here; they come from the vtx/frag WorkQueue job.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct G15RenderLeases {
    pub(crate) pipe: PipeType,
    /// Selected event-control block, and its index in the 36-state ring.
    pub(crate) evctl_fwva: u64,
    pub(crate) evctl_slot: u32,
    /// Range-7 stamp paired with the selected event-control block.
    pub(crate) evctl_stamp_fwva: u64,
    /// JobMeta `evctl_index` (AGXChannel +0x38), from the profile.
    pub(crate) evctl_index: u32,
    /// Event-control +0x08 sequence for this command.
    pub(crate) state_sequence: u32,
    pub(crate) sku_slot_fwva: u64,
    pub(crate) sku_slot_bytes: usize,
    pub(crate) channel_state_fwva: u64,
    pub(crate) firmware_state_fwva: u64,
    /// Channel-command resource base, or 0 when the channel has none.
    pub(crate) command_region_fwva: u64,
    pub(crate) uma: G15UmaSnapshot,
    pub(crate) hwmetrics_fwva: u64,
}

/// One command's leases with the fence reference that keeps them in flight.
/// Hand it back to `abort` (never published) or `complete` (published).
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15ArmedRenderLeases {
    arm: super::G15CommandFenceArm::ver,
    leases: G15RenderLeases,
    event_index: usize,
    sku: G15PipeSkuSlot,
    hardware_buffer_id: Option<u32>,
    sku_size: Option<u32>,
    /// W8f: `(previous, written)` once `publish_uma_epoch` wrote this
    /// command's coherency epoch; `abort` restores `previous`.
    uma_epoch: Option<(u64, u64)>,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15ArmedRenderLeases::ver {
    pub(super) fn leases(&self) -> &G15RenderLeases {
        &self.leases
    }

    /// SKU stream size once `write_sku` succeeded.
    pub(super) fn sku_size(&self) -> Option<u32> {
        self.sku_size
    }
}

/// UMA side of a render channel.
#[allow(dead_code)]
enum G15RenderUma {
    /// No lease. The container is kept only for the shared state sequence.
    None(Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>),
    Shared(G15RenderPoolRef),
}

/// A render channel's pool reference. Dropping the last reference to a
/// pool retires it; before the retired pool's memory goes, the pool's UMA
/// descriptor-table entry (written by `publish_uma_descriptor`) is zeroed.
///
/// This follows the PB descriptor rule: a channel only drops once its
/// commands retired and its queue was torn down with certain firmware
/// state; with uncertain state the queue forgets the channels, so the pool
/// and its entry stay. A failed clear keeps the pool (leaked) as well.
struct G15RenderPoolRef {
    pool: core::mem::ManuallyDrop<buffer::G15ClientUmaComputeChannelRef>,
    dev: AsahiDevRef,
    /// Writes a zero UMA descriptor-table record for an ID
    /// (`GpuManager::g15_set_uma_descriptor`).
    clear: fn(&AsahiDevRef, u32) -> Result,
}

impl core::ops::Deref for G15RenderPoolRef {
    type Target = buffer::G15ClientUmaComputeChannelRef;

    fn deref(&self) -> &Self::Target {
        &self.pool
    }
}

impl Drop for G15RenderPoolRef {
    fn drop(&mut self) {
        // SAFETY: `pool` is taken exactly once, here, and never used again.
        let pool = unsafe { core::mem::ManuallyDrop::take(&mut self.pool) };
        let Some(mut retired) = pool.release() else {
            return;
        };
        let (dev, clear) = (&self.dev, self.clear);
        match retired.clear_uma_descriptor(|id| clear(dev, id)) {
            // Row 15: after overlapped renders the GPU writes the pool's
            // last returned pages back into its page list only when the
            // next pool runs; keep the pool mapped until the reap (macOS
            // also frees a dead client's memory 1-3 s late).
            Ok(_) => super::g15_render_job::g15_defer_retired_uma_pool(dev, retired),
            Err(err) => {
                pr_err!(
                    "G15 render UMA pool {}: descriptor clear failed: {:?}; retaining the pool\n",
                    retired.pool_id(),
                    err
                );
                core::mem::forget(retired);
            }
        }
    }
}

/// One lazily assembled TA (Vertex) or 3D (Fragment) G15 channel.
///
/// Built by `ensure` from a [`G15PipeProfile`]; owns the same resource set as
/// the Compute channel and implements the same selected-channel transport.
/// There is no submission caller yet.
#[versions(AGX)]
#[allow(dead_code)]
pub(crate) struct G15RenderChannel {
    // Channel-local resources and guards drop before the UMA reference, as in
    // the Compute channel.
    owners: KBox<G15PipeChannelOwners>,
    guards: G15PipeGuards::ver,
    fw_channel_resources: buffer::G15FirmwareChannelResourceLeases,
    scheduler_publication: Arc<super::G15SchedulerPublication>,
    commands_submitted: bool,
    /// Whether this channel's first submission started the queue's
    /// scheduler publication.
    owns_scheduler_publication: bool,
    uma: G15RenderUma,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15RenderChannel::ver {
    /// Empty per-subqueue lifetime slot, filled by `ensure`.
    pub(super) fn new_slot() -> Result<Arc<Mutex<Option<Self>>>> {
        Arc::pin_init(
            new_mutex!(None, "g15_render_channel_lifetime"),
            GFP_KERNEL,
        )
    }

    /// Return the channel slot for `profile.pipe` (Vertex or Fragment),
    /// assembling the channel on first use. The slot lock is held across
    /// assembly, so concurrent first uses cannot select resources twice. A
    /// later call with a different profile fails with EBUSY.
    pub(super) fn ensure(
        queue: &super::Queue::ver,
        gpu: &gpu::GpuManager::ver,
        profile: &G15PipeProfile,
    ) -> Result<Arc<Mutex<Option<Self>>>> {
        #[ver(G != G15)]
        {
            let _ = (queue, gpu, profile);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            profile.validate()?;
            let subqueue = match profile.pipe {
                PipeType::Vertex => queue.q_vtx.as_ref(),
                PipeType::Fragment => queue.q_frag.as_ref(),
                PipeType::Compute => return Err(EINVAL),
            }
            .ok_or(EINVAL)?;
            let slot = subqueue._g15_render_channel.as_ref().ok_or(EINVAL)?.clone();
            {
                let mut channel = slot.lock();
                if let Some(existing) = channel.as_ref() {
                    if existing.owners.profile() != profile {
                        return Err(EBUSY);
                    }
                }
                if channel.is_none() {
                    crate::debug::g15_stage(format_args!(
                        "ensure {:?}: slot empty, assembling (uma {:?} class {})",
                        profile.pipe, profile.uma, profile.uma_priority_class
                    ))?;
                    let render_uma_backing = match profile.uma {
                        G15PipeUmaSource::RenderPool { .. } => Some(
                            queue
                                .inner
                                .g15_render_windows
                                .as_ref()
                                .ok_or(EINVAL)?
                                .lock()
                                .render_uma_heap(&queue.dev, &queue.vm)?,
                        ),
                        _ => None,
                    };
                    crate::debug::g15_stage(format_args!(
                        "ensure {:?}: render UMA backing heap ready ({})",
                        profile.pipe,
                        render_uma_backing.is_some()
                    ))?;
                    let parts = queue.inner.g15_assemble_pipe_channel(
                        gpu,
                        profile,
                        render_uma_backing.as_ref(),
                    )?;
                    let uma = match parts.pool {
                        Some(pool) => G15RenderUma::Shared(G15RenderPoolRef {
                            pool: core::mem::ManuallyDrop::new(pool),
                            dev: queue.dev.clone(),
                            clear: Self::clear_uma_descriptor,
                        }),
                        None => G15RenderUma::None(
                            queue
                                .inner
                                ._g15_uma_shared_pools
                                .as_ref()
                                .ok_or(EINVAL)?
                                .clone(),
                        ),
                    };
                    *channel = Some(Self {
                        owners: parts.owners,
                        guards: parts.guards,
                        fw_channel_resources: parts.fw_channel_resources,
                        scheduler_publication: queue.inner._g15_scheduler_publication.clone(),
                        commands_submitted: false,
                        owns_scheduler_publication: false,
                        uma,
                    });
                    crate::debug::g15_stage(format_args!(
                        "ensure {:?}: channel stored in slot",
                        profile.pipe
                    ))?;
                }
            }
            Ok(slot)
        }
    }

    pub(super) fn pipe(&self) -> PipeType {
        self.owners.profile().pipe
    }

    /// Zero UMA descriptor-table record `id` ([`G15RenderPoolRef`]).
    fn clear_uma_descriptor(dev: &AsahiDevRef, id: u32) -> Result {
        // `g15_pb_bind` bit2: macOS leaves the record for the next owner.
        if *crate::module_parameters::g15_pb_bind.value() & 4 != 0 {
            return Ok(());
        }
        (**dev)
            .gpu
            .as_any()
            .downcast_ref::<gpu::GpuManager::ver>()
            .ok_or(EIO)?
            .g15_set_uma_descriptor(id, Default::default())
    }

    /// Write this channel's render UMA pool descriptor-table entry if the
    /// pool still needs it (`G15FListResourceOwner::pending_uma_descriptor`).
    /// Call at the pass's first firmware-visible write, while the pass's
    /// leases hold a pool reference. No-op for other UMA sources and once
    /// written; the TA and 3D channels of a queue share the pool, so the
    /// second call does nothing.
    pub(super) fn publish_uma_descriptor(&self, gpu: &gpu::GpuManager::ver) -> Result {
        let G15RenderUma::Shared(pool) = &self.uma else {
            return Ok(());
        };
        if self.owners.profile().uma.render_population().is_none() {
            return Ok(());
        }
        pool.with_pool(|uma_pool| {
            if let Some((id, descriptor)) = uma_pool.pending_uma_descriptor()? {
                crate::debug::g15_stage(format_args!(
                    "uma descriptor: HW ID {} record {:x?} write next",
                    id, descriptor
                ))?;
                gpu.g15_set_uma_descriptor(id, descriptor)?;
                crate::debug::g15_stage(format_args!("uma descriptor: HW ID {} written", id))?;
                uma_pool.mark_uma_descriptor_written(id);
            }
            Ok(())
        })
    }

    /// Phase 1 for one command: take the next state sequence, bind the next
    /// event-control state and a retired SKU slot to `fence`, seed the state,
    /// reserve the SKU slot, take the UMA reference (if any) and a HWMetrics
    /// record. Same order as the Compute channel.
    pub(super) fn lease(
        &mut self,
        fence: &UserFence<super::JobFence::ver>,
    ) -> Result<G15ArmedRenderLeases::ver> {
        let profile = *self.owners.profile();
        let owners = &mut self.owners;
        let guards = &mut self.guards;
        match &self.uma {
            G15RenderUma::Shared(pool) => {
                let state_sequence = pool.next_stock_empty_state_sequence()?;
                pool.with_pool(|uma_pool| {
                    let (arm, event_index, sku_index) = guards.bind_phase1(owners, fence)?;
                    let leased = Self::lease_bound(
                        owners,
                        Some(uma_pool),
                        &profile,
                        event_index,
                        state_sequence,
                        sku_index,
                    );
                    match leased {
                        Ok((leases, sku, hardware_buffer_id)) => Ok(G15ArmedRenderLeases::ver {
                            arm,
                            leases,
                            event_index,
                            sku,
                            hardware_buffer_id,
                            sku_size: None,
                            uma_epoch: None,
                        }),
                        Err(err) => {
                            guards.rollback(event_index, sku_index);
                            Err(err)
                        }
                    }
                })
            }
            G15RenderUma::None(container) => {
                let state_sequence =
                    buffer::G15ClientUmaPoolContainerState::next_command_buffer_state_sequence(
                        container,
                    );
                let (arm, event_index, sku_index) = guards.bind_phase1(owners, fence)?;
                match Self::lease_bound(
                    owners,
                    None,
                    &profile,
                    event_index,
                    state_sequence,
                    sku_index,
                ) {
                    Ok((leases, sku, hardware_buffer_id)) => Ok(G15ArmedRenderLeases::ver {
                        arm,
                        leases,
                        event_index,
                        sku,
                        hardware_buffer_id,
                        sku_size: None,
                        uma_epoch: None,
                    }),
                    Err(err) => {
                        guards.rollback(event_index, sku_index);
                        Err(err)
                    }
                }
            }
        }
    }

    fn lease_bound(
        owners: &mut G15PipeChannelOwners,
        uma_pool: Option<&mut buffer::G15SharedComputeUmaPoolOwner>,
        profile: &G15PipeProfile,
        event_index: usize,
        state_sequence: u32,
        sku_index: usize,
    ) -> Result<(G15RenderLeases, G15PipeSkuSlot, Option<u32>)> {
        let (channel_state_fwva, evctl_fwva, sku) =
            owners.select_event_and_sku(
                event_index,
                state_sequence,
                sku_index,
                // F2 (`g15_evctl_count` bit 1): the pair's TA +0x14 and 3D
                // +0x20 both name the 3D lease's state (see the render job),
                // so it counts two commands, as macOS raises its shared state
                // to 2; the TA lease's state is used by no command.
                match profile.pipe {
                    crate::fw::channels::PipeType::Fragment
                        if *crate::module_parameters::g15_evctl_count.value() & 2 != 0 =>
                    {
                        2
                    }
                    _ => 0,
                },
            )?;
        // Read everything that can fail before the UMA reference is taken, so
        // no error below this point has a reference to release.
        let evctl_stamp_fwva = owners.evctl_stamp_fwva(event_index)?;
        let command_region_fwva = match profile.command_resource {
            Some(_) => owners.command_resource_fwva()?,
            None => 0,
        };
        let (uma, hwmetrics_fwva, hardware_buffer_id) = match uma_pool {
            Some(uma_pool) => {
                let (page_pool_state_fwva, hwmetrics_fwva, id) =
                    // W8f: the coherency epoch is written at publication
                    // (`publish_uma_epoch`), not here: the pair's two
                    // references are both taken before either publishes.
                    owners.lease_uma_and_hwmetrics(
                        uma_pool,
                        profile.uma_priority_class,
                        buffer::G15UmaEpochTiming::AtPublication,
                    )?;
                (
                    G15UmaSnapshot {
                        page_pool_state_fwva,
                        prepared: true,
                        min_pool_size: profile.uma_pool_sizes.0,
                        ideal_pool_size: profile.uma_pool_sizes.1,
                    },
                    hwmetrics_fwva,
                    Some(id),
                )
            }
            None => (G15UmaSnapshot::default(), owners.take_hwmetrics_fwva()?, None),
        };
        Ok((
            G15RenderLeases {
                pipe: profile.pipe,
                evctl_fwva,
                evctl_slot: event_index as u32,
                evctl_stamp_fwva,
                evctl_index: profile.evctl_index,
                state_sequence,
                sku_slot_fwva: sku.fwva(),
                sku_slot_bytes: profile.sku_slot_stride,
                channel_state_fwva,
                firmware_state_fwva: owners.firmware_state_fwva(),
                command_region_fwva,
                uma,
                hwmetrics_fwva,
            },
            sku,
            hardware_buffer_id,
        ))
    }

    /// Phase 2: write the serialized SKU stream (which embeds the command
    /// FWVA) into the slot reserved in phase 1.
    pub(super) fn write_sku(
        &mut self,
        armed: &mut G15ArmedRenderLeases::ver,
        stream: &[u8],
    ) -> Result<u32> {
        if armed.sku_size.is_some() {
            return Err(EBUSY);
        }
        let written = self.owners.write_sku(armed.sku, stream)?;
        if written.fwva() != armed.leases.sku_slot_fwva {
            return Err(EIO);
        }
        armed.sku_size = Some(written.size());
        Ok(written.size())
    }

    fn release_uma(&self, hardware_buffer_id: Option<u32>) -> Result<bool> {
        match (&self.uma, hardware_buffer_id) {
            (G15RenderUma::Shared(pool), Some(id)) => {
                pool.with_pool(|uma_pool| uma_pool.complete_reference(id))
            }
            (_, None) => Ok(false),
            (G15RenderUma::None(_), Some(_)) => Err(EIO),
        }
    }

    /// W8f: write the UMA coherency epoch for `armed`'s command. Call
    /// immediately before that command's publication, in publication order;
    /// the TA and 3D channels share the pool, so the pair writes 1 then 2
    /// from a zero mirror, as native does. Returns the value written, or
    /// `None` for a command without a UMA reference.
    pub(super) fn publish_uma_epoch(
        &mut self,
        armed: &mut G15ArmedRenderLeases::ver,
    ) -> Result<Option<u64>> {
        let Some(_) = armed.hardware_buffer_id else {
            return Ok(None);
        };
        if armed.uma_epoch.is_some() {
            return Err(EBUSY);
        }
        let G15RenderUma::Shared(pool) = &self.uma else {
            return Err(EIO);
        };
        let (previous, written) = pool.with_pool(|uma_pool| uma_pool.publish_coherency_epoch())?;
        armed.uma_epoch = Some((previous, written));
        Ok(Some(written))
    }

    /// Release a command that never reached firmware: undo its UMA epoch
    /// write (if any), unbind both rotating slots, release the UMA
    /// reference, then drop the fence reference.
    pub(super) fn abort(&mut self, armed: G15ArmedRenderLeases::ver) -> Result<bool> {
        let G15ArmedRenderLeases::ver {
            arm,
            event_index,
            sku,
            hardware_buffer_id,
            uma_epoch,
            ..
        } = armed;
        // Row 15: with renders in flight another pass may already hold the
        // written value; a skipped value is harmless (the next publication
        // writes max(mirror, current) + 1), a value going back is not.
        let uma_epoch = uma_epoch.filter(|_| !super::g15_overlap_enabled());
        if let (Some((previous, written)), G15RenderUma::Shared(pool)) = (uma_epoch, &self.uma) {
            if let Err(err) = pool.with_pool(|uma_pool| {
                uma_pool.rollback_coherency_epoch(previous, written);
                Ok(())
            }) {
                pr_err!("G15 render UMA epoch rollback failed: {:?}\n", err);
            }
        }
        self.guards.rollback(event_index, sku.index());
        let result = self.release_uma(hardware_buffer_id);
        core::mem::drop(arm);
        result
    }

    /// Completion of a published command: release the UMA reference, then
    /// drop the fence reference. The slots stay bound to the fence until it
    /// signals, then `scrub` frees them.
    pub(super) fn complete(&mut self, armed: G15ArmedRenderLeases::ver) -> Result<bool> {
        let G15ArmedRenderLeases::ver {
            arm,
            hardware_buffer_id,
            ..
        } = armed;
        let result = self.release_uma(hardware_buffer_id);
        core::mem::drop(arm);
        self.guards.scrub_completed();
        result
    }

    fn transport_queue_info_fwva(&self) -> Result<u64> {
        self.fw_channel_resources.transport_queue_info_fwva()
    }

    pub(super) fn transport_state(&self) -> Result<buffer::G15ChannelTransportState> {
        self.fw_channel_resources.transport_state()
    }

    pub(super) fn execution_state(&self) -> Result<buffer::G15ChannelExecutionState> {
        self.fw_channel_resources.execution_state()
    }

    fn transport_write_command(&self, command_fwva: u64) -> Result<u32> {
        self.fw_channel_resources.transport_write_command(command_fwva)
    }

    /// The returned flag is the RunWorkQueue "new" bit: true exactly for
    /// this channel's first submission, as natively for both the TA and the
    /// 3D channel. The scheduler resource is per command queue, so only the
    /// queue's first published channel moves it to Published; a later
    /// channel joins it (`G15SchedulerPublication::begin_channel`).
    fn begin_transport_submission(&mut self) -> Result<bool> {
        if self.commands_submitted {
            if self.scheduler_publication.state() != super::G15SchedulerPublicationState::Published {
                return Err(EIO);
            }
            return Ok(false);
        }
        self.owns_scheduler_publication = self.scheduler_publication.begin_channel()?;
        Ok(true)
    }

    fn finish_transport_submission(&mut self, first_submission: bool) -> Result {
        if first_submission {
            if self.commands_submitted {
                return Err(EIO);
            }
            self.scheduler_publication
                .finish_channel(self.owns_scheduler_publication)?;
            self.commands_submitted = true;
            return Ok(());
        }
        if self.scheduler_publication.state() != super::G15SchedulerPublicationState::Published {
            return Err(EIO);
        }
        self.commands_submitted = true;
        Ok(())
    }

    fn fail_transport_submission(&mut self, first_submission: bool) {
        if first_submission {
            self.scheduler_publication
                .fail_channel(self.owns_scheduler_publication);
        }
    }
}

#[versions(AGX)]
#[allow(dead_code)]
impl workqueue::G15WorkQueueTransport for Mutex<Option<G15RenderChannel::ver>> {
    fn queue_info_fwva(&self) -> Result<NonZeroU64> {
        let slot = self.lock();
        let channel = (&*slot).as_ref().ok_or(EINVAL)?;
        NonZeroU64::new(channel.transport_queue_info_fwva()?).ok_or(EIO)
    }

    fn state(&self) -> Result<workqueue::G15WorkQueueTransportState> {
        let slot = self.lock();
        let channel = (&*slot).as_ref().ok_or(EINVAL)?;
        let state = channel.transport_state()?;
        Ok(workqueue::G15WorkQueueTransportState {
            doneptr: state.doneptr,
            wptr: state.wptr,
            ring_size: state.ring_size,
        })
    }

    fn write_command(&self, command_fwva: NonZeroU64) -> Result<u32> {
        let slot = self.lock();
        let channel = (&*slot).as_ref().ok_or(EINVAL)?;
        channel.transport_write_command(command_fwva.get())
    }

    fn begin_submission(&self) -> Result<bool> {
        let mut slot = self.lock();
        let channel = (&mut *slot).as_mut().ok_or(EINVAL)?;
        channel.begin_transport_submission()
    }

    fn finish_submission(&self, first_submission: bool) -> Result {
        let mut slot = self.lock();
        let channel = (&mut *slot).as_mut().ok_or(EINVAL)?;
        channel.finish_transport_submission(first_submission)
    }

    fn fail_submission(&self, first_submission: bool) {
        let mut slot = self.lock();
        if let Some(channel) = (&mut *slot).as_mut() {
            channel.fail_transport_submission(first_submission);
        }
    }
}

/// Per-job owner of one render command's leases. Dropping it returns the
/// leases: `abort` if the command was never marked published, `complete`
/// otherwise. Holds the channel slot, so it does not depend on the Queue
/// outliving the job.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15RenderJobLeases {
    channel: Arc<Mutex<Option<G15RenderChannel::ver>>>,
    armed: Option<G15ArmedRenderLeases::ver>,
    published: bool,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15RenderJobLeases::ver {
    // Not inlined: keeps the lease temporaries out of the submit frame.
    #[inline(never)]
    pub(super) fn new(
        channel: Arc<Mutex<Option<G15RenderChannel::ver>>>,
        fence: &UserFence<super::JobFence::ver>,
    ) -> Result<Self> {
        let armed = {
            let mut slot = channel.lock();
            (&mut *slot).as_mut().ok_or(EINVAL)?.lease(fence)?
        };
        Ok(Self {
            channel,
            armed: Some(armed),
            published: false,
        })
    }

    pub(super) fn leases(&self) -> Result<G15RenderLeases> {
        Ok(*self.armed.as_ref().ok_or(EINVAL)?.leases())
    }

    pub(super) fn write_sku(&mut self, stream: &[u8]) -> Result<u32> {
        let armed = self.armed.as_mut().ok_or(EINVAL)?;
        let mut slot = self.channel.lock();
        (&mut *slot).as_mut().ok_or(EINVAL)?.write_sku(armed, stream)
    }

    /// W8f: write this command's UMA coherency epoch
    /// (`G15RenderChannel::publish_uma_epoch`). Call immediately before the
    /// command's publication; if it is never published, dropping the leases
    /// restores the previous value.
    pub(super) fn publish_uma_epoch(&mut self) -> Result<Option<u64>> {
        let armed = self.armed.as_mut().ok_or(EINVAL)?;
        if self.published {
            return Err(EINVAL);
        }
        let mut slot = self.channel.lock();
        (&mut *slot).as_mut().ok_or(EINVAL)?.publish_uma_epoch(armed)
    }

    /// Call once the command FWVA has been written to the channel ring.
    pub(super) fn mark_published(&mut self) {
        self.published = true;
    }
}

#[versions(AGX)]
#[allow(dead_code)]
impl Drop for G15RenderJobLeases::ver {
    fn drop(&mut self) {
        let Some(armed) = self.armed.take() else {
            return;
        };
        let mut slot = self.channel.lock();
        let Some(channel) = (&mut *slot).as_mut() else {
            core::mem::forget(armed);
            pr_err!("G15 render job lost its channel; retaining leases fail-closed\n");
            return;
        };
        crate::debug::g15_trace(format_args!(
            "lease drop {:?}: {}",
            channel.pipe(),
            if self.published { "complete" } else { "abort" }
        ));
        let result = if self.published {
            channel.complete(armed)
        } else {
            channel.abort(armed)
        };
        if let Err(err) = result {
            pr_err!("G15 render lease release failed: {:?}\n", err);
        }
        crate::debug::g15_trace(format_args!("lease drop: released"));
    }
}
