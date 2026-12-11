// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Top-level GPU manager
//!
//! This module is the root of all GPU firmware management for a given driver instance. It is
//! responsible for initialization, owning the top-level managers (events, UAT, etc.), and
//! communicating with the raw RtKit endpoints to send and receive messages to/from the GPU
//! firmware.
//!
//! It is also the point where diverging driver firmware/GPU variants (using the versions macro)
//! are unified, so that the top level of the driver itself (in `driver`) does not have to concern
//! itself with version dependence.

use core::any::Any;
use core::ops::Range;
use core::slice;
use core::sync::atomic::{
    AtomicBool,
    AtomicU64,
    Ordering, //
};

use kernel::{
    c_str,
    drm::gem::shmem,
    error::code::*,
    io::mem::{
        Mem,
        MemFlag, //
    },
    iosys_map::IoSysMapRef,
    macros::versions,
    new_mutex,
    prelude::*,
    soc::apple::rtkit,
    sync::{
        lock::{
            mutex::MutexBackend,
            Guard, //
        },
        Arc,
        Mutex,
        UniqueArc, //
    },
    time::{
        delay::fsleep,
        Delta,
        Instant,
        Monotonic, //
    },
    types::{
        ForeignOwnable,
        ScopeGuard, //
    },
};

use crate::alloc::Allocator;
use crate::debug::*;
use crate::driver::{
    AsahiDevRef,
    AsahiDevice, //
};
use crate::fw::channels::{
    ChannelErrorType,
    PipeType, //
};
use crate::fw::types::{
    U32,
    U64, //
};
use crate::{
    alloc,
    buffer,
    channel,
    event,
    fw,
    gem,
    hw,
    initdata,
    mem,
    mmu,
    module_parameters,
    queue,
    regs,
    workqueue, //
};

const DEBUG_CLASS: DebugFlags = DebugFlags::Gpu;

/// Set by the TA command's completion callback of the serialized pair in
/// flight (one G15 job runs at a time device-wide); the firmware's completion
/// processing, including its cache maintenance, has run by then.
pub(crate) static G15_SERIAL_TA_RETIRED: AtomicBool = AtomicBool::new(false);
/// Whether the last serialized pair saw its TA retire before 3D.
pub(crate) static G15_SERIAL_TA_DONE: AtomicBool = AtomicBool::new(false);
/// Set with `G15_SERIAL_TA_RETIRED` when the TA's callback carried an error.
pub(crate) static G15_SERIAL_TA_FAILED: AtomicBool = AtomicBool::new(false);

/// Firmware endpoint for init & incoming notifications.
/// J613 RGX/SGX MMIO base (the ADT `sgx` region; `build-j613-gpu-dtb.py`
/// checks it).
const G15_RGX_PA: u64 = 0x2_9000_0000;

/// The 29 RGX offsets the V14_7 firmware initialization reads (all 64-bit;
/// `research/g15-g2-firmware-rgx-init-audit.md`): probe 17 reads them at the
/// park (with the write-only outputs `0x1c058`/`0x1c858` and the SLC
/// controls `0x120a8`/`0x13030`), and
/// `g15_rgx_set_off` may only name one of their two words.
const G15_FW_RGX_READS: [usize; 29] = [
    0x1720, 0x1728, 0xa598, 0xa5a0, 0xa5a8, 0xa728, 0xd020, 0xd028, 0xd408, 0xd948, 0xd950,
    0xd958, 0xd960, 0xd968, 0xd970, 0xd978, 0xd980, 0xd988, 0x10028, 0x10190, 0x12020,
    0x13028, 0x14088, 0x14898, 0x150f8, 0x16420, 0x1a118, 0x1bc28, 0x1ec78,
];
const G15_PROBE17_READS: usize = G15_FW_RGX_READS.len() + 4;

/// `g15_rgx_set_{off,mask,val}` as a 64-bit register offset, mask and value
/// (the named 32-bit word shifted into place), or None when off or not one of
/// the firmware-read words.
pub(crate) fn g15_rgx_set_params() -> Option<(usize, u64, u64)> {
    let off = *crate::module_parameters::g15_rgx_set_off.value() as usize;
    let mask = *crate::module_parameters::g15_rgx_set_mask.value();
    let val = *crate::module_parameters::g15_rgx_set_val.value();
    if off == 0 || off % 4 != 0 || !G15_FW_RGX_READS.iter().any(|&o| off == o || off == o + 4) {
        return None;
    }
    let shift = (off & 4) * 8;
    Some((off & !7, (mask as u64) << shift, ((val & mask) as u64) << shift))
}

/// One 64-bit RGX register through its own `ioremap_np` page (J613 /soc is
/// nonposted-mmio): read it, or set `(old & !mask) | (val & mask)` and read
/// it back. The caller guarantees the GPU is powered.
pub(crate) fn g15_rgx_access64(off: usize, set: Option<(u64, u64)>) -> Option<(u64, u64, u64)> {
    // SAFETY: maps one page of RGX MMIO; unmapped below.
    let v = unsafe { kernel::bindings::ioremap_np(((G15_RGX_PA + off as u64) & !0xfff) as _, 0x1000) } as *mut u8;
    if v.is_null() {
        return None;
    }
    // SAFETY: 8-byte aligned and inside the mapped page.
    let reg = unsafe { v.add(off & 0xfff) };
    // SAFETY: see `reg`; powered per the caller.
    let old = unsafe { kernel::bindings::readq(reg as *const _) };
    let (new, back) = match set {
        Some((mask, val)) => {
            let new = (old & !mask) | (val & mask);
            // SAFETY: as above.
            unsafe { kernel::bindings::writeq(new, reg as *mut _) };
            // SAFETY: as above.
            (new, unsafe { kernel::bindings::readq(reg as *const _) })
        }
        None => (old, old),
    };
    // SAFETY: `v` came from ioremap_np above.
    unsafe { kernel::bindings::iounmap(v as *mut _) };
    Some((old, new, back))
}

const EP_FIRMWARE: u8 = 0x20;

/// Doorbell endpoint for work/message submissions.
const EP_DOORBELL: u8 = 0x21;

/// Initialize the GPU firmware.
const MSG_INIT: u64 = 0x81 << 48;
const INIT_DATA_MASK: u64 = (1 << 44) - 1;

/// TX channel doorbell.
/// Experiment (`g15_omit_ane_doorbell`): leave HwDataB io_mappings[25]
/// (ANE0Doorbell, in the ANE_SYS power domain that Linux keeps off) empty.
/// Long full-screen runs end in a firmware SError; an access to the
/// unpowered ANE doorbell is the candidate.
fn g15_io_mapping_omitted(index: usize) -> bool {
    index == 25 && *crate::module_parameters::g15_omit_ane_doorbell.value() != 0
}

const MSG_TX_DOORBELL: u64 = 0x83 << 48;
/// Firmware control channel doorbell.
const MSG_FWCTL: u64 = 0x84 << 48;
// /// Halt the firmware (?).
// const MSG_HALT: u64 = 0x85 << 48;

/// Receive channel doorbell notification.
const MSG_RX_DOORBELL: u64 = 0x42 << 48;

/// Doorbell number for firmware kicks/wakeups.
const DOORBELL_KICKFW: u64 = 0x10;
/// Doorbell number for device control channel kicks.
const DOORBELL_DEVCTRL: u64 = 0x11;

// Upper kernel half VA address ranges.
/// Private (cached) firmware structure VA range base.
const IOVA_KERN_PRIV_RANGE: Range<u64> = 0xffffffa000000000..0xffffffa600000000;
/// Private (cached) GPU-RO firmware structure VA range base.
const IOVA_KERN_GPU_RO_RANGE: Range<u64> = 0xffffffa600000000..0xffffffa800000000;
/// Shared (uncached) firmware structure VA range base.
const IOVA_KERN_SHARED_RANGE: Range<u64> = 0xffffffa800000000..0xffffffaa00000000;
/// Shared (uncached) read-only firmware structure VA range base.
const IOVA_KERN_SHARED_RO_RANGE: Range<u64> = 0xffffffaa00000000..0xffffffac00000000;
/// GPU/FW shared structure VA range base.
const IOVA_KERN_GPU_RANGE: Range<u64> = 0xffffffac00000000..0xffffffae00000000;
/// GPU/FW shared structure VA range base.
const IOVA_KERN_RTKIT_RANGE: Range<u64> = 0xffffffae00000000..0xffffffae10000000;
/// Shared (uncached) timestamp region.
pub(crate) const IOVA_KERN_TIMESTAMP_RANGE: Range<u64> = 0xffffffae10000000..0xffffffae14000000;
/// FW MMIO VA range base.
const IOVA_KERN_MMIO_RANGE: Range<u64> = 0xffffffaf00000000..0xffffffb000000000;

/// GPU/FW buffer manager control address (context 0 low)
pub(crate) const IOVA_KERN_GPU_BUFMGR_LOW: u64 = 0x20_0000_0000;
/// GPU/FW buffer manager control address (context 0 high)
pub(crate) const IOVA_KERN_GPU_BUFMGR_HIGH: u64 = 0xffffffaeffff0000;

/// Timeout for entering the halt state after a fault or request.
const HALT_ENTER_TIMEOUT: Delta = Delta::from_millis(100);

/// Maximum amount of firmware-private memory garbage allowed before collection.
/// Collection flushes the FW cache and is expensive, so this needs to be
/// reasonably high.
const MAX_FW_ALLOC_GARBAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum count of firmware-private memory garbage objects allowed before collection.
/// This works out to 16K of memory in the garbage list (8 bytes each), which keeps us
/// within the safe range for kmalloc (on 16K page systems).
const MAX_FW_ALLOC_GARBAGE_OBJECTS: usize = 2048;

/// G15: kernel-heap garbage collections done through a fresh-context
/// ReleaseResource (debugfs `g15_accounting`).
pub(crate) static G15_KALLOC_FLUSHES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Global allocators used for kernel-half structures.
pub(crate) struct KernelAllocators {
    pub(crate) private: alloc::DefaultAllocator,
    pub(crate) shared: alloc::DefaultAllocator,
    pub(crate) shared_ro: alloc::DefaultAllocator,
    #[allow(dead_code)]
    pub(crate) gpu: alloc::DefaultAllocator,
    pub(crate) gpu_ro: alloc::DefaultAllocator,
}

/// Receive (GPU->driver) ring buffer channels.
#[versions(AGX)]
#[pin_data]
struct RxChannels {
    event: channel::EventChannel::ver,
    fw_log: channel::FwLogChannel,
    ktrace: channel::KTraceChannel,
    stats: channel::StatsChannel::ver,
}

/// GPU work submission pipe channels (driver->GPU).
#[versions(AGX)]
struct PipeChannels {
    pub(crate) vtx: KVec<Pin<KBox<Mutex<channel::PipeChannel::ver>>>>,
    pub(crate) frag: KVec<Pin<KBox<Mutex<channel::PipeChannel::ver>>>>,
    pub(crate) comp: KVec<Pin<KBox<Mutex<channel::PipeChannel::ver>>>>,
}

/// Misc command transmit (driver->GPU) channels.
#[versions(AGX)]
#[pin_data]
struct TxChannels {
    pub(crate) device_control: channel::DeviceControlChannel::ver,
}

/// Number of work submission pipes per type, one for each priority level.
const NUM_PIPES: usize = 4;

/// A generic monotonically incrementing ID used to uniquely identify object instances within the
/// driver.
pub(crate) struct ID(AtomicU64);

impl ID {
    /// Create a new ID counter with a given value.
    fn new(val: u64) -> ID {
        ID(AtomicU64::new(val))
    }

    /// Fetch the next unique ID.
    pub(crate) fn next(&self) -> u64 {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}

impl Default for ID {
    /// IDs default to starting at 2, as 0/1 are considered reserved for the system.
    fn default() -> Self {
        Self::new(2)
    }
}

/// A guard representing one active submission on the GPU. When dropped, decrements the active
/// submission count.
pub(crate) struct OpGuard(Arc<dyn GpuManagerPriv>);

impl Drop for OpGuard {
    fn drop(&mut self) {
        self.0.end_op();
    }
}

/// One G15 q4 pending-submission reservation (`pending_submissions_074`).
///
/// `g15_begin_submission` arms it after raising the count. The count is then
/// lowered through `g15_release_submission`, which only acts while the
/// reservation is still armed. The submit error path and the WorkQueue
/// completion callback (normal signal or `fail_all`) can both try to release
/// the same submission; whichever runs first lowers the count and the other
/// is a no-op, so each raise is undone exactly once.
pub(crate) struct G15SubmissionReservation {
    armed: AtomicBool,
    /// Row 15: armed under the held q4 count (nothing to lower on release).
    held: AtomicBool,
}

/// Row 15: q4 +0x074 was raised once and stays raised (`g15_q4_hold`, or
/// `g15_inflight` above 1 at any time since load).
static G15_Q4_HELD: AtomicBool = AtomicBool::new(false);

impl G15SubmissionReservation {
    pub(crate) fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(
            Self {
                armed: AtomicBool::new(false),
                held: AtomicBool::new(false),
            },
            GFP_KERNEL,
        )?)
    }
}

/// Device-global G15 submission accounting, served by debugfs
/// `asahi/g15_accounting`. Relaxed: these are evidence counters, not
/// synchronization.
pub(crate) struct G15Counters {
    /// q4 raises: `g15_begin_submission` successes.
    submissions: AtomicU64,
    /// q4 lowers: `g15_release_submission` calls that disarmed a reservation.
    releases: AtomicU64,
    /// G15 completion callbacks run.
    completions: AtomicU64,
    /// Completion callbacks that failed the fence.
    completion_errors: AtomicU64,
    /// `g15_recover` runs that wrote halted = 0, resume = 1.
    recoveries: AtomicU64,
}

impl G15Counters {
    const fn new() -> Self {
        Self {
            submissions: AtomicU64::new(0),
            releases: AtomicU64::new(0),
            completions: AtomicU64::new(0),
            completion_errors: AtomicU64::new(0),
            recoveries: AtomicU64::new(0),
        }
    }
}

/// Set of global sequence IDs used in the driver.
#[derive(Default)]
pub(crate) struct SequenceIDs {
    /// `File` instance ID.
    pub(crate) file: ID,
    /// `Vm` instance ID.
    pub(crate) vm: ID,
    /// Submission instance ID.
    pub(crate) submission: ID,
    /// `Queue` instance ID.
    pub(crate) queue: ID,
}

/// Top-level GPU manager that owns all the global state relevant to the driver instance.
#[versions(AGX)]
#[pin_data]
pub(crate) struct GpuManager {
    dev: AsahiDevRef,
    cfg: &'static hw::HwConfig,
    dyncfg: hw::DynConfig,
    pub(crate) initdata: fw::types::GpuObject<fw::initdata::InitData::ver>,
    uat: mmu::Uat,
    crashed: AtomicBool,
    #[ver(G == G15)]
    g15_init_preflight: AtomicBool,
    /// Exact accelerator +0x622 logical command-submission enable state.
    /// E193 keeps this separate from firmware-visible q4 +0x070.
    #[ver(G == G15)]
    g15_host_command_submission_enabled: AtomicBool,
    #[ver(G == G15)]
    g15_preflight_rx_doorbells: AtomicU64,
    #[ver(G == G15)]
    g15_preflight_unknown_messages: AtomicU64,
    #[ver(G == G15)]
    g15_counters: G15Counters,
    /// Exact J615 accelerator-global UMA host state. E138 places only the
    /// 0x100 HardwareBuffer-ID namespace plus zero-seeded pool-ID sequence;
    /// it allocates no UMAPool and has no live Queue/RunCompute consumer.
    #[ver(G == G15)]
    #[pin]
    g15_uma: Mutex<buffer::G15DeviceUmaOwnerState>,
    /// #16/partials diagnostic: dumps the in-flight render's firmware state
    /// when the watchdog fires (set at render publication, read only).
    #[ver(G == G15)]
    #[pin]
    g15_watchdog_snapshot: Mutex<Option<KBox<dyn Fn() + Send + Sync>>>,
    /// E147-E152 exact accelerator-global firmware resource stacks. Their
    /// initial mapped backings are created in the pre-RTKit manager graph with
    /// E151 bootstrap-silent q22 policy; Queue/channel leases remain the only
    /// path that can select an element/FWVA, and Compute still has no live writer.
    #[ver(G == G15)]
    g15_fw_resources: buffer::G15DeviceFirmwareResourceState,
    #[pin]
    alloc: Mutex<KernelAllocators>,
    io_mappings: KVec<mmu::KernelMapping>,
    next_mmio_iova: u64,
    #[pin]
    rtkit: Mutex<Option<rtkit::RtKit<GpuManager::ver>>>,
    #[pin]
    rx_channels: Mutex<RxChannels::ver>,
    #[pin]
    tx_channels: Mutex<TxChannels::ver>,
    // G15 replaces the legacy FwStatus-owned firmware-control channel with
    // q22 +0x4568/+0x4570 (0x20 state + 0x1800 ring). Keep the old channel
    // allocation entirely out of the G15 object until that successor is wired.
    #[ver(G != G15)]
    #[pin]
    fwctl_channel: Mutex<channel::FwCtlChannel>,
    pipes: PipeChannels::ver,
    event_manager: Arc<event::EventManager>,
    buffer_mgr: buffer::BufferManager::ver,
    ids: SequenceIDs,
    #[allow(clippy::vec_box)]
    #[pin]
    garbage_contexts: Mutex<KVec<KBox<fw::types::GpuObject<fw::workqueue::GpuContextData>>>>,
}

/// Trait used to abstract the firmware/GPU-dependent variants of the GpuManager.
pub(crate) trait GpuManager: Send + Sync {
    /// Cast as an Any type.
    fn as_any(&self) -> &dyn Any;
    /// Cast Arc<Self> as an Any type.
    fn arc_as_any(self: Arc<Self>) -> Arc<dyn Any + Sync + Send>;
    /// Initialize the GPU.
    fn init(&self) -> Result;
    /// Update the GPU globals from global info
    ///
    /// TODO: Unclear what can and cannot be updated like this.
    fn update_globals(&self);
    /// Get a reference to the KernelAllocators.
    fn alloc(&self) -> Guard<'_, KernelAllocators, MutexBackend>;
    /// Create a new `Vm` given a unique `File` ID.
    fn new_vm(&self, kernel_range: Range<u64>) -> Result<mmu::Vm>;
    /// Bind a `Vm` to an available slot and return the `VmBind`.
    fn bind_vm(&self, vm: &mmu::Vm) -> Result<mmu::VmBind>;
    /// Create a new user command queue.
    fn new_queue(
        &self,
        vm: mmu::Vm,
        ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
        ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
        g15_ualloc_range5_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_uncached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_cached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_prime_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_prime_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_uma_shared_pools: Option<Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>>,
        g15_render_windows: Option<Arc<Mutex<queue::g15_render_job::G15VmRenderWindows>>>,
        owner_pid: u32,
        priority: u32,
        usc_exec_base: u64,
    ) -> Result<KBox<dyn queue::Queue>>;
    /// Return a reference to the global `SequenceIDs` instance.
    fn ids(&self) -> &SequenceIDs;
    /// Kick the firmware (wake it up if asleep).
    ///
    /// This should be useful to reduce latency on work submission, so we can ask the firmware to
    /// wake up while we do some preparatory work for the work submission.
    fn kick_firmware(&self) -> Result;
    /// Send the native G15 q22 mapping-ring pressure async note on EP21.
    fn g15_mapping_pressure_kick(&self) -> Result;
    /// Flush the entire firmware cache.
    ///
    /// TODO: Does this actually work?
    fn flush_fw_cache(&self) -> Result;
    /// Handle a GPU work timeout event.
    fn handle_timeout(&self, counter: u32, event_slot: i32, unk: u32);
    /// Handle a GPU fault event.
    fn handle_fault(&self);
    /// Handle a channel error event.
    fn handle_channel_error(
        &self,
        error_type: ChannelErrorType,
        pipe_type: u32,
        event_slot: u32,
        event_value: u32,
    );
    /// Acknowledge a Buffer grow op.
    fn ack_grow(&self, buffer_slot: u32, vm_slot: u32, counter: u32);
    /// Send a firmware control command (secure cache flush).
    fn fwctl(&self, msg: fw::channels::FwCtlMsg) -> Result;
    /// Get the static GPU configuration for this SoC.
    fn get_cfg(&self) -> &'static hw::HwConfig;
    /// Get the dynamic GPU configuration for this SoC.
    fn get_dyncfg(&self) -> &hw::DynConfig;
    /// Register an unused context as garbage
    fn free_context(
        &self,
        data: KBox<fw::types::GpuObject<fw::workqueue::GpuContextData>>,
        published_to_firmware: bool,
    );
    /// Check whether the GPU is crashed
    fn is_crashed(&self) -> bool;
    /// G15: fail-stop as on a firmware crash (`why` is logged): fail every
    /// pending job and refuse new work, freeing nothing firmware-visible.
    fn g15_fail_stop(&self, why: &str);
    /// G15: read-only state dump at a fail-stop.
    fn g15_fail_stop_forensics(&self);
    /// Map a BO as a timestamp buffer
    fn map_timestamp_buffer(
        &self,
        bo: gem::ObjectRef,
        range: Range<usize>,
    ) -> Result<mmu::KernelMapping>;
}

/// Private generic trait for functions that don't need to escape this module.
trait GpuManagerPriv {
    /// Decrement the pending submission counter.
    fn end_op(&self);
}

pub(crate) struct RtkitObject {
    vmap: shmem::VMapOwned<gem::AsahiObject>,
    mapping: mmu::KernelMapping,
}

pub(crate) struct RtkitPrealloc {
    phys: usize,
    mem: Mem,
}

pub(crate) enum RtkitBuffer {
    Allocated(RtkitObject),
    Preallocated(RtkitPrealloc),
}

impl rtkit::Buffer for RtkitBuffer {
    fn iova(&self) -> Result<usize> {
        Ok(match self {
            Self::Allocated(obj) => obj.mapping.iova() as usize,
            Self::Preallocated(obj) => obj.phys,
        })
    }

    fn buf(&mut self) -> Result<IoSysMapRef<'_, u8>> {
        Ok(match self {
            Self::Allocated(obj) => obj.vmap.get(),
            Self::Preallocated(obj) => obj.mem.as_iosys_map(),
        })
    }
}

#[versions(AGX)]
#[vtable]
impl rtkit::Operations for GpuManager::ver {
    type Data = Arc<GpuManager::ver>;
    type Buffer = RtkitBuffer;

    fn recv_message(data: <Self::Data as ForeignOwnable>::Borrowed<'_>, ep: u8, msg: u64) {
        let dev = &data.dev;
        //dev_info!(dev.as_ref(), "RtKit message: {:#x}:{:#x}\n", ep, msg);

        #[ver(G == G15)]
        if data.g15_init_preflight.load(Ordering::Relaxed) {
            if ep == EP_FIRMWARE && msg == MSG_RX_DOORBELL {
                data.g15_preflight_rx_doorbells
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                data.g15_preflight_unknown_messages
                    .fetch_add(1, Ordering::Relaxed);
                dev_err!(
                    dev.as_ref(),
                    "G15 first-init preflight unknown message: {:#x}:{:#x}\n",
                    ep,
                    msg
                );
            }
            return;
        }

        #[ver(G == G15)]
        {
            if ep == EP_FIRMWARE && msg == MSG_RX_DOORBELL {
                data.g15_preflight_rx_doorbells
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                data.g15_preflight_unknown_messages
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        if ep != EP_FIRMWARE || msg != MSG_RX_DOORBELL {
            dev_err!(dev.as_ref(), "Unknown message: {:#x}:{:#x}\n", ep, msg);
            return;
        }

        let mut ch = data.rx_channels.lock();

        ch.fw_log.poll();
        ch.ktrace.poll();
        ch.stats.poll();
        ch.event.poll();
    }

    fn crashed(data: <Self::Data as ForeignOwnable>::Borrowed<'_>, crashlog: Option<&[u8]>) {
        let dev = &data.dev;

        data.crashed.store(true, Ordering::Relaxed);
        if let Some(log) = crashlog {
            g15_dump_crashlog_sections(dev.as_ref().as_ref(), log);
        }

        if debug_enabled(DebugFlags::OopsOnGpuCrash) {
            panic!("GPU firmware crashed");
        } else {
            dev_err!(dev.as_ref(), "GPU firmware crashed, failing all jobs\n");
            data.event_manager.fail_all(workqueue::WorkError::NoDevice);
        }
    }

    fn shmem_alloc(
        data: <Self::Data as ForeignOwnable>::Borrowed<'_>,
        size: usize,
    ) -> Result<Self::Buffer> {
        let dev = &data.dev;
        mod_dev_dbg!(dev, "shmem_alloc() {:#x} bytes\n", size);

        let mut obj = gem::new_kernel_object(dev, size)?;
        let vmap = obj.gem.owned_vmap()?;
        let mapping = obj.map_into_range(
            data.uat.kernel_vm(),
            IOVA_KERN_RTKIT_RANGE,
            mmu::UAT_PGSZ as u64,
            mmu::PROT_FW_SHARED_RW,
            true,
        )?;
        mod_dev_dbg!(dev, "shmem_alloc() -> VA {:#x}\n", mapping.iova());
        Ok(RtkitBuffer::Allocated(RtkitObject { vmap, mapping }))
    }

    fn shmem_map(
        data: <Self::Data as ForeignOwnable>::Borrowed<'_>,
        iova: usize,
        size: usize,
    ) -> Result<Self::Buffer> {
        #[ver(G != G15)]
        {
            let _ = (data, iova, size);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            // G15 RTKit supplies its crashlog as a firmware-owned physical
            // DRAM allocation. The exact J615 live ADT places the observed
            // buffer inside a carveout, and live probing proves it has no AGX
            // UAT PTE but is CPU-readable with a WB memremap.
            //
            // Keep this deliberately narrow during bring-up: only accept the
            // high G15 DRAM aperture, page-aligned buffers, and a bounded size.
            if (iova >> 40) != 1
                || (iova & (mmu::UAT_PGSZ - 1)) != 0
                || size == 0
                || size > 0x0100_0000
            {
                dev_err!(
                    data.dev.as_ref(),
                    "G15 RTKit rejected preallocated buffer PA {:#x}, size {:#x}\n",
                    iova,
                    size
                );
                return Err(EINVAL);
            }

            // SAFETY: G15 firmware supplied this address as an RTKit
            // preallocated ordinary-memory buffer. The aperture/alignment/size
            // checks above keep MMIO and malformed requests out, and live J615
            // evidence confirms the buffer resides in firmware-carved DRAM.
            let mem = unsafe { Mem::try_new_phys(iova as u64, size, (MemFlag::WB).into())? };
            mod_dev_dbg!(
                data.dev.as_ref(),
                "G15 RTKit mapped firmware-preallocated physical buffer {:#x}+{:#x}\n",
                iova,
                size
            );
            Ok(RtkitBuffer::Preallocated(RtkitPrealloc { phys: iova, mem }))
        }
    }
}

#[versions(AGX)]
impl GpuManager::ver {
    /// Create a new GpuManager of this version/GPU combination.
    #[inline(never)]
    pub(crate) fn new(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<Arc<GpuManager::ver>> {
        #[ver(G == G15)]
        let mgr = Self::build_validated_pre_rtkit(dev, res, cfg)?;
        #[ver(G != G15)]
        let mgr = Self::build_pre_rtkit(dev, res, cfg)?;
        let mgr = Arc::from(mgr);

        let rtkit = rtkit::RtKit::<GpuManager::ver>::new(dev.as_ref().as_ref(), None, 0, mgr.clone())?;

        *mgr.rtkit.lock() = Some(rtkit);

        {
            let mut rxc = mgr.rx_channels.lock();
            rxc.event.set_manager(mgr.clone());
        }

        Ok(mgr)
    }

    /// Build and wire the complete manager object graph up to, but excluding,
    /// RTKit construction. This is also the safe G15 bring-up boundary used by
    /// the build-and-destroy preflight.
    #[inline(never)]
    fn build_pre_rtkit(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<Pin<UniqueArc<GpuManager::ver>>> {
        let uat = Self::make_uat(dev, cfg)?;
        let dyncfg = Self::make_dyncfg(dev, res, cfg, &uat)?;

        let mut alloc = KernelAllocators {
            private: alloc::DefaultAllocator::new(
                dev,
                uat.kernel_vm(),
                IOVA_KERN_PRIV_RANGE,
                0x80,
                mmu::PROT_FW_PRIV_RW,
                1024 * 1024,
                true,
                fmt!("Kernel Private"),
                true,
            )?,
            shared: alloc::DefaultAllocator::new(
                dev,
                uat.kernel_vm(),
                IOVA_KERN_SHARED_RANGE,
                0x80,
                mmu::PROT_FW_SHARED_RW,
                1024 * 1024,
                true,
                fmt!("Kernel Shared"),
                false,
            )?,
            shared_ro: alloc::DefaultAllocator::new(
                dev,
                uat.kernel_vm(),
                IOVA_KERN_SHARED_RO_RANGE,
                0x80,
                mmu::PROT_FW_SHARED_RO,
                64 * 1024,
                true,
                fmt!("Kernel RO Shared"),
                false,
            )?,
            gpu: alloc::DefaultAllocator::new(
                dev,
                uat.kernel_vm(),
                IOVA_KERN_GPU_RANGE,
                0x80,
                mmu::PROT_GPU_FW_SHARED_RW,
                64 * 1024,
                true,
                fmt!("Kernel GPU Shared"),
                false,
            )?,
            gpu_ro: alloc::DefaultAllocator::new(
                dev,
                uat.kernel_vm(),
                IOVA_KERN_GPU_RO_RANGE,
                0x80,
                mmu::PROT_GPU_RO_FW_PRIV_RW,
                1024 * 1024,
                true,
                fmt!("Kernel GPU RO Shared"),
                true,
            )?,
        };

        let event_manager = Self::make_event_manager(&mut alloc)?;
        let mut initdata = Self::make_initdata(dev, cfg, &dyncfg, &mut alloc, uat.g15_shared_bank1())?;

        initdata.runtime_pointers.buffer_mgr_ctl_low_mapping =
            Some(initdata.runtime_pointers.buffer_mgr_ctl.map_at(
                uat.kernel_lower_vm(),
                IOVA_KERN_GPU_BUFMGR_LOW,
                mmu::PROT_GPU_SHARED_RW,
                false,
            )?);
        initdata.runtime_pointers.buffer_mgr_ctl_high_mapping =
            Some(initdata.runtime_pointers.buffer_mgr_ctl.map_at(
                uat.kernel_vm(),
                IOVA_KERN_GPU_BUFMGR_HIGH,
                mmu::PROT_FW_SHARED_RW,
                false,
            )?);

        let mut mgr = Self::make_mgr(dev, cfg, dyncfg, uat, alloc, event_manager, initdata)?;

        #[ver(G != G15)]
        {
            let fwctl = mgr.fwctl_channel.lock();
            let p_fwctl = fwctl.to_raw();
            core::mem::drop(fwctl);

            mgr.as_mut()
                .initdata_mut()
                .fw_status
                .with_mut(|raw, _inner| {
                    raw.fwctl_channel = p_fwctl;
                });
        }
        #[ver(G == G15)]
        {
            // G15 no longer exposes the legacy FwStatus object in InitData.
            // Its exact 0x20 state + 0x1800 mapping/control ring already live
            // in q22 +0x4568/+0x4570. Runtime notification production remains
            // fail-closed; there is no separate legacy FwCtlChannel to wire.
        }

        {
            let txc = mgr.tx_channels.lock();
            #[ver(G != G15)]
            let p_device_control = txc.device_control.to_raw();
            #[ver(G == G15)]
            let p_device_control = txc.device_control.to_raw_g15();
            core::mem::drop(txc);

            let rxc = mgr.rx_channels.lock();
            let p_event = rxc.event.to_raw();
            let p_fw_log = rxc.fw_log.to_raw();
            let p_ktrace = rxc.ktrace.to_raw();
            let p_stats = rxc.stats.to_raw();
            let p_fwlog_buf = rxc.fw_log.get_buf();
            core::mem::drop(rxc);

            mgr.as_mut()
                .initdata_mut()
                .runtime_pointers
                .with_mut(|raw, _inner| {
                    raw.device_control = p_device_control;
                    raw.event = p_event;
                    raw.fw_log = p_fw_log;
                    raw.ktrace = p_ktrace;
                    raw.stats = p_stats;
                    raw.fwlog_buf = Some(p_fwlog_buf);
                });
        }

        #[ver(G != G15)]
        let mut p_pipes: KVec<fw::initdata::raw::PipeChannels::ver> = KVec::new();
        #[ver(G == G15)]
        let mut p_pipes: KVec<fw::initdata::raw::G15PipeChannels> = KVec::new();

        for ((v, f), c) in mgr
            .pipes
            .vtx
            .iter()
            .zip(&mgr.pipes.frag)
            .zip(&mgr.pipes.comp)
        {
            #[ver(G != G15)]
            p_pipes.push(
                fw::initdata::raw::PipeChannels::ver {
                    vtx: v.lock().to_raw(),
                    frag: f.lock().to_raw(),
                    comp: c.lock().to_raw(),
                },
                GFP_KERNEL,
            )?;
            #[ver(G == G15)]
            p_pipes.push(
                fw::initdata::raw::G15PipeChannels {
                    vtx: v.lock().to_raw_g15(),
                    frag: f.lock().to_raw_g15(),
                    comp: c.lock().to_raw_g15(),
                },
                GFP_KERNEL,
            )?;
        }

        mgr.as_mut()
            .initdata_mut()
            .runtime_pointers
            .with_mut(|raw, _inner| {
                for (i, p) in p_pipes.into_iter().enumerate() {
                    raw.pipes[i].vtx = p.vtx;
                    raw.pipes[i].frag = p.frag;
                    raw.pipes[i].comp = p.comp;
                }
            });

        for (i, map) in cfg.io_mappings.iter().enumerate() {
            if g15_io_mapping_omitted(i) {
                continue;
            }
            if let Some(map) = map.as_ref() {
                Self::iomap(&mut mgr, cfg, i, map)?;
            }
        }

        #[ver(V >= V13_0B4)]
        if let Some(base) = cfg.sram_base {
            let size = cfg.sram_size.unwrap();
            let iova = mgr.as_mut().alloc_mmio_iova(size);

            let mapping = mgr
                .uat
                .kernel_vm()
                .map_io(iova, base, size, mmu::PROT_FW_SHARED_RW)?;

            mgr.as_mut()
                .initdata_mut()
                .runtime_pointers
                .hwdata_b
                .with_mut(|raw, _| {
                    raw.sgx_sram_ptr = U64(mapping.iova());
                });

            mgr.as_mut().io_mappings_mut().push(mapping, GFP_KERNEL)?;
        }

        Ok(mgr)
    }

    /// G15 bring-up checkpoint: construct the full InitData allocation tree,
    /// validate the deterministic J615/C0 HwDataA pre-tail in CPU memory, and
    /// drop everything without creating RTKit or sending firmware messages.
    pub(crate) fn initdata_preflight(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<()> {
        #[ver(G != G15)]
        {
            let _ = (dev, res, cfg);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let uat = Self::make_uat(dev, cfg)?;
            let dyncfg = Self::make_dyncfg(dev, res, cfg, &uat)?;

            let mut alloc = KernelAllocators {
                private: alloc::DefaultAllocator::new(
                    dev,
                    uat.kernel_vm(),
                    IOVA_KERN_PRIV_RANGE,
                    0x80,
                    mmu::PROT_FW_PRIV_RW,
                    1024 * 1024,
                    true,
                    fmt!("Kernel Private"),
                    true,
                )?,
                shared: alloc::DefaultAllocator::new(
                    dev,
                    uat.kernel_vm(),
                    IOVA_KERN_SHARED_RANGE,
                    0x80,
                    mmu::PROT_FW_SHARED_RW,
                    1024 * 1024,
                    true,
                    fmt!("Kernel Shared"),
                    false,
                )?,
                shared_ro: alloc::DefaultAllocator::new(
                    dev,
                    uat.kernel_vm(),
                    IOVA_KERN_SHARED_RO_RANGE,
                    0x80,
                    mmu::PROT_FW_SHARED_RO,
                    64 * 1024,
                    true,
                    fmt!("Kernel RO Shared"),
                    false,
                )?,
                gpu: alloc::DefaultAllocator::new(
                    dev,
                    uat.kernel_vm(),
                    IOVA_KERN_GPU_RANGE,
                    0x80,
                    mmu::PROT_GPU_FW_SHARED_RW,
                    64 * 1024,
                    true,
                    fmt!("Kernel GPU Shared"),
                    false,
                )?,
                gpu_ro: alloc::DefaultAllocator::new(
                    dev,
                    uat.kernel_vm(),
                    IOVA_KERN_GPU_RO_RANGE,
                    0x80,
                    mmu::PROT_GPU_RO_FW_PRIV_RW,
                    1024 * 1024,
                    true,
                    fmt!("Kernel GPU RO Shared"),
                    true,
                )?,
            };

            let initdata = Self::make_initdata(dev, cfg, &dyncfg, &mut alloc, uat.g15_shared_bank1())?;
            let hwdata_a_va = initdata.runtime_pointers.hwdata_a.gpu_va().get();
            let initdata_va = initdata.gpu_va().get();

            let pre_ok = initdata.runtime_pointers.hwdata_a.with(|raw, _inner| {
                let pre = &raw.g15_pretail_3a9c;
                let dpe = &pre.dpe_00c;
                let u64_is = |v: &U64, x: u64| v.0 == x;

                pre.constant_008.to_bits() == 0x40a0_0000
                    && dpe.loop_count_000 == 0
                    && dpe.all_ones_0cc.iter().all(|v| u64_is(v, u64::MAX))
                    && u64_is(&dpe.bootstrap_0ec, 0x0000_0000_0008_0000)
                    && dpe
                        .q_3fffff_0f4
                        .iter()
                        .all(|v| u64_is(v, 0x003f_ffff_003f_ffff))
                    && u64_is(&dpe.literal_114, 0x003f_0000_0000_0000)
                    && u64_is(&dpe.literal_13c, 0x2000_0000_0000_0000)
                    && dpe.all_ones_144.iter().all(|v| u64_is(v, u64::MAX))
                    && dpe
                        .q_0f07_164
                        .iter()
                        .all(|v| u64_is(v, 0x0f07_0f07_0f07_0f07))
                    && dpe
                        .bank1_184
                        .iter()
                        .all(|v| u64_is(v, 0x03ff_ffff_03ff_ffff))
                    && u64_is(&dpe.special_384, 0xa000_0000_0000_0017)
                    && dpe.all_ones_38c.iter().all(|v| u64_is(v, u64::MAX))
                    && dpe
                        .q_0f07_3ac
                        .iter()
                        .all(|v| u64_is(v, 0x0f07_0f07_0f07_0f07))
                    && dpe
                        .bank2_3cc
                        .iter()
                        .all(|v| u64_is(v, 0x03ff_ffff_03ff_ffff))
                    && u64_is(&dpe.control_5d4, 0x0000_0000_00c0_0000)
                    && pre.dpe_leakage_6ec.value_000 == 0
                    && pre.dpe_leakage_6ec.value_004 == 1
                    && u64_is(&pre.dpe_leakage_6ec.value_008, 0x0000_0005_0000_01f4)
                    && u64_is(&pre.dpe_leakage_6ec.value_010, 0x0000_30d4_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_018, 0x0000_30d4_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_020, 0x0000_0bb8_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_028, 0x0000_0bb8_0000_0bb8)
                    && u64_is(&pre.dpe_leakage_6ec.value_030, 0x0000_30d4_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_038, 0x0000_30d4_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_040, 0x0000_30d4_0000_30d4)
                    && u64_is(&pre.dpe_leakage_6ec.value_048, 0x0000_30d4_0000_30d4)
                    && pre.dpe_leakage_6ec.value_050 == 1
            });

            if !pre_ok {
                dev_err!(dev.as_ref(), "T8122 G15 InitData preflight HwDataA pre-tail mismatch\n");
                return Err(EIO);
            }

            dev_info!(
                dev.as_ref(),
                "T8122 G15 InitData construction PASS (InitData VA {:#x}, HwDataA VA {:#x}, pre-tail 0x3a9c..0x421b exact); dropping without RTKit/MSG_INIT\n",
                initdata_va,
                hwdata_a_va
            );

            core::mem::drop(initdata);
            core::mem::drop(alloc);
            core::mem::drop(dyncfg);
            core::mem::drop(uat);
            Ok(())
        }
    }

    /// G15 bring-up checkpoint: build and wire the complete manager graph up
    /// to the exact RTKit construction boundary, validate all startup-visible
    /// channel/backing pointers, then drop it without constructing RTKit or
    /// sending MSG_INIT.
    fn build_validated_pre_rtkit(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<Pin<UniqueArc<GpuManager::ver>>> {
        #[ver(G != G15)]
        {
            let _ = (dev, res, cfg);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            // E031: the persistent manager must be the sole owner of the live
            // accelerator-shared bank-1 mappings. The old initdata_preflight()
            // constructed and discarded a second complete q22/range-7 graph;
            // with the correct shared root that deliberately fail-closed graph
            // cannot be followed by another UAT in the same boot. The full
            // manager/root/q21/q22/q23 validation below remains intact.
            let mgr = Self::build_pre_rtkit(dev, res, cfg)?;

            let initdata_va = mgr.initdata.gpu_va().get();
            let init_sequence_va = mgr.initdata.g15_init_sequence.gpu_va().get();
            let wrapper_va = mgr.initdata.runtime_pointers.gpu_va().get();
            let globals_va = mgr.initdata.g15_globals.gpu_va().get();
            let q21_va = mgr.initdata.g15_q21.gpu_va().get();
            let q22_va = mgr.initdata.g15_q22.gpu_va().get();
            let q23_va = mgr.initdata.g15_q23.gpu_va().get();
            let (q22_state_va, q22_ring_va, q22_ring_empty) = {
                let notifier = mgr.initdata.g15_mapping_notifier.lock();
                (
                    notifier.state_gpu_va(),
                    notifier.ring_gpu_va(),
                    notifier.is_empty(),
                )
            };
            let hwdata_a_va = mgr.initdata.runtime_pointers.hwdata_a.gpu_va().get();
            let hwdata_b_va = mgr.initdata.runtime_pointers.hwdata_b.gpu_va().get();
            let persistent_time_va = mgr.initdata.runtime_pointers.g15_persistent_time.gpu_va().get();
            let hwds_va = mgr.initdata.runtime_pointers.g15_hwds_counters.gpu_va().get();
            let pb_desc_va = mgr.initdata.runtime_pointers.g15_pb_desc_table.gpu_va().get();
            let uma_desc_va = mgr.initdata.runtime_pointers.g15_uma_page_pool_desc_table.gpu_va().get();

            // Validate every populated qword in the exact 24-qword G15 root.
            // q2 is allocation-zero; q19/q20 are the trailing zero pad of the
            // compact UAT descriptor. The level geometry is exact for J615.
            let root_ok = mgr.initdata.with(|raw, _inner| {
                let uat = &raw.g15_q6_q20_uat;
                let uat_bytes = unsafe {
                    core::slice::from_raw_parts(
                        uat as *const _ as *const u8,
                        core::mem::size_of_val(uat),
                    )
                };
                let mut expected_uat = [0u8; 0x78];
                expected_uat[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
                expected_uat[2] = 14;
                expected_uat[3] = 3;
                let oas_mask = ((1u64 << cfg.uat_oas) - 1) & !(mmu::UAT_PGMSK as u64);
                for (i, (shift, entries)) in [(36u8, 64u16), (25, 2048), (14, 2048)]
                    .into_iter()
                    .enumerate()
                {
                    let off = 4 + i * 0x20;
                    expected_uat[off] = 8;
                    expected_uat[off + 1] = 14;
                    expected_uat[off + 2] = 14;
                    expected_uat[off + 3] = shift;
                    expected_uat[off + 4..off + 6]
                        .copy_from_slice(&entries.to_le_bytes());
                    expected_uat[off + 6..off + 8]
                        .copy_from_slice(&0x4000u16.to_le_bytes());
                    expected_uat[off + 8..off + 16]
                        .copy_from_slice(&1u64.to_le_bytes());
                    expected_uat[off + 16..off + 24]
                        .copy_from_slice(&oas_mask.to_le_bytes());
                    let index_mask = ((entries as u64 - 1) << shift) as u64;
                    expected_uat[off + 24..off + 32]
                        .copy_from_slice(&index_mask.to_le_bytes());
                }

                raw.g15_q0_signature.0 == 0x0c08_e21e_8380_0490
                    && raw.g15_q1_init_sequence.0 == init_sequence_va
                    && raw.g15_q2.0 == 0
                    && raw.g15_q3_runtime_pointers.0 == wrapper_va
                    && raw.g15_q4_globals.0 == globals_va
                    && raw.g15_q5_host_mapped.0 == 0x0000_0001_0000_0000
                    && uat_bytes == expected_uat
                    && raw.g15_q21.0 == q21_va
                    && raw.g15_q22.0 == q22_va
                    && raw.g15_q23.0 == q23_va
            });

            let q22_ok = mgr.initdata.g15_q22.with(|raw, _inner| {
                // Root importer FUN_fffffc00000066dc snapshots q22 +0x008
                // before firmware_ready. Apple clears both bootstrap words.
                raw.host_zero_0000.0 == 0
                    && raw.host_zero_0008.0 == 0
                    && raw.shared_ptr_4568.0 == q22_state_va
                    && raw.shared_ptr_4570.0 == q22_ring_va
                    && mmu::G15_GART_RANGE7.contains(&q22_state_va)
                    && mmu::G15_GART_RANGE7.contains(&q22_ring_va)
                    && q22_ring_empty
                    && raw.host_flag_45c4.0 == 1
                    && raw.kick_channel_qos_valid_c3c8.0 == 0
                    && raw.feature_c3cc.0 == 0
            });

            // Exact fields consumed while q21 +0x14 (firmware_ready) is still 0.
            // G15/G15G's host init-sequence callback is a no-op, so q1 starts
            // with the type-0 terminator. q4 +0x964 is an explicitly zeroed
            // patch-record count, disabling the +0x7f4 register-patch loop.
            // q23 +0x1e8 is likewise explicitly host-zero and gates its only
            // direct pre-ready branch observed in the boot consumer sweep.
            let pre_ready_ok = mgr.initdata.g15_init_sequence.with(|raw, _inner| {
                raw.terminator.value.0 == 0
                    && raw.terminator.register_offset.0 == 0
                    && raw.terminator.shift.0 == 0
                    && raw.terminator.kind.0 == 0
                    && raw.terminator.reserved.0 == 0
            }) && mgr.initdata.g15_globals.with(|raw, _inner| {
                raw.flags_000.0 == 0
                    && raw.zero_004.0 == 0
                    && raw.zero_008.0 == 0
                    && raw.zero_00c.0 == 0
                    && raw.zero_010.0 == 0
                    && raw.zero_014.0 == 0
                    && raw.zero_018.0 == 0
                    && raw.unk_01c.0 == 0
                    && raw.relaxed_cl_kill_timeout_020.0 == 3000
                    && raw.frg_task_timeout_024.0 == 0
                    && raw.accelerator_config_660_028.0 == 0
                    && raw.accelerator_config_bit0_02c.0 == 1
                    && raw.smart_idle_off_enabled_030.0 == 1
                    && raw.zero_034.0 == 0
                    && raw.constant_038.0 == 0x78
                    && raw.cpms_window_size_03c.0 == 0
                    && raw.cpms_tfca_size_040.0 == 0
                    && raw.zero_044.0 == 0
                    && raw.kick_channel_qos_arg2_048.0 == 0
                    && raw.kick_channel_qos_arg1_04c.0 == 0
                    && raw.unk_050 == 0xffff
                    && raw.unk_052 == 0x28
                    && raw.unk_054 == 0xffff
                    && raw.zero_056.0 == 0
                    && raw.low2_clear_05a.0 == 1
                    && raw.cswitch_timer_multiplier_05e.0 == 1
                    && raw.cdm_cswitch_mode_change_062.0 == 0
                    && raw.command_submission_enabled_070.load(Ordering::Acquire) == 0
                    && raw.pending_submissions_074.load(Ordering::Acquire) == 0
                    && raw.gpu_max_power_078.0 == 22301
                    && raw.power_interface_1_target_07c.0 == 800
                    && raw.power_interface_2_target_080.0 == 800
                    && raw.perf_state_cap_x100_08c.0 == 800
                    && raw.performance_target_090.0 == 0
                    && raw.performance_transfer_output_094.0 == 0
                    && raw.performance_boost_min_util_098.0 == 0
                    && raw.performance_boost_ce_step_09c.0 == 0
                    && raw.performance_reset_iters_0a0.0 == 0
                    && raw.performance_boost_min_util_valid_0a4 == 0
                    && raw.conflict_scan_enable_26f == 3
                    && raw.smart_idle_standby_timer_us_7a8.0 == 700
                    && raw.smart_idle_prob_init_val_7ac.to_bits() == 1.0f32.to_bits()
                    && raw.smart_idle_fn_hit_7b0.to_bits() == 0.8f32.to_bits()
                    && raw.smart_idle_fi_hit_7b4.to_bits() == 0.2f32.to_bits()
                    && raw.smart_idle_fn_miss_7b8.to_bits() == 0.9f32.to_bits()
                    && raw.smart_idle_fi_miss_7bc.to_bits() == 0.1f32.to_bits()
                    && raw.smart_idle_nei_hit_7c0.to_bits() == 0.25f32.to_bits()
                    && raw.smart_idle_min_confidence_7c4.to_bits() == 0.7f32.to_bits()
                    && raw.smart_idle_high_confidence_7c8.to_bits() == 0.9f32.to_bits()
                    && raw.smart_idle_reset_iterations_7cc.0 == 6
                    && raw.ut_engagement_enabled_7d0.0 == *crate::module_parameters::g15_ut_engagement.value()
                    && raw.clvr_engagement_enabled_7d4.0 == 1
                    && raw.gpu_keepalive_perf_mode_threshold_7d8.0 == 100
                    && raw.gpu_keepalive_off_mode_threshold_7dc.0 == 100
                    && raw.boot_patch_record_count_964.0 == 0
                    && raw.boot_patch_count_zero_968.0 == 0
                    && raw.display_pm_timestamp_96c.0 == 0
                    && raw.display_pm_interval_974.0 == 0
                    && raw.progress_check_interval_3d_97c.0 == 40
                    && raw.progress_check_interval_ta_980.0 == 10
                    && raw.progress_check_interval_cl_984.0 == 250
                    && raw.unk_988.0 == 1
                    && raw.unk_98c.0 == 1
                    && raw.unk_990.0 == 100
                    && raw.unk_994.0 == 1
                    && raw.gpu_idle_off_delay_ms_9a0.0 == crate::initdata::g15_idle_off_delay_ms()
                    && raw.fender_idle_off_delay_ms_9a4.0 == 40
                    && raw.fw_early_wake_timeout_ms_9a8.0 == 5
                    && raw.gvdm_timer_interval_9ac.0 == 0
                    && raw.cl_context_switch_timeout_9b0.0 == 0x28
                    && raw.cl_kill_timeout_9b4.0 == 0x32
                    && raw.zero_9b8.0 == 0
                    && raw.cdm_backoff_timeout_9bc == 4
                    && raw.table_selector_9dd.0 == 0
                    && raw.zero_de5.0 == 0
                    && raw.gpu_keepalive_override_de9.0 == 0
                    && raw.gfxc_keepalive_override_ded.0 == 0
                    && raw.gpu_keepalive_perf_mode_threshold_override_df1.0 == 0
                    && raw.gpu_keepalive_off_mode_threshold_override_df5.0 == 0
                    && raw.soft_fault_settings_df9.0 == 3
            }) && mgr.initdata.g15_q21.with(|raw, _inner| {
                raw.host_flags == 0
                    && raw.banner_guard.load(Ordering::Relaxed) == 1
                    && raw.busy.load(Ordering::Relaxed) == 0
                    && raw.firmware_ready.load(Ordering::Relaxed) == 0
                    && raw.power_state.load(Ordering::Relaxed) == 0
            }) && mgr.initdata.g15_q23.with(|raw, _inner| {
                raw.snapshot_update_158.0 == 0
                    && raw.snapshot_15c.0 == 1
                    && raw.snapshot_160.0 == 500
                    && raw.snapshot_164.0 == 5
                    && raw.snapshot_168.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_170.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_178.0 == 0x0000_0bb8_0000_30d4
                    && raw.snapshot_180.0 == 0x0000_0bb8_0000_0bb8
                    && raw.snapshot_188.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_190.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_198.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_1a0.0 == 0x0000_30d4_0000_30d4
                    && raw.snapshot_1a8.0 == 1
                    && raw.tuning_update_1d0 == 0
                    && raw.host_zero_1e8.0 == 0
            });

            let tx_ring_ok = |r: &fw::initdata::raw::G15TxChannelRing| {
                let read = r.read_ptr.0;
                read != 0
                    && r.write_ptr_shadow.0 == read + 0x10
                    && r.write_ptr.0 == read + 0x20
                    && r.ring.0 != 0
            };

            let persistent_time_ok = mgr
                .initdata
                .runtime_pointers
                .g15_persistent_time
                .with(|raw, _inner| {
                    raw.initialized.load(Ordering::Relaxed) == 0
                        && raw.values.iter().all(|v| v.0 == 0)
                        && raw.tail_84.0 == 0
                });

            let wrapper_ok = mgr.initdata.runtime_pointers.with(|raw, _inner| {
                let pipes_ok = raw.pipes.iter().all(|p| {
                    tx_ring_ok(&p.vtx) && tx_ring_ok(&p.frag) && tx_ring_ok(&p.comp)
                });

                // Consumer-driven pre-ready wrapper invariants. The root importer
                // binds q3 as this 0x490-byte object; nested boot helpers consume
                // these fields before q21 +0x14 becomes firmware_ready=1.
                // Read the packed GPU pointers exactly as firmware-visible qwords.
                let wrapper_base = raw as *const _ as *const u8;
                let ptr_000 = u64::from_le(unsafe {
                    core::ptr::read_unaligned(wrapper_base.add(0x000) as *const u64)
                });
                let ptr_010 = u64::from_le(unsafe {
                    core::ptr::read_unaligned(wrapper_base.add(0x010) as *const u64)
                });

                ptr_000 == hwdata_b_va
                    && raw.g15_fwbrn_table.0 == persistent_time_va
                    && ptr_010 == persistent_time_va
                    && persistent_time_ok
                    && pipes_ok
                    && tx_ring_ok(&raw.device_control)
                    && raw.event.state.is_some()
                    && raw.event.ring.is_some()
                    && raw.fw_log.state.is_some()
                    && raw.fw_log.ring.is_some()
                    && raw.ktrace.state.is_some()
                    && raw.ktrace.ring.is_some()
                    && raw.stats.state.is_some()
                    && raw.stats.ring.is_some()
                    && raw.fwlog_buf.is_some()
                    // FUN_fffffc000003da5c exits before touching FWLog backing
                    // while this Apple-explicit bootstrap gate is zero.
                    && raw.fwlog_enabled_230 == 0
                    && raw.g15_hwds_counters.0 == hwds_va
                    // FUN_fffffc000000f34c directly consumes +0x2b0 and +0x2c0.
                    // The adjacent FW-VA aliases are exact host-image invariants;
                    // convertGPUVAToFWVA() is identity on this G15 host.
                    && raw.g15_pb_desc_addr.0 == pb_desc_va
                    && raw.g15_pb_desc_fw_addr.0 == pb_desc_va
                    && raw.g15_uma_page_pool_desc_addr.0 == uma_desc_va
                    && raw.g15_uma_page_pool_desc_fw_addr.0 == uma_desc_va
                    // FUN_fffffc000000f34c indexes wrapper[0x5a] == +0x2d0;
                    // FUN_fffffc0000018864 directly reads +0x2d4.
                    && raw.g15_usc_max_tgmem == 4
                    && raw.g15_zero_2d4 == 0
                    // FUN_fffffc0000006908 dereferences +0x441 as HwDataA.
                    && raw.g15_ptr_441.0 == hwdata_a_va
                    && raw.g15_zero_449.0 == 0
                    && raw.g15_zero_451.0 == 0
            });

            let bufmgr_ok = mgr
                .initdata
                .runtime_pointers
                .buffer_mgr_ctl_low_mapping
                .is_some()
                && mgr
                    .initdata
                    .runtime_pointers
                    .buffer_mgr_ctl_high_mapping
                    .is_some();

            let hwdataa_ok = mgr.initdata.runtime_pointers.hwdata_a.with(|raw, _inner| {
                let bytes = unsafe {
                    core::slice::from_raw_parts(
                        raw as *const _ as *const u8,
                        core::mem::size_of_val(raw),
                    )
                };
                // R46: the power state is generated from the ADT, fuses and
                // T8122 constants. The R45 native tables remain only as the
                // reference here. Firmware owns temp_c (+0x1c4) and six
                // +0x1048-block counters at runtime; the host leaves them zero.
                const FIRMWARE_OWNED: [usize; 7] =
                    [0x1c4, 0x14d4, 0x1510, 0x1538, 0x154c, 0x1574, 0x15b0];
                let mut checked = 0usize;
                for &(offset, expected) in initdata::G15_J613_HWDATA_A_STATIC_WORDS {
                    if FIRMWARE_OWNED.contains(&offset) {
                        continue;
                    }
                    let actual =
                        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                    if actual != expected {
                        dev_err!(
                            dev.as_ref(),
                            "T8122 G15 generated HwDataA differs from R45 reference at {:#x}: actual={:#010x} expected={:#010x}\n",
                            offset,
                            actual,
                            expected
                        );
                        return false;
                    }
                    checked += 1;
                }
                dev_info!(
                    dev.as_ref(),
                    "T8122 G15 generated HwDataA matches R45 reference ({} words)\n",
                    checked
                );
                true
            });

            // Validate the complete first-read HwDataB image that is known
            // mechanically for J615: chip identity, the bounded native power
            // transplant, all 31 firmware MMIO descriptors, and the exact
            // G15 startup suffix. The core/UAT block below +0xb58 remains
            // Linux-owned and is validated separately below.
            let io_mapping_count = |skip_omitted: bool| -> usize {
                cfg.io_mappings
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !(skip_omitted && g15_io_mapping_omitted(*i)))
                    .filter_map(|(_, map)| map.as_ref())
                    .map(|map| {
                        let dies = if map.per_die { cfg.num_dies as usize } else { 1 };
                        map.count * dies
                    })
                    .sum()
            };
            let expected_io_mapping_count = io_mapping_count(false);

            let hwdatab_ok = mgr.initdata.runtime_pointers.hwdata_b.with(|raw, _inner| {
                let bytes = unsafe {
                    core::slice::from_raw_parts(
                        raw as *const _ as *const u8,
                        core::mem::size_of_val(raw),
                    )
                };
                let mut perf_ok = true;
                for &(offset, expected) in initdata::G15_J613_HWDATA_B_POWER_WORDS {
                    let actual =
                        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                    if actual != expected {
                        dev_err!(
                            dev.as_ref(),
                            "T8122 G15 generated HwDataB differs from R45 reference at {:#x}: actual={:#010x} expected={:#010x}\n",
                            offset,
                            actual,
                            expected
                        );
                        perf_ok = false;
                        break;
                    }
                }

                let mut map_ok = raw.io_mappings.len() == cfg.io_mappings.len();
                for (i, rec) in raw.io_mappings.iter().enumerate() {
                    if let Some(map) = cfg.io_mappings[i].as_ref().filter(|_| !g15_io_mapping_omitted(i)) {
                        let dies = if map.per_die { cfg.num_dies as usize } else { 1 };
                        let expected_total = map.size * map.count * dies;
                        let off = map.base & mmu::UAT_PGMSK;
                        map_ok &= rec.phys_addr.0 == map.base as u64;
                        map_ok &= rec.virt_addr.0 != 0;
                        map_ok &= (rec.virt_addr.0 & mmu::UAT_PGMSK as u64) == off as u64;
                        map_ok &= rec.total_size as usize == expected_total;
                        map_ok &= rec.element_size as usize == map.size;
                        map_ok &= rec.readwrite.0 == map.writable as u64;
                    } else {
                        map_ok &= rec.phys_addr.0 == 0;
                        map_ok &= rec.virt_addr.0 == 0;
                        map_ok &= rec.total_size == 0;
                        map_ok &= rec.element_size == 0;
                        map_ok &= rec.readwrite.0 == 0;
                    }
                }

                let tail = &raw.g15_startup_17ec;
                let tail_bytes = unsafe {
                    core::slice::from_raw_parts(
                        tail as *const _ as *const u8,
                        core::mem::size_of_val(tail),
                    )
                };
                let expected_tail_words: [u32; 29] = [
                    0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0,
                    0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff,
                    0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff,
                    0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff,
                    0, 0, 0, 0, 1, 0,
                ];
                let mut expected_tail = [0u8; 0x74];
                for (i, word) in expected_tail_words.into_iter().enumerate() {
                    expected_tail[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
                let tail_ok = tail_bytes == expected_tail;

                raw.chip_id == 0x8122
                    && raw.unk_454 == 2
                    && raw.unk_458 == 0
                    && raw.unk_45c == 4
                    && raw.base_clock_khz == 24_000
                    && raw.power_sample_period == 1
                    // Exact G15 UAT/GPTBAT + core-config header consumed by
                    // RTKit-2419 firmware. The GPTBAT base is dynamic but must
                    // be the physical base of Linux's ttbs region and 16 KiB aligned.
                    && raw.g15_zero_b38 == 0
                    && raw.g15_zero_b3c == 0
                    && raw.g15_uat_mode_b40 == 1
                    && raw.uat_ttb_base.0 == mgr.dyncfg.uat_ttb_base
                    && raw.uat_ttb_base.0 != 0
                    && (raw.uat_ttb_base.0 & mmu::UAT_PGMSK as u64) == 0
                    && raw.gpu_core_id == cfg.gpu_core as u32
                    && raw.gpu_rev_id == hw::GpuRevisionID::C0 as u32
                    && raw.num_cores == mgr.dyncfg.id.num_cores * mgr.dyncfg.id.num_clusters
                    // Physical HwDataB +0xad0 is source field unk_4f8 on G15.
                    && raw.unk_4f8 == 1
                    // Firmware pre-ready qword at +0x17e4 remains allocation-zero.
                    && raw.g15_tail_1794.pre_ready_17e4.0 == 0
                    && raw.num_frags == mgr.dyncfg.id.num_frags * mgr.dyncfg.id.num_clusters
                    && perf_ok
                    && map_ok
                    && tail_ok
            });

            let mappings_ok = cfg.io_mappings.len() == 0x1f
                && cfg.sram_base.is_none()
                && cfg.sram_size.is_none()
                && expected_io_mapping_count == 13
                && mgr.io_mappings.len() == io_mapping_count(true);

            if !(root_ok && q22_ok && pre_ready_ok && wrapper_ok && bufmgr_ok && hwdataa_ok && hwdatab_ok && mappings_ok) {
                dev_err!(
                    dev.as_ref(),
                    "T8122 G15 pre-RTKit manager validation failed: root={} q22={} pre_ready={} wrapper={} bufmgr={} hwdataa={} hwdatab={} mappings={}\n",
                    root_ok,
                    q22_ok,
                    pre_ready_ok,
                    wrapper_ok,
                    bufmgr_ok,
                    hwdataa_ok,
                    hwdatab_ok,
                    mappings_ok
                );
                return Err(EIO);
            }

            dev_info!(
                dev.as_ref(),
                "T8122 G15 pre-RTKit manager PASS (InitData {:#x}, wrapper {:#x}, q22 {:#x}, q22 ctl {:#x}/{:#x}; root + pre-ready q1/q4/q21/q23 gates + HwDataB GPTBAT/core/scalars/perf + 31 MMIO records/13 maps + G15 startup exact; dropping before RtKit::new/MSG_INIT\n",
                initdata_va,
                wrapper_va,
                q22_va,
                q22_state_va,
                q22_ring_va
            );

            Ok(mgr)
        }
    }

    /// G15 bring-up checkpoint: validate and discard the exact pre-RTKit manager.
    pub(crate) fn manager_preflight(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<()> {
        let mgr = Self::build_validated_pre_rtkit(dev, res, cfg)?;
        #[ver(G == G15)]
        {
            mgr.initdata
                .g15_mapping_notifier
                .lock()
                .preflight_roundtrip()?;
            dev_info!(
                dev.as_ref(),
                "T8122 G15 q22 native mapping encoder PASS (map/unmap bytes + DMB-before-write-index publication; ring restored empty)\n"
            );
        }
        core::mem::drop(mgr);
        Ok(())
    }

    /// G15 bring-up checkpoint: complete RTKit management, then start the
    /// firmware and doorbell application endpoints without sending InitData,
    /// device-control traffic, a doorbell, or MSG_INIT. RTKit is destroyed
    /// again before ASC is stopped by the caller.
    pub(crate) fn rtkit_endpoint_preflight(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<()> {
        #[ver(G != G15)]
        {
            let _ = (dev, res, cfg);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            // Validate the exact manager object that is about to enter RTKit.
            let mgr = Arc::from(Self::build_validated_pre_rtkit(dev, res, cfg)?);
            let rtkit = rtkit::RtKit::<GpuManager::ver>::new(
                dev.as_ref().as_ref(),
                None,
                0,
                mgr.clone(),
            )?;
            *mgr.rtkit.lock() = Some(rtkit);

            let (fw_ep, doorbell_ep) = {
                let mut guard = mgr.rtkit.lock();
                let mut rtk = guard.as_mut().as_pin_mut().ok_or(EIO)?;

                // Complete RTKit management/system-endpoint boot first.
                rtk.as_mut().boot()?;
                let fw = rtk.as_mut().has_endpoint(EP_FIRMWARE);
                let doorbell = rtk.as_mut().has_endpoint(EP_DOORBELL);
                if !fw || !doorbell {
                    return Err(EIO);
                }

                // m1n1 starts these endpoints before it builds InitData. The
                // RTKit core sends only STARTEP management messages here; no
                // InitData address or application payload is sent.
                rtk.as_mut().start_endpoint(EP_FIRMWARE)?;
                rtk.as_mut().start_endpoint(EP_DOORBELL)?;
                (fw, doorbell)
            };

            let q21_untouched = mgr.initdata.g15_q21.with(|raw, _inner| {
                raw.busy.load(Ordering::Relaxed) == 0
                    && raw.firmware_ready.load(Ordering::Relaxed) == 0
                    && raw.power_state.load(Ordering::Relaxed) == 0
            });
            let crashed = mgr.crashed.load(Ordering::Relaxed);

            if !fw_ep || !doorbell_ep || !q21_untouched || crashed {
                dev_err!(
                    dev.as_ref(),
                    "T8122 G15 RTKit endpoint-start validation failed: fw_ep={} doorbell_ep={} q21_untouched={} crashed={}\n",
                    fw_ep,
                    doorbell_ep,
                    q21_untouched,
                    crashed
                );
                return Err(EIO);
            }

            dev_info!(
                dev.as_ref(),
                "T8122 G15 RTKit endpoint-start PASS (EP20 firmware + EP21 doorbell started; no InitData/device-control/doorbell/MSG_INIT; q21 untouched); destroying RTKit\n"
            );

            // Stop mailbox RX and release any RTKit system buffers before the
            // manager/UAT disappear. The caller stops ASC immediately after.
            let rtkit = mgr.rtkit.lock().take();
            core::mem::drop(rtkit);
            core::mem::drop(mgr);
            Ok(())
        }
    }

    /// G15 first-handoff checkpoint: send only the InitData MSG_INIT on EP20,
    /// observe the firmware-owned q21 ready transition, then destroy RTKit.
    /// No EP21 application payload, device-control doorbell, firmware kick, DRM
    /// registration, or GPU work submission is permitted in this probe.
    pub(crate) fn first_msg_init_preflight(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<()> {
        #[ver(G != G15)]
        {
            let _ = (dev, res, cfg);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            // The exact manager object that will be published to firmware must
            // itself pass the complete byte-exact pre-ready validator.
            let mgr = Arc::from(Self::build_validated_pre_rtkit(dev, res, cfg)?);
            mgr.g15_init_preflight.store(true, Ordering::Relaxed);
            mgr.g15_preflight_rx_doorbells.store(0, Ordering::Relaxed);
            mgr.g15_preflight_unknown_messages.store(0, Ordering::Relaxed);

            let rtkit = rtkit::RtKit::<GpuManager::ver>::new(
                dev.as_ref().as_ref(),
                None,
                0,
                mgr.clone(),
            )?;
            *mgr.rtkit.lock() = Some(rtkit);

            let probe_result = (|| -> Result<(u64, u64, u32, u32, u32)> {
                let initdata_va = mgr.initdata.gpu_va().get();

                {
                    let mut guard = mgr.rtkit.lock();
                    let mut rtk = guard.as_mut().as_pin_mut().ok_or(EIO)?;

                    rtk.as_mut().boot()?;
                    if !rtk.as_mut().has_endpoint(EP_FIRMWARE)
                        || !rtk.as_mut().has_endpoint(EP_DOORBELL)
                    {
                        return Err(EIO);
                    }
                    rtk.as_mut().start_endpoint(EP_FIRMWARE)?;
                    rtk.as_mut().start_endpoint(EP_DOORBELL)?;
                }

                let bootstrap_ok = mgr.initdata.g15_q21.with(|raw, _inner| {
                    raw.banner_guard.load(Ordering::Relaxed) == 1
                        && raw.busy.load(Ordering::Relaxed) == 0
                        && raw.firmware_ready.load(Ordering::Relaxed) == 0
                        && raw.power_state.load(Ordering::Relaxed) == 0
                });
                if !bootstrap_ok || mgr.crashed.load(Ordering::Relaxed) {
                    return Err(EIO);
                }

                // This is the sole application TX in E012. In particular, do
                // not ring EP21 device-control or KICKFW after publication.
                {
                    let mut guard = mgr.rtkit.lock();
                    let mut rtk = guard.as_mut().as_pin_mut().ok_or(EIO)?;
                    rtk.as_mut().send_message(
                        EP_FIRMWARE,
                        MSG_INIT | (initdata_va & INIT_DATA_MASK),
                    )?;
                }

                let start = Instant::<Monotonic>::now();
                const READY_TIMEOUT: Delta = Delta::from_millis(1000);
                loop {
                    if mgr.crashed.load(Ordering::Relaxed) {
                        return Err(EIO);
                    }
                    let ready = mgr.initdata.g15_q21.with(|raw, _inner| {
                        raw.firmware_ready.load(Ordering::Relaxed)
                    });
                    if ready == 1 {
                        break;
                    }
                    if start.elapsed() >= READY_TIMEOUT {
                        return Err(ETIMEDOUT);
                    }
                    fsleep(Delta::from_millis(1));
                }

                // Give the post-ready thread/EP21-registration tail a bounded
                // window to surface an immediate crash or unexpected RTKit app
                // message without sending any host follow-on traffic.
                fsleep(Delta::from_millis(20));

                let (busy, ready, power_state) = mgr.initdata.g15_q21.with(|raw, _inner| {
                    (
                        raw.busy.load(Ordering::Relaxed),
                        raw.firmware_ready.load(Ordering::Relaxed),
                        raw.power_state.load(Ordering::Relaxed),
                    )
                });
                let rx_doorbells = mgr
                    .g15_preflight_rx_doorbells
                    .load(Ordering::Relaxed);
                let unknown = mgr
                    .g15_preflight_unknown_messages
                    .load(Ordering::Relaxed);

                if ready != 1 || mgr.crashed.load(Ordering::Relaxed) || unknown != 0 {
                    return Err(EIO);
                }

                Ok((initdata_va, rx_doorbells, busy, ready, power_state))
            })();

            // Always stop mailbox RX/release RTKit buffers before dropping the
            // manager. The caller stops ASC immediately after this function.
            let rtkit = mgr.rtkit.lock().take();
            core::mem::drop(rtkit);
            mgr.g15_init_preflight.store(false, Ordering::Relaxed);

            match probe_result {
                Ok((initdata_va, rx_doorbells, busy, ready, power_state)) => {
                    dev_info!(
                        dev.as_ref(),
                        "T8122 G15 first MSG_INIT PASS (InitData {:#x}; q21 busy={} ready={} power={}; EP20 RX doorbells={}; no EP21 TX/device-control/kick); RTKit destroyed\n",
                        initdata_va,
                        busy,
                        ready,
                        power_state,
                        rx_doorbells
                    );
                    core::mem::drop(mgr);
                    Ok(())
                }
                Err(e) => {
                    let (busy, ready, power_state) = mgr.initdata.g15_q21.with(|raw, _inner| {
                        (
                            raw.busy.load(Ordering::Relaxed),
                            raw.firmware_ready.load(Ordering::Relaxed),
                            raw.power_state.load(Ordering::Relaxed),
                        )
                    });
                    let rx_doorbells = mgr
                        .g15_preflight_rx_doorbells
                        .load(Ordering::Relaxed);
                    let unknown = mgr
                        .g15_preflight_unknown_messages
                        .load(Ordering::Relaxed);
                    let crashed = mgr.crashed.load(Ordering::Relaxed);
                    dev_err!(
                        dev.as_ref(),
                        "T8122 G15 first MSG_INIT preflight failed: {:?} (q21 busy={} ready={} power={}; EP20 RX doorbells={}; unknown={}; crashed={})\n",
                        e,
                        busy,
                        ready,
                        power_state,
                        rx_doorbells,
                        unknown,
                        crashed
                    );
                    core::mem::drop(mgr);
                    Err(e)
                }
            }
        }
    }

    /// G15 production-bootstrap/RX checkpoint: exercise the normal GpuManager
    /// new() -> init() pair, then enable the real Event/FWLog/KTrace/Stats RX
    /// callback path for a bounded idle window. Destroy the manager before DRM
    /// registration or any GPU work is possible.
    pub(crate) fn production_init_preflight(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
    ) -> Result<()> {
        #[ver(G != G15)]
        {
            let _ = (dev, res, cfg);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let mgr = Self::new(dev, res, cfg)?;
            mgr.g15_init_preflight.store(true, Ordering::Relaxed);
            mgr.g15_preflight_rx_doorbells.store(0, Ordering::Relaxed);
            mgr.g15_preflight_unknown_messages.store(0, Ordering::Relaxed);

            let probe_result = (|| -> Result<(u64, u64, u32, u32, u32)> {
                let initdata_va = mgr.initdata.gpu_va().get();
                let bootstrap_ok = mgr.initdata.g15_q21.with(|raw, _inner| {
                    raw.banner_guard.load(Ordering::Relaxed) == 1
                        && raw.busy.load(Ordering::Relaxed) == 0
                        && raw.firmware_ready.load(Ordering::Relaxed) == 0
                        && raw.power_state.load(Ordering::Relaxed) == 0
                });
                if !bootstrap_ok || mgr.crashed.load(Ordering::Relaxed) {
                    return Err(EIO);
                }

                // Exercise the actual production initializer. Its G15 branch
                // prequeues the native zero-payload DeviceControl 0x13, sends
                // EP20 MSG_INIT, and waits for q21 firmware_ready.
                GpuManager::init(mgr.as_ref())?;

                // Drain any bootstrap RX records once while asynchronous RTKit
                // callbacks are still telemetry-only. This exercises the exact
                // G15 Event/FWLog/KTrace/Stats parsers without racing a callback.
                {
                    let mut ch = mgr.rx_channels.lock();
                    ch.fw_log.poll();
                    ch.ktrace.poll();
                    ch.stats.poll();
                    ch.event.poll();
                }

                mgr.g15_preflight_rx_doorbells.store(0, Ordering::Relaxed);
                mgr.g15_preflight_unknown_messages.store(0, Ordering::Relaxed);

                // E014 bounded normal-RX window. Firmware is idle and this
                // checkpoint submits no EP21 traffic or GPU work; only the real
                // production EP20 receive callback is enabled for 500 ms.
                mgr.g15_init_preflight.store(false, Ordering::Release);
                fsleep(Delta::from_millis(500));

                // Quiesce new callbacks before the final snapshot/drain, then
                // leave telemetry-only mode set until RTKit is destroyed.
                mgr.g15_init_preflight.store(true, Ordering::Release);
                fsleep(Delta::from_millis(5));
                {
                    let mut ch = mgr.rx_channels.lock();
                    ch.fw_log.poll();
                    ch.ktrace.poll();
                    ch.stats.poll();
                    ch.event.poll();
                }

                let (busy, ready, power_state) = mgr.initdata.g15_q21.with(|raw, _inner| {
                    (
                        raw.busy.load(Ordering::Relaxed),
                        raw.firmware_ready.load(Ordering::Relaxed),
                        raw.power_state.load(Ordering::Relaxed),
                    )
                });
                let rx_doorbells = mgr
                    .g15_preflight_rx_doorbells
                    .load(Ordering::Relaxed);
                let unknown = mgr
                    .g15_preflight_unknown_messages
                    .load(Ordering::Relaxed);

                if ready != 1 || mgr.crashed.load(Ordering::Relaxed) || unknown != 0 {
                    return Err(EIO);
                }

                Ok((initdata_va, rx_doorbells, busy, ready, power_state))
            })();

            // Always stop mailbox RX/release RTKit buffers before the manager
            // and its UAT allocations disappear. The caller stops ASC next.
            let rtkit = mgr.rtkit.lock().take();
            core::mem::drop(rtkit);
            mgr.g15_init_preflight.store(false, Ordering::Relaxed);

            match probe_result {
                Ok((initdata_va, rx_doorbells, busy, ready, power_state)) => {
                    dev_info!(
                        dev.as_ref(),
                        "T8122 G15 production init + normal RX PASS (InitData {:#x}; q21 busy={} ready={} power={}; normal EP20 RX doorbells={}; native DeviceControl 0x13 prequeued; no unknown messages/EP21 doorbell/kick); RTKit destroyed\n",
                        initdata_va,
                        busy,
                        ready,
                        power_state,
                        rx_doorbells
                    );
                    core::mem::drop(mgr);
                    Ok(())
                }
                Err(e) => {
                    let (busy, ready, power_state) = mgr.initdata.g15_q21.with(|raw, _inner| {
                        (
                            raw.busy.load(Ordering::Relaxed),
                            raw.firmware_ready.load(Ordering::Relaxed),
                            raw.power_state.load(Ordering::Relaxed),
                        )
                    });
                    let rx_doorbells = mgr
                        .g15_preflight_rx_doorbells
                        .load(Ordering::Relaxed);
                    let unknown = mgr
                        .g15_preflight_unknown_messages
                        .load(Ordering::Relaxed);
                    let crashed = mgr.crashed.load(Ordering::Relaxed);
                    dev_err!(
                        dev.as_ref(),
                        "T8122 G15 production init preflight failed: {:?} (q21 busy={} ready={} power={}; EP20 RX doorbells={}; unknown={}; crashed={})\n",
                        e,
                        busy,
                        ready,
                        power_state,
                        rx_doorbells,
                        unknown,
                        crashed
                    );
                    core::mem::drop(mgr);
                    Err(e)
                }
            }
        }
    }

    /// Return a mutable reference to the initdata member
    fn initdata_mut(
        self: Pin<&mut Self>,
    ) -> &mut fw::types::GpuObject<fw::initdata::InitData::ver> {
        // SAFETY: initdata does not require structural pinning.
        unsafe { &mut self.get_unchecked_mut().initdata }
    }

    /// Return a mutable reference to the io_mappings member
    fn io_mappings_mut(self: Pin<&mut Self>) -> &mut KVec<mmu::KernelMapping> {
        // SAFETY: io_mappings does not require structural pinning.
        unsafe { &mut self.get_unchecked_mut().io_mappings }
    }

    /// Allocate an MMIO iova range
    fn alloc_mmio_iova(self: Pin<&mut Self>, size: usize) -> u64 {
        // SAFETY: next_mmio_iova does not require structural pinning.
        let next_ref = unsafe { &mut self.get_unchecked_mut().next_mmio_iova };

        let addr = *next_ref;
        let next = addr + (size + mmu::UAT_PGSZ) as u64;

        assert!(next <= IOVA_KERN_MMIO_RANGE.end);

        *next_ref = next;

        addr
    }

    /// Build the entire GPU InitData structure tree and return it as a boxed GpuObject.
    fn make_initdata(
        dev: &AsahiDevice,
        cfg: &'static hw::HwConfig,
        dyncfg: &hw::DynConfig,
        alloc: &mut KernelAllocators,
        g15_shared_bank1: Option<mmu::G15SharedBank1>,
    ) -> Result<KBox<fw::types::GpuObject<fw::initdata::InitData::ver>>> {
        let mut builder = initdata::InitDataBuilder::ver::new(
            dev,
            alloc,
            cfg,
            dyncfg,
            g15_shared_bank1,
        );
        builder.build()
    }

    /// Create a fresh boxed Uat instance.
    ///
    /// Force disable inlining to avoid blowing up the stack.
    #[inline(never)]
    fn make_uat(dev: &AsahiDevice, cfg: &'static hw::HwConfig) -> Result<KBox<mmu::Uat>> {
        // G14X has a new thing in the Scene structure that unfortunately requires
        // write access from user contexts. Hopefully it's not security-sensitive.
        #[ver(G >= G14X)]
        let map_kernel_to_user = true;
        #[ver(G < G14X)]
        let map_kernel_to_user = false;

        Ok(KBox::new(
            mmu::Uat::new(dev, cfg, map_kernel_to_user)?,
            GFP_KERNEL,
        )?)
    }

    /// Actually create the final GpuManager instance, as a UniqueArc.
    ///
    /// Force disable inlining to avoid blowing up the stack.
    #[inline(never)]
    fn make_mgr(
        dev: &AsahiDevice,
        cfg: &'static hw::HwConfig,
        dyncfg: KBox<hw::DynConfig>,
        uat: KBox<mmu::Uat>,
        mut alloc: KernelAllocators,
        event_manager: Arc<event::EventManager>,
        initdata: KBox<fw::types::GpuObject<fw::initdata::InitData::ver>>,
    ) -> Result<Pin<UniqueArc<GpuManager::ver>>> {
        let mut pipes = PipeChannels::ver {
            vtx: KVec::new(),
            frag: KVec::new(),
            comp: KVec::new(),
        };

        for _i in 0..=NUM_PIPES - 1 {
            pipes.vtx.push(
                KBox::pin_init(
                    new_mutex!(channel::PipeChannel::ver::new(dev, &mut alloc)?, "pipe_vtx",),
                    GFP_KERNEL,
                )?,
                GFP_KERNEL,
            )?;
            pipes.frag.push(
                KBox::pin_init(
                    new_mutex!(
                        channel::PipeChannel::ver::new(dev, &mut alloc)?,
                        "pipe_frag",
                    ),
                    GFP_KERNEL,
                )?,
                GFP_KERNEL,
            )?;
            pipes.comp.push(
                KBox::pin_init(
                    new_mutex!(
                        channel::PipeChannel::ver::new(dev, &mut alloc)?,
                        "pipe_comp",
                    ),
                    GFP_KERNEL,
                )?,
                GFP_KERNEL,
            )?;
        }

        #[ver(G != G15)]
        let fwctl_channel = channel::FwCtlChannel::new(dev, &mut alloc)?;

        let buffer_mgr = buffer::BufferManager::ver::new()?;
        let event_manager_clone = event_manager.clone();
        let buffer_mgr_clone = buffer_mgr.clone();
        let alloc_ref = &mut alloc;
        let rx_channels = KBox::init(
            try_init!(RxChannels::ver {
                event: channel::EventChannel::ver::new(
                    dev,
                    alloc_ref,
                    event_manager_clone,
                    buffer_mgr_clone,
                )?,
                fw_log: channel::FwLogChannel::new(dev, alloc_ref)?,
                ktrace: channel::KTraceChannel::new(dev, alloc_ref)?,
                stats: channel::StatsChannel::ver::new(dev, alloc_ref)?,
            }),
            GFP_KERNEL,
        )?;

        let alloc_ref = &mut alloc;
        let tx_channels = KBox::init(
            try_init!(TxChannels::ver {
                device_control: channel::DeviceControlChannel::ver::new(dev, alloc_ref)?,
            }),
            GFP_KERNEL,
        )?;

        #[ver(G == G15)]
        let g15_uma = buffer::G15DeviceUmaOwnerState::new_device_global()?;
        #[ver(G == G15)]
        let g15_fw_resources = buffer::G15DeviceFirmwareResourceState::new_mapped_device_global(
            dev,
            uat.g15_shared_bank1().ok_or(EINVAL)?,
            initdata.g15_mapping_notifier.arc(),
        )?;

        let x = UniqueArc::pin_init(
            try_pin_init!(GpuManager::ver {
                dev: dev.into(),
                cfg,
                dyncfg: KBox::<hw::DynConfig>::into_inner(dyncfg),
                initdata: KBox::<fw::types::GpuObject<fw::initdata::InitData::ver>>::into_inner(initdata),
                uat: KBox::<mmu::Uat>::into_inner(uat),
                io_mappings: KVec::new(),
                next_mmio_iova: IOVA_KERN_MMIO_RANGE.start,
                rtkit <- new_mutex!(None, "rtkit"),
                crashed: AtomicBool::new(false),
                #[ver(G == G15)]
                g15_init_preflight: AtomicBool::new(false),
                #[ver(G == G15)]
                g15_host_command_submission_enabled: AtomicBool::new(false),
                #[ver(G == G15)]
                g15_preflight_rx_doorbells: AtomicU64::new(0),
                #[ver(G == G15)]
                g15_preflight_unknown_messages: AtomicU64::new(0),
                #[ver(G == G15)]
                g15_counters: G15Counters::new(),
                #[ver(G == G15)]
                g15_uma <- new_mutex!(g15_uma, "g15_uma"),
                #[ver(G == G15)]
                g15_watchdog_snapshot <- new_mutex!(None, "g15_watchdog_snapshot"),
                #[ver(G == G15)]
                g15_fw_resources,
                event_manager,
                alloc <- new_mutex!(alloc, "alloc"),
                #[ver(G != G15)]
                fwctl_channel <- new_mutex!(fwctl_channel, "fwctl_channel"),
                rx_channels <- new_mutex!(KBox::<RxChannels::ver>::into_inner(rx_channels), "rx_channels"),
                tx_channels <- new_mutex!(KBox::<TxChannels::ver>::into_inner(tx_channels), "tx_channels"),
                pipes,
                buffer_mgr,
                ids: Default::default(),
                garbage_contexts <- new_mutex!(KVec::new(), "garbage_contexts"),
            }),
            GFP_KERNEL,
        )?;

        Ok(x)
    }

    fn load_hwdata_blob(dev: &AsahiDevice, name: &CStr, size_name: &CStr) -> Result<KVVec<u8>> {
        let of_node = dev.as_ref().as_ref().of_node().ok_or(EINVAL)?;
        let size: usize = dev
            .as_ref()
            .as_ref().fwnode()
            .ok_or(ENOENT)?
            .property_read::<u32>(size_name)
            .or(0)
            .try_into()?;
        let res = of_node.reserved_mem_region_to_resource_byname(name)?;
        // SAFETY: No dma here, just loading init data.
        let mem = unsafe { Mem::try_new(res, (MemFlag::WB).into())? };
        if size > mem.size() {
            return Err(ENOENT);
        }
        // SAFETY: trusting the bootloader to fill it out correctly
        let blob_sl = unsafe { slice::from_raw_parts(mem.ptr(), size) };
        let mut blob = KVVec::new();
        blob.extend_from_slice(blob_sl, GFP_KERNEL)?;
        Ok(blob)
    }

    /// Fetch and validate the GPU dynamic configuration from the device tree and hardware.
    ///
    /// Force disable inlining to avoid blowing up the stack.
    #[inline(never)]
    fn make_dyncfg(
        dev: &AsahiDevice,
        res: &regs::Resources,
        cfg: &'static hw::HwConfig,
        uat: &mmu::Uat,
    ) -> Result<KBox<hw::DynConfig>> {
        let gpu_id = res.get_gpu_id()?;

        dev_info!(dev.as_ref(), "GPU Information:\n");
        dev_info!(
            dev.as_ref(),
            "  Type: {:?}{:?}\n",
            gpu_id.gpu_gen,
            gpu_id.gpu_variant
        );
        dev_info!(dev.as_ref(), "  Clusters: {}\n", gpu_id.num_clusters);
        dev_info!(
            dev.as_ref(),
            "  Cores: {} ({})\n",
            gpu_id.num_cores,
            gpu_id.num_cores * gpu_id.num_clusters
        );
        dev_info!(
            dev.as_ref(),
            "  Frags: {} ({})\n",
            gpu_id.num_frags,
            gpu_id.num_frags * gpu_id.num_clusters
        );
        dev_info!(
            dev.as_ref(),
            "  GPs: {} ({})\n",
            gpu_id.num_gps,
            gpu_id.num_gps * gpu_id.num_clusters
        );
        dev_info!(dev.as_ref(), "  Core masks: {:#x?}\n", gpu_id.core_masks);
        dev_info!(
            dev.as_ref(),
            "  Active cores: {}\n",
            gpu_id.total_active_cores
        );

        dev_info!(dev.as_ref(), "Getting configuration from device tree...\n");
        let pwr_cfg = hw::PwrConfig::load(dev, cfg)?;
        dev_info!(dev.as_ref(), "Dynamic configuration fetched\n");

        if gpu_id.gpu_gen != cfg.gpu_gen || gpu_id.gpu_variant != cfg.gpu_variant {
            dev_err!(
                dev.as_ref(),
                "GPU type mismatch (expected {:?}{:?}, found {:?}{:?})\n",
                cfg.gpu_gen,
                cfg.gpu_variant,
                gpu_id.gpu_gen,
                gpu_id.gpu_variant
            );
            return Err(EIO);
        }
        if gpu_id.num_clusters > cfg.max_num_clusters {
            dev_err!(
                dev.as_ref(),
                "Too many clusters ({} > {})\n",
                gpu_id.num_clusters,
                cfg.max_num_clusters
            );
            return Err(EIO);
        }
        if gpu_id.num_cores > cfg.max_num_cores {
            dev_err!(
                dev.as_ref(),
                "Too many cores ({} > {})\n",
                gpu_id.num_cores,
                cfg.max_num_cores
            );
            return Err(EIO);
        }
        if gpu_id.num_frags > cfg.max_num_frags {
            dev_err!(
                dev.as_ref(),
                "Too many frags ({} > {})\n",
                gpu_id.num_frags,
                cfg.max_num_frags
            );
            return Err(EIO);
        }
        if gpu_id.num_gps > cfg.max_num_gps {
            dev_err!(
                dev.as_ref(),
                "Too many GPs ({} > {})\n",
                gpu_id.num_gps,
                cfg.max_num_gps
            );
            return Err(EIO);
        }

        let fwnode = dev.as_ref().as_ref().fwnode().ok_or(ENOENT)?;

        Ok(KBox::new(
            hw::DynConfig {
                pwr: pwr_cfg,
                uat_ttb_base: uat.ttb_base(),
                id: gpu_id,
                firmware_version: fwnode
                    .property_read_array_vec(c_str!("apple,firmware-version"), 3)?
                    .or(kernel::kvec![0; 3]?),

                hw_data_a: Self::load_hwdata_blob(
                    dev,
                    c_str!("hw-cal-a"),
                    c_str!("debug,hw-cal-a-size"),
                )
                .unwrap_or(KVVec::new()),
                hw_data_b: Self::load_hwdata_blob(
                    dev,
                    c_str!("hw-cal-b"),
                    c_str!("debug,hw-cal-b-size"),
                )
                .unwrap_or(KVVec::new()),
                hw_globals: Self::load_hwdata_blob(
                    dev,
                    c_str!("globals"),
                    c_str!("debug,globals-size"),
                )
                .unwrap_or(KVVec::new()),
            },
            GFP_KERNEL,
        )?)
    }

    /// Create the global GPU event manager, and return an `Arc<>` to it.
    fn make_event_manager(alloc: &mut KernelAllocators) -> Result<Arc<event::EventManager>> {
        #[ver(G == G15)]
        let g15_zero_based_counters = true;
        #[ver(G != G15)]
        let g15_zero_based_counters = false;
        Ok(Arc::new(
            event::EventManager::new(alloc, g15_zero_based_counters)?,
            GFP_KERNEL,
        )?)
    }

    /// Create a new MMIO mapping and add it to the mappings list in initdata at the specified
    /// index.
    fn iomap(
        this: &mut Pin<UniqueArc<GpuManager::ver>>,
        cfg: &'static hw::HwConfig,
        index: usize,
        map: &hw::IOMapping,
    ) -> Result {
        let dies = if map.per_die {
            cfg.num_dies as usize
        } else {
            1
        };

        let off = map.base & mmu::UAT_PGMSK;
        let base = map.base - off;
        let end = (map.base + map.size + mmu::UAT_PGMSK) & !mmu::UAT_PGMSK;
        let map_size = end - base;

        // Array mappings must be aligned
        assert!((off == 0 && map_size == map.size) || (map.count == 1 && !map.per_die));
        assert!(map.count > 0);

        let iova = this.as_mut().alloc_mmio_iova(map_size * map.count * dies);
        let mut cur_iova = iova;

        for die in 0..dies {
            for i in 0..map.count {
                let phys_off = die * 0x20_0000_0000 + i * map.stride;

                let mapping = this.uat.kernel_vm().map_io(
                    cur_iova,
                    base + phys_off,
                    map_size,
                    if map.writable {
                        mmu::PROT_FW_MMIO_RW
                    } else {
                        mmu::PROT_FW_MMIO_RO
                    },
                )?;

                this.as_mut().io_mappings_mut().push(mapping, GFP_KERNEL)?;
                cur_iova += map_size as u64;
            }
        }

        this.as_mut()
            .initdata_mut()
            .runtime_pointers
            .hwdata_b
            .with_mut(|raw, _| {
                raw.io_mappings[index] = fw::initdata::raw::IOMapping {
                    phys_addr: U64(map.base as u64),
                    virt_addr: U64(iova + off as u64),
                    total_size: (map.size * map.count * dies) as u32,
                    element_size: map.size as u32,
                    readwrite: U64(map.writable as u64),
                };
            });

        Ok(())
    }

    /// Install the dump the watchdog runs for the render now in flight.
    pub(crate) fn g15_set_watchdog_snapshot(&self, f: KBox<dyn Fn() + Send + Sync>) {
        #[ver(G != G15)]
        let _ = f;
        #[ver(G == G15)]
        {
            *self.g15_watchdog_snapshot.lock() = Some(f);
        }
    }

    /// #16 watchdog (`g15_job_timeout_ms`): a job outlived the watchdog and
    /// the firmware never reported a timeout. A hang the firmware misses has
    /// never recovered on G15 and there is no known way to cancel a running
    /// job, so fail-stop exactly as on a firmware crash: fail every pending
    /// job and refuse new work. Nothing firmware-visible is freed; the crashed
    /// teardown paths retain it.
    pub(crate) fn g15_watchdog_fail_stop(&self) {
        if self.crashed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.g15_recovery_snapshot("watchdog");
        #[ver(G == G15)]
        if let Some(snapshot) = self.g15_watchdog_snapshot.lock().as_ref() {
            snapshot();
        }
        dev_err!(
            self.dev.as_ref(),
            "G15 watchdog: job ran past g15_job_timeout_ms with no firmware timeout; failing all jobs, GPU unusable until reboot\n"
        );
        self.event_manager.fail_all(workqueue::WorkError::Timeout);
    }

    /// F2 diagnostic: the q22 shared words +0x4080..+0x45d0 and the whole q4
    /// globals object, as u32s (read volatile, firmware may be writing).
    pub(crate) fn g15_retire_words(&self, out: &mut KVec<u32>) -> Result {
        #[ver(G != G15)]
        let _ = out;
        #[ver(G == G15)]
        {
            self.initdata.g15_q22.with(|raw, _inner| -> Result {
                let base = raw as *const fw::initdata::raw::G15Q22Shared as *const u32;
                for off in (0x4080..0x45d0).step_by(4) {
                    // SAFETY: inside the CPU-mapped q22 object (the recovery
                    // snapshot reads the same range).
                    out.push(unsafe { core::ptr::read_volatile(base.add(off / 4)) }, GFP_KERNEL)?;
                }
                Ok(())
            })?;
            self.initdata.g15_globals.with(|raw, _inner| -> Result {
                let base = raw as *const _ as *const u32;
                for i in 0..core::mem::size_of_val(raw) / 4 {
                    // SAFETY: inside the CPU-mapped q4 globals object.
                    out.push(unsafe { core::ptr::read_volatile(base.add(i)) }, GFP_KERNEL)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    // J613 RGX MMIO: reading the sgx +0xc000..+0xd000 page with the GPU idle
    // or during passing work resets the SoC; single reads while the fragment
    // unit is parked are safe (g2park168-163850, g2init13-175803). Experiment
    // MMIO must be ioremap_np (nonposted).

    /// The firmware is parked in the fragment wait: unit-1 wait bit set,
    /// ready bit clear (a fragment job in flight, GPU powered).
    #[cfg(CONFIG_DEV_COREDUMP)]
    fn g15_fragment_parked(&self) -> bool {
        let mut wait = [0u64; 1];
        let mut ready = [0u64; 1];
        matches!(self.uat.peek_fw_words(0xfffffc00000a8d70, &mut wait), Ok(Some(_)))
            && matches!(self.uat.peek_fw_words(0xfffffc00000a8c78, &mut ready), Ok(Some(_)))
            && wait[0] & 0x2 != 0
            && ready[0] & 0x2 == 0
    }

    /// G2 read-only: every nonzero 32-bit word of the RGX status page
    /// (sgx +0xc000..+0xd000), except +0xc100 (never read) and +0xc128 (may
    /// clear on read; probe 6 reads it).
    pub(crate) fn g15_rgx_page(&self, emit: &mut dyn FnMut(usize, u32)) {
        for off in (0xc000..0xd000).step_by(4) {
            if off == 0xc100 || off == 0xc128 {
                continue;
            }
            let v = self.dev.resources.g15_sgx_peek32(off);
            if v != 0 {
                emit(off, v);
            }
        }
    }

    /// G2 RGX write A/B (`g15_rgx_set_off` nonzero): after a render pair's
    /// publication, wait (50 ms at most) until the TA unit holds an active
    /// item on two consecutive samples while the fragment unit holds none,
    /// then set `(old & !mask) | (val & mask)` at one whitelisted RGX word
    /// through an `ioremap_np` page and read it back. The TA being active is
    /// the powered guard; no access happens without it.
    pub(crate) fn g15_rgx_set(&self) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        const PAGE_A: u64 = 0xfffffc00000a8000;
        if *crate::module_parameters::g15_rgx_set_off.value() == 0
            || *crate::module_parameters::g15_rgx_set_at_park.value() != 0
        {
            return;
        }
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let Some((off, mask64, val64)) = g15_rgx_set_params() else {
            if n == 0 {
                dev_err!(self.dev.as_ref(), "G15 rgx set: not a firmware-read RGX word; writing nothing\n");
            }
            return;
        };
        let wc = match self.uat.g15_map_fw_page_wc(PAGE_A) {
            Ok(Some(p)) => p,
            _ => {
                dev_err!(self.dev.as_ref(), "G15 rgx set: page not mapped\n");
                return;
            }
        };
        // SAFETY: offsets inside the mapped page.
        let rd = |va: u64| unsafe { core::ptr::read_volatile(wc.add((va - PAGE_A) as usize) as *const u64) };
        // The unit the TA runs on is not known (unit 0 never showed an item in
        // g2rgx0b; probe 18 traces the table): the first unit other than the
        // fragment unit 1 with an active item, while unit 1 has none, as
        // (unit, item).
        let ta_only = || {
            if rd(0xfffffc00000a8f48) != 0 {
                return None;
            }
            [0u64, 2, 3, 4, 5, 6, 7]
                .into_iter()
                .map(|u| (u, rd(0xfffffc00000a8f40 + 8 * u)))
                .find(|&(_, item)| item != 0)
        };
        // The same unit still holds the same item and unit 1 none.
        let still = |(u, item): (u64, u64)| rd(0xfffffc00000a8f48) == 0 && rd(0xfffffc00000a8f40 + 8 * u) == item;
        // Map before polling, so the guard is re-checked right before each
        // access rather than before an ioremap.
        // SAFETY: maps one page of RGX MMIO (nonposted); unmapped below.
        let v = unsafe { kernel::bindings::ioremap_np(((G15_RGX_PA + off as u64) & !0xfff) as _, 0x1000) } as *mut u8;
        if v.is_null() {
            // SAFETY: from memremap above.
            unsafe { kernel::bindings::memunmap(wc as *mut _) };
            dev_err!(self.dev.as_ref(), "G15 rgx set: ioremap failed\n");
            return;
        }
        // SAFETY: 8-byte aligned and inside the mapped page.
        let reg = unsafe { v.add(off & 0xfff) };
        // SAFETY: plain time reads.
        let t0 = unsafe { kernel::bindings::ktime_get() };
        let mut prev = None;
        let mut done: Option<(i64, u64, u64, u64, Option<u64>, bool)> = None;
        let mut raced = false;
        loop {
            let t = unsafe { kernel::bindings::ktime_get() } - t0;
            let a = ta_only();
            if let (Some(cur), true) = (a, a == prev) {
                // A non-fragment unit holds the same item on two samples and
                // again right before each access, so the GPU is powered.
                if !still(cur) {
                    raced = true;
                    break;
                }
                // SAFETY: see `reg`; guarded as above.
                let old = unsafe { kernel::bindings::readq(reg as *const _) };
                if !still(cur) {
                    raced = true;
                    break;
                }
                let new = (old & !mask64) | (val64 & mask64);
                // SAFETY: as above.
                unsafe { kernel::bindings::writeq(new, reg as *mut _) };
                // The write is nonposted; read back only while still guarded.
                // A result qualifies only if the guard also holds after the
                // readback and back == new.
                let back = if still(cur) {
                    // SAFETY: as above.
                    Some(unsafe { kernel::bindings::readq(reg as *const _) })
                } else {
                    None
                };
                let qualified = back == Some(new) && still(cur);
                done = Some((t, cur.0, old, new, back, qualified));
                break;
            }
            prev = a;
            if t > 50_000_000 {
                break;
            }
            // SAFETY: busy-wait only.
            unsafe { kernel::bindings::__udelay(2) };
        }
        let act1 = rd(0xfffffc00000a8f48);
        // SAFETY: `v` from ioremap_np, `wc` from memremap above.
        unsafe {
            kernel::bindings::iounmap(v as *mut _);
            kernel::bindings::memunmap(wc as *mut _);
        }
        if n < 16 || crate::debug::g15_verbose() {
            match done {
                Some((t, u, old, new, Some(back), q)) => dev_info!(
                    self.dev.as_ref(),
                    "G15 rgx set #{}: {:#x} at {} ns unit {} old={:#018x} new={:#018x} back={:#018x} qualified={} act1 after={:#x}\n",
                    n, off, t, u, old, new, back, q, act1
                ),
                Some((t, u, old, new, None, _)) => dev_info!(
                    self.dev.as_ref(),
                    "G15 rgx set #{}: {:#x} at {} ns unit {} old={:#018x} new={:#018x} write made, readback skipped (unqualified) act1 after={:#x}\n",
                    n, off, t, u, old, new, act1
                ),
                None if raced => dev_info!(self.dev.as_ref(), "G15 rgx set #{}: unit item changed at the access, stopped (no write)\n", n),
                None => dev_info!(self.dev.as_ref(), "G15 rgx set #{}: no TA-only window, no MMIO access\n", n),
            }
        }
    }

    /// G2 unit-table trace (`g15_fw_sched_probe=18`, firmware RAM only, no
    /// MMIO): for 2 ms after a render pair's publication, log every change of
    /// the ready/wait bitmaps and the eight active-item slots a8f40 + 8 * unit.
    pub(crate) fn g15_unit_trace(&self) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        const PAGE_A: u64 = 0xfffffc00000a8000;
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n >= 8 {
            return;
        }
        let wc = match self.uat.g15_map_fw_page_wc(PAGE_A) {
            Ok(Some(p)) => p,
            _ => return,
        };
        // SAFETY: offsets inside the mapped page.
        let rd = |va: u64| unsafe { core::ptr::read_volatile(wc.add((va - PAGE_A) as usize) as *const u64) };
        let sample = || {
            let mut w = [0u64; 10];
            w[0] = rd(0xfffffc00000a8c78);
            w[1] = rd(0xfffffc00000a8d70);
            for u in 0..8u64 {
                w[2 + u as usize] = rd(0xfffffc00000a8f40 + 8 * u);
            }
            w
        };
        let mut log: KVec<(i64, [u64; 10])> = KVec::new();
        let _ = log.reserve(64, GFP_KERNEL);
        let mut last = [u64::MAX; 10];
        // SAFETY: plain time reads.
        let t0 = unsafe { kernel::bindings::ktime_get() };
        loop {
            let t = unsafe { kernel::bindings::ktime_get() } - t0;
            let w = sample();
            if w != last && log.len() < 64 {
                let _ = log.push((t, w), GFP_KERNEL);
                last = w;
            }
            if t > 2_000_000 {
                break;
            }
            // SAFETY: busy-wait only.
            unsafe { kernel::bindings::__udelay(1) };
        }
        // SAFETY: from memremap above.
        unsafe { kernel::bindings::memunmap(wc as *mut _) };
        for (t, w) in log.iter() {
            dev_info!(self.dev.as_ref(), "G15 unit trace #{} t={} ready={:#x} wait={:#x} act={:x?}\n", n, t, w[0], w[1], &w[2..]);
        }
    }

    /// G2 single-read qualification (`g15_fw_sched_probe=12`): for 50 ms
    /// after a render's publication, poll ready a8c78, wait a8d70 and unit-1
    /// active a8f48 through a held WC mapping (a qualified read method). At the
    /// first park seen on two consecutive samples, read sgx c020/c028/c038/
    /// c120 exactly once, then re-check the park; no other GPU MMIO.
    pub(crate) fn g15_park_vector(&self) {
        const PAGE_A: u64 = 0xfffffc00000a8000;
        let wc = match self.uat.g15_map_fw_page_wc(PAGE_A) {
            Ok(Some(p)) => p,
            _ => {
                dev_err!(self.dev.as_ref(), "G15 G2 park: page not mapped\n");
                return;
            }
        };
        // SAFETY: offsets inside the mapped page.
        let rd = |va: u64| unsafe { core::ptr::read_volatile(wc.add((va - PAGE_A) as usize) as *const u64) };
        let words = || [rd(0xfffffc00000a8c78), rd(0xfffffc00000a8d70), rd(0xfffffc00000a8f48)];
        let parked = |w: &[u64; 3]| w[1] & 2 != 0 && w[0] & 2 == 0 && w[2] != 0;
        // SAFETY: plain time reads.
        let t0 = unsafe { kernel::bindings::ktime_get() };
        let mut prev_parked = false;
        let mut first_park: i64 = -1;
        let mut vector: Option<(i64, [u32; 4], [u64; 3], [u64; 3])> = None;
        let probe = *crate::module_parameters::g15_fw_sched_probe.value();
        let mut full = [None::<u64>; G15_PROBE17_READS];
        // Probe 17 makes 31 reads: only at a durable (failing) park, the same
        // park held for 10 ms, which a passing render never shows; the park
        // is re-checked before every read.
        let mut park_since: i64 = -1;
        let mut park_set: Option<(usize, (u64, u64, u64))> = None;
        let mut last = [u64::MAX; 3];
        let mut changes: KVec<(i64, [u64; 3])> = KVec::new();
        let _ = changes.reserve(64, GFP_KERNEL);
        loop {
            let t = unsafe { kernel::bindings::ktime_get() } - t0;
            let w = words();
            if w != last && changes.len() < 64 {
                let _ = changes.push((t, w), GFP_KERNEL);
                last = w;
            }
            let p = parked(&w);
            if p && first_park < 0 {
                first_park = t;
            }
            if !p {
                park_since = -1;
            } else if park_since < 0 {
                park_since = t;
            }
            let durable = probe != 17 || (park_since >= 0 && t - park_since >= 10_000_000);
            if p && prev_parked && durable && vector.is_none() {
                let r = |o| self.dev.resources.g15_sgx_peek32(o);
                let m = if probe == 17 {
                    let offs = Iterator::chain(G15_FW_RGX_READS.iter().copied(), [0x1c058, 0x1c858, 0x120a8, 0x13030]);
                    for (i, o) in offs.enumerate() {
                        if !parked(&words()) {
                            break;
                        }
                        full[i] = g15_rgx_access64(o, None).map(|(v, _, _)| v);
                    }
                    if *crate::module_parameters::g15_rgx_set_at_park.value() == 1 && parked(&words()) {
                        park_set = g15_rgx_set_params()
                            .and_then(|(o, m, v)| g15_rgx_access64(o, Some((m, v))).map(|x| (o, x)));
                    }
                    [0; 4]
                } else {
                    [r(0xc020), r(0xc028), r(0xc038), r(0xc120)]
                };
                let after = words();
                vector = Some((t, m, w, after));
            }
            prev_parked = p;
            if t > 50_000_000 {
                break;
            }
            // SAFETY: busy-wait only.
            unsafe { kernel::bindings::__udelay(5) };
        }
        // SAFETY: from memremap above.
        unsafe { kernel::bindings::memunmap(wc as *mut _) };
        dev_info!(self.dev.as_ref(), "G15 G2 park: first park at {} ns\n", first_park);
        match vector {
            Some((t, m, b, a)) => dev_info!(
                self.dev.as_ref(),
                "G15 G2 park: vector at {} ns {:#x} {:#x} {:#x} {:#x} before {:x?} after {:x?}\n",
                t, m[0], m[1], m[2], m[3], b, a
            ),
            None => dev_info!(self.dev.as_ref(), "G15 G2 park: no stable park, no MMIO read\n"),
        }
        if let Some((o, (old, new, back))) = park_set {
            dev_info!(self.dev.as_ref(), "G15 G2 park: rgx set {:#x} old={:#018x} new={:#018x} back={:#018x}\n", o, old, new, back);
        }
        if probe == 17 && vector.is_some() {
            let offs = Iterator::chain(G15_FW_RGX_READS.iter().copied(), [0x1c058, 0x1c858, 0x120a8, 0x13030]);
            for (i, o) in offs.enumerate() {
                match full[i] {
                    Some(v) => dev_info!(self.dev.as_ref(), "G15 G2 park: rgx {:#07x} = {:#018x}\n", o, v),
                    None => dev_info!(self.dev.as_ref(), "G15 G2 park: rgx {:#07x} not read\n", o),
                }
            }
        }
        for (t, w) in changes.iter() {
            dev_info!(self.dev.as_ref(), "G15 G2 park t={} ready={:#x} wait={:#x} act1={:#x}\n", t, w[0], w[1], w[2]);
        }
    }

    /// #16 B0: read-only snapshot of the q22 window that static analysis names
    /// as the G15 recovery state (pending stamps from +0x40a0, recovery count
    /// +0x4580, halted +0x4590, resume +0x45a0, host-recovery stop +0x45b0,
    /// heartbeat +0x45c0). Logs the nonzero words; writes nothing.
    #[inline(never)]
    pub(crate) fn g15_recovery_snapshot(&self, why: &str) {
        #[ver(G != G15)]
        let _ = why;
        // G2 (`g15_fw_sched_probe=6`, read-only), at the firmware-timeout event
        // before recovery only, and only while the firmware is parked in the
        // fragment wait (unit-1 wait bit set, ready bit clear): the unit's RGX
        // status. +0xc128 (the interrupt source ORed into the ready bitmap)
        // may clear on read, so it is read nowhere else. +0xc100 is never read.
        #[cfg(CONFIG_DEV_COREDUMP)]
        if *crate::module_parameters::g15_fw_sched_probe.value() == 6 && why == "fault/timeout event" {
            let mut wait = [0u64; 1];
            let mut ready = [0u64; 1];
            let parked = matches!(self.uat.peek_fw_words(0xfffffc00000a8d70, &mut wait), Ok(Some(_)))
                && matches!(self.uat.peek_fw_words(0xfffffc00000a8c78, &mut ready), Ok(Some(_)))
                && wait[0] & 0x2 != 0
                && ready[0] & 0x2 == 0;
            if parked {
                let r = |o| self.dev.resources.g15_sgx_peek32(o);
                dev_info!(
                    self.dev.as_ref(),
                    "G15 G2 rgx: c020={:#x} c028={:#x} c038={:#x} c120={:#x} c128={:#x} (wait={:#x} ready={:#x})\n",
                    r(0xc020), r(0xc028), r(0xc038), r(0xc120), r(0xc128), wait[0], ready[0]
                );
            } else {
                dev_info!(self.dev.as_ref(), "G15 G2 rgx: not parked in the fragment wait (wait={:#x} ready={:#x}); no RGX read\n", wait[0], ready[0]);
            }
        }
        // G2 (`g15_fw_sched_probe=7`, read-only): the whole RGX status page
        // at the firmware-timeout event, only while the firmware is parked in
        // the fragment wait (GPU powered). Reading it with the GPU idle
        // reset the SoC (`g2rgxpage-095715`), so it is read nowhere else.
        #[cfg(CONFIG_DEV_COREDUMP)]
        if *crate::module_parameters::g15_fw_sched_probe.value() == 7
            && why == "fault/timeout event"
            && self.g15_fragment_parked()
        {
            self.g15_rgx_page(&mut |off, v| {
                dev_info!(self.dev.as_ref(), "G15 G2 rgx+{:#06x}={:#010x}\n", off, v)
            });
            dev_info!(self.dev.as_ref(), "G15 G2 rgx page done\n");
        }
        #[ver(G == G15)]
        {
            const START: usize = 0x4080;
            const END: usize = 0x45d0;
            const _: () =
                assert!(END <= core::mem::size_of::<fw::initdata::raw::G15Q22Shared>());
            dev_err!(
                self.dev.as_ref(),
                "G15 recovery snapshot ({}): q22 +{:#x}..+{:#x}, nonzero words\n",
                why,
                START,
                END
            );
            #[cfg(CONFIG_DEV_COREDUMP)]
            if *crate::module_parameters::g15_fw_sched_probe.value() != 0 {
                let mut w = [0u64; 3];
                let r = self.uat.probe_kernel_words(0xfffffc000010e580, &mut w);
                dev_err!(
                    self.dev.as_ref(),
                    "G15 fw sched +0x580/+0x588/+0x590: {:#x} {:#x} {:#x} ({:?})\n",
                    w[0],
                    w[1],
                    w[2],
                    r.map_err(|e| e.to_errno())
                );
            }
            self.initdata.g15_q22.with(|raw, _inner| {
                let base = raw as *const fw::initdata::raw::G15Q22Shared as *const u32;
                let mut nonzero = 0;
                for off in (START..END).step_by(4) {
                    // SAFETY: `off` is 4-aligned and below the size of the
                    // CPU-mapped q22 object (checked above). Firmware may write
                    // it concurrently, so read it volatile.
                    let v = unsafe { core::ptr::read_volatile(base.add(off / 4)) };
                    if v != 0 {
                        nonzero += 1;
                        dev_err!(self.dev.as_ref(), "  q22+{:#06x} = {:#010x}\n", off, v);
                    }
                }
                dev_err!(
                    self.dev.as_ref(),
                    "G15 recovery snapshot ({}): {} nonzero words\n",
                    why,
                    nonzero
                );
            });
        }
    }

    /// Debugfs `asahi/g15_accounting`: the G15 submission, event and q22
    /// recovery accounting, one `key=value` per line. Reads host atomics and
    /// the CPU-mapped q4/q22 words only; writes nothing and never waits on
    /// firmware. Takes the event allocator lock briefly.
    #[inline(never)]
    pub(crate) fn g15_write_accounting(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        #[ver(G != G15)]
        let _ = f;
        #[ver(G == G15)]
        {
            let c = &self.g15_counters;
            let submissions = c.submissions.load(Ordering::Relaxed);
            let releases = c.releases.load(Ordering::Relaxed);
            writeln!(f, "crashed={}", u32::from(self.is_crashed()))?;
            writeln!(f, "submissions={}", submissions)?;
            writeln!(f, "releases={}", releases)?;
            writeln!(f, "reservations_armed={}", submissions.wrapping_sub(releases))?;
            writeln!(f, "completions={}", c.completions.load(Ordering::Relaxed))?;
            writeln!(
                f,
                "completion_errors={}",
                c.completion_errors.load(Ordering::Relaxed)
            )?;
            writeln!(f, "recoveries={}", c.recoveries.load(Ordering::Relaxed))?;
            writeln!(
                f,
                "inflight_joins={}",
                crate::queue::G15_GATE_JOINS.load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "render_joins={}",
                crate::queue::G15_RENDER_JOINS.load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "render_joined_skipped_reap={}",
                crate::queue::g15_render_job::G15_JOINED_SKIPPED_GC.load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "deferred_uma_pools={}",
                crate::queue::g15_render_job::G15_DEFERRED_UMA_POOLS.load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "ring_overlap={}",
                crate::workqueue::G15_RING_OVERLAP[0].load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "uma_epoch_inflight={}",
                crate::buffer::G15_UMA_EPOCH_INFLIGHT.load(Ordering::Relaxed)
            )?;
            writeln!(
                f,
                "ring_overlap_max={}",
                crate::workqueue::G15_RING_OVERLAP[1].load(Ordering::Relaxed)
            )?;
            let r = &crate::queue::g15_relink::G15_RELINK_TOTALS;
            writeln!(
                f,
                "relink lists={} relinked={} slots={} unsupported={} arena_full={}",
                r[0].load(Ordering::Relaxed),
                r[1].load(Ordering::Relaxed),
                r[2].load(Ordering::Relaxed),
                r[3].load(Ordering::Relaxed),
                r[4].load(Ordering::Relaxed)
            )?;

            let (pending, gate) = self.initdata.g15_globals.with(|raw, _inner| {
                (
                    raw.pending_submissions_074.load(Ordering::Acquire),
                    raw.command_submission_enabled_070.load(Ordering::Acquire),
                )
            });
            // g15_fw_sched_probe=2: a tight cache-invalidating trace (~2M
            // samples) of the same words, printing every change.
            #[cfg(CONFIG_DEV_COREDUMP)]
            if *crate::module_parameters::g15_fw_sched_probe.value() == 2 {
                let mut changes = KVec::with_capacity(64, GFP_KERNEL).map_err(|_| core::fmt::Error)?;
                match self.uat.trace_kernel_words(0xfffffc000010e580, 2_000_000, &mut changes) {
                    Ok(Some((pte, ns))) => {
                        writeln!(f, "fw_sched_trace samples=2000000 ns={} changes={} pte={:#x}", ns, changes.len(), pte)?;
                        for (i, w) in changes.iter() {
                            writeln!(f, "fw_sched_trace_at={} {:#x} {:#x} {:#x}", i, w[0], w[1], w[2])?;
                        }
                    }
                    Ok(None) => writeln!(f, "fw_sched_trace=unmapped")?,
                    Err(e) => writeln!(f, "fw_sched_trace=err{}", e.to_errno())?,
                }
            }
            // G2 snapshot: firmware staging/pending/master words and the
            // state-3 filter mask on the scheduler page (FW VA 0xfffffc000010c000).
            #[cfg(CONFIG_DEV_COREDUMP)]
            if *crate::module_parameters::g15_fw_sched_probe.value() != 0 {
                const OFFS: [usize; 6] = [0x2460, 0x2558, 0x2580, 0x2588, 0x2590, 0x39f8];
                let mut w = [0u64; 6];
                match self.uat.peek_fw_page(0xfffffc000010c000, &OFFS, &mut w) {
                    Ok(Some(_)) => writeln!(
                        f,
                        "fw_e460={:#x} fw_e558={:#x} fw_e580={:#x} fw_e588={:#x} fw_e590={:#x} fw_f9f8={:#x}",
                        w[0], w[1], w[2], w[3], w[4], w[5]
                    )?,
                    Ok(None) => writeln!(f, "fw_e460=unmapped")?,
                    Err(e) => writeln!(f, "fw_e460=err{}", e.to_errno())?,
                }
            }
            #[cfg(CONFIG_DEV_COREDUMP)]
            if *crate::module_parameters::g15_fw_sched_probe.value() != 0 {
                let mut w = [0u64; 3];
                match self.uat.probe_kernel_words(0xfffffc000010e580, &mut w) {
                    Ok(Some(pte)) => writeln!(
                        f,
                        "fw_sched_580={:#x} fw_sched_588={:#x} fw_sched_590={:#x} pte={:#x}",
                        w[0], w[1], w[2], pte
                    )?,
                    Ok(None) => writeln!(f, "fw_sched_580=unmapped")?,
                    Err(e) => writeln!(f, "fw_sched_580=err{}", e.to_errno())?,
                }
            }
            if *crate::module_parameters::g15_job_timing.value() == 2 {
                for n in 0..crate::debug::G15_STAGE_SLOTS {
                    let c = crate::debug::G15_STAGE_CNT[n].load(Ordering::Relaxed);
                    if c != 0 {
                        let s = crate::debug::G15_STAGE_SUM[n].load(Ordering::Relaxed);
                        writeln!(f, "stage_ns {} avg={} count={}", n, s / c, c)?;
                    }
                }
            }
            let w = &crate::queue::g15_render_job::G15_RETIRE_WAITS;
            writeln!(
                f,
                "reseed_age_waits={} reseed_age_wait_total_ns={} reseed_age_wait_max_ns={}",
                w[0].load(Ordering::Relaxed),
                w[1].load(Ordering::Relaxed),
                w[2].load(Ordering::Relaxed)
            )?;
            writeln!(f, "q4_pending_submissions={}", pending)?;
            writeln!(f, "q4_command_gate={}", gate)?;
            // Firmware-written perf state.
            let (actual, tgt, cur) = self.initdata.runtime_pointers.hwdata_a.with(|raw, _inner| {
                // SAFETY: CPU-mapped firmware words, read without a reference held.
                unsafe {
                    (
                        core::ptr::read_volatile(&raw.actual_pstate),
                        core::ptr::read_volatile(&raw.tgt_pstate),
                        core::ptr::read_volatile(&raw.cur_pstate),
                    )
                }
            });
            writeln!(f, "pstate_actual={} pstate_tgt={} pstate_cur={}", actual, tgt, cur)?;
            for (id, d) in self.g15_uma_descriptors_in_use() {
                // Packed record: copy the fields out before formatting.
                let (list, state, pages) = (d.page_pool_list, d.dynamic_state, d.page_count);
                writeln!(
                    f,
                    "uma_descriptor_{}=page_pool_list:{:#x} dynamic_state:{:#x} page_count:{:#x}",
                    id, { list.0 }, { state.0 }, { pages.0 }
                )?;
            }

            let (owned, total) = self.event_manager.owned_slots();
            writeln!(f, "event_slots_owned={}", owned)?;
            writeln!(f, "event_slots_total={}", total)?;
            // G2 (`g15_fw_sched_probe=7`, read-only): the RGX status page,
            // only while the firmware is parked in the fragment wait (GPU
            // powered, a fragment job in flight): a baseline from passing
            // renders for the page dumped at the hang.
            #[cfg(CONFIG_DEV_COREDUMP)]
            if *crate::module_parameters::g15_fw_sched_probe.value() == 7 {
                if self.g15_fragment_parked() {
                    let mut res = Ok(());
                    self.g15_rgx_page(&mut |off, v| {
                        if res.is_ok() {
                            res = writeln!(f, "rgx+{:#06x}={:#010x}", off, v);
                        }
                    });
                    res?;
                    writeln!(f, "rgx_parked=1")?;
                } else {
                    writeln!(f, "rgx_parked=0")?;
                }
            }

            let (halt_count, halted, resume, state_45b0, counter_45c0, stamps) =
                self.initdata.g15_q22.with(|raw, _inner| {
                    // SAFETY: both fields are 4-aligned (repr(C), checked
                    // offsets in an 8-aligned object) and stay mapped while
                    // `initdata` lives. Firmware writes them, so read volatile.
                    let (state_45b0, counter_45c0) = unsafe {
                        (
                            core::ptr::read_volatile(
                                core::ptr::addr_of!(raw.state_45b0).cast::<u32>(),
                            ),
                            core::ptr::read_volatile(
                                core::ptr::addr_of!(raw.counter_45c0).cast::<u32>(),
                            ),
                        )
                    };
                    let stamps = raw
                        .pending_stamps_40a0
                        .iter()
                        .filter(|i| i.info.load(Ordering::Relaxed) & 1 != 0)
                        .count();
                    (
                        raw.halt_count_4580.load(Ordering::Relaxed),
                        raw.halted_4590.load(Ordering::Relaxed),
                        raw.resume_45a0.load(Ordering::Relaxed),
                        state_45b0,
                        counter_45c0,
                        stamps,
                    )
                });
            writeln!(f, "q22_halt_count={}", halt_count)?;
            writeln!(f, "q22_halted={}", halted)?;
            writeln!(f, "q22_resume={}", resume)?;
            writeln!(f, "q22_state_45b0={:#x}", state_45b0)?;
            writeln!(f, "q22_counter_45c0={}", counter_45c0)?;
            writeln!(f, "q22_pending_stamps={}", stamps)?;
        }
        Ok(())
    }

    /// Mark work associated with currently in-progress event slots as failed, after a fault or
    /// timeout.
    fn mark_pending_events(&self, culprit_slot: Option<u32>, error: workqueue::WorkError) {
        dev_err!(self.dev.as_ref(), "  Pending events:\n");

        #[ver(G != G15)]
        self.initdata.globals.with(|raw, _inner| {
            for (index, i) in raw.pending_stamps.iter().enumerate() {
                let info = i.info.load(Ordering::Relaxed);
                let wait_value = i.wait_value.load(Ordering::Relaxed);

                if info & 1 != 0 {
                    #[ver(V >= V13_5)]
                    let slot = (info >> 4) & 0x7f;
                    #[ver(V < V13_5)]
                    let slot = (info >> 3) & 0x7f;
                    #[ver(V >= V13_5)]
                    let flags = info & 0xf;
                    #[ver(V < V13_5)]
                    let flags = info & 0x7;
                    dev_err!(
                        self.dev.as_ref(),
                        "    [{}:{}] flags={} value={:#x}\n",
                        index,
                        slot,
                        flags,
                        wait_value
                    );
                    let error = if culprit_slot.is_some() && culprit_slot != Some(slot) {
                        workqueue::WorkError::Killed
                    } else {
                        error
                    };
                    self.event_manager.mark_error(slot, wait_value, error);
                    i.info.store(0, Ordering::Relaxed);
                    i.wait_value.store(0, Ordering::Relaxed);
                }
            }
        });
        #[ver(G == G15)]
        {
            self.g15_recovery_snapshot("fault/timeout event");
            // Partial-render diagnostic: the in-flight render's firmware
            // state, before recovery changes anything.
            if let Some(snapshot) = self.g15_watchdog_snapshot.lock().as_ref() {
                snapshot();
            }
            if *module_parameters::g15_recovery.value() != 0 {
                self.g15_mark_pending_stamps(culprit_slot, error);
            } else {
                dev_err!(
                    self.dev.as_ref(),
                    "G15 recovery is off (g15_recovery=0); pending work stays in flight\n"
                );
            }
        }
    }

    /// #16 B1: the legacy pending-stamp walk over the q22 table at +0x40a0.
    /// Each valid entry marks its event slot's work up to `wait_value` as
    /// failed; the normal completion (Flag event -> WorkQueue::signal) then
    /// completes it with that error and releases its resources.
    #[inline(never)]
    fn g15_mark_pending_stamps(&self, culprit_slot: Option<u32>, error: workqueue::WorkError) {
        #[ver(G != G15)]
        let _ = (culprit_slot, error);
        #[ver(G == G15)]
        self.initdata.g15_q22.with(|raw, _inner| {
            for (index, i) in raw.pending_stamps_40a0.iter().enumerate() {
                let info = i.info.load(Ordering::Relaxed);
                let wait_value = i.wait_value.load(Ordering::Relaxed);

                if info & 1 != 0 {
                    let slot = (info >> 4) & 0x7f;
                    let flags = info & 0xf;
                    dev_err!(
                        self.dev.as_ref(),
                        "    [{}:{}] flags={} value={:#x}\n",
                        index,
                        slot,
                        flags,
                        wait_value
                    );
                    let error = if culprit_slot.is_some() && culprit_slot != Some(slot) {
                        workqueue::WorkError::Killed
                    } else {
                        error
                    };
                    self.event_manager.mark_error(slot, wait_value, error);
                    i.info.store(0, Ordering::Relaxed);
                    i.wait_value.store(0, Ordering::Relaxed);
                }
            }
        });
    }

    /// Fetch the GPU MMU fault information from the hardware registers.
    fn get_fault_info(&self) -> Option<regs::FaultInfo> {
        let res = &(*self.dev).resources;

        let info = res.get_fault_info(self.cfg);
        if info.is_some() {
            dev_err!(
                self.dev.as_ref(),
                "  Fault info: {:#x?}\n",
                info.as_ref().unwrap()
            );
        }
        // Multi-process diagnostic (`g15_fault_walk=1`, read-only): the
        // faulting slot's page-table entries for the fault address now, as
        // the CPU sees them (cached) and as memory holds them (uncached).
        if let (Some(i), true) = (info.as_ref(), *crate::module_parameters::g15_fault_walk.value() != 0) {
            let w = self.uat.g15_fault_walk(i.vm_slot, i.address);
            dev_err!(self.dev.as_ref(), "G15 fault walk: slot {} va {:#x}: (level, cached, uncached) {:#x?}\n", i.vm_slot, i.address, &w[..]);
        }
        info
    }

    /// Resume the GPU firmware after it halts (due to a timeout, fault, or request).
    fn recover(&self) {
        #[ver(G == G15)]
        {
            // G15 keeps the legacy FwStatus halt/resume words in q22
            // (+0x4580/+0x4590/+0x45a0). Off by default: fail closed.
            if *module_parameters::g15_recovery.value() == 0 {
                dev_err!(
                    self.dev.as_ref(),
                    "G15 recovery is off (g15_recovery=0); refusing recovery\n"
                );
                return;
            }
            self.g15_recover();
            return;
        }
        #[ver(G != G15)]
        self.initdata.fw_status.with(|raw, _inner| {
            let halt_count = raw.flags.halt_count.load(Ordering::Relaxed);
            let mut halted = raw.flags.halted.load(Ordering::Relaxed);
            dev_err!(self.dev.as_ref(), "  Halt count: {}\n", halt_count);
            dev_err!(self.dev.as_ref(), "  Halted: {}\n", halted);

            if halted == 0 {
                let start = Instant::<Monotonic>::now();
                while start.elapsed() < HALT_ENTER_TIMEOUT {
                    halted = raw.flags.halted.load(Ordering::Relaxed);
                    if halted != 0 {
                        break;
                    }
                    mem::sync();
                }
                halted = raw.flags.halted.load(Ordering::Relaxed);
            }

            if debug_enabled(DebugFlags::NoGpuRecovery) {
                dev_crit!(
                    self.dev.as_ref(),
                    "  GPU recovery is disabled, wedging forever!\n"
                );
            } else if halted != 0 {
                dev_err!(self.dev.as_ref(), "  Attempting recovery...\n");
                raw.flags.halted.store(0, Ordering::SeqCst);
                raw.flags.resume.store(1, Ordering::SeqCst);
            } else {
                dev_err!(self.dev.as_ref(), "  Cannot recover.\n");
            }
        });
    }

    /// #16 B2: the legacy halt/resume handshake on the q22 words, as Apple
    /// does it on G15 (halted = 0, then resume = 1). Logs the words before
    /// and after, then snapshots the q22 recovery window.
    #[inline(never)]
    fn g15_recover(&self) {
        #[ver(G == G15)]
        {
            let resumed = self.initdata.g15_q22.with(|raw, _inner| {
                let halt_count = raw.halt_count_4580.load(Ordering::Relaxed);
                let mut halted = raw.halted_4590.load(Ordering::Relaxed);
                dev_err!(
                    self.dev.as_ref(),
                    "  G15 halt count: {}, halted: {}, resume: {}\n",
                    halt_count,
                    halted,
                    raw.resume_45a0.load(Ordering::Relaxed)
                );

                if halted == 0 {
                    let start = Instant::<Monotonic>::now();
                    while start.elapsed() < HALT_ENTER_TIMEOUT {
                        halted = raw.halted_4590.load(Ordering::Relaxed);
                        if halted != 0 {
                            break;
                        }
                        mem::sync();
                    }
                    halted = raw.halted_4590.load(Ordering::Relaxed);
                }

                if debug_enabled(DebugFlags::NoGpuRecovery) {
                    dev_crit!(
                        self.dev.as_ref(),
                        "  GPU recovery is disabled, wedging forever!\n"
                    );
                    false
                } else if halted != 0 {
                    dev_err!(self.dev.as_ref(), "  Attempting G15 recovery...\n");
                    raw.halted_4590.store(0, Ordering::SeqCst);
                    raw.resume_45a0.store(1, Ordering::SeqCst);
                    dev_err!(
                        self.dev.as_ref(),
                        "  G15 after resume: halt count: {}, halted: {}, resume: {}\n",
                        raw.halt_count_4580.load(Ordering::Relaxed),
                        raw.halted_4590.load(Ordering::Relaxed),
                        raw.resume_45a0.load(Ordering::Relaxed)
                    );
                    true
                } else {
                    dev_err!(self.dev.as_ref(), "  Cannot recover.\n");
                    false
                }
            });
            if resumed {
                self.g15_counters.recoveries.fetch_add(1, Ordering::Relaxed);
                self.g15_recovery_snapshot("after resume");
            }
        }
    }

    /// Return the packed GPU enabled core masks.
    // Only used for some versions
    #[allow(dead_code)]
    pub(crate) fn core_masks_packed(&self) -> &[u32] {
        self.dyncfg.id.core_masks_packed.as_slice()
    }

    /// E153 command-queue lifetime selection from the two exact mapped
    /// device-global firmware resource stacks. Queue construction initializes
    /// the selected timestamp/scheduler states before retaining these leases.
    pub(crate) fn g15_select_command_queue_resources(
        &self,
    ) -> Result<buffer::G15FirmwareCommandQueueResourceLeases> {
        #[ver(G != G15)]
        {
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            self.g15_fw_resources.select_command_queue_resources()
        }
    }

    /// E153 dormant AGXChannel-lifetime selection from the three exact mapped
    /// global channel-resource stacks. The unpublished CL-channel constructor
    /// initializes these selected states directly and retains all three leases.
    #[allow(dead_code)]
    pub(crate) fn g15_select_channel_resources(
        &self,
    ) -> Result<buffer::G15FirmwareChannelResourceLeases> {
        #[ver(G != G15)]
        {
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            self.g15_fw_resources.select_channel_resources()
        }
    }

    /// Definition-only E145 bridge from one client-VM weak-pool container to
    /// the accelerator/device-global UMA namespace. The client-container mutex
    /// is held by `select_or_create_compute_channel()` across the create closure,
    /// matching exact AGXChannel::init() replacement serialization. Pool/FList
    /// construction then consumes the global pool identity and cached range-5
    /// allocator only on the absent/dead-slot path. There is no live caller.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn g15_select_or_create_compute_pool(
        &self,
        container: &Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>,
        range5_cached: &Arc<Mutex<alloc::DefaultAllocator>>,
        range5_backing: &Arc<Mutex<alloc::DefaultAllocator>>,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    ) -> Result<buffer::G15ClientUmaComputeChannelRef> {
        #[ver(G != G15)]
        {
            let _ = (
                container,
                range5_cached,
                range5_backing,
                bank1,
                mapping_notifier,
            );
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            buffer::G15ClientUmaPoolContainerState::select_or_create_compute_channel(
                container,
                buffer::G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS,
                || {
                    // Exact host ordering holds the shared-container lock while
                    // replacement construction runs. The wider UMA namespace
                    // and this VM's cached range-5 allocator are nested only on
                    // that replacement path.
                    let mut device_uma = self.g15_uma.lock();
                    let mut range5 = range5_cached.lock();
                    let mut backing = range5_backing.lock();
                    buffer::G15SharedComputeUmaPoolOwner::new_j615_unprepared(
                        &self.dev,
                        &mut device_uma,
                        buffer::G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS,
                        &mut range5,
                        &mut backing,
                        bank1,
                        Some(mapping_notifier),
                        buffer::G15UmaPoolPopulation::J615_COMPUTE,
                    )
                },
            )
        }
    }

    /// Select or create this client's render UMA pool (container slot
    /// `priority_class`), shared by a queue's TA and 3D channels. Same
    /// construction order as the Compute pool; the population comes from
    /// the render profile and the backing from the VM's render-pool arena.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g15_select_or_create_render_pool(
        &self,
        container: &Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>,
        priority_class: u32,
        population: buffer::G15UmaPoolPopulation,
        range5_cached: &Arc<Mutex<alloc::DefaultAllocator>>,
        range5_backing: &Arc<Mutex<alloc::DefaultAllocator>>,
        bank1: mmu::G15SharedBank1,
        mapping_notifier: Arc<Mutex<mmu::G15MappingNotifier>>,
    ) -> Result<buffer::G15ClientUmaComputeChannelRef> {
        #[ver(G != G15)]
        {
            let _ = (
                container,
                priority_class,
                population,
                range5_cached,
                range5_backing,
                bank1,
                mapping_notifier,
            );
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            buffer::G15ClientUmaPoolContainerState::select_or_create_render_channel(
                container,
                priority_class,
                population,
                || {
                    let mut device_uma = self.g15_uma.lock();
                    let mut range5 = range5_cached.lock();
                    let mut backing = range5_backing.lock();
                    crate::debug::g15_stage(format_args!(
                        "render pool: device UMA, range-5 cached and render backing locks taken"
                    ))?;
                    buffer::G15SharedComputeUmaPoolOwner::new_j615_unprepared(
                        &self.dev,
                        &mut device_uma,
                        priority_class,
                        &mut range5,
                        &mut backing,
                        bank1,
                        Some(mapping_notifier),
                        population,
                    )
                },
            )
        }
    }

    /// Write one UMA page-pool descriptor-table record (InitData
    /// RuntimePointers `+0x2c0`/`+0x2c8`, indexed by HardwareBuffer ID).
    /// The caller holds a reference on the pool that owns `id`, which makes
    /// it the only writer of that record.
    pub(crate) fn g15_set_uma_descriptor(
        &self,
        id: u32,
        descriptor: fw::initdata::raw::G15UMAPagePoolDescriptor,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (id, descriptor);
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            // SAFETY: as for the PB table: the record is owned by the
            // caller's pool reference and nothing holds a Rust reference
            // into the table.
            unsafe {
                self.initdata
                    .runtime_pointers
                    .g15_uma_page_pool_desc_table
                    .write_volatile_at(id as usize, descriptor)?
            };
            mem::sync();
            Ok(())
        }
    }

    /// Diagnostic: the UMA page-pool descriptor records that are in use
    /// (nonzero), as the firmware sees them now (`(id, record)`).
    /// Diagnostic copy of the first `len` bytes of the G15 vertex stats
    /// object (RuntimePointers +0x234; firmware scheduler state table at
    /// +0xc + 24 * unit). Empty on other generations.
    pub(crate) fn g15_stats_vtx_bytes(&self, len: usize) -> KVec<u8> {
        #[allow(unused_mut)]
        let mut out = KVec::new();
        #[ver(G == G15)]
        {
            let obj = &self.initdata.runtime_pointers.g15_stats_vtx;
            obj.with(|raw, _inner| {
                let base = raw as *const _ as *const u8;
                let n = len.min(core::mem::size_of_val(raw));
                for i in 0..n {
                    // SAFETY: inside the live, CPU-mapped firmware object.
                    let b = unsafe { core::ptr::read_volatile(base.add(i)) };
                    if out.push(b, GFP_KERNEL).is_err() {
                        break;
                    }
                }
            });
        }
        #[ver(G != G15)]
        let _ = len;
        out
    }

    pub(crate) fn g15_uma_descriptors_in_use(
        &self,
    ) -> KVec<(u32, fw::initdata::raw::G15UMAPagePoolDescriptor)> {
        #[allow(unused_mut)]
        let mut out = KVec::new();
        #[ver(G == G15)]
        {
            let table = &self.initdata.runtime_pointers.g15_uma_page_pool_desc_table;
            for id in 0..table.len() {
                if let Ok(d) = table.read_volatile_at(id) {
                    if d.page_pool_list.0 != 0 && out.push((id as u32, d), GFP_KERNEL).is_err() {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Exact accelerator +0x622 host/runtime command-submission state. Apple
    /// keeps this byte separate from q4 +0x070: ArmFirmware checks +0x622
    /// immediately before deciding whether to ring a work-pipe EP21 doorbell.
    pub(crate) fn g15_host_command_submission_enabled(&self) -> bool {
        #[ver(G != G15)]
        {
            false
        }
        #[ver(G == G15)]
        {
            self.g15_host_command_submission_enabled.load(Ordering::Acquire)
        }
    }

    /// Model the two exact state writes performed by the settled J615
    /// `AGXAccelerator::setCommandSubmissionEnabled()` transition. Auxiliary
    /// Apple host timer/event bookkeeping is deliberately not synthesized here;
    /// only the independently proven +0x622 and q4 +0x070 gate states are owned.
    fn g15_set_command_submission_state(&self, enabled: bool) -> Result {
        #[ver(G != G15)]
        {
            let _ = enabled;
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            let prior = self
                .g15_host_command_submission_enabled
                .swap(enabled, Ordering::AcqRel);
            if let Err(err) = self.g15_set_firmware_command_gate(enabled) {
                self.g15_host_command_submission_enabled
                    .store(prior, Ordering::Release);
                return Err(err);
            }
            Ok(())
        }
    }

    /// Exact firmware-visible q4 +0x070 command gate. E188 separates this
    /// from AGXArmFirmware::isCommandSubmissionEnabled(), which reads the
    /// independent accelerator +0x622 host/runtime byte. Normal J615 start
    /// enables q4 once after firmware bootstrap and keeps it enabled across
    /// ordinary CL submissions; bounded registration must not toggle it.
    pub(crate) fn g15_set_firmware_command_gate(&self, enabled: bool) -> Result {
        #[ver(G != G15)]
        {
            let _ = enabled;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let value = u32::from(enabled);
            let before = self.initdata.g15_globals.with(|raw, _inner| {
                raw.command_submission_enabled_070.load(Ordering::Acquire)
            });
            if before > 1 {
                dev_err!(
                    self.dev.as_ref(),
                    "T8122 G15 invalid q4 command-submission state {}\n",
                    before
                );
                return Err(EIO);
            }
            self.initdata.g15_globals.with(|raw, _inner| {
                raw.command_submission_enabled_070
                    .store(value, Ordering::Release);
            });
            mem::sync();
            let after = self.initdata.g15_globals.with(|raw, _inner| {
                raw.command_submission_enabled_070.load(Ordering::Acquire)
            });
            dev_info!(
                self.dev.as_ref(),
                "T8122 G15 E033 q4 command-submission gate {} -> {}\n",
                before,
                after
            );
            if after != value {
                return Err(EIO);
            }
            Ok(())
        }
    }

    pub(crate) fn g15_firmware_command_gate_enabled(&self) -> bool {
        #[ver(G != G15)]
        {
            false
        }
        #[ver(G == G15)]
        {
            self.initdata.g15_globals.with(|raw, _inner| {
                raw.command_submission_enabled_070.load(Ordering::Acquire) != 0
            })
        }
    }

    /// Raise the G15 pending-submission count at the same lifecycle boundary
    /// observed in the successful native write1337 transaction: after all
    /// prerequisites are published and immediately before the work producer.
    /// On success `reservation` is armed and owns the raise. On EIO this
    /// function undoes its own increment before returning, so a count that
    /// was already nonzero is not pushed higher by every refused submit.
    fn g15_begin_submission(&self, reservation: &G15SubmissionReservation) -> Result {
        #[ver(G != G15)]
        {
            let _ = reservation;
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            if reservation.armed.load(Ordering::Acquire) {
                return Err(EINVAL);
            }
            // Clock experiment (`g15_perf_boost`): the macOS performance
            // controller updates q4 +0x90..+0xa4 after init; Linux leaves
            // them zero and the firmware stays at its base perf state.
            {
                static PERF_DONE: AtomicBool = AtomicBool::new(false);
                let mode = *crate::module_parameters::g15_perf_boost.value();
                if mode != 0 && !PERF_DONE.swap(true, Ordering::AcqRel) {
                    let (min_util, ce_step) = {
                        let pwr = &self.dyncfg.pwr;
                        (pwr.perf_boost_min_util, pwr.perf_boost_ce_step)
                    };
                    let target = *crate::module_parameters::g15_perf_target.value();
                    self.initdata.g15_globals.with(|raw, _inner| {
                        // SAFETY: CPU-mapped firmware-shared q4 words; the
                        // firmware only reads them.
                        unsafe {
                            if mode == 2 {
                                core::ptr::write_volatile(
                                    core::ptr::addr_of!(raw.performance_target_090) as *mut U32,
                                    U32(target),
                                );
                            }
                            core::ptr::write_volatile(
                                core::ptr::addr_of!(raw.performance_boost_min_util_098) as *mut U32,
                                U32(min_util),
                            );
                            core::ptr::write_volatile(
                                core::ptr::addr_of!(raw.performance_boost_ce_step_09c) as *mut U32,
                                U32(ce_step),
                            );
                            core::ptr::write_volatile(
                                core::ptr::addr_of!(raw.performance_boost_min_util_valid_0a4) as *mut u8,
                                1,
                            );
                        }
                    });
                    mem::sync();
                    let shown_target = if mode == 2 { target } else { 0 };
                    dev_info!(
                        self.dev.as_ref(),
                        "G15 perf boost words written: min_util={} ce_step={} valid=1 target={}\n",
                        min_util,
                        ce_step,
                        shown_target
                    );
                }
            }
            // Row 15 (`g15_q4_hold=1`): macOS keeps q4 +0x074 at the number
            // of active clients (1-3), unchanged across each job's kick and
            // completion and never 0 at a kick (Pi run M, 2026-12-07). Raise
            // it once and keep it; jobs still run one at a time.
            // Once held it stays held, also if the runtime limit drops to 1
            // again: the per-job 0 -> 1 -> 0 rule cannot resume from 1.
            if *crate::module_parameters::g15_q4_hold.value() != 0
                || crate::queue::g15_overlap_enabled()
                || G15_Q4_HELD.load(Ordering::Acquire)
            {
                if !G15_Q4_HELD.swap(true, Ordering::AcqRel) {
                    let before = self.initdata.g15_globals.with(|raw, _inner| {
                        raw.pending_submissions_074.fetch_add(1, Ordering::AcqRel)
                    });
                    mem::sync();
                    dev_info!(
                        self.dev.as_ref(),
                        "G15 q4 +0x074 held at {} (macOS client semantics)\n",
                        before + 1
                    );
                }
                reservation.held.store(true, Ordering::Release);
                reservation.armed.store(true, Ordering::Release);
                self.g15_counters.submissions.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            let before = self.initdata.g15_globals.with(|raw, _inner| {
                raw.pending_submissions_074.fetch_add(1, Ordering::AcqRel)
            });
            mem::sync();
            let after = self.initdata.g15_globals.with(|raw, _inner| {
                raw.pending_submissions_074.load(Ordering::Acquire)
            });
            if crate::debug::g15_verbose() {
                dev_info!(
                self.dev.as_ref(),
                "T8122 G15 R43 q4 pending submissions {} -> {}\n",
                before,
                after
            );
                }
            if before != 0 || after != 1 {
                // Undo only our own increment; never go below zero.
                let rolled_back = self.initdata.g15_globals.with(|raw, _inner| {
                    raw.pending_submissions_074
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_sub(1))
                        .unwrap_or(0)
                });
                mem::sync();
                dev_err!(
                    self.dev.as_ref(),
                    "T8122 G15 R48 q4 pending submissions refused ({} -> {}); rolled back {} -> {}\n",
                    before,
                    after,
                    rolled_back,
                    rolled_back.saturating_sub(1)
                );
                return Err(EIO);
            }
            reservation.armed.store(true, Ordering::Release);
            self.g15_counters.submissions.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    /// R48: lower the pending-submission count raised for `reservation`,
    /// at most once. Called by the completion callback and by the submit
    /// error path; only the first caller while armed reaches
    /// `g15_end_submission`.
    pub(crate) fn g15_release_submission(&self, reservation: &G15SubmissionReservation) {
        if reservation.armed.swap(false, Ordering::AcqRel) {
            #[ver(G == G15)]
            self.g15_counters.releases.fetch_add(1, Ordering::Relaxed);
            // Row 15: a job armed under the held count lowers nothing.
            if !reservation.held.load(Ordering::Acquire) {
                self.g15_end_submission();
            }
        }
    }

    /// Count one G15 completion callback; `failed` if it failed the fence.
    pub(crate) fn g15_note_completion(&self, failed: bool) {
        #[ver(G != G15)]
        let _ = failed;
        #[ver(G == G15)]
        {
            self.g15_counters.completions.fetch_add(1, Ordering::Relaxed);
            if failed {
                self.g15_counters
                    .completion_errors
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// R47: release the pending-submission count raised by
    /// `g15_begin_submission` once the job has completed. Native captures
    /// show the count at 1 at every publication of consecutive jobs, so it
    /// returns to 0 between them. Leave it alone if firmware already did.
    /// Only `g15_release_submission` may call this.
    fn g15_end_submission(&self) {
        #[ver(G == G15)]
        {
            let before = self.initdata.g15_globals.with(|raw, _inner| {
                raw.pending_submissions_074
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_sub(1))
                    .unwrap_or(0)
            });
            mem::sync();
            if crate::debug::g15_verbose() {
                dev_info!(
                self.dev.as_ref(),
                "T8122 G15 R47 q4 pending submissions released {} -> {}\n",
                before,
                before.saturating_sub(1)
            );
                }
        }
    }

    /// Publish the bounded G15 QueueInfo registration record. The caller owns
    /// one already-satisfied firmware Barrier at ring[0], so `wptr=1` and the
    /// EventManager-owned slot are firmware-visible without exposing any
    /// RunVertex/RunFragment/RunCompute command.
    pub(crate) fn g15_publish_barrier_queue(
        &self,
        pipe_type: PipeType,
        priority: u32,
        work_queue: fw::types::GpuWeakPointer<fw::workqueue::QueueInfo::ver>,
        event_slot: u8,
        wptr: u16,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (pipe_type, priority, work_queue, event_slot, wptr);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if self.is_crashed() {
                return Err(ENODEV);
            }

            let pipes = match pipe_type {
                PipeType::Vertex => &self.pipes.vtx,
                PipeType::Fragment => &self.pipes.frag,
                PipeType::Compute => &self.pipes.comp,
            };
            let index: usize = priority.try_into()?;
            let mut pipe = pipes.get(index).ok_or(EINVAL)?.lock();

            // Verify EP21 is present before committing a TX-ring entry. This
            // cannot eliminate every transport failure, but avoids creating an
            // unreachable stale pipe entry when the endpoint is absent.
            {
                let mut guard = self.rtkit.lock();
                let mut rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
                if !rtk.as_mut().has_endpoint(EP_DOORBELL) {
                    return Err(ENODEV);
                }
            }

            if !self.g15_firmware_command_gate_enabled() {
                dev_err!(
                    self.dev.as_ref(),
                    "T8122 G15 E033 refusing EP21 pipe doorbell while q4 command submission is disabled\n"
                );
                return Err(EACCES);
            }

            let msg = fw::channels::RunWorkQueueMsg::ver {
                g15_timestamp: U64(workqueue::g15_submission_timestamp()),
                // E186 keeps the E170/E171 bounded registration surrogate
                // byte-identical while correcting the G15 ABI type at +0x08.
                g15_work_queue_fwva: U64(work_queue.into()),
                g15_pipe_type: pipe_type,
                g15_wptr: wptr,
                // E059 proved that the scheduler needs the EventManager-owned
                // slot when ring[0] contains the satisfied Barrier record.
                g15_event_slot: event_slot,
                g15_is_new: true,
            };

            let state_before = pipe.g15_state();
            let token = pipe.send(&msg);
            let state_after_put = pipe.g15_state();
            let doorbell = MSG_TX_DOORBELL | pipe_type as u64 | ((index as u64) << 2);
            dev_info!(
                self.dev.as_ref(),
                "T8122 G15 E033 pipe {:?}/{} state before={:?} after-put={:?} token={} doorbell={:#018x}\n",
                pipe_type,
                index,
                state_before,
                state_after_put,
                token,
                doorbell
            );
            {
                let mut guard = self.rtkit.lock();
                let rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
                if let Err(e) = rtk.send_message(
                    EP_DOORBELL,
                    doorbell,
                ) {
                    // A TX entry exists but its delivery state is uncertain.
                    // Fail-stop so no later host doorbell can accidentally
                    // consume it after backing storage is retired.
                    self.crashed.store(true, Ordering::Release);
                    dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:3880 (submit path)\n");
                    return Err(e);
                }
            }

            let wait_result = pipe.wait_for(token);
            let state_after_wait = pipe.g15_state();
            dev_info!(
                self.dev.as_ref(),
                "T8122 G15 E033 pipe {:?}/{} wait={:?} final-state={:?}\n",
                pipe_type,
                index,
                wait_result,
                state_after_wait
            );
            if let Err(e) = wait_result {
                self.crashed.store(true, Ordering::Release);
                dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:3896 (submit path)\n");
                return Err(e);
            }
            Ok(())
        }
    }

    pub(crate) fn release_context_now(
        &self,
        context: &fw::types::GpuObject<fw::workqueue::GpuContextData>,
    ) -> Result {
        self.invalidate_context(context)
    }

    /// Exact G15 native ReleaseResource transport for the real selected
    /// scheduler resource. E190 keeps this separate from the legacy typed
    /// GpuContext surrogate and leaves it zero-caller until Queue teardown owns
    /// a proven firmware-publication state.
    pub(crate) fn g15_release_resource_fwva_now(
        &self,
        resource_fwva: u64,
        ctx_27: u8,
        ctx_0: u8,
        ctx_1: u8,
        ctx_4: u8,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (resource_fwva, ctx_27, ctx_0, ctx_1, ctx_4);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if resource_fwva == 0 || self.is_crashed() {
                return Err(ENODEV);
            }
            let dc = fw::channels::DeviceControlMsg::ver::ReleaseResource {
                unk_4: 0,
                ctx_27,
                ctx_0,
                ctx_1,
                ctx_4,
                resource_fwva: U64(resource_fwva),
                __pad: Default::default(),
            };
            let tag = unsafe {
                core::ptr::read_unaligned(core::ptr::addr_of!(dc).cast::<u32>())
            };
            if tag != 0x11 {
                return Err(EIO);
            }

            let mut txch = self.tx_channels.lock();
            let token = txch.device_control.send(&dc);
            {
                let mut guard = self.rtkit.lock();
                let rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
                rtk.send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)?;
            }
            txch.device_control.wait_for(token)
        }
    }

    /// E193 zero-caller selected G15 submit/doorbell transaction. All RTKit
    /// endpoint and logical/firmware gate checks happen before E192 mutates the
    /// selected command ring. Once the selected RunWorkQueue is enqueued, any
    /// EP21 delivery failure fail-stops the manager and leaves the E192 ticket
    /// uncompleted so scheduler resources are retained as Uncertain.
    #[allow(dead_code)]
    pub(crate) fn run_g15_selected_job(
        &self,
        job: workqueue::G15SelectedJobSubmission::ver<'_>,
        reservation: &G15SubmissionReservation,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (job, reservation);
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if self.is_crashed()
                || !self.g15_host_command_submission_enabled()
                || !self.g15_firmware_command_gate_enabled()
            {
                return Err(ENODEV);
            }

            // EP21 must exist before the first selected command/ring mutation.
            {
                let mut guard = self.rtkit.lock();
                let mut rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
                if !rtk.as_mut().has_endpoint(EP_DOORBELL) {
                    return Err(ENODEV);
                }
            }

            let pipe_type = job.pipe_type()?;
            let index: usize = job.priority()?.try_into()?;
            let pipes = match pipe_type {
                PipeType::Vertex => &self.pipes.vtx,
                PipeType::Fragment => &self.pipes.frag,
                PipeType::Compute => &self.pipes.comp,
            };
            let mut pipe = pipes.get(index).ok_or(EIO)?.lock();
            self.g15_begin_submission(reservation)?;
            // R48: every early return below must lower the count again, or
            // the next submit sees pending_submissions_074 == 1 and fails
            // with EIO forever. Once `job.run` has queued the command, the
            // completion callback also releases `reservation`; the shared
            // armed flag makes the second release a no-op.
            let rollback = ScopeGuard::new(|| self.g15_release_submission(reservation));
            let state_before = pipe.g15_state();
            let (completion, pipe_token) = job.run(&mut pipe)?;
            let state_after_put = pipe.g15_state();
            if crate::debug::g15_verbose() {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 selected pipe {:?}/{} before={:?} after-put={:?} token={}\n",
                    pipe_type,
                    index,
                    state_before,
                    state_after_put,
                    pipe_token
                );
            }

            // ArmFirmware checks accelerator +0x622 after encoding the pipe
            // record. If the modeled state changed underneath this transaction,
            // do not leave a queued entry available to any later submission.
            if !self.g15_host_command_submission_enabled()
                || !self.g15_firmware_command_gate_enabled()
            {
                self.crashed.store(true, Ordering::Release);
                dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:4029 (submit path)\n");
                core::mem::drop(completion);
                return Err(ENODEV);
            }

            let doorbell = MSG_TX_DOORBELL | pipe_type as u64 | ((index as u64) << 2);
            let send_result = {
                let mut guard = self.rtkit.lock();
                match guard.as_mut().as_pin_mut() {
                    Some(rtk) => rtk.send_message(EP_DOORBELL, doorbell),
                    None => Err(ENODEV),
                }
            };
            if let Err(err) = send_result {
                self.crashed.store(true, Ordering::Release);
                dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:4043 (submit path)\n");
                core::mem::drop(completion);
                return Err(err);
            }

            // Prove the scheduler consumed and returned from this selected
            // RunWorkQueue record before declaring first publication complete.
            // Engine completion remains asynchronous and is observed separately
            // through the stock-empty WorkQueue completion callback.
            let wait_result = pipe.wait_for(pipe_token);
            let state_after_wait = pipe.g15_state();
            if crate::debug::g15_verbose() {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 selected pipe {:?}/{} wait={:?} final={:?}\n",
                    pipe_type,
                    index,
                    wait_result,
                    state_after_wait
                );
            }
            if let Err(err) = wait_result {
                self.crashed.store(true, Ordering::Release);
                dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:4063 (submit path)\n");
                core::mem::drop(completion);
                return Err(err);
            }
            core::mem::drop(pipe);

            if let Err(err) = completion.complete() {
                // EP21 succeeded but host publication bookkeeping did not. The
                // completion ticket marks the scheduler state Uncertain on Drop;
                // fail-stop to prevent a second submission into ambiguous state.
                self.crashed.store(true, Ordering::Release);
                dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:4073 (submit path)\n");
                return Err(err);
            }
            if crate::debug::g15_verbose() {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 selected first RunWorkQueue accepted by scheduler; awaiting engine completion\n"
                );
            }
            // The completion callback now owns the release.
            rollback.dismiss();
            Ok(())
        }
    }

    /// I04 render publication: two selected-channel submissions (the TA and
    /// 3D jobs of one render pass), in the order given, under ONE q4
    /// pending-submission raise. The native capture shows the count at 1
    /// before both publications and 0 only at the pair's completion, so
    /// `reservation` covers the pair and the last completion callback
    /// releases it. Each step mirrors `run_g15_selected_job`: gates,
    /// `before_publish` (W8f: the command's UMA coherency epoch write, under
    /// the pipe lock immediately before the ring write), selected ring write
    /// (`on_published` runs right after the command pointers are in the
    /// ring), doorbell, scheduler acknowledgement. Once anything is
    /// firmware-visible, any later failure fail-stops the manager, because a
    /// half-published pair cannot be completed (the 3D Barrier waits on TA).
    pub(crate) fn run_g15_selected_render_pair(
        &self,
        first: workqueue::G15SelectedJobSubmission::ver<'_>,
        second: workqueue::G15SelectedJobSubmission::ver<'_>,
        serial: Option<(usize, bool)>,
        reservation: &G15SubmissionReservation,
        before_publish: &mut dyn FnMut(PipeType) -> Result,
        on_published: &mut dyn FnMut(PipeType),
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (
                first,
                second,
                serial,
                reservation,
                before_publish,
                on_published,
            );
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if self.is_crashed()
                || !self.g15_host_command_submission_enabled()
                || !self.g15_firmware_command_gate_enabled()
            {
                return Err(ENODEV);
            }
            {
                let mut guard = self.rtkit.lock();
                let mut rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
                if !rtk.as_mut().has_endpoint(EP_DOORBELL) {
                    return Err(ENODEV);
                }
            }
            if first.pipe_type()? == second.pipe_type()? {
                return Err(EINVAL);
            }

            self.g15_begin_submission(reservation)?;
            let rollback = ScopeGuard::new(|| self.g15_release_submission(reservation));
            let mut published_any = false;
            let fail_stop = |published: bool, err: Error| -> Error {
                // Row 15: a pair that fails here otherwise leaves no trace
                // (its fence error is all the client sees).
                dev_err!(
                    self.dev.as_ref(),
                    "G15 render pair publish failed: {:?} (published_any={})\n",
                    err,
                    published
                );
                if published || err == ENOTRECOVERABLE {
                    self.crashed.store(true, Ordering::Release);
                    dev_err!(self.dev.as_ref(), "G15 silent fail-stop at gpu.rs:4144 (submit path)\n");
                }
                err
            };

            // G2 `g15_render_serial`: the TA stamp before publication.
            let (serial_addr, wait_callback) = serial.unwrap_or((0, false));
            // SAFETY: the TA command object is owned by its WorkQueue until
            // completion; the firmware writes the stamp, the CPU only reads.
            let serial_stamp = || unsafe { core::ptr::read_volatile(serial_addr as *const u64) };
            let serial_before = if serial_addr != 0 { serial_stamp() } else { 0 };
            G15_SERIAL_TA_DONE.store(false, Ordering::Release);
            G15_SERIAL_TA_RETIRED.store(false, Ordering::Release);
            G15_SERIAL_TA_FAILED.store(false, Ordering::Release);
            for job in [first, second] {
                let pipe_type = job.pipe_type().map_err(|e| fail_stop(published_any, e))?;
                if published_any && serial_addr != 0 && pipe_type == PipeType::Fragment {
                    // Spin briefly (most TA passes take tens of us), then
                    // sleep in 20 us steps; give up after 1 s.
                    // SAFETY: plain time reads.
                    let t0 = unsafe { kernel::bindings::ktime_get() };
                    let mut polls = 0u32;
                    // The relinker waits for the TA's completion callback
                    // (the stamp alone precedes the visibility of the TA's
                    // tilemap/TPC writes, g2relinkdeg2-204052); serial mode
                    // alone waits for the stamp.
                    let relink = wait_callback;
                    let pending = || {
                        if relink {
                            !G15_SERIAL_TA_RETIRED.load(Ordering::Acquire)
                        } else {
                            serial_stamp() == serial_before
                        }
                    };
                    while pending() {
                        // SAFETY: plain time read.
                        let dt = unsafe { kernel::bindings::ktime_get() } - t0;
                        if dt > 1_000_000_000 {
                            break;
                        }
                        if polls < 100 {
                            // SAFETY: busy-wait only.
                            unsafe { kernel::bindings::__udelay(2) };
                        } else {
                            fsleep(Delta::from_micros(20));
                        }
                        polls += 1;
                    }
                    // SAFETY: plain time read.
                    let dt = unsafe { kernel::bindings::ktime_get() } - t0;
                    let done = !pending();
                    // The stamp precedes the visibility of the TA's tilemap
                    // and TPC writes (the firmware's completion cache
                    // maintenance follows it): settle before reading them.
                    // Only the stamp wait needs a settle; the callback comes
                    // after the firmware's completion processing.
                    let settle = *crate::module_parameters::g15_relink_settle_us.value();
                    if done && settle != 0 && !relink {
                        fsleep(Delta::from_micros(settle.into()));
                    }
                    G15_SERIAL_TA_DONE.store(done, Ordering::Release);
                    if !done || crate::debug::g15_verbose() {
                        dev_info!(
                            self.dev.as_ref(),
                            "G15 serial: 3D after {} ns, TA done {}\n",
                            dt,
                            done
                        );
                    }
                }
                let index: usize = job
                    .priority()
                    .and_then(|p| Ok(p.try_into()?))
                    .map_err(|e| fail_stop(published_any, e))?;
                let pipes = match pipe_type {
                    PipeType::Vertex => &self.pipes.vtx,
                    PipeType::Fragment => &self.pipes.frag,
                    PipeType::Compute => &self.pipes.comp,
                };
                let mut pipe = pipes
                    .get(index)
                    .ok_or(EIO)
                    .map_err(|e| fail_stop(published_any, e))?
                    .lock();
                let state_before = pipe.g15_state();
                before_publish(pipe_type).map_err(|e| fail_stop(published_any, e))?;
                let (completion, pipe_token) =
                    job.run(&mut pipe).map_err(|e| fail_stop(published_any, e))?;
                published_any = true;
                on_published(pipe_type);
                if crate::debug::g15_verbose() {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 render pipe {:?}/{} before={:?} after-put={:?} token={}\n",
                    pipe_type,
                    index,
                    state_before,
                    pipe.g15_state(),
                    pipe_token
                );
                }

                if !self.g15_host_command_submission_enabled()
                    || !self.g15_firmware_command_gate_enabled()
                {
                    core::mem::drop(completion);
                    return Err(fail_stop(true, ENODEV));
                }
                let doorbell = MSG_TX_DOORBELL | pipe_type as u64 | ((index as u64) << 2);
                let send_result = {
                    let mut guard = self.rtkit.lock();
                    match guard.as_mut().as_pin_mut() {
                        Some(rtk) => rtk.send_message(EP_DOORBELL, doorbell),
                        None => Err(ENODEV),
                    }
                };
                if let Err(err) = send_result {
                    core::mem::drop(completion);
                    return Err(fail_stop(true, err));
                }
                let wait_result = pipe.wait_for(pipe_token);
                if crate::debug::g15_verbose() {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 render pipe {:?}/{} wait={:?} final={:?}\n",
                    pipe_type,
                    index,
                    wait_result,
                    pipe.g15_state()
                );
                }
                if let Err(err) = wait_result {
                    core::mem::drop(completion);
                    return Err(fail_stop(true, err));
                }
                core::mem::drop(pipe);
                completion.complete().map_err(|e| fail_stop(true, e))?;
            }
            // The pair's last completion callback now owns the release.
            rollback.dismiss();
            Ok(())
        }
    }

    /// Write one PB descriptor-table record (InitData RuntimePointers
    /// `+0x2b0`). `slot` must be held through a W6 `G15PbSlotLease`, which
    /// makes this the only writer of that record.
    pub(crate) fn g15_set_pb_descriptor(
        &self,
        slot: u8,
        descriptor: fw::initdata::raw::G15PBDescriptor,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (slot, descriptor);
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            // SAFETY: the slot lease gives the caller exclusive ownership of
            // this record; nothing holds a Rust reference into the table.
            unsafe {
                self.initdata
                    .runtime_pointers
                    .g15_pb_desc_table
                    .write_volatile_at(slot.into(), descriptor)?
            };
            mem::sync();
            Ok(())
        }
    }

    /// `g15_pb_bind` bit2: rewrite the first qword of PB descriptor record
    /// `slot` (macOS rewrites it before every job; the firmware updates the
    /// second qword). Same ownership rule as `g15_set_pb_descriptor`.
    pub(crate) fn g15_rewrite_pb_descriptor_head(
        &self,
        slot: u8,
        descriptor: fw::initdata::raw::G15PBDescriptor,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (slot, descriptor);
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            let base = self.initdata.runtime_pointers.g15_pb_desc_table.as_slice().as_ptr() as *mut u32;
            let idx = usize::from(slot);
            if idx >= self.initdata.runtime_pointers.g15_pb_desc_table.len() {
                return Err(EINVAL);
            }
            let w = descriptor.words;
            // SAFETY: inside the table; the slot lease makes the caller the
            // only writer of this record.
            unsafe {
                let p = base.add(idx * 4) as *mut u64;
                core::ptr::write_volatile(p, u64::from(w[0].0) | (u64::from(w[1].0) << 32));
            }
            mem::sync();
            Ok(())
        }
    }

    /// Kick a submission pipe for a submitted job to tell the firmware to start processing it.
    pub(crate) fn run_job(&self, job: workqueue::JobSubmission::ver<'_>) -> Result {
        mod_dev_dbg!(self.dev, "GPU: run_job\n");

        let pipe_type = job.pipe_type();
        mod_dev_dbg!(self.dev, "GPU: run_job: pipe_type={:?}\n", pipe_type);

        let pipes = match pipe_type {
            PipeType::Vertex => &self.pipes.vtx,
            PipeType::Fragment => &self.pipes.frag,
            PipeType::Compute => &self.pipes.comp,
        };

        let index: usize = job.priority() as usize;
        let mut pipe = pipes.get(index).ok_or(EIO)?.lock();

        mod_dev_dbg!(self.dev, "GPU: run_job: run()\n");
        job.run(&mut pipe);
        mod_dev_dbg!(self.dev, "GPU: run_job: ring doorbell\n");

        let mut guard = self.rtkit.lock();
        let rtk = guard.as_mut().as_pin_mut().unwrap();
        rtk.send_message(
            EP_DOORBELL,
            MSG_TX_DOORBELL | pipe_type as u64 | ((index as u64) << 2),
        )?;
        mod_dev_dbg!(self.dev, "GPU: run_job: done\n");

        Ok(())
    }

    pub(crate) fn start_op(self: &Arc<GpuManager::ver>) -> Result<OpGuard> {
        if self.is_crashed() {
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            // Submission accounting moved out of the legacy Globals object on
            // G15. Keep the compile-only variant incapable of queue execution
            // until the replacement shared field is proven.
            return Err(ENODEV);
        }
        #[ver(G != G15)]
        {
            let val = self
                .initdata
                .globals
                .with(|raw, _inner| raw.pending_submissions.fetch_add(1, Ordering::Acquire));

            mod_dev_dbg!(self.dev, "OP start (pending: {})\n", val + 1);
            self.kick_firmware()?;
            Ok(OpGuard(self.clone()))
        }
    }

    fn invalidate_context(
        &self,
        context: &fw::types::GpuObject<fw::workqueue::GpuContextData>,
    ) -> Result {
        mod_dev_dbg!(
            self.dev,
            "Invalidating GPU context @ {:?}\n",
            context.weak_pointer()
        );

        if self.is_crashed() {
            return Err(ENODEV);
        }

        let mut guard = self.alloc.lock();
        let (garbage_count, _) = guard.private.garbage();
        let (garbage_count_gpuro, _) = guard.gpu_ro.garbage();

        let dc = context.with(|raw, _inner| {
            #[ver(G == G15)]
            {
                let (ctx_27, ctx_0, ctx_1, ctx_4) = raw.g15_release_resource_fields();
                fw::channels::DeviceControlMsg::ver::ReleaseResource {
                    unk_4: 0,
                    ctx_27,
                    ctx_0,
                    ctx_1,
                    ctx_4,
                    resource_fwva: U64(context.weak_pointer().into()),
                    __pad: Default::default(),
                }
            }
            #[ver(G != G15)]
            {
                fw::channels::DeviceControlMsg::ver::DestroyContext {
                    unk_4: 0,
                    ctx_23: raw.unk_23,
                    #[ver(V < V13_3)]
                    __pad0: Default::default(),
                    unk_c: U32(0),
                    unk_10: U32(0),
                    ctx_0: raw.unk_0,
                    ctx_1: raw.unk_1,
                    ctx_4: raw.unk_4,
                    #[ver(V < V13_3)]
                    __pad1: Default::default(),
                    #[ver(V < V13_3)]
                    unk_18: 0,
                    gpu_context: Some(context.weak_pointer()),
                    __pad2: Default::default(),
                }
            }
        });

        mod_dev_dbg!(self.dev, "Context invalidation command: {:?}\n", &dc);

        #[ver(G == G15)]
        {
            // E060 exact-target guard: legacy V13.3 Unk0d must not shift G15
            // ReleaseResource away from native opcode 0x11.
            let tag = unsafe {
                core::ptr::read_unaligned(core::ptr::addr_of!(dc).cast::<u32>())
            };
            if tag != 0x11 {
                dev_err!(
                    self.dev.as_ref(),
                    "T8122 G15 E170 refusing malformed ReleaseResource tag {:#x}\n",
                    tag
                );
                return Err(EIO);
            }
            // Once per boot: the periodic kernel-heap GC releases a context
            // about once a second.
            static E170_LOGGED: core::sync::atomic::AtomicBool =
                core::sync::atomic::AtomicBool::new(false);
            if !E170_LOGGED.swap(true, Ordering::Relaxed) {
                dev_info!(
                    self.dev.as_ref(),
                    "T8122 G15 E170 ReleaseResource tag=0x11 ABI check PASS (logged once)\n"
                );
            }
        }

        let mut txch = self.tx_channels.lock();

        let token = txch.device_control.send(&dc);

        {
            let mut guard = self.rtkit.lock();
            let rtk = guard.as_mut().as_pin_mut().unwrap();
            rtk.send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)?;
        }

        txch.device_control.wait_for(token)?;

        mod_dev_dbg!(
            self.dev,
            "GPU context invalidated: {:?}\n",
            context.weak_pointer()
        );

        // The invalidation does a cache flush, so it is okay to collect garbage
        guard.private.collect_garbage(garbage_count);
        guard.gpu_ro.collect_garbage(garbage_count_gpuro);

        Ok(())
    }
}

#[versions(AGX)]
impl GpuManager for GpuManager::ver {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn arc_as_any(self: Arc<Self>) -> Arc<dyn Any + Sync + Send> {
        self as Arc<dyn Any + Sync + Send>
    }

    fn init(&self) -> Result {
        // Pre-G15 firmware expects its legacy Initialize record. Four early
        // macOS 23J631 captures on T8122 instead show one 0x38-byte G15
        // DeviceControl record queued at startup: opcode 0x13 followed by 0x34
        // zero bytes. Under the G15 enum layout that exact discriminant is
        // Unk13. Queue it before MSG_INIT, matching the native ring boundary;
        // firmware consumes it during bootstrap without an EP21 doorbell.
        #[ver(G != G15)]
        self.tx_channels.lock().device_control.send(
            &fw::channels::DeviceControlMsg::ver::Initialize(Default::default()),
        );
        #[ver(G == G15)]
        self.tx_channels.lock().device_control.send(
            &fw::channels::DeviceControlMsg::ver::Unk13(Default::default()),
        );

        let initdata = self.initdata.gpu_va().get();
        let mut guard = self.rtkit.lock();
        let mut rtk = guard.as_mut().as_pin_mut().unwrap();

        rtk.as_mut().boot()?;
        rtk.as_mut().start_endpoint(EP_FIRMWARE)?;
        rtk.as_mut().start_endpoint(EP_DOORBELL)?;
        rtk.as_mut()
            .send_message(EP_FIRMWARE, MSG_INIT | (initdata & INIT_DATA_MASK))?;
        #[ver(G != G15)]
        rtk.as_mut()
            .send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)?;
        core::mem::drop(guard);

        #[ver(G != G15)]
        self.kick_firmware()?;

        #[ver(G == G15)]
        {
            // J615/RTKit-2419 reaches its first stable bootstrap boundary by
            // consuming the prequeued 0x13 with MSG_INIT and publishing
            // q21.firmware_ready. EP21 registers only after this, so neither a
            // DEVCTRL doorbell nor an unconditional KICKFW is part of G15 boot.
            let start = Instant::<Monotonic>::now();
            const READY_TIMEOUT: Delta = Delta::from_millis(1000);
            loop {
                if self.crashed.load(Ordering::Relaxed) {
                    return Err(EIO);
                }
                let ready = self.initdata.g15_q21.with(|raw, _inner| {
                    raw.firmware_ready.load(Ordering::Relaxed)
                });
                if ready == 1 {
                    break;
                }
                if start.elapsed() >= READY_TIMEOUT {
                    return Err(ETIMEDOUT);
                }
                fsleep(Delta::from_millis(1));
            }

            // E152: q21 firmware_ready is the first Linux boundary at which the
            // native q22 consumer is known operational. The exact Apple eager
            // firmware-resource backings were already mapped before its gate was
            // enabled, so activation does not replay them. From this point on,
            // dynamic backing growth and teardown must publish q22 normally.
            self.initdata.g15_mapping_notifier.lock().activate()?;

            // E188 exact normal-start lifetime: q4 +0x070 is enabled once for
            // the settled device runtime, not toggled around individual CL
            // submissions. Userspace submission remains independently gated.
            self.g15_set_command_submission_state(true)?;
        }

        Ok(())
    }

    fn update_globals(&self) {
        let mut timeout: u32 = 2;
        if debug_enabled(DebugFlags::WaitForPowerOff) {
            timeout = 0;
        } else if debug_enabled(DebugFlags::KeepGpuPowered) {
            timeout = 5000;
        }

        #[ver(G != G15)]
        self.initdata.globals.with(|raw, _inner| {
            raw.idle_off_delay_ms.store(timeout, Ordering::Relaxed);
        });
        #[ver(G == G15)]
        let _ = timeout;
    }

    fn alloc(&self) -> Guard<'_, KernelAllocators, MutexBackend> {
        /* Clean up idle contexts */
        let mut garbage_ctx = KVec::new();
        core::mem::swap(&mut *self.garbage_contexts.lock(), &mut garbage_ctx);

        for ctx in garbage_ctx {
            if self.invalidate_context(&ctx).is_err() {
                dev_err!(
                    self.dev.as_ref(),
                    "GpuContext: Failed to invalidate GPU context!\n"
                );
                if debug_enabled(DebugFlags::OopsOnGpuCrash) {
                    panic!("GPU firmware timed out");
                }
            }
        }

        #[allow(unused_mut)]
        let mut guard = self.alloc.lock();
        let (garbage_count, garbage_bytes) = guard.private.garbage();
        let (ro_garbage_count, ro_garbage_bytes) = guard.gpu_ro.garbage();

        if garbage_bytes > MAX_FW_ALLOC_GARBAGE_BYTES
            || ro_garbage_bytes > MAX_FW_ALLOC_GARBAGE_BYTES
            || garbage_count > MAX_FW_ALLOC_GARBAGE_OBJECTS
            || ro_garbage_count > MAX_FW_ALLOC_GARBAGE_OBJECTS
        {
            mod_dev_dbg!(
                self.dev,
                "Collecting kalloc garbage (private: {} objects, {} bytes, gpuro: {} objects, {} bytes)\n",
                garbage_count,
                garbage_bytes,
                ro_garbage_count,
                ro_garbage_bytes
            );
            // G15: no standalone flush exists, but releasing a fresh,
            // never-used context (DeviceControl 0x11 ReleaseResource, ctx IDs
            // 0xff) runs the firmware's data-cache maintenance, and
            // invalidate_context then collects the garbage counted before it.
            // Without this the kernel heaps only shrink when a client exits,
            // and long-lived clients exhaust them (gpu_ro ENOSPC after ~1.5M
            // jobs: the compositor's submits fail and it aborts).
            #[ver(G == G15)]
            {
                core::mem::drop(guard);
                static WARNED15: core::sync::atomic::AtomicBool =
                    core::sync::atomic::AtomicBool::new(false);
                // Everything allocated before the allocator lock is taken, so
                // a failure here never returns with a guard still held.
                let obj = Arc::new((), GFP_KERNEL).map_err(|_| ENOMEM).and_then(|buf| {
                    let mut alloc = self.alloc.lock();
                    alloc.shared.new_object(
                        fw::workqueue::GpuContextData { _buffer: buf },
                        |_inner| fw::workqueue::raw::GpuContextData::g15(),
                    )
                });
                match obj {
                    Ok(o) => match self.invalidate_context(&o) {
                        Ok(()) => {
                            G15_KALLOC_FLUSHES.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            // The release may have been published: the
                            // firmware may still read this object, so keep it.
                            core::mem::forget(o);
                            if !WARNED15.swap(true, Ordering::Relaxed) {
                                dev_err!(self.dev.as_ref(), "G15 kalloc garbage flush failed: {:?}; context kept\n", e);
                            }
                        }
                    },
                    Err(_) => {
                        if !WARNED15.swap(true, Ordering::Relaxed) {
                            dev_err!(self.dev.as_ref(), "G15 kalloc garbage flush: no memory\n");
                        }
                    }
                }
                return self.alloc.lock();
            }
            #[ver(G != G15)]
            {
                if self.flush_fw_cache().is_err() {
                    static WARNED: core::sync::atomic::AtomicBool =
                        core::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        dev_err!(self.dev.as_ref(), "Failed to flush FW cache\n");
                    }
                } else {
                    guard.private.collect_garbage(garbage_count);
                    guard.gpu_ro.collect_garbage(ro_garbage_count);
                }
            }
        }

        guard
    }

    fn new_vm(&self, kernel_range: Range<u64>) -> Result<mmu::Vm> {
        self.uat.new_vm(self.ids.vm.next(), kernel_range)
    }

    fn bind_vm(&self, vm: &mmu::Vm) -> Result<mmu::VmBind> {
        self.uat.bind(vm)
    }

    fn new_queue(
        &self,
        vm: mmu::Vm,
        ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
        ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
        g15_ualloc_range5_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_uncached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_cached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_prime_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_ualloc_range5_prime_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        g15_uma_shared_pools: Option<Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>>,
        g15_render_windows: Option<Arc<Mutex<queue::g15_render_job::G15VmRenderWindows>>>,
        owner_pid: u32,
        priority: u32,
        usc_exec_base: u64,
    ) -> Result<KBox<dyn queue::Queue>> {
        // Exact E147/E148 command-queue-lifetime resource indices are selected
        // before taking the general kernel allocator lock. Any later queue
        // construction failure drops the pair and returns both global indices.
        #[ver(G == G15)]
        let g15_fw_queue_resources = Some(self.g15_select_command_queue_resources()?);
        #[ver(G != G15)]
        let g15_fw_queue_resources = None;
        let mut kalloc = self.alloc();
        let id = self.ids.queue.next();
        #[ver(G == G15)]
        let g15_mapping_notifier = Some(self.initdata.g15_mapping_notifier.arc());
        #[ver(G != G15)]
        let g15_mapping_notifier = None;
        Ok(KBox::new(
            queue::Queue::ver::new(
                &self.dev,
                vm,
                &mut kalloc,
                ualloc,
                ualloc_priv,
                g15_ualloc_range5_code,
                g15_ualloc_range5_uncached,
                g15_ualloc_range5_ppl308,
                g15_ualloc_range5_cached,
                g15_ualloc_range5_prime_code,
                g15_ualloc_range5_prime_ppl308,
                g15_uma_shared_pools,
                owner_pid,
                self.uat.g15_shared_bank1(),
                g15_mapping_notifier,
                g15_fw_queue_resources,
                g15_render_windows,
                self.event_manager.clone(),
                &self.buffer_mgr,
                id,
                priority,
                usc_exec_base,
            )?,
            GFP_KERNEL,
        )?)
    }

    fn kick_firmware(&self) -> Result {
        if self.is_crashed() {
            return Err(ENODEV);
        }

        let mut guard = self.rtkit.lock();
        let rtk = guard.as_mut().as_pin_mut().unwrap();
        rtk.send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_KICKFW)?;

        Ok(())
    }

    fn g15_mapping_pressure_kick(&self) -> Result {
        #[ver(G != G15)]
        {
            return Err(EINVAL);
        }
        #[ver(G == G15)]
        {
            if self.is_crashed() {
                return Err(ENODEV);
            }

            let mut guard = self.rtkit.lock();
            let mut rtk = guard.as_mut().as_pin_mut().ok_or(ENODEV)?;
            if !rtk.as_mut().has_endpoint(EP_DOORBELL) {
                return Err(ENODEV);
            }
            // Exact AGXFirmwareKextRTBuddy::sendAsyncNoteToFirmware()
            // message used by insertNewMappingEntry() once q22 occupancy has
            // both the 0x80 and 0x40 bits set. On G15 this is the same EP21
            // 0x84 message class represented by MSG_FWCTL.
            //
            // Experiment (`g15_q22_wake_kick`): after a long run the last
            // job's unmap is never drained while the firmware is idle; kick
            // the firmware awake first.
            if *module_parameters::g15_q22_wake_kick.value() != 0 {
                rtk.as_mut().send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_KICKFW)?;
            }
            rtk.send_message(EP_DOORBELL, MSG_FWCTL)
        }
    }

    fn flush_fw_cache(&self) -> Result {
        mod_dev_dbg!(self.dev, "Flushing coprocessor data cache\n");

        if self.is_crashed() {
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            // The inherited cache-flush trick used DeviceControl opcode 0x17
            // with invalid context IDs. RTKit-2419 G15 has a different 0x38-byte
            // device-control ABI and native context retirement is opcode 0x11
            // ReleaseResource. Do not emit 0x17 on G15 until an exact standalone
            // cache-flush producer is mechanically identified.
            return Err(ENODEV);
        }

        #[ver(G != G15)]
        {
            // ctx_0 == 0xff or ctx_1 == 0xff cause no effect on context,
            // but this command does a full cache flush too, so abuse it
            // for that.
            let dc = fw::channels::DeviceControlMsg::ver::DestroyContext {
                unk_4: 0,

                ctx_23: 0,
                #[ver(V < V13_3)]
                __pad0: Default::default(),
                unk_c: U32(0),
                unk_10: U32(0),
                ctx_0: 0xff,
                ctx_1: 0xff,
                ctx_4: 0,
                #[ver(V < V13_3)]
                __pad1: Default::default(),
                #[ver(V < V13_3)]
                unk_18: 0,
                gpu_context: None,
                __pad2: Default::default(),
            };

            let mut txch = self.tx_channels.lock();

            let token = txch.device_control.send(&dc);
            {
                let mut guard = self.rtkit.lock();
                let rtk = guard.as_mut().as_pin_mut().unwrap();
                rtk.send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)?;
            }

            txch.device_control.wait_for(token)?;
            Ok(())
        }
    }

    fn ids(&self) -> &SequenceIDs {
        &self.ids
    }

    fn handle_timeout(&self, counter: u32, event_slot: i32, unk: u32) {
        dev_err!(self.dev.as_ref(), " (\\________/) \n");
        dev_err!(self.dev.as_ref(), "  |        |  \n");
        dev_err!(self.dev.as_ref(), "'.| \\  , / |.'\n");
        dev_err!(self.dev.as_ref(), "--| / (( \\ |--\n");
        dev_err!(self.dev.as_ref(), ".'|  _-_-  |'.\n");
        dev_err!(self.dev.as_ref(), "  |________|  \n");
        dev_err!(self.dev.as_ref(), "** GPU timeout nya~!!!!! **\n");
        dev_err!(self.dev.as_ref(), "  Event slot: {}\n", event_slot);
        dev_err!(self.dev.as_ref(), "  Timeout count: {}\n", counter);
        dev_err!(self.dev.as_ref(), "  Unk: {}\n", unk);

        // If we have fault info, consider it a fault.
        let error = match self.get_fault_info() {
            Some(info) => workqueue::WorkError::Fault(info),
            None => workqueue::WorkError::Timeout,
        };
        self.mark_pending_events(event_slot.try_into().ok(), error);
        self.recover();
    }

    fn handle_fault(&self) {
        dev_err!(self.dev.as_ref(), " (\\________/) \n");
        dev_err!(self.dev.as_ref(), "  |        |  \n");
        dev_err!(self.dev.as_ref(), "'.| \\  , / |.'\n");
        dev_err!(self.dev.as_ref(), "--| / (( \\ |--\n");
        dev_err!(self.dev.as_ref(), ".'|  _-_-  |'.\n");
        dev_err!(self.dev.as_ref(), "  |________|  \n");
        dev_err!(self.dev.as_ref(), "GPU fault nya~!!!!!\n");
        let error = match self.get_fault_info() {
            Some(info) => workqueue::WorkError::Fault(info),
            None => workqueue::WorkError::Unknown,
        };
        self.mark_pending_events(None, error);
        self.recover();
    }

    fn handle_channel_error(
        &self,
        error_type: ChannelErrorType,
        pipe_type: u32,
        event_slot: u32,
        event_value: u32,
    ) {
        dev_err!(self.dev.as_ref(), " (\\________/) \n");
        dev_err!(self.dev.as_ref(), "  |        |  \n");
        dev_err!(self.dev.as_ref(), "'.| \\  , / |.'\n");
        dev_err!(self.dev.as_ref(), "--| / (( \\ |--\n");
        dev_err!(self.dev.as_ref(), ".'|  _-_-  |'.\n");
        dev_err!(self.dev.as_ref(), "  |________|  \n");
        dev_err!(self.dev.as_ref(), "GPU channel error nya~!!!!!\n");
        dev_err!(self.dev.as_ref(), "  Error type: {:?}\n", error_type);
        dev_err!(self.dev.as_ref(), "  Pipe type: {}\n", pipe_type);
        dev_err!(self.dev.as_ref(), "  Event slot: {}\n", event_slot);
        dev_err!(self.dev.as_ref(), "  Event value: {:#x?}\n", event_value);

        self.event_manager.mark_error(
            event_slot,
            event_value,
            workqueue::WorkError::ChannelError(error_type),
        );

        let wq = match self.event_manager.get_owner(event_slot) {
            Some(wq) => wq,
            None => {
                dev_err!(
                    self.dev.as_ref(),
                    "Workqueue not found for this event slot!\n"
                );
                return;
            }
        };

        let wq = match wq.as_any().downcast_ref::<workqueue::WorkQueue::ver>() {
            Some(wq) => wq,
            None => {
                dev_crit!(self.dev.as_ref(), "GpuManager mismatched with WorkQueue!\n");
                return;
            }
        };

        if debug_enabled(DebugFlags::VerboseFaults) {
            wq.dump_info();
        }

        let dc = fw::channels::DeviceControlMsg::ver::RecoverChannel {
            pipe_type,
            work_queue: wq.info_pointer(),
            event_value,
            __pad: Default::default(),
        };

        mod_dev_dbg!(self.dev, "Recover Channel command: {:?}\n", &dc);
        let mut txch = self.tx_channels.lock();

        let token = txch.device_control.send(&dc);
        {
            let mut guard = self.rtkit.lock();
            let rtk = guard.as_mut().as_pin_mut().unwrap();
            if rtk
                .send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)
                .is_err()
            {
                dev_err!(
                    self.dev.as_ref(),
                    "Failed to send Recover Channel command\n"
                );
            }
        }

        if txch.device_control.wait_for(token).is_err() {
            dev_err!(
                self.dev.as_ref(),
                "Timed out waiting for Recover Channel command\n"
            );
        }

        if debug_enabled(DebugFlags::VerboseFaults) {
            wq.dump_info();
        }
    }

    fn ack_grow(&self, buffer_slot: u32, vm_slot: u32, counter: u32) {
        #[ver(G == G15)]
        {
            // The G15 halt-count source is not the legacy FwStatus block.
            // Refuse to emit a malformed grow acknowledgement.
            dev_err!(
                self.dev.as_ref(),
                "G15 TVB grow acknowledgement ABI is not mapped yet\n"
            );
            return;
        }
        #[ver(G != G15)]
        {
            let halt_count = self
                .initdata
                .fw_status
                .with(|raw, _inner| raw.flags.halt_count.load(Ordering::Relaxed));

            let dc = fw::channels::DeviceControlMsg::ver::GrowTVBAck {
                unk_4: 1,
                buffer_slot,
                vm_slot,
                counter,
                subpipe: 0, // TODO
                halt_count: U64(halt_count),
                __pad: Default::default(),
            };

            mod_dev_dbg!(self.dev, "TVB Grow Ack command: {:?}\n", &dc);

            let mut txch = self.tx_channels.lock();

            txch.device_control.send(&dc);
            {
                let mut guard = self.rtkit.lock();
                let rtk = guard.as_mut().as_pin_mut().unwrap();
                if rtk
                    .send_message(EP_DOORBELL, MSG_TX_DOORBELL | DOORBELL_DEVCTRL)
                    .is_err()
                {
                    dev_err!(self.dev.as_ref(), "Failed to send TVB Grow Ack command\n");
                }
            }
        }
    }

    fn fwctl(&self, msg: fw::channels::FwCtlMsg) -> Result {
        if self.is_crashed() {
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            // q22 +0x4568/+0x4570 is the exact G15 successor. Apple proves the
            // new +0x14 dword is zero, but notifyNewMapping() also constructs
            // the legacy-looking +0x08/+0x10/+0x12 fields differently. Keep
            // this fail-closed until the G15-native request encoder is ported.
            let _ = msg;
            return Err(ENODEV);
        }
        #[ver(G != G15)]
        {
            let mut fwctl = self.fwctl_channel.lock();
            let token = fwctl.send(&msg);
            {
                let mut guard = self.rtkit.lock();
                let rtk = guard.as_mut().as_pin_mut().unwrap();
                rtk.send_message(EP_DOORBELL, MSG_FWCTL)?;
            }
            fwctl.wait_for(token)?;
            Ok(())
        }
    }

    fn get_cfg(&self) -> &'static hw::HwConfig {
        self.cfg
    }

    fn get_dyncfg(&self) -> &hw::DynConfig {
        &self.dyncfg
    }

    fn free_context(
        &self,
        ctx: KBox<fw::types::GpuObject<fw::workqueue::GpuContextData>>,
        published_to_firmware: bool,
    ) {
        #[ver(G != G15)]
        let _ = published_to_firmware;

        #[ver(G == G15)]
        {
            if !published_to_firmware {
                core::mem::drop(ctx);
                return;
            }
        }

        // Older generations always need the legacy deferred invalidation. G15
        // reaches this path only if a publication attempt was not followed by a
        // confirmed native ReleaseResource completion; retaining the object is
        // safer than freeing a firmware-visible pointer.
        let mut garbage = self.garbage_contexts.lock();

        if garbage.push(ctx, GFP_KERNEL).is_err() {
            dev_err!(
                self.dev.as_ref(),
                "Failed to reserve space for freed context, deadlock possible.\n"
            );
        }
    }

    fn is_crashed(&self) -> bool {
        self.crashed.load(Ordering::Relaxed)
    }

    /// Read-only state at a fail-stop: UAT handoff / GPTBAT, GFX power, the
    /// GPU MMU fault registers (only with GFX on), the GFX ASC CPU_CONTROL.
    fn g15_fail_stop_forensics(&self) {
        self.uat.g15_forensics();
        let rd = |pa: u64| -> Option<u32> {
            // SAFETY: maps one MMIO page for one read; unmapped below.
            let p = unsafe { kernel::bindings::ioremap_np(pa & !0xfff, 0x1000) } as *mut u8;
            if p.is_null() {
                return None;
            }
            // SAFETY: offset inside the mapped page.
            let v = unsafe { kernel::bindings::readl(p.add((pa & 0xfff) as usize) as *const _) };
            // SAFETY: `p` came from ioremap above.
            unsafe { kernel::bindings::iounmap(p as *mut _) };
            Some(v)
        };
        let pm = rd(0x2_d070_01e0);
        let gfx_on = pm.is_some_and(|v| (v >> 4) & 0xf == 0xf);
        dev_err!(self.dev.as_ref(), "G15 forensics: PMGR GFX +0x1e0={:x?} on={}\n", pm, gfx_on);
        dev_err!(self.dev.as_ref(), "G15 forensics: ASC CPU_CONTROL={:x?}\n", rd(0x2_9240_0044));
        if gfx_on {
            let res = &(*self.dev).resources;
            let lo = res.g15_sgx_peek32(0xd8c0) as u64 | (res.g15_sgx_peek32(0xd8c4) as u64) << 32;
            let ad = res.g15_sgx_peek32(0xd8c8) as u64 | (res.g15_sgx_peek32(0xd8cc) as u64) << 32;
            let legacy = res.g15_sgx_peek32(0x17030) as u64 | (res.g15_sgx_peek32(0x17034) as u64) << 32;
            dev_err!(
                self.dev.as_ref(),
                "G15 forensics: FAULT_INFO(0xd8c0)={:#018x} FAULT_ADDR(0xd8c8)={:#018x} legacy 0x17030={:#018x}\n",
                lo, ad, legacy
            );
            if lo & 1 != 0 {
                dev_err!(
                    self.dev.as_ref(),
                    "G15 forensics: fault valid: vm_slot={} unit={:#x} level={} read={} reason={}\n",
                    (lo >> 17) & 0x3f, (lo >> 9) & 0xff, (lo >> 7) & 3, (lo >> 4) & 1, (lo >> 1) & 7
                );
            }
        }
    }

    fn g15_fail_stop(&self, why: &str) {
        if self.crashed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.g15_recovery_snapshot(why);
        self.g15_fail_stop_forensics();
        dev_err!(
            self.dev.as_ref(),
            "G15 fail-stop ({}): failing all jobs, GPU unusable until reboot\n",
            why
        );
        self.event_manager.fail_all(workqueue::WorkError::Timeout);
    }

    fn map_timestamp_buffer(
        &self,
        mut bo: gem::ObjectRef,
        range: Range<usize>,
    ) -> Result<mmu::KernelMapping> {
        bo.map_range_into_range(
            self.uat.kernel_vm(),
            range,
            IOVA_KERN_TIMESTAMP_RANGE,
            mmu::UAT_PGSZ as u64,
            mmu::PROT_FW_SHARED_RW,
            false,
        )
    }
}

#[versions(AGX)]
impl GpuManagerPriv for GpuManager::ver {
    fn end_op(&self) {
        #[ver(G != G15)]
        {
            let val = self
                .initdata
                .globals
                .with(|raw, _inner| raw.pending_submissions.fetch_sub(1, Ordering::Release));

            mod_dev_dbg!(self.dev, "OP end (pending: {})\n", val - 1);
        }
        #[ver(G == G15)]
        {
            // start_op() is hard-blocked for the compile-only G15 variant.
        }
    }
}

/// Hex-dump the RTKit crashlog sections the RTKit parser does not decode
/// (anything but CLHE/Cstr/Cver/Cmbx/Ctim/Crg8), up to 1 KiB each, so
/// firmware crash details reach the persistent kernel log.
fn g15_dump_crashlog_sections(dev: &kernel::device::Device, log: &[u8]) {
    let u32_at = |off: usize| -> Option<u32> {
        log.get(off..off + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let Some(total) = u32_at(8) else { return };
    let end = (total as usize).min(log.len());
    let mut off = 0x20usize;
    let known = [*b"CLHE", *b"Cstr", *b"Cver", *b"Cmbx", *b"Ctim", *b"Crg8"];
    while off + 16 <= end {
        let (Some(fourcc), Some(size)) = (u32_at(off), u32_at(off + 12)) else { break };
        let size = size as usize;
        if size < 16 || off + size > end {
            break;
        }
        let tag = fourcc.to_be_bytes();
        if tag == *b"CLHE" {
            break;
        }
        if !known.contains(&tag) {
            let body = &log[off + 16..off + size];
            dev_err!(
                dev,
                "G15 crashlog section {:?} ({:#x} bytes):\n",
                core::str::from_utf8(&tag).unwrap_or("????"),
                body.len()
            );
            for (i, chunk) in body.chunks(32).take(32).enumerate() {
                let mut line = [0u8; 32 * 3];
                let mut n = 0;
                for b in chunk {
                    let hex = b"0123456789abcdef";
                    line[n] = hex[(b >> 4) as usize];
                    line[n + 1] = hex[(b & 0xf) as usize];
                    line[n + 2] = b' ';
                    n += 3;
                }
                dev_err!(
                    dev,
                    "  +{:#05x}: {}\n",
                    i * 32,
                    core::str::from_utf8(&line[..n]).unwrap_or("")
                );
            }
        }
        off += size;
    }
}
