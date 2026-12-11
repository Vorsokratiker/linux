// SPDX-License-Identifier: GPL-2.0-only OR MIT
#![allow(clippy::unusual_byte_groupings)]

//! File implementation, which represents a single DRM client.
//!
//! This is in charge of managing the resources associated with one GPU client, including an
//! arbitrary number of submission queues and Vm objects, and reporting hardware/driver
//! information to userspace and accepting submissions.

use crate::debug::*;
use crate::driver::AsahiDevice;
use crate::{
    alloc,
    buffer,
    driver,
    gem,
    hw,
    mmu,
    module_parameters,
    queue,
    util::{
        align,
        align_down,
        gcd,
        AnyBitPattern,
        RangeExt,
        Reader, //
    }, //
};
use core::mem::MaybeUninit;
use core::ops::Deref;
use core::ops::Range;
use core::ptr::addr_of_mut;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use kernel::bindings;
use kernel::dma_fence::RawDmaFence;
use kernel::drm::gem::BaseObject;
use kernel::error::code::*;
use kernel::new_mutex;
use kernel::prelude::*;
use kernel::sync::{
    Arc,
    Mutex, //
};
use kernel::time::NSEC_PER_SEC;
use kernel::uaccess::{
    UserPtr,
    UserSlice, //
};
use kernel::{
    dma_fence,
    drm,
    uapi,
    xarray, //
};

const DEBUG_CLASS: DebugFlags = DebugFlags::File;

pub(crate) const MAX_COMMANDS_PER_SUBMISSION: u32 = 64;

// R22 permits exactly two module-lifetime submissions: a terminate-only prime
// followed by the unchanged pipeline launch on the same queue/channel.
static G15_STOCK_EMPTY_COMPUTE_COUNT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn claim_g15_stock_empty_compute() -> Result<u32> {
    let mut count = G15_STOCK_EMPTY_COMPUTE_COUNT.load(Ordering::Acquire);
    loop {
        if count >= 1 {
            return Err(EBUSY);
        }
        match G15_STOCK_EMPTY_COMPUTE_COUNT.compare_exchange_weak(
            count,
            count + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Ok(count),
            Err(actual) => count = actual,
        }
    }
}

/// A client instance of an `mmu::Vm` address space.
struct Vm {
    ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
    ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
    // G15 eGartRange 5 lives above the 39-bit userspace ABI but inside the
    // per-client bank-0 TTBR0. Only instantiate this on a sufficiently wide
    // hardware IAS; current G13/G14 VMs therefore keep no extra allocator.
    g15_ualloc_range5_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    g15_ualloc_range5_uncached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    g15_ualloc_range5_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    g15_ualloc_range5_cached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    g15_ualloc_range5_prime_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    g15_ualloc_range5_prime_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    // Exact J615 `AGXShared +0x1b8` analogue. Keep only the four weak pool
    // identities at client-VM lifetime; E140 intentionally exposes no Queue
    // accessor and performs no UMAPool construction/retention.
    _g15_uma_shared_pools: Option<Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>>,
    // I04: native render VA windows of this VM, created lazily by the first
    // G15 user render on any of its queues.
    g15_render_windows: Option<Arc<Mutex<queue::g15_render_job::G15VmRenderWindows>>>,
    /// G15: the device job slot. Dropping the Vm unmaps the whole user
    /// range; it holds the slot meanwhile so no job is reading it (a client
    /// killed mid-render drops its Vms while that render runs).
    g15_job_gate: Option<Arc<queue::G15JobGate>>,
    /// G15: the device, to tell a dead GPU from a running job at teardown.
    g15_dev: Option<crate::driver::AsahiDevRef>,
    vm: mmu::Vm,
    kernel_range: Range<u64>,
    _dummy_mapping: Option<mmu::KernelMapping>,
    /// G15: the job slot held during teardown. Declared last so it drops
    /// after every other field (render windows, allocators, mappings).
    g15_teardown_slot: Option<queue::G15JobSlot>,
}

impl Drop for Vm {
    fn drop(&mut self) {
        // G15: hold the job slot across the unmap and the drop of every
        // mapping owner (see `queue::G15JobGate::claim_for_teardown`).
        if let (Some(gate), Some(dev)) = (self.g15_job_gate.as_ref(), self.g15_dev.as_ref()) {
            let max_ms = queue::G15_TEARDOWN_WAIT_MAX_MS;
            self.g15_teardown_slot =
                queue::G15JobGate::claim_for_teardown(gate, max_ms, &|| dev.gpu.is_crashed(), 1);
            if self.g15_teardown_slot.is_none() {
                // No slot: a job may still run (120 s ceiling passed, or the
                // GPU crashed with an uncancelable job). Leave the user range
                // mapped and keep its page tables and every mapping owner
                // alive (leaked) rather than unmap under it.
                pr_err!("Vm::Drop: no G15 job slot (timeout or fail-stop after up to {} ms); leaving the VM mapped\n", max_ms);
                core::mem::forget(self.vm.clone());
                core::mem::forget(self.ualloc.clone());
                core::mem::forget(self.ualloc_priv.clone());
                for a in [
                    &self.g15_ualloc_range5_code,
                    &self.g15_ualloc_range5_uncached,
                    &self.g15_ualloc_range5_ppl308,
                    &self.g15_ualloc_range5_cached,
                    &self.g15_ualloc_range5_prime_code,
                    &self.g15_ualloc_range5_prime_ppl308,
                ] {
                    if let Some(a) = a {
                        core::mem::forget(a.clone());
                    }
                }
                if let Some(w) = self.g15_render_windows.as_ref() {
                    core::mem::forget(w.clone());
                }
                if let Some(m) = self._dummy_mapping.take() {
                    core::mem::forget(m);
                }
                return;
            }
        }
        // When the user Vm is dropped, unmap everything in the user range
        let left_range = VM_USER_RANGE.start..self.kernel_range.start;
        let right_range = self.kernel_range.end..VM_USER_RANGE.end;

        if !left_range.is_empty()
            && self
                .vm
                .unmap_range(left_range.start, left_range.range())
                .is_err()
        {
            pr_err!("Vm::Drop: vm.unmap_range() failed\n");
        }
        if !right_range.is_empty()
            && self
                .vm
                .unmap_range(right_range.start, right_range.range())
                .is_err()
        {
            pr_err!("Vm::Drop: vm.unmap_range() failed\n");
        }

        self.vm.bo_deferred_cleanup();
    }
}

/// Sync object from userspace.
pub(crate) struct SyncItem {
    pub(crate) syncobj: drm::syncobj::SyncObj,
    pub(crate) fence: Option<dma_fence::Fence>,
    pub(crate) chain_fence: Option<dma_fence::FenceChain>,
    pub(crate) timeline_value: u64,
}

impl SyncItem {
    fn parse_one(file: &DrmFile, data: uapi::drm_asahi_sync, out: bool) -> Result<SyncItem> {
        match data.sync_type {
            uapi::drm_asahi_sync_type_DRM_ASAHI_SYNC_SYNCOBJ => {
                if data.timeline_value != 0 {
                    cls_pr_debug!(Errors, "Non-timeline sync object with a nonzero value\n");
                    return Err(EINVAL);
                }
                let syncobj = drm::syncobj::SyncObj::lookup_handle(file, data.handle)?;

                Ok(SyncItem {
                    fence: if out {
                        None
                    } else {
                        Some(syncobj.fence_get().ok_or_else(|| {
                            cls_pr_debug!(Errors, "Failed to get fence from sync object\n");
                            EINVAL
                        })?)
                    },
                    syncobj,
                    chain_fence: None,
                    timeline_value: data.timeline_value,
                })
            }
            uapi::drm_asahi_sync_type_DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ => {
                let syncobj = drm::syncobj::SyncObj::lookup_handle(file, data.handle)?;
                let fence = if out {
                    None
                } else {
                    syncobj
                        .fence_get()
                        .ok_or_else(|| {
                            cls_pr_debug!(
                                Errors,
                                "Failed to get fence from timeline sync object\n"
                            );
                            EINVAL
                        })?
                        .chain_find_seqno(data.timeline_value)?
                };

                Ok(SyncItem {
                    fence,
                    syncobj,
                    chain_fence: if out {
                        Some(dma_fence::FenceChain::new()?)
                    } else {
                        None
                    },
                    timeline_value: data.timeline_value,
                })
            }
            _ => {
                cls_pr_debug!(Errors, "Invalid sync type {}\n", data.sync_type);
                Err(EINVAL)
            }
        }
    }

    fn parse_array(
        file: &DrmFile,
        ptr: u64,
        in_count: u32,
        out_count: u32,
    ) -> Result<KVec<SyncItem>> {
        let count = in_count + out_count;
        let mut vec = KVec::with_capacity(count as usize, GFP_KERNEL)?;

        const STRIDE: usize = core::mem::size_of::<uapi::drm_asahi_sync>();
        let size = STRIDE * count as usize;

        // SAFETY: We only read this once, so there are no TOCTOU issues.
        let mut reader = UserSlice::new(UserPtr::from_addr(ptr as _), size).reader();

        for i in 0..count {
            let mut sync: MaybeUninit<uapi::drm_asahi_sync> = MaybeUninit::uninit();

            // SAFETY: The size of `sync` is STRIDE
            reader.read_raw(unsafe {
                core::slice::from_raw_parts_mut(sync.as_mut_ptr() as *mut MaybeUninit<u8>, STRIDE)
            })?;

            // SAFETY: All bit patterns in the struct are valid
            let sync = unsafe { sync.assume_init() };

            vec.push(SyncItem::parse_one(file, sync, i >= in_count)?, GFP_KERNEL)?;
        }

        Ok(vec)
    }
}

#[derive(Clone)]
pub(crate) enum Object {
    TimestampBuffer(Arc<mmu::KernelMapping>),
}

/// State associated with a client.
// #[pin_data]
pub(crate) struct File {
    id: u64,
    // E154 exact J615 IOGPUDevice +0x60 counterpart. Apple snapshots
    // proc_pid(get_bsdtask_info(task)) at per-client device construction and
    // copies it through IOGPUCommandQueue +0x490 -> AGXChannel +0x4c. Capture
    // the opening process once so fd handoff cannot silently change identity.
    owner_pid: u32,
    /// G15: the client called DRM_IOCTL_ASAHI_G15_OPT_IN; SUBMIT is ENODEV
    /// until it has.
    g15_opt_in: AtomicBool,
    // Fields drop in declaration order: vms before queues. Each Vm drop
    // takes the G15 job slot before it unmaps, so a killed client's running
    // render finishes first. Queues first (ef6f2435d) crashed the firmware
    // under fresh-process churn (q22 drain timeout after the next client's
    // first render, G2 areas row 66) with the same completion-to-teardown
    // gaps as this order, which passed 720/720 (`dropA-233138`).
    // #[pin]
    vms: xarray::XArray<KBox<Vm>>,
    // #[pin]
    queues: xarray::XArray<Arc<Mutex<KBox<dyn queue::Queue>>>>,
    // #[pin]
    objects: xarray::XArray<KBox<Object>>,
}

/// Convenience type alias for our DRM `File` type.
pub(crate) type DrmFile = drm::File<File>;

/// Available VM range for the user
const VM_USER_RANGE: Range<u64> = mmu::IOVA_USER_USABLE_RANGE;

/// Minimum reserved AS for kernel mappings
const VM_KERNEL_MIN_SIZE: u64 = 0x20000000;

impl drm::file::DriverFile for File {
    type Driver = driver::AsahiDriver;

    /// Create a new `File` instance for a fresh client.
    fn open(device: &AsahiDevice) -> Result<Pin<KBox<Self>>> {
        debug::update_debug_flags();

        let gpu = &device.gpu;
        let id = gpu.ids().file.next();
        let owner_pid: u32 = kernel::current!()
            .group_leader()
            .pid()
            .try_into()
            .map_err(|_| EINVAL)?;

        mod_dev_dbg!(device, "[File {}]: DRM device opened\n", id);
        Ok(KBox::pin_init(File::new(id, owner_pid), GFP_KERNEL)?)
    }

    fn as_raw(&self) -> *mut bindings::drm_file {
        todo!()
    }
}

// SAFETY: All bit patterns are valid by construction.
unsafe impl AnyBitPattern for uapi::drm_asahi_gem_bind_op {}

/// Log the first 16 refusals device-wide, then stay quiet.
#[inline(never)]
fn dev_info_ratelimited_g15_opt_in(device: &AsahiDevice<drm::device::Registered>, id: u64) {
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
        dev_info!(device.as_ref(), "G15: SUBMIT refused, file {} has not opted in\n", id);
    }
}

impl File {
    /// E163 G15 userspace gate beyond passive Queue lifetime. Queue creation
    /// may allocate private/unpublished QueueInfo state and q22-tracked resource
    /// mappings, but special shared-object binding and submission remain blocked.
    fn reject_g15_client_mutation(device: &AsahiDevice) -> Result<()> {
        if device.gpu.get_cfg().gpu_gen == hw::GpuGen::G15 {
            Err(ENODEV)
        } else {
            Ok(())
        }
    }

    fn new(id: u64, owner_pid: u32) -> impl PinInit<Self, Error> {
        unsafe {
            pin_init::pin_init_from_closure(move |slot: *mut Self| {
                let raw_vms = addr_of_mut!((*slot).vms);
                xarray::XArray::<KBox<Vm>>::new(xarray::AllocKind::Alloc1)
                    .__pinned_init(raw_vms)?;

                let raw_queues = addr_of_mut!((*slot).queues);
                xarray::XArray::<Arc<Mutex<KBox<dyn queue::Queue>>>>::new(
                    xarray::AllocKind::Alloc1,
                )
                .__pinned_init(raw_queues)?;

                let raw_objects = addr_of_mut!((*slot).objects);
                xarray::XArray::<KBox<Object>>::new(xarray::AllocKind::Alloc1)
                    .__pinned_init(raw_objects)?;

                (*slot).id = id;
                (*slot).owner_pid = owner_pid;
                addr_of_mut!((*slot).g15_opt_in).write(AtomicBool::new(false));
                Ok(())
            })
        }
    }

    fn vms(self: Pin<&Self>) -> Pin<&xarray::XArray<KBox<Vm>>> {
        // SAFETY: Structural pinned projection for vms.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.vms) }
    }

    #[allow(clippy::type_complexity)]
    fn queues(self: Pin<&Self>) -> Pin<&xarray::XArray<Arc<Mutex<KBox<dyn queue::Queue>>>>> {
        // SAFETY: Structural pinned projection for queues.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.queues) }
    }

    fn objects(self: Pin<&Self>) -> Pin<&xarray::XArray<KBox<Object>>> {
        // SAFETY: Structural pinned projection for objects.
        // We never move out of this field.
        unsafe { self.map_unchecked(|s| &s.objects) }
    }

    /// IOCTL: get_param: Get a driver parameter value.
    pub(crate) fn get_params(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_get_params,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(device, "[File {}]: IOCTL: get_params\n", file.inner().id);

        let gpu = &device.gpu;

        if data.param_group != 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "get_params: Invalid arguments\n");
            return Err(EINVAL);
        }

        if gpu.is_crashed() {
            return Err(ENODEV);
        }

        let mut params = uapi::drm_asahi_params_global {
            features: 0,

            gpu_generation: gpu.get_dyncfg().id.gpu_gen as u32,
            gpu_variant: gpu.get_dyncfg().id.gpu_variant as u32,
            gpu_revision: gpu.get_dyncfg().id.gpu_rev as u32,
            chip_id: gpu.get_cfg().chip_id,

            num_dies: gpu.get_cfg().num_dies,
            num_clusters_total: gpu.get_dyncfg().id.num_clusters,
            num_cores_per_cluster: gpu.get_dyncfg().id.num_cores,
            core_masks: [0; uapi::DRM_ASAHI_MAX_CLUSTERS as usize],

            vm_start: VM_USER_RANGE.start,
            vm_end: VM_USER_RANGE.end,
            vm_kernel_min_size: VM_KERNEL_MIN_SIZE,

            max_commands_per_submission: MAX_COMMANDS_PER_SUBMISSION,
            max_attachments: crate::microseq::MAX_ATTACHMENTS as u32,
            max_frequency_khz: gpu.get_dyncfg().pwr.max_frequency_khz(),

            command_timestamp_frequency_hz: 1_000_000_000, // User timestamps always in nanoseconds

            usc_window_start: 0,
            usc_window_end: 0,
            render_context_start: 0,
            render_context_end: 0,
        };

        // I05: G15 shaders can only fetch from the VM_BIND USC window.
        let is_g15 = gpu.get_cfg().gpu_gen == hw::GpuGen::G15;
        if is_g15 {
            params.usc_window_start = mmu::G15_USC_USER_WINDOW.start;
            params.usc_window_end = mmu::G15_USC_USER_WINDOW.end;
            // I09 R8: where user VDM streams and PPP state may go.
            params.render_context_start = uapi::DRM_ASAHI_G15_RENDER_CONTEXT_USER_START as u64;
            params.render_context_end = uapi::DRM_ASAHI_G15_RENDER_CONTEXT_END as u64;
            // The G15 submit gate takes exactly one command and no attachment
            // commands (see Queue::submit); advertise that, not the
            // firmware-generic limits.
            params.max_commands_per_submission = 1;
            params.max_attachments = 0;
        }

        for (i, mask) in gpu.get_dyncfg().id.core_masks.iter().enumerate() {
            *(params.core_masks.get_mut(i).ok_or(EIO)?) = (*mask).into();
        }

        // G15 always runs with soft faults (InitData soft_fault_settings 3,
        // as macOS); fault_control does not reach its init path.
        if is_g15 || *module_parameters::fault_control.value() == 0xb {
            params.features |= uapi::drm_asahi_feature_DRM_ASAHI_FEATURE_SOFT_FAULTS as u64;
        }

        let size = core::mem::size_of::<uapi::drm_asahi_params_global>().min(data.size.try_into()?);

        // SAFETY: We only write to this userptr once, so there are no TOCTOU issues.
        let mut params_writer =
            UserSlice::new(UserPtr::from_addr(data.pointer as _), size).writer();

        // SAFETY: `size` is at most the sizeof of `params`
        params_writer.write_slice(unsafe {
            core::slice::from_raw_parts(&params as *const _ as *const u8, size)
        })?;

        Ok(0)
    }

    /// IOCTL: vm_create: Create a new `Vm`.
    pub(crate) fn vm_create(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_vm_create,
        file: &DrmFile,
    ) -> Result<u32> {
        let kernel_range = data.kernel_start..data.kernel_end;

        // Validate requested kernel range
        if !VM_USER_RANGE.is_superset(kernel_range.clone())
            || kernel_range.range() < VM_KERNEL_MIN_SIZE
            || kernel_range.start & (mmu::UAT_PGMSK as u64) != 0
            || kernel_range.end & (mmu::UAT_PGMSK as u64) != 0
        {
            cls_pr_debug!(Errors, "vm_create: Invalid kernel range\n");
            return Err(EINVAL);
        }

        // Align to buffer::PAGE_SIZE so the allocators are happy
        let kernel_range = align(kernel_range.start, buffer::PAGE_SIZE as u64)
            ..align_down(kernel_range.end, buffer::PAGE_SIZE as u64);

        let kernel_half_size = align_down(kernel_range.range() >> 1, buffer::PAGE_SIZE as u64);
        let kernel_gpu_range = kernel_range.start..(kernel_range.start + kernel_half_size);
        let kernel_gpufw_range = kernel_gpu_range.end..kernel_range.end;

        let gpu = &device.gpu;
        let file_id = file.inner().id;
        let vm = gpu.new_vm(kernel_range.clone())?;

        let vm_xa = file.inner().vms();
        let resv = vm_xa.lock().reserve_limit(1..=u32::MAX, GFP_KERNEL)?;
        let id: u32 = resv.index().try_into()?;

        mod_dev_dbg!(device, "[File {} VM {}]: VM Create\n", file_id, id);
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating allocators\n",
            file_id,
            id
        );
        let ualloc = Arc::pin_init(
            new_mutex!(alloc::DefaultAllocator::new(
                device,
                &vm,
                kernel_gpu_range,
                buffer::PAGE_SIZE,
                mmu::PROT_GPU_SHARED_RW,
                512 * 1024,
                true,
                fmt!("File {} VM {} GPU Shared", file_id, id),
                false,
            )?),
            GFP_KERNEL,
        )?;
        let ualloc_priv = Arc::pin_init(
            new_mutex!(alloc::DefaultAllocator::new(
                device,
                &vm,
                kernel_gpufw_range,
                buffer::PAGE_SIZE,
                mmu::PROT_GPU_FW_PRIV_RW,
                64 * 1024,
                true,
                fmt!("File {} VM {} GPU FW Private", file_id, id),
                false,
            )?),
            GFP_KERNEL,
        )?;

        let (
            g15_ualloc_range5_code,
            g15_ualloc_range5_uncached,
            g15_ualloc_range5_ppl308,
            g15_ualloc_range5_cached,
            g15_ualloc_range5_prime_code,
            g15_ualloc_range5_prime_ppl308,
            g15_uma_shared_pools,
        ) = if gpu.get_cfg().uat_ias >= 42 {
                (
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_CODE,
                            buffer::PAGE_SIZE,
                            // E347: hold low VA and uncached memory fixed,
                            // then clear only the GPU RW/UXN permission bit by
                            // selecting the existing GPU-shared RO class.
                            mmu::PROT_GPU_SHARED_RO,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 Code", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_UNCACHED,
                            buffer::PAGE_SIZE,
                            // Native CL command-region mappings are AP=2 shared RW.
                            mmu::PROT_GPU_SHARED_RW,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 Uncached", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_PPL308,
                            buffer::PAGE_SIZE,
                            mmu::PROT_GPU_SHARED_RW,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 PPL308", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_CACHED,
                            buffer::PAGE_SIZE,
                            // Native early write1337 list leaves are AP=2 cached RW (0xc83).
                            mmu::PROT_G15_RANGE5_CODE,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 Cached", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_PRIME_CODE,
                            buffer::PAGE_SIZE,
                            mmu::PROT_GPU_SHARED_RO,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 Prime Code", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(alloc::DefaultAllocator::new(
                            device,
                            &vm,
                            mmu::G15_GART_RANGE5_PRIME_PPL308,
                            buffer::PAGE_SIZE,
                            mmu::PROT_GPU_SHARED_RW,
                            64 * 1024,
                            true,
                            fmt!("File {} VM {} G15 Range 5 Prime PPL308", file_id, id),
                            false,
                        )?),
                        GFP_KERNEL,
                    )?),
                    Some(Arc::pin_init(
                        new_mutex!(
                            buffer::G15ClientUmaPoolContainerState::new_client_address_space(),
                            "g15_uma_shared_pools"
                        ),
                        GFP_KERNEL,
                    )?),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating dummy object\n",
            file_id,
            id
        );
        let g15_render_windows = if gpu.get_cfg().gpu_gen == hw::GpuGen::G15 {
            Some(Arc::pin_init(
                new_mutex!(
                    queue::g15_render_job::G15VmRenderWindows::new(kernel_range.clone()),
                    "g15_render_windows"
                ),
                GFP_KERNEL,
            )?)
        } else {
            None
        };
        // Row 8: the VM's compute heaps, clear of the render fixed sections.
        if let Some(w) = g15_render_windows.as_ref() {
            w.lock().init_compute_heaps(device, &vm)?;
        }

        let mut dummy_obj = gem::new_kernel_object(device, 0x4000)?;
        dummy_obj.vmap()?.memset(0);
        let dummy_mapping =
            dummy_obj.map_at(&vm, mmu::IOVA_UNK_PAGE, mmu::PROT_GPU_SHARED_RW, true)?;

        mod_dev_dbg!(device, "[File {} VM {}]: VM created\n", file_id, id);
        resv.fill(KBox::new(
            Vm {
                ualloc,
                ualloc_priv,
                g15_ualloc_range5_code,
                g15_ualloc_range5_uncached,
                g15_ualloc_range5_ppl308,
                g15_ualloc_range5_cached,
                g15_ualloc_range5_prime_code,
                g15_ualloc_range5_prime_ppl308,
                _g15_uma_shared_pools: g15_uma_shared_pools,
                g15_render_windows,
                g15_job_gate: if gpu.get_cfg().gpu_gen == hw::GpuGen::G15 {
                    Some(device.g15_job_gate.clone())
                } else {
                    None
                },
                g15_dev: if gpu.get_cfg().gpu_gen == hw::GpuGen::G15 {
                    let normal: &crate::driver::AsahiDevice = device;
                    Some(normal.into())
                } else {
                    None
                },
                vm,
                kernel_range,
                _dummy_mapping: Some(dummy_mapping),
                g15_teardown_slot: None,
            },
            GFP_KERNEL,
        )?)?;

        data.vm_id = id;

        Ok(0)
    }

    /// IOCTL: vm_destroy: Destroy a `Vm`.
    pub(crate) fn vm_destroy(
        _device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_vm_destroy,
        file: &DrmFile,
    ) -> Result<u32> {
        let vm = file.inner().vms().remove(data.vm_id as usize);
        if vm.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: gem_create: Create a new GEM object.
    pub(crate) fn gem_create(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_gem_create,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_create size={:#x?}\n",
            file.inner().id,
            data.size
        );

        if (data.flags
            & !(uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_WRITEBACK
                | uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE))
            != 0
            || (data.flags & uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE == 0
                && data.vm_id != 0)
        {
            cls_pr_debug!(Errors, "gem_create: Invalid arguments\n");
            return Err(EINVAL);
        }

        let resv_gem;
        let resv_obj = if data.flags & uapi::drm_asahi_gem_flags_DRM_ASAHI_GEM_VM_PRIVATE != 0 {
            resv_gem = file
                .inner()
                .vms()
                .lock()
                .get(data.vm_id.try_into()?)
                .ok_or(ENOENT)?
                .vm
                .get_resv_obj();
            Some(resv_gem.deref())
        } else {
            None
        };

        let gem = gem::new_object(device, data.size.try_into()?, data.flags, resv_obj)?;

        let handle = gem.create_handle(file)?;
        data.handle = handle;

        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_create size={:#x} handle={:#x?}\n",
            file.inner().id,
            data.size,
            data.handle
        );

        Ok(0)
    }

    /// IOCTL: gem_mmap_offset: Assign an mmap offset to a GEM object.
    pub(crate) fn gem_mmap_offset(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_gem_mmap_offset,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {}]: IOCTL: gem_mmap_offset handle={:#x?}\n",
            file.inner().id,
            data.handle
        );

        if data.flags != 0 {
            cls_pr_debug!(Errors, "gem_mmap_offset: Unexpected flags\n");
            return Err(EINVAL);
        }

        let gem = gem::Object::lookup_handle(file, data.handle)?;
        data.offset = gem.create_mmap_offset()?;
        Ok(0)
    }

    /// IOCTL: vm_bind: Map or unmap memory into a Vm.
    pub(crate) fn vm_bind(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_vm_bind,
        file: &DrmFile,
    ) -> Result<u32> {
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: IOCTL: vm_bind\n",
            file.inner().id,
            data.vm_id,
        );

        if data.stride == 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "vm_bind: Unexpected headers\n");
            return Err(EINVAL);
        }

        let vm_id = data.vm_id.try_into()?;

        let mut vec = KVec::new();
        let size = (data.stride * data.num_binds) as usize;
        let reader = UserSlice::new(UserPtr::from_addr(data.userptr as _), size).reader();
        reader.read_all(&mut vec, GFP_KERNEL)?;
        let mut reader = Reader::new(&vec);

        for _i in 0..data.num_binds {
            let bind: uapi::drm_asahi_gem_bind_op = reader.read_up_to(data.stride as usize)?;
            Self::do_gem_bind_unbind(vm_id, &bind, file)?;
        }

        Ok(0)
    }

    pub(crate) fn do_gem_bind_unbind(
        vm_id: usize,
        data: &uapi::drm_asahi_gem_bind_op,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND) != 0 {
            Self::do_gem_unbind(vm_id, data, file)
        } else {
            Self::do_gem_bind(vm_id, data, file)
        }
    }

    pub(crate) fn do_gem_bind(
        vm_id: usize,
        data: &uapi::drm_asahi_gem_bind_op,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.addr | data.range | data.offset) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind: Addr/range/offset not page aligned: {:#x} {:#x}\n",
                data.addr,
                data.range
            );
            return Err(EINVAL); // Must be page aligned
        }

        if (data.flags
            & !(uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ
                | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE
                | uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE))
            != 0
        {
            cls_pr_debug!(Errors, "gem_bind: Invalid flags {:#x}\n", data.flags);
            return Err(EINVAL);
        }

        let single_page = data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_SINGLE_PAGE != 0;

        let bo = gem::Object::lookup_handle(file, data.handle)?;

        let start = data.addr;
        let end = data.addr.checked_add(data.range).ok_or(EINVAL)?;
        let range = start..end;

        let bo_accessed_size = if single_page {
            mmu::UAT_PGMSK as u64
        } else {
            data.range
        };
        let end_off = data.offset.checked_add(bo_accessed_size).ok_or(EINVAL)?;
        if end_off as usize > bo.size() {
            return Err(EINVAL);
        }

        // I05 (K9): G15 VMs may also bind in the USC window (checked below).
        let in_usc_window = mmu::G15_USC_USER_WINDOW.is_superset(range.clone());
        if !VM_USER_RANGE.is_superset(range.clone()) && !in_usc_window {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid map range {:#x}..{:#x} (not contained in user range)\n",
                start,
                end
            );
            return Err(EINVAL); // Invalid map range
        }

        let prot = if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_READ != 0 {
            if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE != 0 {
                mmu::PROT_GPU_SHARED_RW
            } else {
                mmu::PROT_GPU_SHARED_RO
            }
        } else if data.flags & uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_WRITE != 0 {
            mmu::PROT_GPU_SHARED_WO
        } else {
            cls_pr_debug!(
                Errors,
                "gem_bind: Must specify read or write (flags: {:#x})\n",
                data.flags
            );
            return Err(EINVAL); // Must specify one of DRM_ASAHI_BIND_{READ,WRITE}
        };

        let vms_xa = file.inner().vms();
        let guard = vms_xa.lock();
        let guarded_vm = guard.get(vm_id).ok_or(ENOENT)?;

        // Clone it immediately so we aren't holding the XArray lock
        let vm = guarded_vm.vm.clone();
        let kernel_range = guarded_vm.kernel_range.clone();
        // Only G15 VMs (which own range-5 arenas) have the USC window.
        let g15_vm = guarded_vm.g15_ualloc_range5_code.is_some();
        let _ = guarded_vm;
        core::mem::drop(guard);

        if in_usc_window && !g15_vm {
            return Err(EINVAL);
        }

        if kernel_range.overlaps(range) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid map range {:#x}..{:#x} (intrudes in kernel range)\n",
                start,
                end
            );
            return Err(EINVAL);
        }

        vm.bind_object(&bo, data.addr, data.range, data.offset, prot, single_page)?;

        vm.bo_deferred_cleanup();

        Ok(0)
    }

    pub(crate) fn do_gem_unbind(
        vm_id: usize,
        data: &uapi::drm_asahi_gem_bind_op,
        file: &DrmFile,
    ) -> Result<u32> {
        if data.offset != 0
            || data.flags != uapi::drm_asahi_bind_flags_DRM_ASAHI_BIND_UNBIND
            || data.handle != 0
        {
            cls_pr_debug!(Errors, "gem_unbind: offset/flags/handle not zero\n");
            return Err(EINVAL);
        }

        if (data.addr | data.range) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind: Addr/range/offset not page aligned: {:#x} {:#x}\n",
                data.addr,
                data.range
            );
            return Err(EINVAL); // Must be page aligned
        }

        let start = data.addr;
        let end = data.addr.checked_add(data.range).ok_or(EINVAL)?;
        let range = start..end;

        // I05 (K9): the G15 USC window, as for map. Only G15 VMs can have
        // mappings there, so unmapping it elsewhere finds nothing.
        if !VM_USER_RANGE.is_superset(range.clone())
            && !mmu::G15_USC_USER_WINDOW.is_superset(range.clone())
        {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid unmap range {:#x}..{:#x} (not contained in user range)\n",
                start,
                end
            );
            return Err(EINVAL); // Invalid map range
        }

        let vms_xa = file.inner().vms();
        let guard = vms_xa.lock();
        let guarded_vm = guard.get(vm_id).ok_or(ENOENT)?;

        // Clone it immediately so we aren't holding the XArray lock
        let vm = guarded_vm.vm.clone();
        let kernel_range = guarded_vm.kernel_range.clone();
        let _ = guarded_vm;
        core::mem::drop(guard);

        if kernel_range.overlaps(range.clone()) {
            cls_pr_debug!(
                Errors,
                "gem_bind: Invalid unmap range {:#x}..{:#x} (intrudes in kernel range)\n",
                start,
                end
            );
            return Err(EINVAL);
        }

        vm.unmap_range(range.start, range.range())?;

        vm.bo_deferred_cleanup();

        Ok(0)
    }

    pub(crate) fn unbind_gem_object(file: &DrmFile, bo: &gem::Object) -> Result {
        // TODO: use iter()
        let mut index = 0;
        loop {
            let vms = file.inner().vms();
            let item = vms.find(index, usize::MAX);
            match item {
                Some((idx, file_vm)) => {
                    // Clone since we can't hold the xarray spinlock while
                    // calling drop_mappings()
                    let vm = file_vm.borrow().vm.clone();
                    let gate = file_vm.borrow().g15_job_gate.clone();
                    core::mem::drop(file_vm);
                    // G15: a killed client's handles close while its last
                    // render may still run; do not unmap its buffers under it.
                    if let Some(gate) = gate {
                        let wd = *crate::module_parameters::g15_job_timeout_ms.value();
                        let max_ms = if wd == 0 { 6000 } else { wd.saturating_add(1000) };
                        if !gate.wait_vm_job_done(vm.id(), max_ms) {
                            // Never unmap under the running job: keep the
                            // mappings (the caller retains the object).
                            pr_err!("unbind_gem_object: G15 job of VM {} still running after {} ms; mappings kept\n", vm.id(), max_ms);
                            return Err(EBUSY);
                        }
                    }
                    vm.drop_mappings(bo)?;
                    if idx == usize::MAX {
                        break;
                    }
                    index = idx + 1;
                }
                None => break,
            }
        }
        Ok(())
    }

    /// IOCTL: gem_bind_object: Map or unmap a GEM object as a special object.
    pub(crate) fn gem_bind_object(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        Self::reject_g15_client_mutation(device)?;
        mod_dev_dbg!(
            device,
            "[File {} VM {}]: IOCTL: gem_bind_object op={:?} handle={:#x?} flags={:#x?} {:#x?}:{:#x?} object_handle={:#x?}\n",
            file.inner().id,
            data.vm_id,
            data.op,
            data.handle,
            data.flags,
            data.offset,
            data.range,
            data.object_handle
        );

        if data.pad != 0 {
            cls_pr_debug!(Errors, "gem_bind_object: Unexpected pad\n");
            return Err(EINVAL);
        }

        if data.vm_id != 0 {
            cls_pr_debug!(Errors, "gem_bind_object: Unexpected vm_id\n");
            return Err(EINVAL);
        }

        match data.op {
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_BIND => {
                Self::do_gem_bind_object(device, data, file)
            }
            uapi::drm_asahi_bind_object_op_DRM_ASAHI_BIND_OBJECT_OP_UNBIND => {
                Self::do_gem_unbind_object(device, data, file)
            }
            _ => {
                cls_pr_debug!(Errors, "gem_bind_object: Invalid op {}\n", data.op);
                Err(EINVAL)
            }
        }
    }

    pub(crate) fn do_gem_bind_object(
        device: &AsahiDevice,
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        if (data.range | data.offset) as usize & mmu::UAT_PGMSK != 0 {
            cls_pr_debug!(
                Errors,
                "gem_bind_object: Range/offset not page aligned: {:#x} {:#x}\n",
                data.range,
                data.offset
            );
            return Err(EINVAL); // Must be page aligned
        }

        if data.flags != uapi::drm_asahi_bind_object_flags_DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS {
            cls_pr_debug!(Errors, "gem_bind_object: Invalid flags {:#x}\n", data.flags);
            return Err(EINVAL);
        }

        let offset = data.offset.try_into()?;
        let end_offset = data
            .offset
            .checked_add(data.range)
            .ok_or(EINVAL)?
            .try_into()?;
        let bo = gem::ObjectRef::new(gem::Object::lookup_handle(file, data.handle)?);

        let mapping = Arc::new(
            device.gpu.map_timestamp_buffer(bo, offset..end_offset)?,
            GFP_KERNEL,
        )?;
        let obj = KBox::new(Object::TimestampBuffer(mapping), GFP_KERNEL)?;
        let handle = file
            .inner()
            .objects()
            .lock()
            .insert_limit(1..=u32::MAX, obj, GFP_KERNEL)? as u64;

        data.object_handle = handle as u32;
        Ok(0)
    }

    pub(crate) fn do_gem_unbind_object(
        _device: &AsahiDevice,
        data: &mut uapi::drm_asahi_gem_bind_object,
        file: &DrmFile,
    ) -> Result<u32> {
        if data.range != 0 || data.offset != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Range/offset not zero: {:#x} {:#x}\n",
                data.range,
                data.offset
            );
            return Err(EINVAL);
        }

        if data.flags != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Invalid flags {:#x}\n",
                data.flags
            );
            return Err(EINVAL);
        }

        if data.handle != 0 {
            cls_pr_debug!(
                Errors,
                "gem_unbind_object: Invalid handle {}\n",
                data.handle
            );
            return Err(EINVAL);
        }

        let object = file.inner().objects().remove(data.object_handle as usize);
        if object.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: queue_create: Create a new command submission queue of a given type.
    pub(crate) fn queue_create(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_queue_create,
        file: &DrmFile,
    ) -> Result<u32> {
        let file_id = file.inner().id;

        mod_dev_dbg!(
            device,
            "[File {} VM {}]: Creating queue prio={:?} flags={:#x?}\n",
            file_id,
            data.vm_id,
            data.priority,
            data.flags,
        );

        if data.flags != 0 || data.priority > uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_REALTIME {
            cls_pr_debug!(Errors, "queue_create: Invalid arguments\n");
            return Err(EINVAL);
        }

        // R26 reproduces the native cross-queue prelude: its first Compute
        // queue has the exact priority-0 image and is delivered on CL0.  The
        // UAPI priority is inverted before Queue construction, so permit only
        // the tightly-scoped G15 realtime request used for that prime.  Keep
        // the normal HIGH/REALTIME restriction for every other request.
        let g15_realtime_prime = device.gpu.get_cfg().gpu_gen == hw::GpuGen::G15
            && data.priority == uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_REALTIME
            && data.flags == 0
            && data.usc_exec_base == 0x100_0000_0000;
        if data.priority >= uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_HIGH
            && !g15_realtime_prime
        {
            cls_pr_debug!(Errors, "queue_create: Invalid priority\n");
            return Err(EINVAL);
        }

        let queues_xa = file.inner().queues();
        let resv = queues_xa.lock().reserve_limit(1..=u32::MAX, GFP_KERNEL)?;
        let vms_xa = file.inner().vms();
        let guard = vms_xa.lock();
        let file_vm = guard.get(data.vm_id.try_into()?).ok_or(ENOENT)?;
        let vm = file_vm.vm.clone();
        let ualloc = file_vm.ualloc.clone();
        let ualloc_priv = file_vm.ualloc_priv.clone();
        let g15_ualloc_range5_code = file_vm.g15_ualloc_range5_code.clone();
        let g15_ualloc_range5_uncached = file_vm.g15_ualloc_range5_uncached.clone();
        let g15_ualloc_range5_ppl308 = file_vm.g15_ualloc_range5_ppl308.clone();
        let g15_ualloc_range5_cached = file_vm.g15_ualloc_range5_cached.clone();
        let g15_ualloc_range5_prime_code = file_vm.g15_ualloc_range5_prime_code.clone();
        let g15_ualloc_range5_prime_ppl308 = file_vm.g15_ualloc_range5_prime_ppl308.clone();
        let g15_uma_shared_pools = file_vm._g15_uma_shared_pools.clone();
        let g15_render_windows = file_vm.g15_render_windows.clone();
        // Drop the vms lock eagerly. The Arc above is the exact client-VM
        // lifetime bridge retained by a future lazy G15 channel transaction.
        let _ = file_vm;
        core::mem::drop(guard);

        let queue = device.gpu.new_queue(
            vm,
            ualloc,
            ualloc_priv,
            g15_ualloc_range5_code,
            g15_ualloc_range5_uncached,
            g15_ualloc_range5_ppl308,
            g15_ualloc_range5_cached,
            g15_ualloc_range5_prime_code,
            g15_ualloc_range5_prime_ppl308,
            g15_uma_shared_pools,
            g15_render_windows,
            file.inner().owner_pid,
            // TODO: Plumb deeper the enum
            uapi::drm_asahi_priority_DRM_ASAHI_PRIORITY_REALTIME - data.priority,
            data.usc_exec_base,
        )?;

        data.queue_id = resv.index().try_into()?;
        resv.fill(Arc::pin_init(new_mutex!(queue), GFP_KERNEL)?)?;

        Ok(0)
    }

    /// IOCTL: queue_destroy: Destroy a command submission queue.
    pub(crate) fn queue_destroy(
        _device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_queue_destroy,
        file: &DrmFile,
    ) -> Result<u32> {
        // grab the queue so the xarray spinlock is dropped first
        let queue = file.inner().queues().remove(data.queue_id as usize);
        if queue.is_none() {
            Err(ENOENT)
        } else {
            Ok(0)
        }
    }

    /// IOCTL: submit: Submit GPU work to a command submission queue.
    /// IOCTL: g15_readback: copy the output of the last completed R47 user
    /// launch on a queue, with its firmware timestamps and status.
    pub(crate) fn g15_readback(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_g15_readback,
        file: &DrmFile,
    ) -> Result<u32> {
        if device.gpu.get_cfg().gpu_gen != hw::GpuGen::G15 || data.pad != 0 {
            return Err(EINVAL);
        }
        let size = data.size as usize;
        if size == 0 || size > uapi::DRM_ASAHI_G15_MAX_OUTPUT as usize {
            return Err(EINVAL);
        }
        let queue: Arc<Mutex<KBox<dyn queue::Queue>>> = file
            .inner()
            .queues()
            .lock()
            .get(data.queue_id.try_into()?)
            .ok_or(ENOENT)?
            .into();
        let mut buf = KVVec::<u8>::with_capacity(size, GFP_KERNEL)?;
        buf.resize(size, 0, GFP_KERNEL)?;
        let info = queue.lock().g15_readback(&mut buf)?;
        UserSlice::new(UserPtr::from_addr(data.pointer as _), size)
            .writer()
            .write_slice(&buf)?;
        data.seq = info.seq;
        data.gpu_start = info.gpu_start;
        data.gpu_end = info.gpu_end;
        data.status = info.status;
        Ok(0)
    }

    /// IOCTL: g15_bridge (I09 R8b, root only): install the bridge render
    /// bundle at `data.render`, validated and copied whole, or remove it
    /// when that is 0. A plain render already past its gate keeps the copy
    /// it took.
    pub(crate) fn g15_bridge(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_g15_bridge,
        _file: &DrmFile,
    ) -> Result<u32> {
        if device.gpu.get_cfg().gpu_gen != hw::GpuGen::G15
            || *module_parameters::g15_render_bridge.value() == 0
        {
            return Err(ENODEV);
        }
        if data.flags != 0 || data.pad != 0 {
            return Err(EINVAL);
        }
        let bridge = if data.render == 0 {
            None
        } else {
            let render = crate::render_input::G15UserRender::read_bridge(data.render)?;
            Some(Arc::new(render, GFP_KERNEL)?)
        };
        dev_info!(
            device.as_ref(),
            "G15 I09 R8b: bridge bundle {}\n",
            if bridge.is_some() { "installed" } else { "removed" }
        );
        *device.g15_render_bridge.lock() = bridge;
        Ok(0)
    }

    /// IOCTL: g15_opt_in: the client takes the experimental G15 submission
    /// contract (see `struct drm_asahi_g15_opt_in`).
    pub(crate) fn g15_opt_in(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_g15_opt_in,
        file: &DrmFile,
    ) -> Result<u32> {
        if device.gpu.get_cfg().gpu_gen != hw::GpuGen::G15 {
            return Err(ENODEV);
        }
        if data.version != uapi::DRM_ASAHI_G15_OPT_IN_VERSION || data.flags != 0 {
            return Err(EINVAL);
        }
        file.inner().g15_opt_in.store(true, Ordering::Release);
        Ok(0)
    }

    pub(crate) fn submit(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_submit,
        file: &DrmFile,
    ) -> Result<u32> {
        debug::update_debug_flags();

        let is_g15 = device.gpu.get_cfg().gpu_gen == hw::GpuGen::G15;
        // G15: only a client that opted in submits; nothing is queued for
        // one that has not (a stock Mesa, for example).
        if is_g15 && !file.inner().g15_opt_in.load(Ordering::Acquire) {
            dev_info_ratelimited_g15_opt_in(device, file.inner().id);
            return Err(ENODEV);
        }
        let header_size = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
        let expected_g15_size = header_size + core::mem::size_of::<uapi::drm_asahi_cmd_compute>();
        // I04: one header plus a (possibly truncated) drm_asahi_cmd_render
        // that still holds flags and vdm_ctrl_stream_base. The queue checks
        // the command type and that its flags are exactly
        // DRM_ASAHI_RENDER_G15_USER; anything else stays ENODEV.
        // I09 R1: with `g15_render_user_vdm`, also the HYBRID command, which
        // carries its input pointer after the full drm_asahi_cmd_render.
        // I09 R5: with `g15_render_user_rt` as well, the HYBRID command with
        // a user render target after that.
        let g15_user_render_max = if *module_parameters::g15_render_user_vdm.value() == 0 {
            core::mem::size_of::<uapi::drm_asahi_cmd_render>()
        } else if *module_parameters::g15_render_user_rt.value() == 0 {
            core::mem::size_of::<uapi::drm_asahi_g15_cmd_render_hybrid>()
        } else {
            core::mem::size_of::<uapi::drm_asahi_g15_cmd_render_hybrid_rt>()
        };
        let g15_user_render_size = (header_size + 16)..=(header_size + g15_user_render_max);
        // I05 (K6): Mesa's ordinary compute shape may also carry input syncs
        // and several output syncs, timelines included. Only a compute-sized
        // submit is peeked at; the queue gate rechecks the shape from its own
        // copy of the command buffer, so a buffer changed in between fails
        // there with ENODEV.
        let g15_mesa_shape = is_g15
            && data.flags == 0
            && data.pad == 0
            && data.cmdbuf != 0
            && (data.cmdbuf_size as usize == expected_g15_size
                || (data.cmdbuf_size as usize) <= queue::G15_MESA_RENDER_MAX_BYTES)
            && data.in_sync_count <= queue::G15_MESA_MAX_SYNCS
            && data.out_sync_count <= queue::G15_MESA_MAX_SYNCS
            && g15_peek_mesa_shape(data.cmdbuf, data.cmdbuf_size as usize);
        let g15_selected_shape = g15_mesa_shape
            || (is_g15
                && data.flags == 0
                && data.pad == 0
                && data.in_sync_count == 0
                && ((data.out_sync_count == 0 && data.syncs == 0)
                    || (data.out_sync_count == 1 && data.syncs != 0))
                && data.cmdbuf != 0
                && (data.cmdbuf_size as usize == expected_g15_size
                    || g15_user_render_size.contains(&(data.cmdbuf_size as usize))));

        if is_g15 && !g15_selected_shape {
            return Err(ENODEV);
        }

        if data.flags != 0 || data.pad != 0 {
            cls_pr_debug!(Errors, "submit: Invalid arguments\n");
            return Err(EINVAL);
        }

        let gpu = &device.gpu;
        gpu.update_globals();

        // Upgrade to Arc<T> to drop the XArray lock early.
        let queue: Arc<Mutex<KBox<dyn queue::Queue>>> = file
            .inner()
            .queues()
            .lock()
            .get(data.queue_id.try_into()?)
            .ok_or(ENOENT)?
            .into();

        let id = gpu.ids().submission.next();
        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit (submission ID: {})\n",
            file.inner().id,
            data.queue_id,
            id
        );

        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit({}): Parsing syncs\n",
            file.inner().id,
            data.queue_id,
            id
        );
        let syncs =
            SyncItem::parse_array(file, data.syncs, data.in_sync_count, data.out_sync_count)?;
        if is_g15 && !g15_mesa_shape && data.out_sync_count == 1 {
            let sync = syncs.first().ok_or(EINVAL)?;
            // parse_array copied the record once. A timeline output always owns
            // a chain fence, so reject it before any command can be submitted.
            if sync.timeline_value != 0 || sync.chain_fence.is_some() {
                return Err(EINVAL);
            }
        }

        mod_dev_dbg!(
            device,
            "[File {} Queue {}]: IOCTL: submit({}): Parsing commands\n",
            file.inner().id,
            data.queue_id,
            id
        );

        let mut vec = KVec::new();

        // Copy the command buffer into the kernel. Because we need to iterate
        // the command buffer twice, we do this in one big copy_from_user to
        // avoid TOCTOU issues.
        let reader = UserSlice::new(
            UserPtr::from_addr(data.cmdbuf as _),
            data.cmdbuf_size as usize,
        )
        .reader();
        reader.read_all(&mut vec, GFP_KERNEL)?;

        let objects = file.inner().objects();
        let ret = queue
            .lock()
            .submit(id, syncs, data.in_sync_count as usize, &vec, objects);

        match ret {
            Err(ERESTARTSYS) => Err(ERESTARTSYS),
            Err(e) => {
                dev_info!(
                    device.as_ref(),
                    "[File {} Queue {}]: IOCTL: submit failed! (submission ID: {} err: {:?})\n",
                    file.inner().id,
                    data.queue_id,
                    id,
                    e
                );
                Err(e)
            }
            Ok(()) => Ok(0),
        }
    }

    /// IOCTL: get_time: Get the current GPU timer value.
    pub(crate) fn get_time(
        device: &AsahiDevice<drm::device::Registered>,
        _reg_data: &(),
        data: &mut uapi::drm_asahi_get_time,
        _file: &DrmFile,
    ) -> Result<u32> {
        if data.flags != 0 {
            cls_pr_debug!(Errors, "get_time: Unexpected flags\n");
            return Err(EINVAL);
        }

        // CNTPCT_EL0 counts at CNTFRQ_EL0, which is not always the GPU's
        // base clock: 24 MHz on M1/M2, but 1 GHz on M3 (t8122), where using
        // base_clock_hz made every timestamp 41.67 times too large.
        let gpu = &device.gpu;
        let raw: u64;
        let cntfrq: u64;

        // SAFETY: Assembly only loads the timer and its frequency
        unsafe {
            core::arch::asm!(
                "mrs {x}, CNTPCT_EL0",
                "mrs {f}, CNTFRQ_EL0",
                x = out(reg) raw,
                f = out(reg) cntfrq,
            );
        }

        let frequency_hz = match cntfrq & 0xffff_ffff {
            0 => gpu.get_cfg().base_clock_hz as u64,
            f => f,
        };
        let ts_gcd = gcd(frequency_hz, NSEC_PER_SEC as u64);

        let num = (NSEC_PER_SEC as u64) / ts_gcd;
        let den = frequency_hz / ts_gcd;

        data.gpu_timestamp = (raw * num) / den;

        Ok(0)
    }
}

/// I05 (K6): whether the `len`-byte user command buffer at `cmdbuf` is a
/// Mesa shape G15 admits (`queue::g15_mesa_shape`): one header plus one
/// compute command, or (I09 R8) Mesa's render shape. Reads nothing unless
/// `g15_ordinary_compute` or `g15_render_mesa_shape` is set. Not inlined:
/// keeps the copy out of the submit frame.
#[inline(never)]
fn g15_peek_mesa_shape(cmdbuf: u64, len: usize) -> bool {
    if (*module_parameters::g15_ordinary_compute.value() == 0
        && *module_parameters::g15_render_mesa_shape.value() == 0)
        || len > queue::G15_MESA_RENDER_MAX_BYTES.max(
            core::mem::size_of::<uapi::drm_asahi_cmd_header>()
                + core::mem::size_of::<uapi::drm_asahi_cmd_compute>(),
        )
    {
        return false;
    }
    let mut buf = [0u8; queue::G15_MESA_RENDER_MAX_BYTES];
    let Some(buf) = buf.get_mut(..len) else {
        return false;
    };
    UserSlice::new(UserPtr::from_addr(cmdbuf as _), len)
        .reader()
        .read_slice(buf)
        .is_ok()
        && queue::g15_mesa_shape(buf)
}

impl Drop for File {
    fn drop(&mut self) {
        mod_pr_debug!("[File {}]: Closing...\n", self.id);
    }
}
