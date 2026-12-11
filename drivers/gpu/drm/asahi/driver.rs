// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Top-level GPU driver implementation.

use kernel::{
    c_str,
    device::Core,
    dma::{
        Device,
        DmaMask, //
    },
    drm,
    drm::ioctl,
    of,
    platform,
    prelude::*,
    debugfs,
    new_mutex,
    sync::{
        aref::ARef,
        Arc,
        Mutex, //
    },
    types::ScopeGuard, //
};

use crate::{
    debug,
    file,
    gem::AsahiObject,
    gpu,
    hw,
    mmu,
    regs, //
};

use kernel::macros::vtable;

/// Holds a reference to the top-level `GpuManager` object.
#[pin_data]
pub(crate) struct AsahiData {
    #[pin]
    pub(crate) gpu: Arc<dyn gpu::GpuManager>,
    pub(crate) pdev: ARef<platform::Device>,
    pub(crate) resources: regs::Resources,
    /// Last G15 render dump (G15RDMP1), served by debugfs `g15_render_last`.
    pub(crate) g15_render_last: G15RenderLast,
    /// Device-global G15 PB descriptor-table slots (W6).
    pub(crate) g15_pb_slots: crate::queue::g15_resources::G15PbSlotAllocator,
    /// The device-wide G15 job slot (R47/K7); submits wait on it.
    pub(crate) g15_job_gate: Arc<crate::queue::G15JobGate>,
    /// I09 R8b: the bridge render bundle root installed, if any.
    pub(crate) g15_render_bridge: G15RenderBridge,
    /// Render windows of dropped VMs, released by the next submit.
    pub(crate) g15_dead_windows: crate::queue::g15_render_job::G15DeadWindowsList,
}

/// I09 R8b: the installed bridge bundle. Plain renders take a copy.
pub(crate) type G15RenderBridge = Arc<Mutex<Option<Arc<crate::render_input::G15UserRender>>>>;

/// Bytes of the last G15 render dump.
pub(crate) type G15RenderLast = Arc<Mutex<KVec<u8>>>;

fn new_g15_render_last() -> Result<G15RenderLast> {
    Arc::pin_init(new_mutex!(KVec::new(), "g15_render_last"), GFP_KERNEL)
}

unsafe impl Send for AsahiData {}
unsafe impl Sync for AsahiData {}

/// Debugfs `asahi/g15_accounting`: one `key=value` per line. Reads atomics,
/// the CPU-mapped q4/q22 words and three leaf locks, each taken briefly and
/// released before the next (seq_file copies to user after this returns).
/// Touches no hardware register and sends nothing to firmware.
#[inline(never)]
/// Row 15: debugfs `asahi/g15_inflight`, the runtime job-in-flight limit.
fn g15_inflight_show(_: &(), f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    writeln!(f, "{}", crate::queue::g15_inflight_limit())
}

/// Row 15: write 1..=4 to set the limit, 0 to fall back to `g15_inflight`.
fn g15_inflight_store(_: &(), reader: &mut kernel::uaccess::UserSliceReader) -> Result {
    let v = g15_read_limit(reader)?;
    crate::queue::G15_INFLIGHT_RT.store(v, core::sync::atomic::Ordering::Relaxed);
    pr_info!("G15 row 15: jobs in flight limit now {}\n", crate::queue::g15_inflight_limit());
    Ok(())
}

/// Row 15: debugfs `asahi/g15_render_inflight`, the runtime render limit.
fn g15_render_inflight_show(_: &(), f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    writeln!(f, "{}", crate::queue::g15_render_inflight_limit())
}

/// Row 15: write 1..=4, 0 to fall back to `g15_render_inflight`.
fn g15_render_inflight_store(_: &(), reader: &mut kernel::uaccess::UserSliceReader) -> Result {
    let v = g15_read_limit(reader)?;
    crate::queue::G15_RENDER_INFLIGHT_RT.store(v, core::sync::atomic::Ordering::Relaxed);
    pr_info!(
        "G15 row 15: renders in flight limit now {}\n",
        crate::queue::g15_render_inflight_limit()
    );
    Ok(())
}

/// Row 15: a limit 0..=4 written as ASCII digits.
fn g15_read_limit(reader: &mut kernel::uaccess::UserSliceReader) -> Result<u32> {
    let mut buf = [0u8; 8];
    let n = reader.len().min(buf.len());
    reader.read_slice(&mut buf[..n])?;
    // ASCII digits only (str::trim would pull in core's Unicode tables).
    let digits = buf[..n].trim_ascii();
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) || digits.len() > 2 {
        return Err(EINVAL);
    }
    let v = digits.iter().fold(0u32, |v, d| v * 10 + u32::from(d - b'0'));
    if v > 4 {
        return Err(EINVAL);
    }
    Ok(v)
}

fn g15_accounting_show(
    dev: &AsahiDevRef,
    f: &mut core::fmt::Formatter<'_>,
) -> core::fmt::Result {
    let (busy, waiters) = dev.g15_job_gate.snapshot();
    writeln!(f, "job_gate_busy={}", u32::from(busy))?;
    writeln!(f, "job_gate_waiters={}", waiters)?;
    writeln!(f, "pb_desc_slots_used={}", dev.g15_pb_slots.in_use())?;
    {
        use crate::queue::{G15_TEARDOWN_CLAIMS, G15_TEARDOWN_CONTENDED, G15_TEARDOWN_MAX_MS, G15_TEARDOWN_TIMEOUTS};
        use core::sync::atomic::Ordering::Relaxed;
        writeln!(f, "queue_teardown_claims={}", G15_TEARDOWN_CLAIMS.load(Relaxed))?;
        writeln!(f, "queue_teardown_contended={}", G15_TEARDOWN_CONTENDED.load(Relaxed))?;
        writeln!(f, "queue_teardown_max_wait_ms={}", G15_TEARDOWN_MAX_MS.load(Relaxed))?;
        writeln!(f, "queue_teardown_timeouts={}", G15_TEARDOWN_TIMEOUTS.load(Relaxed))?;
        writeln!(f, "queue_teardown_fail_stopped={}", crate::queue::G15_TEARDOWN_FAIL_STOPPED.load(Relaxed))?;
        use crate::queue::{G15_UNBIND_MAX_MS, G15_UNBIND_TIMEOUTS, G15_UNBIND_WAITS};
        writeln!(f, "gem_unbind_waits={}", G15_UNBIND_WAITS.load(Relaxed))?;
        writeln!(f, "gem_unbind_max_wait_polls={}", G15_UNBIND_MAX_MS.load(Relaxed))?;
        writeln!(f, "gem_unbind_timeouts={}", G15_UNBIND_TIMEOUTS.load(Relaxed))?;
        writeln!(f, "kalloc_gc_flushes={}", crate::gpu::G15_KALLOC_FLUSHES.load(Relaxed))?;
        let a = &crate::queue::g15_render_job::G15_TEARDOWN_AGE;
        writeln!(f, "teardown_age_waits={}", a[0].load(Relaxed))?;
        writeln!(f, "teardown_age_total_ns={}", a[1].load(Relaxed))?;
        writeln!(f, "teardown_age_max_ns={}", a[2].load(Relaxed))?;
        let s = &crate::queue::g15_render_job::G15_AGE_SLEEP;
        writeln!(
            f,
            "age_sleeps={} age_sleep_late_total_ns={} age_sleep_late_max_ns={} age_spins={}",
            s[0].load(Relaxed),
            s[1].load(Relaxed),
            s[2].load(Relaxed),
            s[3].load(Relaxed)
        )?;
        let p = &crate::queue::g15_render_job::G15_PARTIALS;
        writeln!(f, "partial_renders={} partials={}", p[0].load(Relaxed), p[1].load(Relaxed))?;
        for (who, g) in ["queue", "vm"].iter().zip(crate::queue::g15_render_job::G15_TEARDOWN_GAP.iter()) {
            writeln!(
                f,
                "teardown_gap_{}: claims={} min_ns={} under_500us={} under_2ms={}",
                who,
                g[0].load(Relaxed),
                g[1].load(Relaxed),
                g[2].load(Relaxed),
                g[3].load(Relaxed)
            )?;
        }
    }
    writeln!(
        f,
        "render_windows_live={}",
        crate::queue::g15_resources::g15_render_windows_live()
    )?;
    let (pending, reaped, leaked) = crate::queue::g15_render_job::g15_dead_windows_counts();
    writeln!(f, "dead_windows_pending={}", pending)?;
    writeln!(f, "dead_windows_reaped={}", reaped)?;
    writeln!(f, "dead_windows_leaked={}", leaked)?;
    match dev.gpu.as_any().downcast_ref::<gpu::GpuManagerG15V14_7>() {
        Some(gpu) => gpu.g15_write_accounting(f),
        None => Ok(()),
    }
}

pub(crate) struct AsahiDriver;

/// Per-binding platform data: keeps the DRM device registered while bound.
pub(crate) struct AsahiPlatformData<'bound> {
    // debugfs `asahi/g15_render_last`; removed before the DRM device goes.
    _g15_debugfs: Option<Pin<KBox<debugfs::File<G15RenderLast>>>>,
    // debugfs `asahi/g15_pmp_sram` (G2 PMP qualification, default off).
    _g15_pmp_sram: Option<Pin<KBox<debugfs::File<G15RenderLast>>>>,
    // debugfs `asahi/g15_accounting`; holds a device reference until unbind.
    _g15_accounting: Option<Pin<KBox<debugfs::File<AsahiDevRef>>>>,
    _g15_inflight: Option<Pin<KBox<debugfs::File<()>>>>,
    _g15_render_inflight: Option<Pin<KBox<debugfs::File<()>>>>,
    _drm: ARef<AsahiDevice>,
    _reg: drm::Registration<'bound, AsahiDriver>,
}

unsafe impl Send for AsahiPlatformData<'_> {}
unsafe impl Sync for AsahiPlatformData<'_> {}

unsafe impl Send for AsahiDriver {}
unsafe impl Sync for AsahiDriver {}

/// Convenience type alias for the DRM device type for this driver.
pub(crate) type AsahiDevice<Ctx = drm::device::Normal> = drm::device::Device<AsahiDriver, Ctx>;
pub(crate) type AsahiDevRef = ARef<AsahiDevice>;

pub(crate) fn load_g15_launch_input(
    dev: &kernel::device::Device,
) -> Result<Option<crate::queue::launch_input::LaunchInput>> {
    use crate::queue::launch_input::{LaunchInput, HEADER_CELLS, MAX_CELLS};
    let node = dev.fwnode().ok_or(EIO)?;
    let name = c_str!("brian,g15-launch-v1");
    if !node.property_present(name) {
        return Ok(None);
    }
    let count = node.property_count_elem::<u32>(name)?;
    if !(HEADER_CELLS..=MAX_CELLS).contains(&count) {
        return Err(EINVAL);
    }
    let cells: KVec<u32> = node.property_read_array_vec(name, count)?.required_by(dev)?;
    let input = LaunchInput::parse(cells.as_slice()).map_err(|error| {
        dev_err!(dev, "J613 G15 launch input rejected: {:?}\n", error);
        EINVAL
    })?;
    Ok(Some(input))
}

/// DRM Driver metadata
const INFO: drm::driver::DriverInfo = drm::driver::DriverInfo {
    major: 0,
    minor: 0,
    patchlevel: 0,
    name: c_str!("asahi"),
    desc: c_str!("Apple AGX Graphics"),
};

/// DRM Driver implementation for `AsahiDriver`.
#[vtable]
impl drm::driver::Driver for AsahiDriver {
    /// Our `DeviceData` type, reference-counted
    type Data = AsahiData;
    /// No data is owned by the registration itself.
    type RegistrationData<'a> = ();
    /// Our `File` type.
    type File = file::File;
    /// Our `Object` type.
    type Object = drm::gem::shmem::Object<AsahiObject>;
    /// The GPU is a platform device.
    type ParentDevice<Ctx: kernel::device::DeviceContext> = platform::Device<Ctx>;

    const INFO: drm::driver::DriverInfo = INFO;
    const FEAT_RENDER: bool = true;
    const FEAT_SYNCOBJ: bool = true;
    const FEAT_SYNCOBJ_TIMELINE: bool = true;

    kernel::declare_drm_ioctls! {
        (ASAHI_GET_PARAMS,      drm_asahi_get_params,
                          ioctl::RENDER_ALLOW, crate::file::File::get_params),
        (ASAHI_GET_TIME,        drm_asahi_get_time,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::get_time),
        (ASAHI_VM_CREATE,       drm_asahi_vm_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_create),
        (ASAHI_VM_DESTROY,      drm_asahi_vm_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_destroy),
        (ASAHI_VM_BIND,         drm_asahi_vm_bind,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::vm_bind),
        (ASAHI_GEM_CREATE,      drm_asahi_gem_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_create),
        (ASAHI_GEM_MMAP_OFFSET, drm_asahi_gem_mmap_offset,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_mmap_offset),
        (ASAHI_GEM_BIND_OBJECT, drm_asahi_gem_bind_object,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::gem_bind_object),
        (ASAHI_QUEUE_CREATE,    drm_asahi_queue_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::queue_create),
        (ASAHI_QUEUE_DESTROY,   drm_asahi_queue_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::queue_destroy),
        (ASAHI_SUBMIT,          drm_asahi_submit,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::submit),
        (ASAHI_G15_READBACK,    drm_asahi_g15_readback,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::g15_readback),
        (ASAHI_G15_BRIDGE,      drm_asahi_g15_bridge,
            ioctl::ROOT_ONLY | ioctl::RENDER_ALLOW, crate::file::File::g15_bridge),
        (ASAHI_G15_OPT_IN,      drm_asahi_g15_opt_in,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::File::g15_opt_in),
    }
}

// OF Device ID table.s
kernel::of_device_table!(
    OF_TABLE,
    MODULE_OF_TABLE,
    <AsahiDriver as platform::Driver>::IdInfo,
    [
        (
            of::DeviceId::new(c_str!("apple,agx-t8103")),
            &hw::t8103::HWCONFIG
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t8112")),
            &hw::t8112::HWCONFIG
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t8122")),
            &hw::t8122::HWCONFIG_PREFLIGHT
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6000")),
            &hw::t600x::HWCONFIG_T6000
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6001")),
            &hw::t600x::HWCONFIG_T6001
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6002")),
            &hw::t600x::HWCONFIG_T6002
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6020")),
            &hw::t602x::HWCONFIG_T6020
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6021")),
            &hw::t602x::HWCONFIG_T6021
        ),
        (
            of::DeviceId::new(c_str!("apple,agx-t6022")),
            &hw::t602x::HWCONFIG_T6022
        ),
    ]
);

/// Platform Driver implementation for `AsahiDriver`.
impl platform::Driver for AsahiDriver {
    type IdInfo = &'static hw::HwConfig;
    type Data<'bound> = AsahiPlatformData<'bound>;
    const OF_ID_TABLE: Option<of::IdTable<Self::IdInfo>> = Some(&OF_TABLE);

    /// Device probe function.
    fn probe<'bound>(
        pdev: &'bound platform::Device<Core<'_>>,
        info: Option<&'bound Self::IdInfo>,
    ) -> impl PinInit<Self::Data<'bound>, Error> + 'bound {
        debug::update_debug_flags();

        dev_info!(pdev.as_ref(), "Probing...\n");

        let cfg = info.ok_or(ENODEV)?;

        if cfg.gpu_gen == hw::GpuGen::G15 {
            // Reject invalid immutable launch input before any G15 DMA/MMIO setup.
            let _ = load_g15_launch_input(pdev.as_ref())?;
            // Private J613 experiment: require the captured calibration and
            // firmware ABI before DMA/MMIO setup or starting the preloaded ASC.
            let fwnode = pdev.as_ref().fwnode().ok_or(EIO)?;
            let calibration_len =
                fwnode.property_count_elem::<u32>(c_str!("brian,j613-calibration"))?;
            let firmware_len =
                fwnode.property_count_elem::<u32>(c_str!("apple,firmware-compat"))?;
            if calibration_len != 4 || firmware_len != 3 {
                dev_err!(
                    pdev.as_ref(),
                    "J613 G15 calibration/firmware array length mismatch: {} / {}\n",
                    calibration_len,
                    firmware_len
                );
                return Err(EINVAL);
            }
            let calibration: KVec<u32> = fwnode
                .property_read_array_vec(c_str!("brian,j613-calibration"), 4)?
                .required_by(pdev.as_ref())?;
            let firmware_compat: KVec<u32> = fwnode
                .property_read_array_vec(c_str!("apple,firmware-compat"), 3)?
                .required_by(pdev.as_ref())?;
            if calibration.as_slice() != &[0x8122, 10, 0xe000_0014, 0x5e41_7050]
                || firmware_compat.as_slice() != &[14, 7, 0]
            {
                dev_err!(
                    pdev.as_ref(),
                    "J613 G15 calibration/firmware tuple mismatch: {:?} / {:?}\n",
                    calibration,
                    firmware_compat
                );
                return Err(ENODEV);
            }
            dev_info!(
                pdev.as_ref(),
                "J613 G15 calibration/firmware DT guard PASS (14.7, 10 USCs)\n"
            );

            // T8122 bring-up checkpoint: first validate the exact generation-7
            // identity, then start only the preloaded GFX ASC and initialize
            // the UAT handoff/TTB state. Do not create a GpuManager/RTKit
            // object, build firmware initdata, start RTKit endpoints, send
            // MSG_INIT, register DRM, or submit GPU work.
            unsafe { pdev.dma_set_mask_and_coherent(DmaMask::try_new(cfg.uat_oas)?)? };

            let res = regs::Resources::new(pdev)?;
            res.init_mmio()?;
            let id = res.get_gpu_id()?;

            if id.gpu_gen != hw::GpuGen::G15
                || id.gpu_variant != hw::GpuVariant::G
                || id.gpu_rev != hw::GpuRevision::C0
                || id.num_clusters != cfg.max_num_clusters
                || id.num_cores != cfg.max_num_cores
                || id.total_active_cores != cfg.max_num_cores
                || id.core_masks.len() != 1
                || id.core_masks[0] != 0x3ff
            {
                dev_err!(pdev.as_ref(), "T8122 G15 preflight identity mismatch: {:?}\n", id);
                return Err(EIO);
            }

            dev_info!(
                pdev.as_ref(),
                "T8122 G15G C0 identity PASS (1 MGPU, 10/10 cores); starting UAT handoff preflight\n"
            );

            // G2 (`g15_pmp_sram_export`, read-only): snapshot the PMP SRAM
            // before any ASC RUN, for debugfs `asahi/g15_pmp_sram`.
            let g15_pmp_sram = if *crate::module_parameters::g15_pmp_sram_export.value() != 0 {
                regs::Resources::g15_pmp_sram_snapshot(pdev).ok()
            } else {
                None
            };
            // G2 experiment (`g15_fabric_tunables`,
            // research/g15-g2-fabric-tunables-plan.md): macOS replays the
            // 24-register GPU fabric-port tunable sequence (pmgr[54]) before
            // every GFX ASC RUN, setting bit 31 on +0x200..+0x254; here before
            // both G15 RUNs (this one and the persistent one below).
            // 1, 4: write here; 2, 3: read-only preflight here.
            match *crate::module_parameters::g15_fabric_tunables.value() {
                0 => {}
                1 | 4 => regs::Resources::g15_fabric_tunables(pdev, true)?,
                _ => regs::Resources::g15_fabric_tunables(pdev, false)?,
            }
            // G2 (`g15_pmp_sram_objects`, read-only): log fixed PMP SRAM
            // objects of the running PMP before any AGX vote.
            match *crate::module_parameters::g15_pmp_sram_objects.value() {
                0 => {}
                1 => regs::Resources::g15_pmp_sram_objects(pdev, false)?,
                2 => regs::Resources::g15_pmp_sram_objects(pdev, true)?,
                v => {
                    dev_err!(pdev.as_ref(), "g15_pmp_sram_objects={} invalid (0, 1 or 2)\n", v);
                    return Err(EINVAL);
                }
            }
            // G2 experiment (`g15_agx_report_slot0`): callback 88's slot-0
            // writes without a vote (research/g15-g2-agx-report-plan.md).
            match *crate::module_parameters::g15_agx_report_slot0.value() {
                0 => {}
                1 => regs::Resources::g15_agx_report_slot0(pdev)?,
                v => {
                    dev_err!(pdev.as_ref(), "g15_agx_report_slot0={} invalid (0 or 1)\n", v);
                    return Err(EINVAL);
                }
            }
            // G2 step 3 (`g15_pmp_report_gfx`): report the GPU active to the
            // running PMP before any GFX ASC RUN (natively the vote precedes
            // the sole RUN); the bit stays set for the persistent RUN below.
            let report = *crate::module_parameters::g15_pmp_report_gfx.value();
            if report > 2 {
                dev_err!(pdev.as_ref(), "g15_pmp_report_gfx={} invalid (0, 1 or 2)\n", report);
                return Err(EINVAL);
            }
            if report != 0 {
                // 1: vote; 2: every step but the write (read-only split).
                regs::Resources::g15_pmp_report_gfx(pdev, report == 1)?;
                if report == 1 {
                    dev_info!(pdev.as_ref(), "G15 PMP report: done, starting the GFX ASC next\n");
                } else {
                    dev_info!(pdev.as_ref(), "G15 PMP report: dry run complete (no vote), starting the GFX ASC next\n");
                }
                // G2 (`g15_rgx_set_at_park=2`): set the RGX word before the
                // firmware's first init RMW, while the acknowledged vote holds
                // the GFX domain on; the power state is re-read before each
                // access, and nothing is touched without the vote.
                if report == 1 && *crate::module_parameters::g15_rgx_set_at_park.value() == 2 {
                    regs::Resources::g15_rgx_preasc_set(pdev);
                }
                let diag_ms = *crate::module_parameters::g15_pmp_report_diag_ms.value();
                if diag_ms != 0 {
                    // SAFETY: plain sleep (diagnostic only).
                    unsafe { kernel::bindings::msleep(diag_ms.min(1000)) };
                }
            }
            // G2 experiment (`g15_single_start`,
            // research/g15-g2-single-run-plan.md): natively the GFX ASC is
            // started once. Skip the temporary UAT checkpoint and its RUN/stop;
            // the persistent manager's Uat::new below still does the handoff.
            let single_start = *crate::module_parameters::g15_single_start.value() != 0;
            if !single_start {
                regs::Resources::start_cpu(pdev)?;
            }

            // Uat::new() needs an Asahi DRM device for its private GEM-backed
            // page tables, but this device is never registered with DRM. This
            // is the same uninitialized-device construction used by the normal
            // probe path before manager setup.
            let uninit = unsafe {
                pin_init::pin_init_from_closure::<AsahiData, kernel::error::Error>(|_slot| Ok(()))
            };
            // AsahiData is initialized in place further down. Until then a failed
            // probe must not release the DRM device, which would drop the
            // uninitialized data, so the device is leaked instead.
            let udev = ScopeGuard::new_with_data(
                drm::UnregisteredDevice::<AsahiDriver>::new(pdev, uninit)?,
                core::mem::forget,
            );
            let drm: ARef<AsahiDevice> = (&**udev).into();

            if !single_start {
                let uat_result = mmu::Uat::new(&drm, cfg, true);
                match uat_result {
                    Ok(uat) => {
                        dev_info!(
                            pdev.as_ref(),
                            "T8122 G15 UAT handoff preflight PASS; RTKit/initdata/MSG_INIT intentionally blocked\n"
                        );
                        core::mem::drop(uat);
                    }
                    Err(e) => {
                        dev_err!(pdev.as_ref(), "T8122 G15 UAT handoff preflight failed: {:?}\n", e);
                        let _ = regs::Resources::stop_cpu(pdev);
                        return Err(e);
                    }
                }

                regs::Resources::stop_cpu(pdev)?;
                dev_info!(pdev.as_ref(), "T8122 G15 ASC stopped after UAT preflight\n");
            } else {
                dev_info!(pdev.as_ref(), "T8122 G15 single start: UAT preflight RUN/stop skipped\n");
            }

            // E157 retires only the obsolete E075 early-return gate. E075 already
            // live-proved clean reversible range-7/range-8 parent/leaf teardown;
            // E031-E033 separately live-proved the persistent manager/RTKit boot
            // boundary. Re-enter that persistent path now to exercise the newer
            // E147-E152 mapped global resource graph, but keep DRM registration
            // below a new later gate so File/VM/Queue creation stays unreachable.
            dev_info!(
                pdev.as_ref(),
                "T8122 G15 E075 range-8 preflight PASS; continuing to E157 persistent-manager checkpoint\n"
            );

            // Revalidate the fuse-derived J613 power configuration before the
            // persistent manager takes ownership of the restarted ASC/UAT state.
            let pwr = match hw::PwrConfig::load(&drm, cfg) {
                Ok(pwr) => pwr,
                Err(e) => {
                    dev_err!(pdev.as_ref(), "J613 G15 PwrConfig load failed: {:?}\n", e);
                    return Err(e);
                }
            };

            const FREQ_HZ: [u32; 14] = [
                0, 338_000_000, 618_000_000, 796_000_000, 836_000_000, 928_000_000,
                952_000_000, 1_056_000_000, 1_053_000_000, 1_170_000_000,
                1_152_000_000, 1_278_000_000, 1_204_000_000, 1_338_000_000,
            ];
            const VOLT_MV: [u32; 14] = [
                125, 630, 685, 730, 770, 770, 820, 820, 880, 880, 920, 920, 945, 945,
            ];
            const POWER_MW: [u32; 14] = [
                0, 3012, 5643, 7980, 9372, 10226, 12046, 13155, 15410, 16867,
                18422, 20152, 20349, 22301,
            ];

            let mut power_ok = pwr.perf_states.len() == FREQ_HZ.len();
            if power_ok {
                for i in 0..FREQ_HZ.len() {
                    let ps = &pwr.perf_states[i];
                    if ps.freq_hz != FREQ_HZ[i]
                        || ps.pwr_mw != POWER_MW[i]
                        || ps.volt_mv.len() != 1
                        || ps.volt_mv[0] != VOLT_MV[i]
                    {
                        power_ok = false;
                        break;
                    }
                }
            }

            power_ok = power_ok
                && pwr.power_zones.is_empty()
                && pwr.csafr.is_none()
                && pwr.core_leak_coef.len() == 1
                && pwr.sram_leak_coef.len() == 1
                && pwr.core_leak_coef[0].to_bits() == 0x44a2_0000 // 1296.0
                && pwr.sram_leak_coef[0].to_bits() == 0x423c_0000 // 47.0
                && pwr.max_power_mw == 22_301
                && pwr.max_freq_mhz == 1_338
                && pwr.perf_base_pstate == 1
                && pwr.perf_max_pstate == 8 // nine G15 voltage levels
                && pwr.levels.len() == 9
                && pwr.min_sram_microvolt == 790_000
                && pwr.avg_power_filter_tc_ms == 40
                && pwr.avg_power_ki_only.to_bits() == 0x428c_0000 // 70.0
                && pwr.avg_power_kp.to_bits() == 0x3ff9_999a // 1.95
                && pwr.avg_power_min_duty_cycle == 30
                && pwr.avg_power_target_filter_tc == 1
                && pwr.fast_die0_integral_gain.to_bits() == 0x43e1_0000 // 450.0
                && pwr.fast_die0_proportional_gain.to_bits() == 0x4208_0000 // 34.0
                && pwr.fast_die0_prop_tgt_delta == 0
                && pwr.fast_die0_release_temp == 0 // absent from the J613 ADT
                && pwr.fender_idle_off_delay_ms == 40
                && pwr.fw_early_wake_timeout_ms == 5
                && pwr.idle_off_delay_ms == 2
                && pwr.idle_off_standby_timer == 700
                && pwr.perf_boost_ce_step == 50
                && pwr.perf_boost_min_util == 90
                && pwr.perf_filter_drop_threshold == 0
                && pwr.perf_filter_time_constant == 5
                && pwr.perf_filter_time_constant2 == 200
                && pwr.perf_integral_gain.to_bits() == 0x3f4c_28f6
                && pwr.perf_integral_gain2.to_bits() == 0x3f4c_28f6
                && pwr.perf_integral_min_clamp == 0
                && pwr.perf_proportional_gain.to_bits() == 0x40ac_cccd
                && pwr.perf_proportional_gain2.to_bits() == 0x40ac_cccd
                && pwr.perf_reset_iters == 6
                && pwr.perf_tgt_utilization == 85
                && pwr.power_sample_period == 8
                && pwr.ppm_filter_time_constant_ms == 100
                && pwr.ppm_ki.to_bits() == 0x42c2_3333
                && pwr.ppm_kp.to_bits() == 0x4039_999a
                && pwr.pwr_filter_time_constant == 313
                && pwr.pwr_integral_gain.to_bits() == 0x3ca5_9586
                && pwr.pwr_integral_min_clamp == 0
                && pwr.pwr_min_duty_cycle == 30
                && pwr.pwr_proportional_gain.to_bits() == 0x40a9_0fdb
                && pwr.pwr_sample_period_aic_clks == 200_000
                && pwr.se_engagement_criteria == 600
                && pwr.se_filter_time_constant == 9
                && pwr.se_filter_time_constant_1 == 3
                && pwr.se_inactive_threshold == 2500
                && pwr.se_ki.to_bits() == 0xc248_0000
                && pwr.se_ki_1.to_bits() == 0xc2c8_0000
                && pwr.se_kp.to_bits() == 0xc0a0_0000
                && pwr.se_kp_1.to_bits() == 0xc120_0000
                && pwr.se_reset_criteria == 50;

            if !power_ok {
                dev_err!(pdev.as_ref(), "J613 G15 PwrConfig mismatch: {:?}\n", pwr);
                return Err(EIO);
            }

            dev_info!(
                pdev.as_ref(),
                "J613 G15 PwrConfig PASS (14 OPPs, leak 1296/47, SRAM floor 790mV, max 22301mW); starting persistent manager/DRM checkpoint\n"
            );

            // E015: transition from the bounded teardown checkpoint to the
            // normal persistent manager/RTKit lifetime, but keep userspace
            // completely below File::open() so no GPU-visible command path is
            // reachable yet.
            // `g15_fabric_tunables` before the persistent RUN (natively the
            // last sequence precedes the single RUN): 1, 3 write; 2 read-only.
            match *crate::module_parameters::g15_fabric_tunables.value() {
                0 | 4 => {}
                2 => regs::Resources::g15_fabric_tunables(pdev, false)?,
                _ => regs::Resources::g15_fabric_tunables(pdev, true)?,
            }
            regs::Resources::start_cpu(pdev)?;
            let gpu = gpu::GpuManagerG15V14_7::new(&drm, &res, cfg)?
                as Arc<dyn gpu::GpuManager>;

            let g15_render_last = new_g15_render_last()?;
            // The Rust DRM binding has no debugfs root for the minor, so the
            // dump lives at /sys/kernel/debug/asahi/g15_render_last.
            let g15_dir = debugfs::Dir::new(c_str!("asahi"));
            let g15_debugfs = KBox::pin_init(
                g15_dir.read_binary_file(c_str!("g15_render_last"), g15_render_last.clone()),
                GFP_KERNEL,
            )
            .ok();
            let g15_pmp_sram_file = match g15_pmp_sram {
                Some(v) => match Arc::pin_init(new_mutex!(v, "g15_pmp_sram"), GFP_KERNEL) {
                    Ok(a) => KBox::pin_init(g15_dir.read_binary_file(c_str!("g15_pmp_sram"), a), GFP_KERNEL).ok(),
                    Err(_) => None,
                },
                None => None,
            };
            let data = try_pin_init!(AsahiData {
                gpu,
                pdev: pdev.into(),
                resources: res,
                g15_render_last,
                g15_pb_slots: crate::queue::g15_resources::G15PbSlotAllocator::new()?,
                g15_job_gate: crate::queue::G15JobGate::new()?,
                g15_render_bridge: Arc::pin_init(new_mutex!(None, "g15_render_bridge"), GFP_KERNEL)?,
            g15_dead_windows: crate::queue::g15_render_job::new_dead_windows_list()?,
            });

            let ptr: *const AsahiData = &raw const **drm;
            unsafe {
                data.__pinned_init(ptr as *mut AsahiData)?;
            }
            let udev = udev.dismiss();

            (*drm).gpu.init()?;

            // #16: /sys/kernel/debug/asahi/g15_accounting, created once
            // AsahiData is initialized since the reader dereferences it.
            let g15_accounting = KBox::pin_init(
                g15_dir.read_callback_file(
                    c_str!("g15_accounting"),
                    drm.clone(),
                    &g15_accounting_show,
                ),
                GFP_KERNEL,
            )
            .ok();
            let g15_inflight = KBox::pin_init(
                g15_dir.read_write_callback_file(
                    c_str!("g15_inflight"),
                    (),
                    &g15_inflight_show,
                    &g15_inflight_store,
                ),
                GFP_KERNEL,
            )
            .ok();
            let g15_render_inflight = KBox::pin_init(
                g15_dir.read_write_callback_file(
                    c_str!("g15_render_inflight"),
                    (),
                    &g15_render_inflight_show,
                    &g15_render_inflight_store,
                ),
                GFP_KERNEL,
            )
            .ok();

            // E163 opens passive Queue create/destroy on top of E162. Queue
            // construction may exercise q22-tracked resource map/unmap, but no
            // firmware context/QueueInfo publication, channel ensure, or submit.
            // SAFETY: the Registration is stored in the platform data and
            // dropped on unbind; it is never forgotten.
            let reg = unsafe { drm::Registration::new(pdev.as_ref(), udev, (), 0)? };
            dev_info!(
                pdev.as_ref(),
                "T8122 G15 bounded stock-empty Compute ready; other G15 submit blocked\n"
            );
            return Ok(AsahiPlatformData {
                _g15_debugfs: g15_debugfs,
                _g15_pmp_sram: g15_pmp_sram_file,
                _g15_accounting: g15_accounting,
                _g15_inflight: g15_inflight,
                _g15_render_inflight: g15_render_inflight,
                _drm: drm,
                _reg: reg,
            });
        }

        unsafe { pdev.dma_set_mask_and_coherent(DmaMask::try_new(cfg.uat_oas)?)? };

        let res = regs::Resources::new(pdev)?;

        // Initialize misc MMIO
        res.init_mmio()?;

        // Start the coprocessor CPU, so UAT can initialize the handoff
        regs::Resources::start_cpu(pdev)?;

        let fwnode = pdev.as_ref().fwnode().ok_or(EIO)?;
        let compat: KVec<u32> = fwnode
            .property_read_array_vec(c_str!("apple,firmware-compat"), 3)?
            .required_by(pdev.as_ref())?;

        // TODO: This is very temporary
        // SAFETY: This should be safe as data is not touched by the driver
        // untill it gets fully initialised.
        // Additionally drm::device::Device::release() will not drop data and
        // leaks instead.
        let uninit = unsafe {
            pin_init::pin_init_from_closure::<AsahiData, kernel::error::Error>(|_slot| Ok(()))
        };
        // AsahiData is initialized in place further down. Until then a failed
        // probe must not release the DRM device, which would drop the
        // uninitialized data, so the device is leaked instead.
        let udev = ScopeGuard::new_with_data(
            drm::UnregisteredDevice::<AsahiDriver>::new(pdev, uninit)?,
            core::mem::forget,
        );
        let drm: ARef<AsahiDevice> = (&**udev).into();

        let gpu = match (cfg.gpu_gen, cfg.gpu_variant, compat.as_slice()) {
            (hw::GpuGen::G13, _, &[12, 3, 0]) => {
                gpu::GpuManagerG13V12_3::new(&drm.clone(), &res, cfg)? as Arc<dyn gpu::GpuManager>
            }
            (hw::GpuGen::G14, hw::GpuVariant::G, &[12, 4, 0]) => {
                gpu::GpuManagerG14V12_4::new(&drm.clone(), &res, cfg)? as Arc<dyn gpu::GpuManager>
            }
            (hw::GpuGen::G13, _, &[13, 5, 0]) => {
                gpu::GpuManagerG13V13_5::new(&drm.clone(), &res, cfg)? as Arc<dyn gpu::GpuManager>
            }
            (hw::GpuGen::G14, hw::GpuVariant::G, &[13, 5, 0]) => {
                gpu::GpuManagerG14V13_5::new(&drm.clone(), &res, cfg)? as Arc<dyn gpu::GpuManager>
            }
            (hw::GpuGen::G14, _, &[13, 5, 0]) => {
                gpu::GpuManagerG14XV13_5::new(&drm.clone(), &res, cfg)? as Arc<dyn gpu::GpuManager>
            }
            _ => {
                dev_info!(
                    pdev.as_ref(),
                    "Unsupported GPU/firmware combination ({:?}, {:?}, {:?})\n",
                    cfg.gpu_gen,
                    cfg.gpu_variant,
                    compat
                );
                return Err(ENODEV);
            }
        };

        let data = try_pin_init!(AsahiData {
            gpu,
            pdev: pdev.into(),
            resources: res,
            g15_render_last: new_g15_render_last()?,
            g15_pb_slots: crate::queue::g15_resources::G15PbSlotAllocator::new()?,
            g15_job_gate: crate::queue::G15JobGate::new()?,
            g15_render_bridge: Arc::pin_init(new_mutex!(None, "g15_render_bridge"), GFP_KERNEL)?,
            g15_dead_windows: crate::queue::g15_render_job::new_dead_windows_list()?,
        });

        let ptr: *const AsahiData = &raw const **drm;
        unsafe {
            data.__pinned_init(ptr as *mut AsahiData)?;
        }
        let udev = udev.dismiss();

        (*drm).gpu.init()?;

        // SAFETY: as above.
        let reg = unsafe { drm::Registration::new(pdev.as_ref(), udev, (), 0)? };

        Ok(AsahiPlatformData {
            _g15_debugfs: None,
            _g15_pmp_sram: None,
            _g15_accounting: None,
            _g15_inflight: None,
            _g15_render_inflight: None,
            _drm: drm,
            _reg: reg,
        })
    }
}
