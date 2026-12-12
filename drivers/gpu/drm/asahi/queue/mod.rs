// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Submission queue management
//!
//! This module implements the userspace view of submission queues and the logic to map userspace
//! submissions to firmware queues.

use kernel::dma_fence::*;
use kernel::prelude::*;
use kernel::{
    c_str,
    new_mutex,
    dma_fence,
    drm::sched,
    macros::versions,
    new_condvar,
    sync::{
        Arc,
        CondVar,
        LockClassKey,
        Mutex, //
    },
    time::{
        delay::fsleep,
        Delta, //
    },
    uapi,
    workqueue as kernel_workqueue,
    xarray, //
};

use crate::alloc::Allocator;
use crate::debug::*;
use crate::driver::{AsahiDevRef, AsahiDevice};
use crate::file::MAX_COMMANDS_PER_SUBMISSION;
use crate::fw::types::*;
use crate::gpu::GpuManager;
use crate::inner_weak_ptr;
use crate::microseq;
use crate::module_parameters;
use crate::util::{
    AnyBitPattern,
    Reader, //
};
use crate::{
    alloc,
    buffer,
    channel,
    event,
    file,
    fw,
    gpu,
    mmu,
    workqueue, //
};

use core::num::NonZeroU64;
use core::sync::atomic::{
    AtomicI32,
    AtomicU32,
    AtomicU8,
    AtomicU64,
    Ordering, //
};

const DEBUG_CLASS: DebugFlags = DebugFlags::Queue;

/// R47: completion record of the last G15 user launch on a queue, written by
/// the completion callback and read by DRM_IOCTL_ASAHI_G15_READBACK.
#[derive(Default)]
pub(crate) struct G15UserStatus {
    pub(crate) seq: AtomicU64,
    pub(crate) gpu_start: AtomicU64,
    pub(crate) gpu_end: AtomicU64,
    pub(crate) status: AtomicI32,
    /// Jobs holding the status (row 15: several renders of the queue).
    pub(crate) busy: AtomicU32,
    pub(crate) output_size: AtomicU32,
}

/// W8f: one G15 user job's claim on its queue's [`G15UserStatus::busy`].
///
/// `arm` sets `busy`. The guard then travels with the job's completion
/// callback payload; the WorkQueue invokes that callback only for a command
/// that was handed to the firmware-visible queue, and the callback hands the
/// result over with `complete`, which consumes the guard. Every other way the
/// payload can go (a `Queue::submit` failure after the job was built, a
/// `run` failure before publication, a job dropped by the scheduler) drops
/// the guard uncalled, and `Drop` clears `busy`. Without that, `busy` stayed
/// set forever and every later readback or submit failed with EBUSY.
///
/// The guard is the only writer of `busy == false` for its job, so the two
/// release paths cannot both run or race. The rollback leaves `seq` and the
/// timestamps alone (no job completed) and sets `status` to ECANCELED: the
/// failed submit already replaced the previous job's output (canary fill or
/// a new render target), so the previous result must not read back as good.
pub(crate) struct G15UserBusy(Option<Arc<G15UserStatus>>);

impl G15UserBusy {
    /// Claim `status` for a job whose output is `output_size` bytes. EBUSY
    /// if a previous job still holds it, unless `shared` (row 15: a render
    /// that joined renders of its queue; the last to complete wins).
    pub(crate) fn arm(status: &Arc<G15UserStatus>, output_size: u32, shared: bool) -> Result<Self> {
        if shared {
            status.busy.fetch_add(1, Ordering::AcqRel);
        } else {
            status
                .busy
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| EBUSY)?;
        }
        status.output_size.store(output_size, Ordering::Release);
        Ok(Self(Some(status.clone())))
    }

    /// Completion callback only: publish the job's result and clear `busy`.
    pub(crate) fn complete(mut self, gpu_start: u64, gpu_end: u64, result: i32) {
        if let Some(status) = self.0.take() {
            status.gpu_start.store(gpu_start, Ordering::Release);
            status.gpu_end.store(gpu_end, Ordering::Release);
            status.status.store(result, Ordering::Release);
            status.seq.fetch_add(1, Ordering::AcqRel);
            status.busy.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for G15UserBusy {
    fn drop(&mut self) {
        if let Some(status) = self.0.take() {
            pr_info!("G15 user job dropped before completion; clearing busy\n");
            status.status.store(ECANCELED.to_errno(), Ordering::Release);
            status.busy.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// R47: G15 jobs run one at a time across all clients. Firmware expects the
/// pending-submission count to be 0 at each publication, and the launch heaps
/// are shared, so two clients publishing together lose a job and wedge the
/// GPU. A submit takes the device's one `G15JobSlot` before it builds its
/// command, and the job holds it until its completion callback has run (or
/// the job is dropped unpublished).
///
/// K7: a submit that finds the slot taken sleeps until it is free instead of
/// failing with EBUSY, so Mesa can pipeline. The wait stays in the ioctl, in
/// front of the build, rather than in the scheduler: building a G15 command
/// binds per-channel rotating state and uses the shared heaps, which so far
/// is only proven with no other G15 job in flight.
#[pin_data]
pub(crate) struct G15JobGate {
    #[pin]
    busy: Mutex<bool>,
    #[pin]
    idle: CondVar,
    /// Submits sleeping in `G15JobSlot::acquire` (debugfs only).
    waiters: AtomicU32,
    /// mmu::Vm id of the job holding the slot (0: none or a teardown).
    owner: AtomicU64,
    /// mmu::Vm id of the last job that released the slot.
    last_owner: AtomicU64,
    /// Row 15 (`g15_inflight` > 1): further jobs of the slot owner's VM that
    /// hold the slot together with it. Changed only under `busy`.
    extra: AtomicU32,
    /// Row 15: who may join the slot holder (`G15Join::key`, 0: nobody):
    /// ordinary compute of its VM, or renders of its queue. Changed only
    /// under `busy`.
    join_key: AtomicU64,
    /// Row 15: waiters that cannot join (renders, other VMs). While any
    /// waits, nothing joins, so the slot drains and they get it.
    blocked: AtomicU32,
}

/// Row 15: runtime override of `g15_inflight` (debugfs `asahi/g15_inflight`;
/// 0 = the module parameter).
pub(crate) static G15_INFLIGHT_RT: AtomicU32 = AtomicU32::new(0);

/// Row 15: most G15 jobs of one VM in flight at once (1 = one job device-wide).
pub(crate) fn g15_inflight_limit() -> u32 {
    match G15_INFLIGHT_RT.load(Ordering::Relaxed) {
        0 => *module_parameters::g15_inflight.value(),
        n => n,
    }
}

/// Row 15: jobs that joined the device slot while another job of their VM
/// held it (`g15_inflight` > 1); g15_accounting.
pub(crate) static G15_GATE_JOINS: AtomicU64 = AtomicU64::new(0);

/// Row 15 renders: runtime override of `g15_render_inflight` (debugfs
/// `asahi/g15_render_inflight`; 0 = the module parameter).
pub(crate) static G15_RENDER_INFLIGHT_RT: AtomicU32 = AtomicU32::new(0);

/// Row 15 renders: most renders of one queue in flight at once.
pub(crate) fn g15_render_inflight_limit() -> u32 {
    match G15_RENDER_INFLIGHT_RT.load(Ordering::Relaxed) {
        0 => *module_parameters::g15_render_inflight.value(),
        n => n,
    }
}

/// Row 15: whether any G15 job may be published while another is in flight.
pub(crate) fn g15_overlap_enabled() -> bool {
    g15_inflight_limit() > 1 || g15_render_inflight_limit() > 1
}

/// Row 15 renders: renders that joined a render of their queue
/// (g15_accounting `render_joins`).
pub(crate) static G15_RENDER_JOINS: AtomicU64 = AtomicU64::new(0);

/// Row 15: which jobs may share the device slot with this one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum G15Join {
    /// Runs alone (every job before patch 0015).
    No,
    /// Ordinary compute: with ordinary compute of the same VM.
    Compute,
    /// A render: with renders of the same queue (the key identifies it).
    Render(u64),
}

impl G15Join {
    /// Gate key: 0 none, 1 compute, else the queue key (an address, never 0
    /// or 1).
    fn key(self) -> u64 {
        match self {
            G15Join::No => 0,
            G15Join::Compute => 1,
            G15Join::Render(k) => k,
        }
    }

    fn limit(self) -> u32 {
        match self {
            G15Join::No => 1,
            G15Join::Compute => g15_inflight_limit(),
            G15Join::Render(_) => g15_render_inflight_limit(),
        }
    }
}

impl G15JobGate {
    pub(crate) fn new() -> Result<Arc<Self>> {
        Arc::pin_init(
            pin_init!(Self {
                busy <- new_mutex!(false, "g15_job_gate"),
                idle <- new_condvar!("g15_job_gate"),
                waiters: AtomicU32::new(0),
                owner: AtomicU64::new(0),
                last_owner: AtomicU64::new(0),
                extra: AtomicU32::new(0),
                join_key: AtomicU64::new(0),
                blocked: AtomicU32::new(0),
            }),
            GFP_KERNEL,
        )
    }

    /// Queue teardown: take the slot, uninterruptibly and waiting at most
    /// `max_ms`, so that no G15 job runs while the queue's firmware resources
    /// are released. A job keeps the slot until its completion callback has
    /// run, so once the slot is ours no job (of this queue or another) is on
    /// the GPU, and none can start before the returned slot drops. The caller
    /// may be a killed process closing its files: a signal must not cut the
    /// wait short. None on timeout (`max_ms`) or once the GPU is
    /// fail-stopped (`gpu_fail_stopped`), which may still run an
    /// uncancelable job: the caller then retains everything it would free.
    pub(crate) fn claim_for_teardown(
        gate: &Arc<Self>,
        max_ms: u32,
        gpu_fail_stopped: &dyn Fn() -> bool,
        who: usize,
    ) -> Option<G15JobSlot> {
        G15_TEARDOWN_CLAIMS.fetch_add(1, Ordering::Relaxed);
        for waited in 0..=max_ms {
            // A crashed or fail-stopped GPU may still be running an
            // uncancelable job that never frees the slot: stop waiting; the
            // caller retains everything firmware-visible.
            if gpu_fail_stopped() {
                G15_TEARDOWN_FAIL_STOPPED.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            {
                let mut busy = gate.busy.lock();
                if !*busy {
                    *busy = true;
                    if waited > 0 {
                        G15_TEARDOWN_CONTENDED.fetch_add(1, Ordering::Relaxed);
                        G15_TEARDOWN_MAX_MS.fetch_max(waited, Ordering::Relaxed);
                    }
                    gate.join_key.store(0, Ordering::Relaxed);
                    let slot = G15JobSlot(gate.clone(), false);
                    core::mem::drop(busy);
                    g15_render_job::g15_note_teardown_gap(who);
                    // Slot held: let the last job's tail finish first.
                    g15_render_job::g15_wait_teardown_age();
                    return Some(slot);
                }
            }
            // SAFETY: plain sleep, no locks held.
            unsafe { kernel::bindings::msleep(1) };
        }
        G15_TEARDOWN_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// GEM unbind: if the job holding the slot belongs to `vm_id`, wait
    /// (uninterruptibly, at most `max_ms`) until it completes, so its
    /// buffers are not unmapped under it (a killed client's handles close
    /// before any queue teardown). Returns false on timeout.
    pub(crate) fn wait_vm_job_done(&self, vm_id: u64, max_ms: u32) -> bool {
        let mut waited = 0;
        while waited <= max_ms {
            {
                let busy = self.busy.lock();
                if !*busy || self.owner.load(Ordering::Acquire) != vm_id {
                    if waited > 0 {
                        G15_UNBIND_WAITS.fetch_add(1, Ordering::Relaxed);
                        G15_UNBIND_MAX_MS.fetch_max(waited, Ordering::Relaxed);
                    }
                    let own_last = self.last_owner.load(Ordering::Acquire) == vm_id;
                    core::mem::drop(busy);
                    // This VM's job just finished: let its tail finish too.
                    if own_last {
                        g15_render_job::g15_wait_teardown_age();
                    }
                    return true;
                }
            }
            // SAFETY: plain sleep, no locks held.
            unsafe { kernel::bindings::msleep(1) };
            waited += 1;
        }
        G15_UNBIND_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        false
    }

    /// Debugfs `g15_accounting`: (busy, waiters). Takes the gate lock only
    /// to read the flag; the holder never keeps it across a wait.
    pub(crate) fn snapshot(&self) -> (bool, u32) {
        let busy = *self.busy.lock();
        (busy, self.waiters.load(Ordering::Relaxed))
    }
}

/// A field that drops normally unless `retain()` was called, in which case
/// its value is leaked (G15 teardown that could not take the job slot).
pub(crate) struct G15Retainable<T> {
    val: core::mem::ManuallyDrop<T>,
    retain: bool,
}

impl<T> G15Retainable<T> {
    pub(crate) fn new(val: T) -> Self {
        Self { val: core::mem::ManuallyDrop::new(val), retain: false }
    }

    /// Leak the value instead of dropping it.
    pub(crate) fn retain(&mut self) {
        self.retain = true;
    }
}

impl<T> core::ops::Deref for G15Retainable<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.val
    }
}

impl<T> core::ops::DerefMut for G15Retainable<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.val
    }
}

impl<T> Drop for G15Retainable<T> {
    fn drop(&mut self) {
        if !self.retain {
            // SAFETY: dropped exactly once, here.
            unsafe { core::mem::ManuallyDrop::drop(&mut self.val) };
        }
    }
}

/// Debugfs `g15_accounting`: queue teardowns that took the job slot, those
/// that had to wait for a running job, the longest wait (ms), and timeouts.
pub(crate) static G15_TEARDOWN_CLAIMS: AtomicU32 = AtomicU32::new(0);
pub(crate) static G15_TEARDOWN_CONTENDED: AtomicU32 = AtomicU32::new(0);
pub(crate) static G15_TEARDOWN_MAX_MS: AtomicU32 = AtomicU32::new(0);
pub(crate) static G15_TEARDOWN_TIMEOUTS: AtomicU32 = AtomicU32::new(0);
/// Teardowns that stopped waiting because the GPU had crashed (resources
/// retained).
pub(crate) static G15_TEARDOWN_FAIL_STOPPED: AtomicU32 = AtomicU32::new(0);
/// Teardown wait ceiling: past the scheduler's own job timeout (100 s), so
/// a claim that still fails means the GPU never finished or failed the job.
pub(crate) const G15_TEARDOWN_WAIT_MAX_MS: u32 = 120_000;
/// Debugfs `g15_accounting`: GEM unbinds that waited for their VM's running
/// job, the longest such wait (polls of ~1 ms), and timeouts.
pub(crate) static G15_UNBIND_WAITS: AtomicU32 = AtomicU32::new(0);
pub(crate) static G15_UNBIND_MAX_MS: AtomicU32 = AtomicU32::new(0);
pub(crate) static G15_UNBIND_TIMEOUTS: AtomicU32 = AtomicU32::new(0);

pub(crate) struct G15JobSlot(Arc<G15JobGate>, bool);

impl G15JobSlot {
    /// K7: take the device-wide slot, sleeping interruptibly while another
    /// G15 job holds it. The holder needs nothing a waiter holds (its
    /// dependencies were fences when it was submitted, and its completion
    /// takes only WorkQueue, channel and leaf locks), so the wait ends when
    /// that job completes, fails, or is dropped. A signal returns
    /// ERESTARTSYS, which unwinds the submit like any other error.
    #[inline(never)]
    fn acquire(dev: &AsahiDevice, owner_vm: u64, join: G15Join) -> Result<Self> {
        let gate = dev.g15_job_gate.clone();
        let may_join = join != G15Join::No;
        let joined_slot;
        {
            let mut busy = gate.busy.lock();
            // Row 15: a job of the VM that holds the slot may join it when
            // both have the same join key (ordinary compute of the VM, or
            // renders of one queue), up to that kind's limit in flight; any
            // other job waits. Rechecked on every wakeup (a finishing
            // joined job notifies).
            let can_join = |gate: &G15JobGate| {
                let limit = join.limit();
                may_join
                    && limit > 1
                    && owner_vm != 0
                    && gate.join_key.load(Ordering::Relaxed) == join.key()
                    && gate.blocked.load(Ordering::Relaxed) == 0
                    && gate.owner.load(Ordering::Acquire) == owner_vm
                    && gate.extra.load(Ordering::Relaxed) + 1 < limit
            };
            let mut waited = false;
            let mut joined = false;
            // Counted as blocking while waiting unless it could join this
            // holder; joiners waiting only for room do not block.
            let blocks = !may_join
                || (*busy && gate.owner.load(Ordering::Acquire) != owner_vm);
            while *busy {
                if can_join(&gate) {
                    gate.extra.fetch_add(1, Ordering::Relaxed);
                    G15_GATE_JOINS.fetch_add(1, Ordering::Relaxed);
                    if let G15Join::Render(_) = join {
                        G15_RENDER_JOINS.fetch_add(1, Ordering::Relaxed);
                    }
                    joined = true;
                    break;
                }
                if !waited {
                    waited = true;
                    gate.waiters.fetch_add(1, Ordering::Relaxed);
                    if blocks {
                        gate.blocked.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if gate.idle.wait_interruptible(&mut busy) {
                    gate.waiters.fetch_sub(1, Ordering::Relaxed);
                    if blocks {
                        gate.blocked.fetch_sub(1, Ordering::Relaxed);
                    }
                    return Err(ERESTARTSYS);
                }
            }
            if waited {
                gate.waiters.fetch_sub(1, Ordering::Relaxed);
                if blocks {
                    gate.blocked.fetch_sub(1, Ordering::Relaxed);
                }
            }
            if !joined {
                *busy = true;
                gate.owner.store(owner_vm, Ordering::Release);
                gate.join_key.store(join.key(), Ordering::Relaxed);
            }
            joined_slot = joined;
        }
        let slot = Self(gate, joined_slot);
        // A firmware crash fails every job, which frees the slot for the
        // waiters; do not let them build on a dead GPU.
        if dev.gpu.is_crashed() {
            return Err(ENODEV);
        }
        Ok(slot)
    }
}

impl G15JobSlot {
    /// Row 15: this job joined one of its kind already in flight.
    pub(crate) fn joined(&self) -> bool {
        self.1
    }
}

impl Drop for G15JobSlot {
    fn drop(&mut self) {
        {
            let mut busy = self.0.busy.lock();
            // Row 15: one of several jobs of the owner VM finished; the slot
            // stays with that VM until the last one is done.
            if self.0.extra.load(Ordering::Relaxed) > 0 {
                self.0.extra.fetch_sub(1, Ordering::Relaxed);
                core::mem::drop(busy);
                self.0.idle.notify_all();
                return;
            }
            self.0.join_key.store(0, Ordering::Relaxed);
            let o = self.0.owner.swap(0, Ordering::AcqRel);
            if o != 0 {
                self.0.last_owner.store(o, Ordering::Release);
            }
            *busy = false;
        }
        // All waiters recheck under the lock. One woken waiter that leaves
        // on a signal must not swallow the only wakeup.
        self.0.idle.notify_all();
    }
}

/// I05: an ordinary G15 compute command, `flags == 0` with a real CDM stream
/// in a user-bound BO. The submit gate admits it only with the
/// `g15_ordinary_compute` module parameter; `base == 0` stays stock-empty.
pub(crate) fn g15_is_ordinary(compute: &uapi::drm_asahi_cmd_compute) -> bool {
    compute.flags == 0 && compute.cdm_ctrl_stream_base != 0
}

/// I05: largest ordinary CDM stream, terminator excluded.
const G15_ORDINARY_MAX_CDM: u64 = 0x10000;

/// I05 (K6): most input and most output syncs of one Mesa-shaped submit, each
/// way. It also keeps `in + out` in `SyncItem::parse_array` far from u32
/// overflow.
pub(crate) const G15_MESA_MAX_SYNCS: u32 = 256;

/// I05 (K6): whether `cmdbuf_raw` is a Mesa submit shape G15 admits: Mesa's
/// compute shape (`g15_mesa_compute_shape`) or, I09 R8, its render shape
/// (`g15_mesa_render_split`). Such a submit may also carry input syncs,
/// several output syncs (timelines included) and barriers of NONE or 0.
/// Every other G15 shape keeps the stricter rules.
pub(crate) fn g15_mesa_shape(cmdbuf_raw: &[u8]) -> bool {
    g15_mesa_compute_shape(cmdbuf_raw) || g15_mesa_render_split(cmdbuf_raw).is_some()
}

/// I09 R8: most fragment attachments in one Mesa render submit (Mesa sends
/// up to 8 colour buffers, depth and separate stencil).
pub(crate) const G15_MESA_MAX_ATTACHMENTS: usize = 16;

/// I09 R8: largest Mesa render command buffer: the attachment prefix plus
/// the longest HYBRID render.
pub(crate) const G15_MESA_RENDER_MAX_BYTES: usize = 2
    * core::mem::size_of::<uapi::drm_asahi_cmd_header>()
    + G15_MESA_MAX_ATTACHMENTS * core::mem::size_of::<uapi::drm_asahi_attachment>()
    + core::mem::size_of::<uapi::drm_asahi_g15_cmd_render_hybrid_rt>();

/// I09 R8: Mesa's render submit shape, admitted only with
/// `g15_render_mesa_shape` and `g15_render_user_vdm` set: an optional
/// SET_FRAGMENT_ATTACHMENTS (1..=16 attachments, barriers NONE) followed by
/// exactly one HYBRID render command. Returns the attachment bytes and the
/// offset of the render header. The render itself is checked by the gate.
#[inline(never)]
pub(crate) fn g15_mesa_render_split(
    cmdbuf_raw: &[u8],
) -> Option<(core::ops::Range<usize>, usize)> {
    if *module_parameters::g15_render_mesa_shape.value() == 0
        || *module_parameters::g15_render_user_vdm.value() == 0
        || cmdbuf_raw.len() > G15_MESA_RENDER_MAX_BYTES
    {
        return None;
    }
    let hdr = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
    let att = core::mem::size_of::<uapi::drm_asahi_attachment>();
    let none = uapi::DRM_ASAHI_BARRIER_NONE as u16;
    let mut shape = Reader::new(cmdbuf_raw);
    let mut header: uapi::drm_asahi_cmd_header = shape.read().ok()?;
    let mut attachments = 0..0;
    let mut render_at = 0;
    if header.cmd_type as u32 == uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS {
        let size = header.size as usize;
        if size == 0
            || size % att != 0
            || size / att > G15_MESA_MAX_ATTACHMENTS
            || header.vdm_barrier != none
            || header.cdm_barrier != none
        {
            return None;
        }
        attachments = hdr..hdr + size;
        render_at = hdr + size;
        shape.skip(size);
        header = shape.read().ok()?;
    }
    let flags = cmdbuf_raw.get(render_at + hdr..render_at + hdr + 4)?;
    let flags = u32::from_le_bytes(flags.try_into().ok()?);
    let hybrid = uapi::DRM_ASAHI_RENDER_G15_USER | uapi::DRM_ASAHI_RENDER_G15_HYBRID;
    (header.cmd_type as u32 == uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER
        && cmdbuf_raw.len() == render_at + hdr + header.size as usize
        && (flags & hybrid == hybrid || (g15_plain_render(flags) && !attachments.is_empty())))
        .then_some((attachments, render_at))
}

/// I09 R8b: whether render `flags` are a plain (Mesa) render's, which runs on
/// the bridge bundle: no `DRM_ASAHI_RENDER_G15_*` bit, and only with
/// `g15_render_bridge` set (the other R8b parameters are checked by the gate).
pub(crate) fn g15_plain_render(flags: u32) -> bool {
    let private = uapi::DRM_ASAHI_RENDER_G15_USER
        | uapi::DRM_ASAHI_RENDER_G15_HYBRID
        | uapi::DRM_ASAHI_RENDER_G15_USER_RT
        | uapi::DRM_ASAHI_RENDER_G15_USER_REGS;
    *module_parameters::g15_render_bridge.value() != 0 && flags & private == 0
}

/// I05 (K6): Mesa's compute submit shape, admitted only for an ordinary
/// compute with `g15_ordinary_compute` set: one header plus one full-size
/// compute command with flags 0 and a CDM base. Not inlined: keeps the
/// copies out of the callers' frames.
#[inline(never)]
fn g15_mesa_compute_shape(cmdbuf_raw: &[u8]) -> bool {
    if *module_parameters::g15_ordinary_compute.value() == 0 {
        return false;
    }
    let hdr = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
    let size = core::mem::size_of::<uapi::drm_asahi_cmd_compute>();
    if cmdbuf_raw.len() != hdr + size {
        return false;
    }
    let mut shape = Reader::new(cmdbuf_raw);
    let Ok(header) = shape.read::<uapi::drm_asahi_cmd_header>() else {
        return false;
    };
    let Ok(compute) = shape.read::<uapi::drm_asahi_cmd_compute>() else {
        return false;
    };
    header.cmd_type as u32 == uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE
        && header.size as usize == size
        && g15_is_ordinary(&compute)
}

/// Values returned by `Queue::g15_readback`.
pub(crate) struct G15Readback {
    pub(crate) seq: u64,
    pub(crate) gpu_start: u64,
    pub(crate) gpu_end: u64,
    pub(crate) status: i32,
}

const WQ_SIZE: u32 = 0x500;

mod common;
mod compute;
pub(crate) mod g15_channel;
pub(crate) mod g15_relink;
pub(crate) mod g15_render;
pub(crate) mod g15_render_job;
pub(crate) mod g15_resources;
pub(crate) mod launch_input;
mod render;

/// Trait implemented by all versioned queues.
pub(crate) trait Queue: Send + Sync {
    fn submit(
        &mut self,
        id: u64,
        syncs: KVec<file::SyncItem>,
        in_sync_count: usize,
        cmdbuf_raw: &[u8],
        objects: Pin<&xarray::XArray<KBox<file::Object>>>,
    ) -> Result;

    /// R47: copy the output of the last completed G15 user launch.
    fn g15_readback(&self, _out: &mut [u8]) -> Result<G15Readback> {
        Err(ENODEV)
    }
}

#[versions(AGX)]
struct SubQueue {
    // E155 exact AGXCLWorkQueue lifetime anchor. The concrete slot is also
    // retained opaquely by the WorkQueue itself, so WorkQueue::Job/Event Arc
    // clones cannot outlive an activated channel. Keep this host-side clone
    // physically before `wq`; if this is the last external slot reference it
    // is dropped before the WorkQueue Arc, while the WorkQueue's own anchor
    // still preserves exact channel-before-base-WorkQueue destruction.
    #[ver(G == G15)]
    _g15_compute_channel: Option<Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>>,
    // TA/3D counterpart of the slot above, filled by `G15RenderChannel::ensure`.
    #[ver(G == G15)]
    _g15_render_channel: Option<Arc<Mutex<Option<g15_channel::G15RenderChannel::ver>>>>,
    wq: Arc<workqueue::WorkQueue::ver>,
}

#[versions(AGX)]
impl SubQueue::ver {
    fn new_job(&mut self, fence: dma_fence::Fence) -> SubQueueJob::ver {
        SubQueueJob::ver {
            wq: self.wq.clone(),
            fence: Some(fence),
            job: None,
        }
    }
}

#[versions(AGX)]
struct SubQueueJob {
    wq: Arc<workqueue::WorkQueue::ver>,
    job: Option<workqueue::Job::ver>,
    fence: Option<dma_fence::Fence>,
}

#[versions(AGX)]
impl SubQueueJob::ver {
    fn get(&mut self) -> Result<&mut workqueue::Job::ver> {
        if self.job.is_none() {
            mod_pr_debug!("SubQueueJob: Creating {:?} job\n", self.wq.pipe_type());
            self.job
                .replace(self.wq.new_job(self.fence.take().unwrap())?);
        }
        Ok(self.job.as_mut().expect("expected a Job"))
    }

    fn commit(&mut self) -> Result {
        match self.job.as_mut() {
            Some(job) => job.commit(),
            None => Ok(()),
        }
    }

    fn can_submit(&self) -> Option<Fence> {
        self.job.as_ref().and_then(|job| job.can_submit())
    }
}

/// First phase of the E112 two-phase transaction. The rotating slots and
/// command-independent UMA/HWMetrics assets are known, but the SKU bytes have
/// not been serialized or written because the RunCompute FWVA is not known yet.
#[derive(Debug)]
#[allow(dead_code)]
struct G15UnpublishedStockEmptyPrepare {
    event_index: usize,
    event_control_fwva: u64,
    sku: g15_channel::G15PipeSkuSlot,
    channel_state_fwva: u64,
    page_pool_state_fwva: u64,
    hwmetrics_fwva: u64,
    hardware_buffer_id: u32,
    state_sequence: u32,
}

/// E131 closes the remaining command-local stock-empty SKU sources at the
/// dormant finalize boundary. Exact 23J220 encodeCLCommandSKUStream() reads
/// these values back from the already-initialized RunCompute image: counter
/// +0x04, context ID +0x10, JobMeta fw-stamp/value/UUID/event-sequence at
/// +0x7f0/+0x7f8/+0x808/+0x80c, plus user-timestamp presence at +0x828/+0x830.
/// The finalizer therefore takes that typed command image instead of a parallel
/// bag of raw values that could drift from the command being serialized.

/// Fully materialized stock-empty command assets that are still deliberately
/// unpublished. This token is not a firmware structure and has no RunCompute
/// conversion/consumer. It exists only to prove the exact owner graph can
/// produce one coherent set of addresses after callers have separately proved
/// event-control and SKU slots retired.
#[derive(Debug)]
#[allow(dead_code)]
struct G15UnpublishedStockEmptyCommandAssets {
    event_control_fwva: u64,
    sku_fwva: u64,
    sku_size: u32,
    page_pool_state_fwva: u64,
    hwmetrics_fwva: u64,
    hardware_buffer_id: u32,
}

/// Host-only staging image for the exact stock-empty RunCompute pointer/UMA
/// fields closed by E071/E072/E088/E102. This is intentionally not a firmware
/// structure and there is no method that writes it into `fw::compute::RunCompute`.
/// Keeping the underlying non-Copy asset token inside preserves HardwareBuffer
/// completion ownership until this staging object is consumed.
#[derive(Debug)]
#[allow(dead_code)]
struct G15UnpublishedRunComputeFieldStage {
    assets: G15UnpublishedStockEmptyCommandAssets,
    event_control_fwva_14: u64,
    sku_fwva_760: u64,
    sku_size_768: u32,
    page_pool_state_fwva_83e: u64,
    uma_prepared_846: u8,
    uma_min_pool_size_847: u64,
    uma_ideal_pool_size_84f: u64,
    hwmetrics_fwva_857: u64,
}

/// Traced macOS 14.8.9 UMA pool sizes on every compute command (R2).
const G15_NATIVE_UMA_MIN_POOL_SIZE: u64 = 0x117_0000;
const G15_NATIVE_UMA_IDEAL_POOL_SIZE: u64 = 0x1e8_8000;

#[allow(dead_code)]
impl G15UnpublishedRunComputeFieldStage {
    /// Apply only the E111/E176 command-facing fields after phase-2 SKU
    /// finalization. The destination must still be the exact fail-closed
    /// phase-0 stock-empty image; rejecting any pre-existing pointer prevents
    /// accidental double-application or mutation of a non-stock command.
    fn apply_stock_empty_runcompute_fields(
        &self,
        command: &mut fw::compute::raw::RunComputeG15V14_7<'_>,
    ) -> Result {
        if self.event_control_fwva_14 == 0
            || self.sku_fwva_760 == 0
            || self.sku_size_768 as usize != fw::compute::G15_STOCK_EMPTY_SKU_STREAM_SIZE
            || self.page_pool_state_fwva_83e == 0
            || self.uma_prepared_846 != 1
            || self.uma_min_pool_size_847 != G15_NATIVE_UMA_MIN_POOL_SIZE
            || self.uma_ideal_pool_size_84f != G15_NATIVE_UMA_IDEAL_POOL_SIZE
            || self.hwmetrics_fwva_857 == 0
        {
            return Err(EINVAL);
        }

        if command.g15_event_control_fwva_14.0 != 0
            || command.g15_sku_stream_fwva_760.0 != 0
            || command.g15_sku_stream_size_768 != 0
            || command.g15_uma_page_pool_state_fwva_83e.0 != 0
            || command.g15_uma_metrics_fwva_857.0 != 0
            || command.g15_uma_prepared_846 != 1
            || command.g15_uma_min_pool_size_847.0 != 0
            || command.g15_uma_ideal_pool_size_84f.0 != 0
        {
            return Err(EBUSY);
        }

        command.g15_event_control_fwva_14 = U64(self.event_control_fwva_14);
        command.g15_sku_stream_fwva_760 = U64(self.sku_fwva_760);
        command.g15_sku_stream_size_768 = self.sku_size_768;
        command.g15_uma_page_pool_state_fwva_83e = U64(self.page_pool_state_fwva_83e);
        command.g15_uma_metrics_fwva_857 = U64(self.hwmetrics_fwva_857);
        command.g15_uma_min_pool_size_847 = U64(self.uma_min_pool_size_847);
        command.g15_uma_ideal_pool_size_84f = U64(self.uma_ideal_pool_size_84f);
        Ok(())
    }

    fn from_assets(assets: G15UnpublishedStockEmptyCommandAssets) -> Self {
        Self {
            event_control_fwva_14: assets.event_control_fwva,
            sku_fwva_760: assets.sku_fwva,
            sku_size_768: assets.sku_size,
            page_pool_state_fwva_83e: assets.page_pool_state_fwva,
            // R2: native 14.8.9 values seen on every traced compute command
            // (the stock-empty E071/E072 values were 0/0).
            uma_prepared_846: 1,
            uma_min_pool_size_847: G15_NATIVE_UMA_MIN_POOL_SIZE,
            uma_ideal_pool_size_84f: G15_NATIVE_UMA_IDEAL_POOL_SIZE,
            hwmetrics_fwva_857: assets.hwmetrics_fwva,
            assets,
        }
    }
}

/// Unreachable channel/command-side ownership for exact stock-empty G15
/// Compute prerequisites.
///
/// E135 removes the FList/UMAPool from this lifetime: normal CL channels retain
/// a reusable shared Compute pool selected by priority class, while the 0x100
/// HardwareBuffer-ID namespace and pool-ID sequence are accelerator-global.
/// This owner therefore keeps only channel/command resources. Every phase that
/// needs Page-Pool State must receive a separate `G15SharedComputeUmaPoolOwner`.
/// The resources themselves are the pipe-generic `G15PipeChannelOwners`,
/// built from `G15PipeProfile::J615_COMPUTE`. E130: their firmware-state FWVA
/// is the manager-owned 0xe10-byte G15StatsComp slice, the exact Linux
/// counterpart of Apple AGXFirmware +0x268.
#[allow(dead_code)]
struct G15StockEmptyComputeChannelOwners {
    core: KBox<g15_channel::G15PipeChannelOwners>,
}

#[allow(dead_code)]
impl G15StockEmptyComputeChannelOwners {
    /// Phase 1: after the caller has bound both retirement guards, seed the
    /// selected event-control state, reserve (but do not write) the SKU slot,
    /// activate the exact stock-empty FList epoch and reserve the HWMetrics
    /// record. No RunCompute address is required or published here.
    fn prepare_unpublished_phase1(
        &mut self,
        uma_pool: &mut buffer::G15SharedComputeUmaPoolOwner,
        event_index: usize,
        state_sequence: u32,
        sku_index: usize,
        priority: u32,
    ) -> Result<G15UnpublishedStockEmptyPrepare> {
        let (channel_state_fwva, event_control_fwva, sku) =
            self.core
                .select_event_and_sku(
                    event_index,
                    state_sequence,
                    sku_index,
                    *crate::module_parameters::g15_evctl_count.value() & 1,
                )?;
        let (page_pool_state_fwva, hwmetrics_fwva, hardware_buffer_id) =
            self.core.lease_uma_and_hwmetrics(
                uma_pool,
                priority,
                buffer::G15UmaEpochTiming::AtReference,
            )?;

        Ok(G15UnpublishedStockEmptyPrepare {
            event_index,
            event_control_fwva,
            sku,
            channel_state_fwva,
            page_pool_state_fwva,
            hwmetrics_fwva,
            hardware_buffer_id,
            state_sequence,
        })
    }

    /// Phase 2: after a future caller has initialized the RunCompute backing
    /// and therefore knows both its typed image and FWVA, serialize E102 from
    /// that exact command plus the already-owned persistent resources, then
    /// write only the already-retired SKU slot. The result remains host-only.
    fn finalize_unpublished(
        &mut self,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        prepared: G15UnpublishedStockEmptyPrepare,
        command_fwva: u64,
        command: &fw::compute::raw::RunComputeG15V14_7<'_>,
    ) -> Result<G15UnpublishedRunComputeFieldStage> {
        if command_fwva == 0 {
            let _ = uma_pool.complete_reference(prepared.hardware_buffer_id);
            return Err(EINVAL);
        }

        let channel_command_region_base_fwva = match self.core.command_resource_fwva() {
            Ok(fwva) => fwva,
            Err(err) => {
                let _ = uma_pool.complete_reference(prepared.hardware_buffer_id);
                return Err(err);
            }
        };
        let sku_input = fw::compute::G15StockEmptySkuInputs {
            command_fwva,
            stream_fwva: prepared.sku.fwva(),
            // E130: manager-owned G15StatsComp is the exact Linux counterpart
            // of Apple AGXFirmware +0x268 used by the stock-empty SKU stream.
            firmware_state_fwva: self.core.firmware_state_fwva(),
            channel_state_fwva: prepared.channel_state_fwva,
            channel_command_region_base_fwva,
            event_control_fwva: prepared.event_control_fwva,
            page_pool_state_fwva: prepared.page_pool_state_fwva,
            hwmetrics_fwva: prepared.hwmetrics_fwva,
            // E131 exact command-local sources. Apple reads these from the
            // same already-initialized RunCompute image immediately before
            // serializing the SKU stream, so do not accept duplicate values.
            fw_stamp_fwva: command.meta.fw_stamp.into(),
            user_timestamps_present: command.user_timestamp_pointers.start_addr.is_some()
                || command.user_timestamp_pointers.end_addr.is_some(),
            command_counter: command.counter.0,
            context_id: command.g15_context_id_10,
            state_sequence: prepared.state_sequence,
            queue_event_sequence: command.meta.event_seq,
            // E119/E128: this dormant graph models the first normal J615 CL
            // channel, whose AGXChannel +0x38 / G15JobMeta evctl_index is 0.
            evctl_index: self.core.profile().evctl_index,
            uuid: command.meta.uuid,
            stamp_value: command.meta.stamp_value.raw(),
            // E129 exact ordinary IOGPU device chain: userspace passes options=0,
            // so IOServiceOpen type 5 propagates zero through IOGPUDeviceUserClient,
            // IOGPU::createDevice(), AGXShared and AGXSecureGart. Together with the
            // normal J615 accelerator soft-fault feature byte staying zero,
            // AGXGart::isHWSoftFaultEnabled() is false for this target.
            // R2: the traced 14.8.9 StartCompute packets all carry 1.
            gart_soft_fault_enabled: true,
            // E128 exact 23J220 configure chain: the base configure mask
            // 0xf4840fffffff7f clears packed feature bit 39 (halfword +0x654
            // bit 7); G15 and G15G preserve that bit. Stock J615 is false.
            accelerator_654_bit7: false,
        };
        let stream = match fw::compute::G15StockEmptySkuStream::new(sku_input) {
            Ok(stream) => stream,
            Err(err) => {
                let _ = uma_pool.complete_reference(prepared.hardware_buffer_id);
                return Err(err);
            }
        };
        let sku = match self.core.write_sku(prepared.sku, stream.as_bytes()) {
            Ok(sku) => sku,
            Err(err) => {
                let _ = uma_pool.complete_reference(prepared.hardware_buffer_id);
                return Err(err);
            }
        };
        if sku.fwva() == 0
            || sku.size() as usize != fw::compute::G15_STOCK_EMPTY_SKU_STREAM_SIZE
        {
            let _ = uma_pool.complete_reference(prepared.hardware_buffer_id);
            return Err(EIO);
        }

        Ok(G15UnpublishedRunComputeFieldStage::from_assets(
            G15UnpublishedStockEmptyCommandAssets {
                event_control_fwva: prepared.event_control_fwva,
                sku_fwva: sku.fwva(),
                sku_size: sku.size(),
                page_pool_state_fwva: prepared.page_pool_state_fwva,
                hwmetrics_fwva: prepared.hwmetrics_fwva,
                hardware_buffer_id: prepared.hardware_buffer_id,
            },
        ))
    }

    fn abort_unpublished(
        &self,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        prepared: G15UnpublishedStockEmptyPrepare,
    ) -> Result<bool> {
        uma_pool.complete_reference(prepared.hardware_buffer_id)
    }

    fn complete_unpublished(
        &self,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        assets: G15UnpublishedStockEmptyCommandAssets,
    ) -> Result<bool> {
        uma_pool.complete_reference(assets.hardware_buffer_id)
    }

    fn complete_staged(
        &self,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        stage: G15UnpublishedRunComputeFieldStage,
    ) -> Result<bool> {
        self.complete_unpublished(uma_pool, stage.assets)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum G15SchedulerPublicationState {
    Unpublished = 0,
    Publishing = 1,
    Published = 2,
    Released = 3,
    Uncertain = 4,
}

/// Command-queue-lifetime ownership state for the selected G15 scheduler
/// resource. E191 makes teardown fail-closed before any selected submit caller
/// is enabled; later transport work may only advance this state monotonically.
struct G15SchedulerPublication {
    state: AtomicU8,
}

impl G15SchedulerPublication {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(G15SchedulerPublicationState::Unpublished as u8),
        }
    }

    fn state(&self) -> G15SchedulerPublicationState {
        match self.state.load(Ordering::Acquire) {
            0 => G15SchedulerPublicationState::Unpublished,
            1 => G15SchedulerPublicationState::Publishing,
            2 => G15SchedulerPublicationState::Published,
            3 => G15SchedulerPublicationState::Released,
            _ => G15SchedulerPublicationState::Uncertain,
        }
    }

    #[allow(dead_code)]
    fn begin_publication(&self) -> Result {
        self.state
            .compare_exchange(
                G15SchedulerPublicationState::Unpublished as u8,
                G15SchedulerPublicationState::Publishing as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(|_| EBUSY)
    }

    #[allow(dead_code)]
    fn mark_published(&self) -> Result {
        self.state
            .compare_exchange(
                G15SchedulerPublicationState::Publishing as u8,
                G15SchedulerPublicationState::Published as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(|_| EIO)
    }

    #[allow(dead_code)]
    fn mark_uncertain(&self) {
        self.state
            .store(G15SchedulerPublicationState::Uncertain as u8, Ordering::Release);
    }

    /// First submission of one channel of this command queue. Every
    /// channel's first RunWorkQueue is "new" (native capture-triangle-1:
    /// both the 3D and the TA channel's first message carry new_queue = 1),
    /// but only the queue's first channel starts the scheduler publication.
    /// Returns whether this channel owns that transaction; a later channel
    /// joins an already Published resource.
    fn begin_channel(&self) -> Result<bool> {
        match self.begin_publication() {
            Ok(()) => Ok(true),
            Err(_) if self.state() == G15SchedulerPublicationState::Published => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Completion of a channel's first submission (see `begin_channel`).
    fn finish_channel(&self, owns_publication: bool) -> Result {
        if owns_publication {
            self.mark_published()
        } else if self.state() == G15SchedulerPublicationState::Published {
            Ok(())
        } else {
            Err(EIO)
        }
    }

    /// Failure of a channel's first submission (see `begin_channel`).
    fn fail_channel(&self, owns_publication: bool) {
        if owns_publication {
            self.mark_uncertain();
        }
    }

    fn mark_released(&self) -> Result {
        self.state
            .compare_exchange(
                G15SchedulerPublicationState::Published as u8,
                G15SchedulerPublicationState::Released as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(|_| EIO)
    }
}

#[versions(AGX)]
pub(crate) struct Queue {
    dev: AsahiDevRef,
    _sched: sched::Scheduler<QueueJob::ver>,
    entity: sched::Entity<QueueJob::ver>,
    vm: mmu::Vm,
    q_vtx: Option<SubQueue::ver>,
    q_frag: Option<SubQueue::ver>,
    q_comp: Option<SubQueue::ver>,
    fence_ctx: FenceContexts,
    // Drops in its usual place in field order; leaked instead if G15
    // teardown could not take the job slot (a job may still use it).
    inner: G15Retainable<QueueInner::ver>,
    // G15: the job slot held during teardown. Declared last so it drops
    // after every other field (the scheduler, entity, Vm and inner state).
    #[ver(G == G15)]
    g15_teardown_slot: Option<G15JobSlot>,
}

#[versions(AGX)]
pub(crate) struct QueueInner {
    dev: AsahiDevRef,
    ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
    buffer: buffer::Buffer::ver,
    gpu_context: Arc<workqueue::GpuContext>,
    notifier_list: Arc<GpuObject<fw::event::NotifierList>>,
    notifier: Arc<GpuObject<fw::event::Notifier::ver>>,
    usc_exec_base: u64,
    id: u64,
    // R26 selects the traced CL0/priority-0 prelude and CL2/priority-2 target
    // from the same internal priority that chooses the firmware pipe.
    #[ver(G == G15)]
    g15_transport_priority: u32,
    // Apple G15 stores this sequence per AGXCommandQueue (+0x5c8) and every
    // submitted channel command consumes one value from it across engines.
    #[ver(V >= V13_0B4)]
    counter: AtomicU64,
    // G15 AGXParameterManagement +0x2c equivalent. Apple scopes the PM to
    // AGX3DWorkQueue and advances this 80-record ring before each applicable
    // render setup. The selector is independent from the range-5 backing below.
    #[ver(G == G15)]
    g15_pm_record_index: AtomicU32,
    // Exact 0x6f0 Parameter Scene Allocations backing. Apple scopes this to
    // AGXShared/eGartRange 5 and PM/work-queue lifetime. Register emission is
    // still disabled; this only establishes the correct hidden-VA resource.
    #[ver(G == G15)]
    g15_pm_scene_alloc: GpuArray<u8>,
    // Exact G15 TA-channel object-payload backing. Apple allocates one normal
    // option-0x3 eGartRange-5 resource at channel initialization. J615's
    // topology fixes its size at 0x80000 bytes. Register emission remains
    // disabled; retaining the allocation here only reconstructs channel state.
    #[ver(G == G15)]
    g15_ta_object_payload: GpuArray<u8>,
    // Exact E139-E143 AGXShared/client address-space bridge plus the allocator
    // and bank-1/q22 handles required by the future lazy CL-channel transaction.
    // E144 only retains these handles; no owner constructor or pool selector is
    // called and no device-global pool ID is consumed.
    #[ver(G == G15)]
    _g15_uma_shared_pools: Option<Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>>,
    #[ver(G == G15)]
    _g15_range5_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    #[ver(G == G15)]
    _g15_range5_uncached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    #[ver(G == G15)]
    _g15_range5_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    /// R47 per-queue output for user launches, allocated on first use from
    /// the same range-5 PPL308 heap as the proven result buffer.
    g15_user_output: Option<GpuArray<u8>>,
    g15_user_status: Arc<G15UserStatus>,
    /// Render target of the last G15 user render, which READBACK copies
    /// instead of `g15_user_output` while it is set.
    g15_last_render_target: Option<Arc<g15_resources::G15RenderTargetBo>>,
    // Held by `QueueJob::run` while it publishes to the firmware; set to
    // `true` (closing) by `Queue::drop` once any publication in flight has
    // finished, so teardown never races a half-published render pair.
    #[ver(G == G15)]
    g15_publish_gate: Arc<Mutex<bool>>,
    // Row 19: the last parsed render profile (see `G15CachedProfile`).
    g15_profile_cache: g15_render_job::G15ProfileCache,
    // mmu::Vm id of this queue's VM: the job slot's owner while its job runs.
    #[ver(G == G15)]
    g15_vm_id: u64,
    // I04: this VM's native render VA windows (shared by its queues).
    #[ver(G == G15)]
    g15_render_windows: Option<Arc<Mutex<g15_render_job::G15VmRenderWindows>>>,
    // I04: queue-lifetime render objects, built by the first user render.
    #[ver(G == G15)]
    g15_render_queue: Option<g15_render_job::G15QueueRenderState>,
    #[ver(G == G15)]
    _g15_range5_cached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    #[ver(G == G15)]
    _g15_range5_prime_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    #[ver(G == G15)]
    _g15_range5_prime_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    #[ver(G == G15)]
    _g15_shared_bank1: Option<mmu::G15SharedBank1>,
    #[ver(G == G15)]
    _g15_mapping_notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    // E154 exact per-client process identity captured at DRM File open. Apple
    // copies IOGPUDevice +0x60 (proc_pid of the owning task) through command
    // queue +0x490 into AGXChannel +0x4c / selected QueueInfo +0x50.
    #[ver(G == G15)]
    _g15_owner_pid: u32,
    // E153 exact AGXCommandQueue-lifetime mapped selections from the global
    // timestamp/scheduler stacks, initialized once during Queue construction.
    #[ver(G == G15)]
    _g15_fw_queue_resources: Option<buffer::G15FirmwareCommandQueueResourceLeases>,
    #[ver(G == G15)]
    _g15_scheduler_publication: Arc<G15SchedulerPublication>,
    // Exact 0x2800 GPU-facing PM record backing. Apple uses range 5 with
    // compact PTE class 0x300; the separate 0x40 tail is intentionally absent.
    #[ver(G == G15)]
    g15_pm_records: GpuArray<buffer::G15PmRecord>,
    // Exact range-7 resources referenced by every PM record. Apple obtains the
    // 0x140 metrics element from a firmware-owned resource stack and allocates
    // the 0x80 page-list/statistics object separately; both map through shared
    // UAT bank 1 with option word 0x700000007.
    #[ver(G == G15)]
    _g15_pm_page_metrics: alloc::G15SharedGpuArray<u8>,
    #[ver(G == G15)]
    _g15_pm_scene_stats: alloc::G15SharedGpuArray<u8>,
}

#[versions(AGX)]
#[derive(Default)]
pub(crate) struct JobFence {
    id: u64,
    pending: AtomicU64,
}

#[versions(AGX)]
impl JobFence::ver {
    fn add_command(self: &FenceObject<Self>) {
        self.pending.fetch_add(1, Ordering::Relaxed);
    }

    fn command_complete(self: &FenceObject<Self>) {
        let remain = self.pending.fetch_sub(1, Ordering::Relaxed) - 1;
        mod_pr_debug!(
            "JobFence[{}]: Command complete (remain: {})\n",
            self.id,
            remain
        );
        if remain == 0 {
            mod_pr_debug!("JobFence[{}]: Signaling\n", self.id);
            self.signal();
        }
    }
}

/// Definition-only RAII command reference for the dormant G15 two-phase
/// transaction. E112 requires the submission fence to be armed before rotating
/// event/SKU state is reserved, but every constructor/finalizer failure must
/// release that reference. Keeping the decrement in Drop makes those rollback
/// paths structural rather than caller-convention dependent.
#[versions(AGX)]
#[allow(dead_code)]
struct G15CommandFenceArm {
    fence: UserFence<JobFence::ver>,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15CommandFenceArm::ver {
    fn new(fence: &UserFence<JobFence::ver>) -> Self {
        let fence = fence.clone();
        fence.add_command();
        Self { fence }
    }

    fn fence(&self) -> &UserFence<JobFence::ver> {
        &self.fence
    }
}

#[versions(AGX)]
impl Drop for G15CommandFenceArm::ver {
    fn drop(&mut self) {
        self.fence.command_complete();
    }
}

/// E134 pairs phase-1 ownership with the command fence reference that made the
/// rotating-slot bindings legitimately in-flight. The arm survives every
/// successful intermediate stage and rolls itself back automatically if any
/// later construction path returns an error.
#[versions(AGX)]
#[allow(dead_code)]
struct G15ArmedUnpublishedStockEmptyPrepare {
    arm: G15CommandFenceArm::ver,
    prepared: G15UnpublishedStockEmptyPrepare,
}

/// Final host-only E134 transaction token. The command reference remains armed
/// until this token is consumed at the future completion boundary; dropping it
/// on any unpublished/error path decrements the pending count automatically.
#[versions(AGX)]
#[allow(dead_code)]
struct G15ArmedUnpublishedRunComputeFieldStage {
    arm: G15CommandFenceArm::ver,
    stage: G15UnpublishedRunComputeFieldStage,
}

/// GPU-VA-only WorkQueue command handle used after E182 transfers the actual
/// typed allocation into the completion payload stored beside this handle in
/// one SubmittedWork container. The proxy owns no GPU memory by itself.
#[derive(Copy, Clone)]
struct G15StockEmptyCommandRef {
    gpu_va: core::num::NonZeroU64,
}

impl crate::object::OpaqueGpuObject for G15StockEmptyCommandRef {
    fn gpu_va(&self) -> core::num::NonZeroU64 {
        self.gpu_va
    }
}

impl workqueue::OpaqueCommandObject for G15StockEmptyCommandRef {}

/// E182 WorkQueue callback payload. The callback owns both the finalized armed
/// assets and the real typed RunCompute allocation. Drop completes assets first
/// while `command` is still alive; normal field destruction releases the command
/// only after this destructor returns. If the channel disappeared impossibly,
/// both are retained fail-closed.
#[versions(AGX)]
struct G15StockEmptyWorkQueuePayload {
    channel: Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>,
    finalized: Option<G15ArmedUnpublishedRunComputeFieldStage::ver>,
    command: Option<Arc<GpuObject<fw::compute::RunCompute::ver>>>,
}

#[versions(AGX)]
impl G15StockEmptyWorkQueuePayload::ver {
    #[ver(G == G15)]
    fn log_progress_snapshot(
        dev: &kernel::device::Device,
        command: &GpuObject<fw::compute::RunCompute::ver>,
        channel: &Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>,
        elapsed_ms: u32,
    ) {
        let execution_state = {
            let slot = channel.lock();
            (&*slot).as_ref().map(|channel| channel.execution_state())
        };
        let result = {
            let bytes = command.g15_result.as_slice();
            if bytes.len() < 4 {
                None
            } else {
                // SAFETY: The retained command owns this CPU mapping for the
                // entire probe, and the length check covers all four bytes.
                let bytes = unsafe {
                    [
                        bytes.as_ptr().read_volatile(),
                        bytes.as_ptr().add(1).read_volatile(),
                        bytes.as_ptr().add(2).read_volatile(),
                        bytes.as_ptr().add(3).read_volatile(),
                    ]
                };
                Some(u32::from_le_bytes(bytes))
            }
        };
        let snapshot = command.with(|raw, inner| {
            // SAFETY: These are CPU-mapped command fields retained by
            // `command`. Volatile loads observe firmware writes without
            // introducing any GPU MMIO access.
            let command_time = unsafe {
                core::ptr::addr_of!(raw.command_time).read_volatile().0
            };
            let context_store_req = unsafe {
                core::ptr::addr_of!(raw.context_store_req).read_volatile().0
            };
            let context_store_compl = unsafe {
                core::ptr::addr_of!(raw.context_store_compl).read_volatile().0
            };
            let recovery_marker = unsafe {
                core::ptr::addr_of!(raw.g15_recovery_marker_878)
                    .read_volatile()
                    .0
            };
            let fw_stamp_addr: u64 = raw.meta.fw_stamp.into();
            let stamp_value = raw.meta.stamp_value.raw();
            let (start, end) = inner.timestamps.with(|timestamps, _inner| {
                (
                    timestamps.start.load(Ordering::Acquire),
                    timestamps.end.load(Ordering::Acquire),
                )
            });
            (
                command_time,
                start,
                end,
                context_store_req,
                context_store_compl,
                recovery_marker,
                fw_stamp_addr,
                stamp_value,
            )
        });

        dev_info!(
            dev,
            "T8122 G15 progress elapsed_ms={} command_time={:#x} ts_start={:#x} ts_end={:#x} context_store_req={:#x} context_store_compl={:#x} recovery_marker={:#x} fw_stamp_addr={:#x} stamp_value={:#x} execution={:?} result={:#x?}\n",
            elapsed_ms,
            snapshot.0,
            snapshot.1,
            snapshot.2,
            snapshot.3,
            snapshot.4,
            snapshot.5,
            snapshot.6,
            snapshot.7,
            execution_state,
            result,
        );
    }

    /// Snapshot the real selected uncached channel cursors after firmware stamp
    /// completion and before host resource cleanup. The bounded path uses this to observe
    /// whether the first command advances the selected done pointer.
    fn transport_state(&self) -> Result<buffer::G15ChannelTransportState> {
        let slot = self.channel.lock();
        let channel = (&*slot).as_ref().ok_or(EINVAL)?;
        channel.transport_state()
    }

    #[ver(G == G15)]
    fn fixed_shader_result(&self) -> Result<u32> {
        let command = self.command.as_ref().ok_or(EINVAL)?;
        let bytes = command.g15_result.as_slice();
        if bytes.len() < 4 {
            return Err(EIO);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        // SAFETY: The retained command owns this CPU mapping through completion,
        // and the length check covers all four byte reads of the GPU-written word.
        let result = unsafe {
            [
                bytes.as_ptr().read_volatile(),
                bytes.as_ptr().add(1).read_volatile(),
                bytes.as_ptr().add(2).read_volatile(),
                bytes.as_ptr().add(3).read_volatile(),
            ]
        };
        Ok(u32::from_le_bytes(result))
    }

    #[ver(G == G15)]
    fn shader_result_required(&self) -> Result<bool> {
        Ok(self.command.as_ref().ok_or(EINVAL)?.g15_shader_result_required)
    }

    #[ver(G == G15)]
    fn expected_shader_result(&self) -> Result<u32> {
        Ok(self.command.as_ref().ok_or(EINVAL)?.g15_expected_result)
    }

    #[ver(G == G15)]
    /// E251 observes whether firmware appends the G15-only register tail that
    /// Alyssa's independently working M3 path sees after the host list. This is
    /// deliberately read-only completion telemetry: the command and register
    /// array have already been submitted and no field is mutated here.
    fn log_register_snapshot(&self, dev: &kernel::device::Device) -> Result {
        const HOST_REGISTER_COUNT: usize = 20;
        const SNAPSHOT_END: usize = 40;
        let command = self.command.as_ref().ok_or(EINVAL)?;

        command.with(|raw, _inner| {
            let regs = &raw.registers;
            let count = regs.count;
            let length = regs.length;
            let addr: u64 = regs.addr.into();
            dev_info!(
                dev,
                "T8122 G15 E251 RegisterArray post count={} length={:#x} addr={:#x}\n",
                count,
                length,
                addr
            );

            for index in HOST_REGISTER_COUNT..SNAPSHOT_END {
                let reg = &regs.registers[index];
                let number = reg.number;
                let value = reg.value.0;
                if number != 0 || value != 0 || index < count as usize {
                    dev_info!(
                        dev,
                        "T8122 G15 E251 RegisterArray[{}] number={:#x} value={:#x}\n",
                        index,
                        number,
                        value
                    );
                }
            }
        });

        Ok(())
    }
}

#[versions(AGX)]
impl Drop for G15StockEmptyWorkQueuePayload::ver {
    fn drop(&mut self) {
        // F2 on the compute channel: the firmware retires the finished event
        // control after the callback; the next compute submission waits
        // g15_reseed_min_age_us from here before reseeding a state.
        g15_render_job::G15_T_LAST_FIN.store(g15_render_job::g15_now_ns(), Ordering::Release);
        let mut slot = self.channel.lock();
        let Some(channel) = (&mut *slot).as_mut() else {
            if let Some(finalized) = self.finalized.take() {
                core::mem::forget(finalized);
            }
            if let Some(command) = self.command.take() {
                core::mem::forget(command);
            }
            pr_err!(
                "G15 WorkQueue payload lost Compute channel; retaining assets and command fail-closed\n"
            );
            return;
        };

        if let Some(finalized) = self.finalized.take() {
            match channel.complete_stock_empty(finalized) {
                Ok(_) => channel.scrub_completed_stock_empty_slots(),
                Err(err) => pr_err!(
                    "G15 WorkQueue stock-empty completion cleanup failed: {:?}\n",
                    err
                ),
            }
        }
        // `command` intentionally remains owned until after this Drop returns.
    }
}

/// QueueJob-owned two-phase stock-empty transaction state. The prepared and
/// finalized tokens are mutually exclusive; both retain the E134 fence arm.
/// Keeping the channel-slot Arc here makes rollback/completion independent of
/// the parent Queue lifetime once a job has acquired command assets.
#[versions(AGX)]
#[allow(dead_code)]
struct G15QueueJobStockEmptyAssets {
    channel: Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>,
    prepared: Option<G15ArmedUnpublishedStockEmptyPrepare::ver>,
    finalized: Option<G15ArmedUnpublishedRunComputeFieldStage::ver>,
    // E179 makes the typed RunCompute allocation part of the same per-job
    // owner as the armed assets. No accessor exists, so an unpublished command
    // cannot outlive or diverge from the transaction that finalized its SKU.
    command: Option<GpuObject<fw::compute::RunCompute::ver>>,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15QueueJobStockEmptyAssets::ver {
    fn new_prepared(
        channel: Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>,
        prepared: G15ArmedUnpublishedStockEmptyPrepare::ver,
    ) -> Self {
        Self {
            channel,
            prepared: Some(prepared),
            finalized: None,
            command: None,
        }
    }

    /// Consume phase 1 together with the exact typed RunCompute allocation.
    /// The FWVA is derived from that object, the SKU finalizer reads the same
    /// raw image, and E177 mutates that image in place. The command is retained
    /// only after the finalized armed token is safely stored beside it.
    fn finalize_owned_command(
        &mut self,
        command: GpuObject<fw::compute::RunCompute::ver>,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = command;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let mut command = command;
            if self.finalized.is_some() || self.command.is_some() {
                return Err(EBUSY);
            }
            let prepared = self.prepared.take().ok_or(EINVAL)?;
            let command_fwva = command.gpu_va().get();
            let mut slot = self.channel.lock();
            let Some(channel) = (&mut *slot).as_mut() else {
                pr_err!(
                    "G15 phase-2 lost channel; retaining token and command fail-closed\n"
                );
                core::mem::forget(prepared);
                core::mem::forget(command);
                return Err(ENODEV);
            };

            let finalized = command.with_mut(|raw, _inner| {
                let finalized = channel.finalize_stock_empty(prepared, command_fwva, raw)?;
                if let Err(apply_err) = finalized.stage.apply_stock_empty_runcompute_fields(raw) {
                    match channel.complete_stock_empty(finalized) {
                        Ok(_) => {
                            channel.scrub_completed_stock_empty_slots();
                            return Err(apply_err);
                        }
                        Err(err) => {
                            pr_err!(
                                "G15 phase-2 field apply cleanup failed: {:?}\n",
                                err
                            );
                            return Err(err);
                        }
                    }
                }
                Ok(finalized)
            })?;

            self.finalized = Some(finalized);
            self.command = Some(command);
            Ok(())
        }
    }

    /// Consume the finalized command state into one WorkQueue transfer pair.
    /// The proxy supplies only the GPU VA; the callback payload keeps the real
    /// allocation and armed assets inseparable until completion/drop.
    fn take_workqueue_transfer(
        &mut self,
    ) -> Result<(G15StockEmptyCommandRef, G15StockEmptyWorkQueuePayload::ver)> {
        if self.prepared.is_some() || self.finalized.is_none() || self.command.is_none() {
            return Err(EINVAL);
        }

        let gpu_va = self.command.as_ref().ok_or(EINVAL)?.gpu_va();
        let finalized = self.finalized.take().ok_or(EINVAL)?;
        let command = Arc::new(self.command.take().ok_or(EINVAL)?, GFP_KERNEL)?;
        Ok((
            G15StockEmptyCommandRef { gpu_va },
            G15StockEmptyWorkQueuePayload::ver {
                channel: self.channel.clone(),
                finalized: Some(finalized),
                command: Some(command),
            },
        ))
    }
}

#[versions(AGX)]
impl Drop for G15QueueJobStockEmptyAssets::ver {
    fn drop(&mut self) {
        let mut slot = self.channel.lock();
        let Some(channel) = (&mut *slot).as_mut() else {
            if let Some(prepared) = self.prepared.take() {
                core::mem::forget(prepared);
            }
            if let Some(finalized) = self.finalized.take() {
                core::mem::forget(finalized);
            }
            if let Some(command) = self.command.take() {
                core::mem::forget(command);
            }
            pr_err!(
                "G15 QueueJob lost Compute channel; retaining assets and command fail-closed\n"
            );
            return;
        };

        if let Some(prepared) = self.prepared.take() {
            if let Err(err) = channel.abort_stock_empty(prepared) {
                pr_err!(
                    "G15 stock-empty phase-1 abort failed during QueueJob teardown: {:?}\n",
                    err
                );
            }
        }

        if let Some(finalized) = self.finalized.take() {
            match channel.complete_stock_empty(finalized) {
                Ok(_) => channel.scrub_completed_stock_empty_slots(),
                Err(err) => pr_err!(
                    "G15 stock-empty finalized cleanup failed during QueueJob teardown: {:?}\n",
                    err
                ),
            }
        }
    }
}

#[versions(AGX)]
#[vtable]
impl dma_fence::FenceOps for JobFence::ver {
    fn get_driver_name<'a>(self: &'a FenceObject<Self>) -> &'a CStr {
        c_str!("asahi")
    }
    fn get_timeline_name<'a>(self: &'a FenceObject<Self>) -> &'a CStr {
        c_str!("queue")
    }
}

/// Definition-only guard integration for one stock-empty Compute asset set.
/// The versioned wrapper is required only because the existing submission fence
/// and E096/E106 guard types are firmware-versioned. It has no Queue call site.
#[versions(AGX)]
#[allow(dead_code)]
struct G15StockEmptyAssetGuards {
    pipe: g15_channel::G15PipeGuards::ver,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15StockEmptyAssetGuards::ver {
    /// Phase 1: acquire the command fence reference first, then bind both exact
    /// rotating lifetimes and reserve command-independent assets without
    /// serializing or writing SKU bytes. The returned token owns the fence arm;
    /// every error path drops it after fresh slot/shared-pool rollback.
    fn prepare_unpublished_phase1(
        &mut self,
        owners: &mut G15StockEmptyComputeChannelOwners,
        uma_pool: &mut buffer::G15SharedComputeUmaPoolOwner,
        fence: &UserFence<JobFence::ver>,
        state_sequence: u32,
        priority: u32,
    ) -> Result<G15ArmedUnpublishedStockEmptyPrepare::ver> {
        g15_render_job::g15_wait_retire_age_us(
            *crate::module_parameters::g15_compute_reseed_min_age_us.value(),
        );
        let (arm, event_index, sku_index) = self.pipe.bind_phase1(&mut owners.core, fence)?;

        match owners.prepare_unpublished_phase1(
            uma_pool,
            event_index,
            state_sequence,
            sku_index,
            priority,
        ) {
            Ok(prepared) => Ok(G15ArmedUnpublishedStockEmptyPrepare::ver { arm, prepared }),
            Err(err) => {
                self.pipe.rollback(event_index, sku_index);
                Err(err)
            }
        }
    }

    /// Phase 2: once a future caller has an initialized RunCompute image and
    /// its FWVA, finalize the reserved slot from that same command while keeping
    /// the command reference armed. This still has no firmware-command writer.
    fn finalize_unpublished(
        &mut self,
        owners: &mut G15StockEmptyComputeChannelOwners,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        armed: G15ArmedUnpublishedStockEmptyPrepare::ver,
        command_fwva: u64,
        command: &fw::compute::raw::RunComputeG15V14_7<'_>,
    ) -> Result<G15ArmedUnpublishedRunComputeFieldStage::ver> {
        let G15ArmedUnpublishedStockEmptyPrepare::ver { arm, prepared } = armed;
        let event_index = prepared.event_index;
        let sku_index = prepared.sku.index();
        match owners.finalize_unpublished(uma_pool, prepared, command_fwva, command) {
            Ok(stage) => Ok(G15ArmedUnpublishedRunComputeFieldStage::ver { arm, stage }),
            Err(err) => {
                self.pipe.rollback(event_index, sku_index);
                Err(err)
            }
        }
    }

    fn abort_unpublished(
        &mut self,
        owners: &G15StockEmptyComputeChannelOwners,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        armed: G15ArmedUnpublishedStockEmptyPrepare::ver,
    ) -> Result<bool> {
        let G15ArmedUnpublishedStockEmptyPrepare::ver { arm, prepared } = armed;
        let event_index = prepared.event_index;
        let sku_index = prepared.sku.index();
        self.pipe.rollback(event_index, sku_index);
        let result = owners.abort_unpublished(uma_pool, prepared);
        core::mem::drop(arm);
        result
    }

    /// Future completion boundary: release the FList HardwareBuffer epoch and
    /// then let the armed token's Drop decrement the submission-fence command
    /// reference. There is still no live caller in E136.
    fn complete_staged(
        &mut self,
        owners: &G15StockEmptyComputeChannelOwners,
        uma_pool: &buffer::G15SharedComputeUmaPoolOwner,
        armed: G15ArmedUnpublishedRunComputeFieldStage::ver,
    ) -> Result<bool> {
        let G15ArmedUnpublishedRunComputeFieldStage::ver { arm, stage } = armed;
        let result = owners.complete_staged(uma_pool, stage);
        core::mem::drop(arm);
        result
    }

    fn scrub_completed(&mut self) {
        self.pipe.scrub_completed();
    }
}

/// One fully assembled but unpublished J615 Compute-channel host lifetime.
///
/// E153 couples the E142 shared-pool channel reference to the real mapped
/// global channel-resource selections, command owners, and E110 retirement
/// guards. The pool itself remains owned by
/// the client-VM selection container and is reached only through the identity-
/// checked channel reference. Dropping this object therefore tears down channel
/// resources and then releases the modeled direct/active pool references without
/// any RunCompute publication.
#[versions(AGX)]
#[allow(dead_code)]
struct G15UnpublishedComputeChannel {
    // Keep channel-local resources/guards and the exact global resource-stack
    // leases physically ahead of the pool reference so normal Rust field-drop
    // order tears them down before the modeled direct pool lifetime.
    owners: G15StockEmptyComputeChannelOwners,
    guards: G15StockEmptyAssetGuards::ver,
    _fw_channel_resources: buffer::G15FirmwareChannelResourceLeases,
    _scheduler_publication: Arc<G15SchedulerPublication>,
    commands_submitted: bool,
    /// Whether this channel's first submission started the queue's
    /// scheduler publication (see `G15SchedulerPublication::begin_channel`).
    owns_scheduler_publication: bool,
    pool: buffer::G15ClientUmaComputeChannelRef,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15UnpublishedComputeChannel::ver {
    fn pool_id(&self) -> u64 {
        self.pool.pool_id()
    }

    /// E172 gives the dormant E134 transaction its exact persistent lifetime
    /// home without making it reachable from Queue submission. All command-
    /// local rotating state stays under this CL channel, while shared UMA/FList
    /// state is reached only through the channel's identity-checked pool ref.
    fn prepare_stock_empty_phase1(
        &mut self,
        fence: &UserFence<JobFence::ver>,
    ) -> Result<G15ArmedUnpublishedStockEmptyPrepare::ver> {
        // E173 closes the last external scalar at this dormant boundary. Apple
        // sources event-control +0x08 from AGXShared +0x160 before incrementing
        // it. The channel's retained client-container reference now supplies
        // the corresponding unmasked shared sequence directly.
        let state_sequence = self.pool.next_stock_empty_state_sequence()?;
        let owners = &mut self.owners;
        let guards = &mut self.guards;
        self.pool.with_pool(|uma_pool| {
            guards.prepare_unpublished_phase1(
                owners,
                uma_pool,
                fence,
                state_sequence,
                buffer::G15_J615_NORMAL_COMPUTE_POOL_PRIORITY_CLASS,
            )
        })
    }

    fn finalize_stock_empty(
        &mut self,
        armed: G15ArmedUnpublishedStockEmptyPrepare::ver,
        command_fwva: u64,
        command: &fw::compute::raw::RunComputeG15V14_7<'_>,
    ) -> Result<G15ArmedUnpublishedRunComputeFieldStage::ver> {
        let owners = &mut self.owners;
        let guards = &mut self.guards;
        self.pool.with_pool(|uma_pool| {
            guards.finalize_unpublished(owners, uma_pool, armed, command_fwva, command)
        })
    }

    fn abort_stock_empty(
        &mut self,
        armed: G15ArmedUnpublishedStockEmptyPrepare::ver,
    ) -> Result<bool> {
        let owners = &self.owners;
        let guards = &mut self.guards;
        self.pool
            .with_pool(|uma_pool| guards.abort_unpublished(owners, uma_pool, armed))
    }

    fn complete_stock_empty(
        &mut self,
        armed: G15ArmedUnpublishedRunComputeFieldStage::ver,
    ) -> Result<bool> {
        let owners = &self.owners;
        let guards = &mut self.guards;
        self.pool
            .with_pool(|uma_pool| guards.complete_staged(owners, uma_pool, armed))
    }

    fn scrub_completed_stock_empty_slots(&mut self) {
        self.guards.scrub_completed();
    }

    fn transport_queue_info_fwva(&self) -> Result<u64> {
        self._fw_channel_resources.transport_queue_info_fwva()
    }

    fn transport_state(&self) -> Result<buffer::G15ChannelTransportState> {
        self._fw_channel_resources.transport_state()
    }

    fn execution_state(&self) -> Result<buffer::G15ChannelExecutionState> {
        self._fw_channel_resources.execution_state()
    }

    fn transport_write_command(&self, command_fwva: u64) -> Result<u32> {
        self._fw_channel_resources
            .transport_write_command(command_fwva)
    }

    /// Exact channel +0x3c first-submit ownership from E188. Publication starts
    /// before the first selected command-ring mutation, while the channel stays
    /// logically unsubmitted until the future EP21 transaction succeeds.
    fn begin_transport_submission(&mut self) -> Result<bool> {
        if self.commands_submitted {
            if self._scheduler_publication.state() != G15SchedulerPublicationState::Published {
                return Err(EIO);
            }
            return Ok(false);
        }
        self.owns_scheduler_publication = self._scheduler_publication.begin_channel()?;
        Ok(true)
    }

    fn finish_transport_submission(&mut self, first_submission: bool) -> Result {
        if first_submission {
            if self.commands_submitted {
                return Err(EIO);
            }
            self._scheduler_publication
                .finish_channel(self.owns_scheduler_publication)?;
            self.commands_submitted = true;
            return Ok(());
        }
        if !self.commands_submitted
            || self._scheduler_publication.state() != G15SchedulerPublicationState::Published
        {
            return Err(EIO);
        }
        Ok(())
    }

    fn fail_transport_submission(&mut self, first_submission: bool) {
        if first_submission {
            self._scheduler_publication
                .fail_channel(self.owns_scheduler_publication);
        }
    }
}

#[versions(AGX)]
impl workqueue::G15WorkQueueTransport
    for Mutex<Option<G15UnpublishedComputeChannel::ver>>
{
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

#[versions(AGX)]
#[allow(dead_code)]
impl QueueInner::ver {
    /// The G15 Compute command of `submit` (R47 user launch or the stock
    /// empty launch). The submit gate admits no attachment command, so the
    /// command's attachment set is empty. Not inlined: keeps its temporaries
    /// out of the submit frame.
    #[inline(never)]
    fn g15_submit_compute(
        &mut self,
        job: &mut sched::Job<QueueJob::ver>,
        compute: &uapi::drm_asahi_cmd_compute,
        objects: Pin<&xarray::XArray<KBox<file::Object>>>,
        id: u64,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (job, compute, objects, id);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let compute_attachments: microseq::Attachments = Default::default();
            // R47: a user launch brings its own program and
            // parameters and writes the per-queue output buffer.
            // K7: waits here while any other G15 job is in flight.
            // Row 15: only ordinary compute may share the slot with other
            // ordinary compute of its VM (`g15_inflight_limit()` > 1).
            job.g15_job_slot = Some(G15JobSlot::acquire(
                &self.dev,
                self.g15_vm_id,
                if g15_is_ordinary(compute) { G15Join::Compute } else { G15Join::No },
            )?);
            // I05: an ordinary compute writes user BOs only. It arms no
            // status and has no UOUT, and READBACK on this queue answers
            // ENODATA until the next user launch or render.
            if g15_is_ordinary(compute) {
                job.g15_ordinary = true;
                self.g15_user_output = None;
                self.g15_last_render_target = None;
            }
            let user = if compute.flags == uapi::DRM_ASAHI_COMPUTE_G15_USER_LAUNCH {
                Some(launch_input::UserLaunch::read(compute.cdm_ctrl_stream_base)?)
            } else {
                None
            };
            let output_va = match user.as_ref() {
                Some(launch) => {
                    if self.g15_user_status.busy.load(Ordering::Acquire) != 0 {
                        return Err(EBUSY);
                    }
                    if self.g15_user_output.is_none() {
                        let heap = self._g15_range5_ppl308.as_ref().ok_or(EINVAL)?;
                        self.g15_user_output = Some(
                            heap.lock().array_empty_tagged::<u8>(
                                uapi::DRM_ASAHI_G15_MAX_OUTPUT as usize,
                                b"UOUT",
                            )?,
                        );
                    }
                    let out = self.g15_user_output.as_mut().ok_or(EINVAL)?;
                    let canary = launch.canary().to_le_bytes();
                    for word in out.as_mut_slice()[..launch.output_size()].chunks_exact_mut(4) {
                        word.copy_from_slice(&canary);
                    }
                    self.g15_last_render_target = None;
                    // W8f: any failure from here until the
                    // command is published drops the guard with
                    // `job`, which clears `busy` again.
                    job.g15_user_status = Some(G15UserBusy::arm(
                        &self.g15_user_status,
                        launch.output_size() as u32,
                        false,
                    )?);
                    Some(out.gpu_va().get())
                }
                None => None,
            };
            self.prepare_g15_stock_empty_workqueue_unpublished(
                job,
                compute,
                &compute_attachments,
                objects,
                id,
                false,
                user.as_ref().zip(output_va),
            )
        }
    }

    /// Assemble the exact owner tiers for the future first normal
    /// non-foreground J615 CL/Compute channel, but return only a private host
    /// object with no WorkQueue/submit attachment and no firmware-command
    /// writer. Foreground-priority policy remains a separate future bridge.
    fn g15_assemble_unpublished_nonforeground_compute_channel(
        &self,
        gpu: &gpu::GpuManager::ver,
    ) -> Result<G15UnpublishedComputeChannel::ver> {
        #[ver(G != G15)]
        {
            let _ = gpu;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            // Pool selection, channel-resource selection and initialization,
            // channel owners and guards, in that order (see
            // `g15_assemble_pipe_channel`).
            let parts = self
                .g15_assemble_pipe_channel(gpu, &g15_channel::G15PipeProfile::J615_COMPUTE, None)?;
            let g15_channel::G15PipeChannelParts::ver {
                owners,
                guards,
                fw_channel_resources,
                pool,
            } = parts;
            // J615_COMPUTE always selects the shared Compute pool.
            let pool = pool.ok_or(EIO)?;

            Ok(G15UnpublishedComputeChannel::ver {
                pool,
                owners: G15StockEmptyComputeChannelOwners { core: owners },
                guards: G15StockEmptyAssetGuards::ver { pipe: guards },
                _fw_channel_resources: fw_channel_resources,
                _scheduler_publication: self._g15_scheduler_publication.clone(),
                commands_submitted: false,
                owns_scheduler_publication: false,
            })
        }
    }
}

#[versions(AGX)]
pub(crate) struct QueueJob {
    dev: AsahiDevRef,
    vm_bind: mmu::VmBind,
    op_guard: Option<gpu::OpGuard>,
    // E174 typed per-job retain of the exact E155 Compute WorkQueue channel
    // slot. This is a clone of the same Arc stored by `SubQueue` and retained
    // opaquely by `WorkQueue`; it creates no channel and performs no lock or
    // command preparation. Keeping it in QueueJob gives a future E134 token a
    // single per-submission lifetime home without inventing a second owner.
    #[ver(G == G15)]
    _g15_compute_channel: Option<Arc<Mutex<Option<G15UnpublishedComputeChannel::ver>>>>,
    // E175 stores a future phase-1 token only in this per-job RAII owner. The
    // acquisition method remains zero-caller; None is the only live value.
    #[ver(G == G15)]
    _g15_stock_empty_assets: Option<G15QueueJobStockEmptyAssets::ver>,
    // E196 marks the one-command stock-empty selected scheduler route. The
    // public G15 file::submit gate still prevents userspace from reaching it.
    #[ver(G == G15)]
    g15_stock_empty_selected: bool,
    #[ver(G == G15)]
    g15_selected_prepare_failed: bool,
    // I04: one G15 user render (TA + 3D) on the selected vtx/frag channels.
    #[ver(G == G15)]
    g15_render_selected: bool,
    // I04: the TA and 3D lease slots, marked published by `run`.
    #[ver(G == G15)]
    g15_render_leases: Option<[g15_render_job::G15RenderLeaseSlot::ver; 2]>,
    // W8f: TA command FWVA naming this job's G15RDMP1 dump, if it wrote one;
    // `run` appends the UMA epoch written for each engine to it.
    #[ver(G == G15)]
    g15_render_dump_ta: Option<u64>,
    // Diagnostic-only actual installed payload read, consumed before first ring write.
    #[ver(G == G15)]
    g15_render_payload_snapshot: Option<g15_render_job::G15SelectedPayloadSnapshot::ver>,
    // G2 workaround (`g15_relink`): run after the TA completes, before the 3D
    // publication.
    #[ver(G == G15)]
    g15_relink: Option<KBox<g15_relink::G15RelinkPlan>>,
    // This render's TA completes before its 3D is published (relinked, or
    // `g15_render_serial`).
    g15_serial_job: bool,
    // This render is relinked (see `g15_render_job::g15_relink_wanted`).
    g15_relink_job: bool,
    // Serialized render: CPU address of its TA completion stamp, and whether
    // it waits for the TA's callback instead.
    g15_serial: Option<(usize, bool)>,
    // The queue's publication gate (see `QueueInner::g15_publish_gate`).
    #[ver(G == G15)]
    g15_publish_gate: Option<Arc<Mutex<bool>>>,
    /// R47: set for user launches; moved into the completion callback,
    /// which reports into it (W8f: clears `busy` if dropped uncalled).
    g15_user_status: Option<G15UserBusy>,
    g15_job_slot: Option<G15JobSlot>,
    // I05: an ordinary compute; completion needs only the transport.
    #[ver(G == G15)]
    g15_ordinary: bool,
    /// R48: the q4 pending-submission reservation shared by `run` and the
    /// completion callback, so the count is lowered exactly once.
    g15_submission: Option<Arc<gpu::G15SubmissionReservation>>,
    sj_vtx: Option<SubQueueJob::ver>,
    sj_frag: Option<SubQueueJob::ver>,
    sj_comp: Option<SubQueueJob::ver>,
    fence: UserFence<JobFence::ver>,
    notifier: Arc<GpuObject<fw::event::Notifier::ver>>,
    notification_count: u32,
    did_run: bool,
    id: u64,
}

#[versions(AGX)]
impl QueueJob::ver {
    /// Dormant E175 entry point for the exact E134 phase-1 transaction. It
    /// requires the E168 lazy channel to already exist, acquires assets through
    /// that exact slot, and immediately moves the armed token into the RAII
    /// owner above. There are deliberately no callers in E175.
    fn prepare_g15_stock_empty_phase1(&mut self) -> Result {
        #[ver(G != G15)]
        {
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if self._g15_stock_empty_assets.is_some() {
                return Err(EBUSY);
            }
            let channel_slot = self._g15_compute_channel.as_ref().ok_or(EINVAL)?.clone();
            let armed = {
                let mut slot = channel_slot.lock();
                (&mut *slot)
                    .as_mut()
                    .ok_or(EINVAL)?
                    .prepare_stock_empty_phase1(&self.fence)?
            };
            self._g15_stock_empty_assets =
                Some(G15QueueJobStockEmptyAssets::ver::new_prepared(channel_slot, armed));
            Ok(())
        }
    }

    /// Dormant E179 phase-2 transition. Ownership of the already-initialized
    /// typed RunCompute object moves into the same QueueJob RAII state as the
    /// phase-1 token. Its FWVA is derived internally and no command reference is
    /// returned or exposed for WorkQueue publication.
    fn finalize_g15_stock_empty_phase2(
        &mut self,
        command: GpuObject<fw::compute::RunCompute::ver>,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = command;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            self._g15_stock_empty_assets
                .as_mut()
                .ok_or(EINVAL)?
                .finalize_owned_command(command)
        }
    }

    /// Stock-empty transaction wrapper. Phase 1 installs the armed RAII owner
    /// before `build_command` can run, so command allocation can never precede
    /// the E134 fence reference / rotating-slot bindings through this API. Any
    /// builder or phase-2 error drops the owner immediately and therefore runs
    /// the existing explicit abort/completion rollback before returning.
    fn construct_g15_stock_empty_unpublished(
        &mut self,
        build_command: impl FnOnce() -> Result<GpuObject<fw::compute::RunCompute::ver>>,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = build_command;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            self.prepare_g15_stock_empty_phase1()?;

            let command = match build_command() {
                Ok(command) => command,
                Err(err) => {
                    core::mem::drop(self._g15_stock_empty_assets.take());
                    return Err(err);
                }
            };

            if let Err(err) = self.finalize_g15_stock_empty_phase2(command) {
                core::mem::drop(self._g15_stock_empty_assets.take());
                return Err(err);
            }

            Ok(())
        }
    }

    /// Stock-empty one-way transfer into the existing Compute WorkQueue job.
    /// Phase 1 already armed exactly one command reference, so this path must
    /// not call `add_command()` again. The callback payload owns the finalized
    /// token and actual command allocation; `add_cb()` receives only its GPU VA
    /// proxy and stores both values in the same SubmittedWork container.
    // Not inlined: the stock-empty construction and transfer run one after
    // the other, so their frames need not add up.
    #[inline(never)]
    fn transfer_g15_stock_empty_to_workqueue(&mut self) -> Result {
        #[ver(G != G15)]
        {
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            if self.fence.pending.load(Ordering::Acquire) == 0 {
                return Err(EINVAL);
            }

            let vm_slot = self.vm_bind.slot();
            let fence = self.fence.clone();
            let dev = self.dev.clone();
            let job_id = self.id;
            let (command_ref, payload) = self
                ._g15_stock_empty_assets
                .as_mut()
                .ok_or(EINVAL)?
                .take_workqueue_transfer()?;

            let user_status = self.g15_user_status.take();
            let job_slot = self.g15_job_slot.take();
            let ordinary = self.g15_ordinary;
            let reservation = gpu::G15SubmissionReservation::new()?;
            self.g15_submission = Some(reservation.clone());
            let probe_command = payload.command.as_ref().ok_or(EINVAL)?.clone();
            let probe_channel = payload.channel.clone();
            let probe_dev = dev.clone();
            // R47: user launches repeat every frame; the 2 s probe would keep
            // each job's range-5 allocations alive and exhaust the heaps.
            // I05: ordinary jobs repeat the same way.
            if user_status.is_some() || ordinary {
                core::mem::drop((probe_command, probe_channel, probe_dev));
            } else if kernel_workqueue::system()
                .try_spawn(GFP_KERNEL, move || {
                    fsleep(Delta::from_millis(10));
                    G15StockEmptyWorkQueuePayload::ver::log_progress_snapshot(
                        probe_dev.as_ref().as_ref(),
                        probe_command.as_ref(),
                        &probe_channel,
                        10,
                    );
                    fsleep(Delta::from_millis(240));
                    G15StockEmptyWorkQueuePayload::ver::log_progress_snapshot(
                        probe_dev.as_ref().as_ref(),
                        probe_command.as_ref(),
                        &probe_channel,
                        250,
                    );
                    fsleep(Delta::from_millis(1750));
                    G15StockEmptyWorkQueuePayload::ver::log_progress_snapshot(
                        probe_dev.as_ref().as_ref(),
                        probe_command.as_ref(),
                        &probe_channel,
                        2000,
                    );
                })
                .is_err()
            {
                dev_warn!(dev.as_ref(), "T8122 G15 progress probe allocation failed\n");
            }

            // The per-job owner is empty after extraction. Drop it now so there
            // is exactly one owner for the command/finalized token: `payload`.
            core::mem::drop(self._g15_stock_empty_assets.take());

            let comp_job = self.get_comp()?;
            comp_job.add_cb(command_ref, vm_slot, move |error| {
                let selected_state = payload.transport_state();
                let fixed_result = payload.fixed_shader_result();
                let shader_required = payload.shader_result_required();
                let expected_result = payload.expected_shader_result();
                // R47: any number of serialized jobs may precede this one.
                // Row 15: with more than one job in flight a later job may
                // already sit on the ring; this job's stamp has signalled.
                let transport_complete = matches!(
                    selected_state,
                    Ok(state) if state.doneptr == state.wptr || g15_overlap_enabled()
                );
                // The result starts at 0xffffffff. Only the real shader mode
                // requires the published body to replace it with its exact value.
                // I05: an ordinary job writes only user BOs, so the kernel
                // result says nothing about it; the transport is the check.
                let verified = error.is_none()
                    && transport_complete
                    && (ordinary
                        || match (shader_required, expected_result, fixed_result) {
                            (Ok(false), Ok(u32::MAX), Ok(u32::MAX)) => true,
                            (Ok(true), Ok(expected), Ok(actual)) => {
                                expected != u32::MAX && actual == expected
                            }
                            _ => false,
                        });
                let register_snapshot = if crate::debug::g15_verbose() {
                    payload.log_register_snapshot(dev.as_ref().as_ref())
                } else {
                    Ok(())
                };
                if crate::debug::g15_verbose() {
                    dev_info!(
                        dev.as_ref(),
                        "T8122 G15 E251 WorkQueue completion job={} error={:?} selected_state={:?} result={:?} register_snapshot={:?}\n",
                        job_id,
                        error,
                        selected_state,
                        fixed_result,
                        register_snapshot
                    );
                }
                if crate::debug::g15_verbose() {
                    dev_info!(
                        dev.as_ref(),
                        "J613 G15 configured completion evidence shader_required={:?} result={:#x?} transport_complete={} expected={:#x?} initial=0xffffffff verified={} ordinary={}\n",
                        shader_required,
                        fixed_result,
                        transport_complete,
                        expected_result,
                        verified,
                        ordinary
                    );
                }
                if let Some(busy) = user_status {
                    let (start, end) = payload
                        .command
                        .as_ref()
                        .map(|command| {
                            command.with(|_raw, inner| {
                                inner.timestamps.with(|ts, _| {
                                    (ts.start.load(Ordering::Acquire), ts.end.load(Ordering::Acquire))
                                })
                            })
                        })
                        .unwrap_or((0, 0));
                    busy.complete(start, end, if verified { 0 } else { EIO.to_errno() });
                }
                if let Some(gpu) = (*dev).gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
                    gpu.g15_release_submission(&reservation);
                    gpu.g15_note_completion(error.is_some() || !verified);
                }
                if let Some(err) = error {
                    fence.set_error(err.into());
                } else if !verified {
                    fence.set_error(EIO);
                }
                // Dropping the payload returns the channel state and the
                // command's fence reference, which signals the fence.
                core::mem::drop(payload);
                // K7: free the slot last. A waiting submit builds as soon as
                // it wakes, so it must find this job's channel state already
                // returned; a submit after the fence just waits briefly.
                core::mem::drop(job_slot);
            })?;
            comp_job.next_seq();
            Ok(())
        }
    }

    fn get_vtx(&mut self) -> Result<&mut workqueue::Job::ver> {
        self.sj_vtx
            .as_mut()
            .ok_or_else(|| {
                cls_pr_debug!(Errors, "No vertex queue\n");
                EINVAL
            })?
            .get()
    }
    fn get_frag(&mut self) -> Result<&mut workqueue::Job::ver> {
        self.sj_frag
            .as_mut()
            .ok_or_else(|| {
                cls_pr_debug!(Errors, "No fragment queue\n");
                EINVAL
            })?
            .get()
    }
    fn get_comp(&mut self) -> Result<&mut workqueue::Job::ver> {
        self.sj_comp
            .as_mut()
            .ok_or_else(|| {
                cls_pr_debug!(Errors, "No compute queue\n");
                EINVAL
            })?
            .get()
    }

    fn commit(&mut self) -> Result {
        mod_dev_dbg!(self.dev, "QueueJob {}: Committing\n", self.id);

        self.sj_vtx.as_mut().map(|a| a.commit()).unwrap_or(Ok(()))?;
        self.sj_frag
            .as_mut()
            .map(|a| a.commit())
            .unwrap_or(Ok(()))?;
        self.sj_comp.as_mut().map(|a| a.commit()).unwrap_or(Ok(()))
    }
}

#[versions(AGX)]
impl sched::JobImpl for QueueJob::ver {
    fn prepare(job: &mut sched::Job<Self>) -> Option<Fence> {
        mod_dev_dbg!(job.dev, "QueueJob {}: Checking runnability\n", job.id);

        #[ver(G == G15)]
        if job.g15_render_selected {
            if job.g15_selected_prepare_failed
                || job.sj_comp.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
            {
                job.g15_selected_prepare_failed = true;
                return None;
            }
            let mut readiness = Ok(None);
            for sj in [job.sj_vtx.as_ref(), job.sj_frag.as_ref()] {
                readiness = match sj.and_then(|sj| sj.job.as_ref()) {
                    Some(wq_job) => wq_job
                        .can_submit_g15_selected(g15_render_job::G15_RENDER_COMMANDS_PER_PIPE),
                    None => Err(EIO),
                };
                if !matches!(readiness, Ok(None)) {
                    break;
                }
            }
            return match readiness {
                Ok(wait) => wait,
                Err(err) => {
                    pr_err!(
                        "G15 render readiness failed for QueueJob {}: {:?}\n",
                        job.id,
                        err
                    );
                    job.g15_selected_prepare_failed = true;
                    None
                }
            };
        }

        #[ver(G == G15)]
        if job.g15_stock_empty_selected {
            if job.g15_selected_prepare_failed
                || job.sj_vtx.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
                || job.sj_frag.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
            {
                job.g15_selected_prepare_failed = true;
                return None;
            }
            let Some(comp_job) = job.sj_comp.as_ref().and_then(|sj| sj.job.as_ref()) else {
                job.g15_selected_prepare_failed = true;
                return None;
            };
            return match comp_job.can_submit_g15_selected_stock_empty() {
                Ok(wait) => wait,
                Err(err) => {
                    pr_err!(
                        "G15 selected stock-empty readiness failed for QueueJob {}: {:?}\n",
                        job.id,
                        err
                    );
                    job.g15_selected_prepare_failed = true;
                    None
                }
            };
        }

        if let Some(sj) = job.sj_vtx.as_ref() {
            if let Some(fence) = sj.can_submit() {
                mod_dev_dbg!(
                    job.dev,
                    "QueueJob {}: Blocking due to vertex queue full\n",
                    job.id
                );
                return Some(fence);
            }
        }
        if let Some(sj) = job.sj_frag.as_ref() {
            if let Some(fence) = sj.can_submit() {
                mod_dev_dbg!(
                    job.dev,
                    "QueueJob {}: Blocking due to fragment queue full\n",
                    job.id
                );
                return Some(fence);
            }
        }
        if let Some(sj) = job.sj_comp.as_ref() {
            if let Some(fence) = sj.can_submit() {
                mod_dev_dbg!(
                    job.dev,
                    "QueueJob {}: Blocking due to compute queue full\n",
                    job.id
                );
                return Some(fence);
            }
        }
        None
    }

    #[allow(unused_assignments)]
    fn run(job: &mut sched::Job<Self>) -> Result<Option<dma_fence::Fence>> {
        mod_dev_dbg!(job.dev, "QueueJob {}: Running Job\n", job.id);

        // Publish only while the queue is open, and hold the gate until this
        // job's commands are all published (see `QueueInner::g15_publish_gate`).
        #[ver(G == G15)]
        let gate = job.g15_publish_gate.clone();
        #[ver(G == G15)]
        let _publishing = match gate.as_ref() {
            Some(g) => {
                let guard = g.lock();
                if *guard {
                    return Err(ECANCELED);
                }
                Some(guard)
            }
            None => None,
        };

        #[ver(G == G15)]
        if (job.g15_stock_empty_selected
            && (job.g15_selected_prepare_failed || job.notification_count != 1))
            || (job.g15_render_selected
                && (job.g15_selected_prepare_failed || job.notification_count != 2))
        {
            // Do not mutate the notifier threshold when selected readiness
            // already failed. The one-command route owns exactly one event.
            return Err(EIO);
        }

        // We can only increase the notifier threshold here, now that we are
        // actually running the job. We cannot increase it while queueing the
        // job without introducing subtle race conditions. Suppose we did, as
        // early versions of drm/asahi did:
        //
        // 1. When processing the ioctl submit, a job is queued to drm_sched.
        //    Incorrectly, the notifier threshold is increased, gating firmware
        //    events.
        // 2. When DRM schedules an event, the hardware is kicked.
        // 3. When the number of processed jobs equals the threshold, the
        //    firmware signals the complete event to the kernel
        // 4. When the kernel gets a complete event, we signal the out-syncs.
        //
        // Does that work? There are a few scenarios.
        //
        // 1. There is nothing else ioctl submitted before the job completes.
        //    The job is scheduled, completes, and signals immediately.
        //    Everything works.
        // 2. There is nontrivial sync across different queues. Since each queue
        //    has a separate own notifier threshold, submitting one does not
        //    block scheduling of the other. Everything works the way you'd
        //    expect. drm/sched handles the wait/signal ordering.
        // 3. Two ioctls are submitted back-to-back. The first signals a fence
        //    that the second waits on. Due to the notifier threshold increment,
        //    the first job's completion event is deferred. But in good
        //    conditions, drm/sched will schedule the second submit anyway
        //    because it kills the pointless intra-queue sync. Then both
        //    commands execute and are signalled together.
        // 4. Two ioctls are submitted back-to-back as above, but conditions are
        //    bad. Reporting completion of the first job is still masked by the
        //    notifier threshold, but the intra-queue fences are not optimized
        //    out in drm/sched... drm/sched doesn't schedule the second job
        //    until the first is signalled, but the first isn't signalled until
        //    the second is completed, but the second can't complete until it's
        //    scheduled. We hang!
        //
        // In good conditions, everything works properly and/or we win the race
        // to mask the issue. So the issue here is challenging to hit.
        // Nevertheless, we do need to get it right.
        //
        // The intention with drm/sched is that jobs that are not yet scheduled
        // are "invisible" to the firmware. Incrementing the notifier threshold
        // earlier than this violates that which leads to circles like the
        // above. Deferring the increment to submit solves the race.
        // G2 relinker: a selected render pair arms only the TA's
        // notification here; the 3D command's is armed right before its
        // publication, once the relink succeeded. A cancelled 3D command then
        // leaves nothing armed that will never fire (lowering the threshold
        // later would race a TA already counted against it).
        #[allow(unused_mut)]
        let mut arm_now = job.notification_count;
        #[ver(G == G15)]
        if job.g15_render_selected
            && job.g15_relink_job
            && arm_now == 2
        {
            arm_now = 1;
        }
        job.notifier.threshold.with(|raw, _inner| {
            raw.increase(arm_now);
        });

        let gpu = match (*job.dev)
            .gpu
            .clone()
            .arc_as_any()
            .downcast::<gpu::GpuManager::ver>()
        {
            Ok(gpu) => gpu,
            Err(_) => {
                dev_crit!(job.dev.as_ref(), "GpuManager mismatched with QueueJob!\n");
                return Err(EIO);
            }
        };

        #[ver(G == G15)]
        if job.g15_render_selected {
            if job.op_guard.is_some()
                || job.sj_comp.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
            {
                return Err(EIO);
            }
            let reservation = job.g15_submission.clone().ok_or(EIO)?;
            let leases = job.g15_render_leases.clone().ok_or(EIO)?;
            let mut vtx_job = job.sj_vtx.as_mut().and_then(|sj| sj.job.take()).ok_or(EIO)?;
            let mut frag_job = job.sj_frag.as_mut().and_then(|sj| sj.job.take()).ok_or(EIO)?;
            // Lock order: TA WorkQueue, then 3D WorkQueue.
            let ta = vtx_job.submit_g15_selected(g15_render_job::G15_RENDER_COMMANDS_PER_PIPE)?;
            let frag = frag_job.submit_g15_selected(g15_render_job::G15_RENDER_COMMANDS_PER_PIPE)?;
            let (first, second) = match g15_render_job::G15_RENDER_PUBLISH_ORDER {
                _ if job.g15_serial_job => (ta, frag),
                g15_render_job::G15RenderPublishOrder::FragmentFirst => (frag, ta),
                g15_render_job::G15RenderPublishOrder::TaFirst => (ta, frag),
            };
            let slot_of = |pipe| match pipe {
                channel::PipeType::Vertex => &leases[0],
                _ => &leases[1],
            };
            let dump_ta = job.g15_render_dump_ta;
            let mut payload_snapshot = job.g15_render_payload_snapshot.take();
            let relink = job.g15_relink.take();
            let notifier = job.notifier.clone();
            let dev = job.dev.clone();
            // W8f: the shared render UMA pool's coherency epoch is written
            // here, per command, immediately before its ring write and
            // doorbell, in publication order (3D 1, TA 2 from a zero mirror,
            // as native). Lease construction and dry runs leave it alone; a
            // command that is then not published restores it on abort.
            let mut before_publish = |pipe: channel::PipeType| -> Result {
                // G2 workaround: the TA is complete here (the pair loop waited
                // for its stamp); rewrite long tile lists before 3D sees them.
                // A refusal (an unsupported list, a full arena) or a TA that
                // failed or did not retire publishes the 3D command
                // unchanged: at worst the firmware times out and recovers,
                // as before the relinker. Cancelling the 3D command or
                // emptying the tilemap both leave the next TA on the queue
                // stuck (g2relinkneg2-202907, g2relinkdeg3-204438).
                // G2 discriminator (`g15_tvb_fill`): pattern the TVB blocks
                // before the TA, and do not relink at the 3D publication.
                let tvb_fill = *crate::module_parameters::g15_tvb_fill.value();
                if let (channel::PipeType::Vertex, Some(plan), true) = (pipe, relink.as_ref(), tvb_fill != 0) {
                    let n = plan.fill_blocks(tvb_fill as u8);
                    dev_info!(dev.as_ref(), "G15 tvb fill {:#x}: {:#x} bytes\n", tvb_fill as u8, n);
                }
                if let (channel::PipeType::Fragment, Some(plan), false) = (pipe, relink.as_ref(), tvb_fill != 0) {
                    if gpu::G15_SERIAL_TA_DONE.load(Ordering::Acquire)
                        && !gpu::G15_SERIAL_TA_FAILED.load(Ordering::Acquire)
                    {
                        let pad = *crate::module_parameters::g15_relink_pad.value() as usize;
                        if *crate::module_parameters::g15_relink_clone.value() != 0 {
                            // G2 discriminator: same bytes, fresh memory.
                            let (cloned, skipped) = plan.clone_run();
                            dev_info!(dev.as_ref(), "G15 relink clone: {} lists cloned, {} left alone\n", cloned, skipped);
                        } else if pad != 0 {
                            // G2 discriminator: pad short lists instead.
                            let (padded, skipped) = plan.pad_run(pad.min(16));
                            dev_info!(dev.as_ref(), "G15 relink pad {}: {} lists padded, {} left alone\n", pad, padded, skipped);
                        } else {
                            let st = plan.run();
                            if st.unsupported != 0 || st.arena_full || crate::debug::g15_verbose() {
                                dev_info!(dev.as_ref(), "G15 relink: {:?}\n", st);
                            }
                        }
                    } else {
                        dev_info!(dev.as_ref(), "G15 relink: TA failed or not retired; 3D published unchanged\n");
                    }
                }
                // Exactly once, before the first Fragment UMA epoch/ring write.
                // Failure aborts the selected pair; no payload success record is appended.
                if let Some(snapshot) = payload_snapshot.take() {
                    snapshot.capture(&dev, pipe).inspect_err(|err| {
                        dev_err!(dev.as_ref(), "G15 selected payload snapshot failed: {:?}\n", err);
                    })?;
                }
                let epoch = (&mut *slot_of(pipe).lock())
                    .as_mut()
                    .ok_or(EIO)?
                    .publish_uma_epoch()?;
                if let (Some(epoch), Some(ta_command)) = (epoch, dump_ta) {
                    let name = match pipe {
                        channel::PipeType::Vertex => "publish.uma_epoch_ta",
                        _ => "publish.uma_epoch_frag",
                    };
                    let mut last = (*dev).g15_render_last.lock();
                    if let Err(err) = g15_render::G15RenderDump::append_scalars(
                        &mut *last,
                        ta_command,
                        &[(name, epoch)],
                    ) {
                        dev_err!(dev.as_ref(), "G15 render dump epoch append failed: {:?}\n", err);
                    }
                }
                // G2 relinker: arm the 3D command's notification last, right
                // before its ring write (a failure past this point is a
                // fail-stop anyway).
                if let (channel::PipeType::Fragment, Some(_)) = (pipe, relink.as_ref()) {
                    notifier.threshold.with(|raw, _inner| raw.increase(1));
                }
                Ok(())
            };
            gpu.run_g15_selected_render_pair(
                first,
                second,
                job.g15_serial,
                &reservation,
                &mut before_publish,
                &mut |pipe| {
                    if let Some(l) = (&mut *slot_of(pipe).lock()).as_mut() {
                        l.mark_published();
                    }
                },
            )?;

            // G2 unit-table trace (`g15_fw_sched_probe=18`, no MMIO).
            if *crate::module_parameters::g15_fw_sched_probe.value() == 18 {
                gpu.g15_unit_trace();
            }
            // G2 RGX write A/B (`g15_rgx_set_off`), while the TA runs.
            gpu.g15_rgx_set();
            // G2 (`g15_fw_sched_probe=12|17`, read only): the fragment unit's
            // park vector right after publication.
            if matches!(*crate::module_parameters::g15_fw_sched_probe.value(), 12 | 17) {
                gpu.g15_park_vector();
            }
            core::mem::drop(vtx_job);
            core::mem::drop(frag_job);
            job.did_run = true;
            return Ok(Some(Fence::from_fence(&job.fence)));
        }

        #[ver(G == G15)]
        if job.g15_stock_empty_selected {
            if job.op_guard.is_some()
                || job.notification_count != 1
                || job.sj_vtx.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
                || job.sj_frag.as_ref().and_then(|sj| sj.job.as_ref()).is_some()
            {
                return Err(EIO);
            }

            let reservation = job.g15_submission.clone().ok_or(EIO)?;
            let mut comp_job = job
                .sj_comp
                .as_mut()
                .and_then(|sj| sj.job.take())
                .ok_or(EIO)?;
            let selected = comp_job.submit_g15_selected_stock_empty()?;
            gpu.run_g15_selected_job(selected, &reservation)?;
            core::mem::drop(comp_job);
            job.did_run = true;
            return Ok(Some(Fence::from_fence(&job.fence)));
        }

        if job.op_guard.is_none() {
            job.op_guard = Some(gpu.start_op()?);
        }

        // First submit all the commands for each queue. This can fail.

        let mut frag_job = None;
        let mut frag_sub = None;
        if let Some(sj) = job.sj_frag.as_mut() {
            frag_job = sj.job.take();
            if let Some(wqjob) = frag_job.as_mut() {
                mod_dev_dbg!(job.dev, "QueueJob {}: Submit fragment\n", job.id);
                frag_sub = Some(wqjob.submit()?);
            }
        }

        let mut vtx_job = None;
        let mut vtx_sub = None;
        if let Some(sj) = job.sj_vtx.as_mut() {
            vtx_job = sj.job.take();
            if let Some(wqjob) = vtx_job.as_mut() {
                mod_dev_dbg!(job.dev, "QueueJob {}: Submit vertex\n", job.id);
                vtx_sub = Some(wqjob.submit()?);
            }
        }

        let mut comp_job = None;
        let mut comp_sub = None;
        if let Some(sj) = job.sj_comp.as_mut() {
            comp_job = sj.job.take();
            if let Some(wqjob) = comp_job.as_mut() {
                mod_dev_dbg!(job.dev, "QueueJob {}: Submit compute\n", job.id);
                comp_sub = Some(wqjob.submit()?);
            }
        }

        // Now we fully commit to running the job
        mod_dev_dbg!(job.dev, "QueueJob {}: Run fragment\n", job.id);
        frag_sub.map(|a| gpu.run_job(a)).transpose()?;

        mod_dev_dbg!(job.dev, "QueueJob {}: Run vertex\n", job.id);
        vtx_sub.map(|a| gpu.run_job(a)).transpose()?;

        mod_dev_dbg!(job.dev, "QueueJob {}: Run compute\n", job.id);
        comp_sub.map(|a| gpu.run_job(a)).transpose()?;

        mod_dev_dbg!(job.dev, "QueueJob {}: Drop compute job\n", job.id);
        core::mem::drop(comp_job);
        mod_dev_dbg!(job.dev, "QueueJob {}: Drop vertex job\n", job.id);
        core::mem::drop(vtx_job);
        mod_dev_dbg!(job.dev, "QueueJob {}: Drop fragment job\n", job.id);
        core::mem::drop(frag_job);

        job.did_run = true;

        Ok(Some(Fence::from_fence(&job.fence)))
    }

    fn timed_out(job: &mut sched::Job<Self>) -> sched::Status {
        // FIXME: Handle timeouts properly
        dev_err!(
            job.dev.as_ref(),
            "QueueJob {}: Job timed out on the DRM scheduler, things will probably break (ran: {})\n",
            job.id, job.did_run
        );
        #[ver(G == G15)]
        if *module_parameters::g15_job_timeout_ms.value() != 0 {
            if let Some(gpu) = job.dev.gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
                gpu.g15_watchdog_fail_stop();
            }
        }
        sched::Status::NoDevice
    }

    fn cancel(job: &mut sched::Job<Self>) {
        dev_info!(
            job.dev.as_ref(),
            "QueueJob {}: Job canceled on DRM scheduler teardown\n",
            job.id
        );
    }
}

#[versions(AGX)]
impl Drop for QueueJob::ver {
    fn drop(&mut self) {
        mod_dev_dbg!(self.dev, "QueueJob {}: Dropping\n", self.id);
    }
}

static QUEUE_NAME: &CStr = c_str!("asahi_fence");
static QUEUE_CLASS_KEY: Pin<&LockClassKey> = kernel::static_lock_class!();

#[versions(AGX)]
impl Queue::ver {
    /// Create a new user queue.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        dev: &AsahiDevice,
        vm: mmu::Vm,
        alloc: &mut gpu::KernelAllocators,
        ualloc: Arc<Mutex<alloc::DefaultAllocator>>,
        ualloc_priv: Arc<Mutex<alloc::DefaultAllocator>>,
        _g15_ualloc_range5_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_ualloc_range5_uncached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_ualloc_range5_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_ualloc_range5_cached: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_ualloc_range5_prime_code: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_ualloc_range5_prime_ppl308: Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        _g15_uma_shared_pools: Option<Arc<Mutex<buffer::G15ClientUmaPoolContainerState>>>,
        _owner_pid: u32,
        _g15_shared_bank1: Option<mmu::G15SharedBank1>,
        _g15_mapping_notifier: Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
        _g15_fw_queue_resources: Option<buffer::G15FirmwareCommandQueueResourceLeases>,
        _g15_render_windows: Option<Arc<Mutex<g15_render_job::G15VmRenderWindows>>>,
        event_manager: Arc<event::EventManager>,
        mgr: &buffer::BufferManager::ver,
        id: u64,
        priority: u32,
        usc_exec_base: u64,
    ) -> Result<Queue::ver> {
        #[ver(G == G15)]
        let g15_vm_id = vm.id();
        mod_dev_dbg!(dev, "[Queue {}] Creating queue\n", id);

        // Must be shared, no cache management on this one!
        let mut notifier_list = alloc.shared.new_default::<fw::event::NotifierList>()?;

        let self_ptr = notifier_list.weak_pointer();
        notifier_list.with_mut(|raw, _inner| {
            raw.list_head.next = Some(inner_weak_ptr!(self_ptr, list_head));
        });

        let threshold = alloc.shared.new_default::<fw::event::Threshold>()?;

        let notifier: Arc<GpuObject<fw::event::Notifier::ver>> = Arc::new(
            alloc.private.new_init(
                /*try_*/ init!(fw::event::Notifier::ver { threshold }),
                |inner, _p| {
                    try_init!(fw::event::raw::Notifier::ver {
                        threshold: inner.threshold.gpu_pointer(),
                        generation: AtomicU32::new(id as u32),
                        cur_count: AtomicU32::new(0),
                        unk_10: AtomicU32::new(0x50),
                        state: Default::default()
                    })
                },
            )?,
            GFP_KERNEL,
        )?;

        // Priorities are handled by the AGX scheduler, there is no meaning within a
        // per-queue scheduler. Use a single run queue wth Kernel priority.
        #[allow(unused_mut)]
        let mut timeout_ms: kernel::time::Msecs = 100000;
        #[ver(G == G15)]
        if *module_parameters::g15_job_timeout_ms.value() != 0 {
            timeout_ms = *module_parameters::g15_job_timeout_ms.value();
        }
        let sched = sched::Scheduler::new(
            dev.as_ref().as_ref(),
            1,
            WQ_SIZE,
            0,
            timeout_ms,
            c_str!("asahi_sched"),
        )?;
        let entity = sched::Entity::new(&sched, sched::Priority::Kernel)?;

        let buffer =
            buffer::Buffer::ver::new(&*(*dev).gpu, alloc, ualloc.clone(), ualloc_priv, mgr)?;

        #[ver(G == G15)]
        let g15_lazy_range5_code = _g15_ualloc_range5_code.clone();
        #[ver(G == G15)]
        let g15_lazy_range5_uncached = _g15_ualloc_range5_uncached.clone();
        #[ver(G == G15)]
        let g15_lazy_range5_ppl308 = _g15_ualloc_range5_ppl308.clone();
        #[ver(G == G15)]
        let g15_lazy_range5_cached = _g15_ualloc_range5_cached.clone();
        #[ver(G == G15)]
        let g15_lazy_range5_prime_code = _g15_ualloc_range5_prime_code.clone();
        #[ver(G == G15)]
        let g15_lazy_range5_prime_ppl308 = _g15_ualloc_range5_prime_ppl308.clone();
        #[ver(G == G15)]
        let g15_lazy_shared_bank1 = _g15_shared_bank1.clone();
        #[ver(G == G15)]
        let g15_lazy_mapping_notifier = _g15_mapping_notifier.clone();

        #[ver(G == G15)]
        let g15_fw_queue_resources = _g15_fw_queue_resources.ok_or(EINVAL)?;
        #[ver(G == G15)]
        g15_fw_queue_resources.initialize_j615_stock()?;
        #[ver(G == G15)]
        let g15_scheduler_publication = Arc::new(G15SchedulerPublication::new(), GFP_KERNEL)?;

        #[ver(G == G15)]
        let g15_pm_scene_alloc = _g15_ualloc_range5_uncached
            .as_ref()
            .ok_or(EINVAL)?
            .lock()
            .array_empty_tagged(buffer::G15_J615_PM_SCENE_ALLOC_BYTES, b"PMSC")?;
        #[ver(G == G15)]
        let g15_ta_object_payload = _g15_ualloc_range5_uncached
            .as_ref()
            .ok_or(EINVAL)?
            .lock()
            .array_empty_tagged(buffer::G15_J615_TA_OBJECT_PAYLOAD_BYTES, b"TAOP")?;
        #[ver(G == G15)]
        let mut g15_bank1_alloc = alloc::G15SharedBank1Allocator::new(
            dev,
            _g15_shared_bank1.ok_or(EINVAL)?,
            buffer::PAGE_SIZE,
            mmu::PROT_G15_RANGE7_FW,
            true,
            _g15_mapping_notifier,
        );
        #[ver(G == G15)]
        let g15_pm_page_metrics = g15_bank1_alloc.array_empty_tagged(
            buffer::G15_J615_PM_PAGE_METRICS_BYTES,
            b"PMET",
        )?;
        #[ver(G == G15)]
        let g15_pm_scene_stats = g15_bank1_alloc.array_empty_tagged(
            buffer::G15_PM_PAGE_LIST_STATS_BYTES,
            b"PSTS",
        )?;
        #[ver(G == G15)]
        let mut g15_pm_records = _g15_ualloc_range5_cached
            .as_ref()
            .ok_or(EINVAL)?
            .lock()
            .array_empty_tagged(buffer::G15_J615_PM_RECORD_COUNT, b"PMRC")?;
        #[ver(G == G15)]
        {
            let scene_base: u64 = g15_pm_scene_alloc.gpu_pointer().into();
            let shared_scene =
                scene_base + buffer::g15_j615_pm_shared_scene_slice_offset() as u64;
            let metrics_base: u64 = g15_pm_page_metrics.gpu_pointer().into();
            let scene_stats_fwva: u64 = g15_pm_scene_stats.gpu_offset_pointer(0x40).into();
            for (i, record) in g15_pm_records.as_mut_slice().iter_mut().enumerate() {
                let scene = scene_base + buffer::g15_j615_pm_scene_slice_offset(i as u32) as u64;
                let metrics_slot = metrics_base + (i * 4) as u64;
                *record = buffer::G15PmRecord::new_with_resources(
                    scene,
                    shared_scene,
                    metrics_slot,
                    scene_stats_fwva,
                );
            }
        }

        let mut ret = Queue::ver {
            dev: dev.into(),
            _sched: sched,
            entity,
            vm,
            q_vtx: None,
            q_frag: None,
            q_comp: None,
            fence_ctx: FenceContexts::new(1, QUEUE_NAME, QUEUE_CLASS_KEY)?,
            inner: G15Retainable::new(QueueInner::ver {
                dev: dev.into(),
                ualloc,
                gpu_context: Arc::new(
                    workqueue::GpuContext::new(dev, alloc, buffer.any_ref())?,
                    GFP_KERNEL,
                )?,

                buffer,
                notifier_list: Arc::new(notifier_list, GFP_KERNEL)?,
                notifier,
                usc_exec_base,
                id,
                #[ver(G == G15)]
                g15_transport_priority: priority,
                #[ver(V >= V13_0B4)]
                counter: AtomicU64::new(0),
                #[ver(G == G15)]
                g15_pm_record_index: AtomicU32::new(0),
                #[ver(G == G15)]
                g15_pm_scene_alloc,
                #[ver(G == G15)]
                g15_ta_object_payload,
                #[ver(G == G15)]
                _g15_uma_shared_pools,
                #[ver(G == G15)]
                _g15_range5_code: g15_lazy_range5_code,
                #[ver(G == G15)]
                _g15_range5_uncached: g15_lazy_range5_uncached,
                #[ver(G == G15)]
                _g15_range5_ppl308: g15_lazy_range5_ppl308,
                g15_user_output: None,
                g15_user_status: Arc::new(G15UserStatus::default(), GFP_KERNEL)?,
                g15_last_render_target: None,
                #[ver(G == G15)]
                g15_publish_gate: Arc::pin_init(new_mutex!(false, "g15_publish_gate"), GFP_KERNEL)?,
                g15_profile_cache: Arc::pin_init(new_mutex!(None, "g15_profile_cache"), GFP_KERNEL)?,
                #[ver(G == G15)]
                g15_vm_id,
                #[ver(G == G15)]
                g15_render_windows: _g15_render_windows,
                #[ver(G == G15)]
                g15_render_queue: None,
                #[ver(G == G15)]
                _g15_range5_cached: g15_lazy_range5_cached,
                #[ver(G == G15)]
                _g15_range5_prime_code: g15_lazy_range5_prime_code,
                #[ver(G == G15)]
                _g15_range5_prime_ppl308: g15_lazy_range5_prime_ppl308,
                #[ver(G == G15)]
                _g15_shared_bank1: g15_lazy_shared_bank1,
                #[ver(G == G15)]
                _g15_mapping_notifier: g15_lazy_mapping_notifier,
                #[ver(G == G15)]
                _g15_owner_pid: _owner_pid,
                #[ver(G == G15)]
                _g15_fw_queue_resources: Some(g15_fw_queue_resources),
                #[ver(G == G15)]
                _g15_scheduler_publication: g15_scheduler_publication,
                #[ver(G == G15)]
                g15_pm_records,
                #[ver(G == G15)]
                _g15_pm_page_metrics: g15_pm_page_metrics,
                #[ver(G == G15)]
                _g15_pm_scene_stats: g15_pm_scene_stats,
            }),
            #[ver(G == G15)]
            g15_teardown_slot: None,
        };

        // Rendering structures. G15: none; the first user render installs
        // the native TVB blocks, and that install refuses legacy blocks.
        #[ver(G != G15)]
        {
            let tvb_blocks = *module_parameters::initial_tvb_size.value();

            ret.inner.buffer.ensure_blocks(tvb_blocks)?;
        }

        // TA and 3D channel lifetime slots. They stay empty until
        // `G15RenderChannel::ensure`; like the Compute slot below, each is also
        // the WorkQueue's channel-lifetime anchor and selected transport.
        #[ver(G == G15)]
        let g15_vtx_channel = g15_channel::G15RenderChannel::ver::new_slot()?;
        #[ver(G == G15)]
        let g15_vtx_wq_lifetime =
            Some(g15_vtx_channel.clone() as Arc<dyn workqueue::G15WorkQueueTransport>);
        #[ver(G != G15)]
        let g15_vtx_wq_lifetime = None;

        ret.q_vtx = Some(SubQueue::ver {
            #[ver(G == G15)]
            _g15_compute_channel: None,
            #[ver(G == G15)]
            _g15_render_channel: Some(g15_vtx_channel),
            wq: workqueue::WorkQueue::ver::new(
                dev,
                alloc,
                event_manager.clone(),
                ret.inner.gpu_context.clone(),
                ret.inner.notifier_list.clone(),
                g15_vtx_wq_lifetime,
                channel::PipeType::Vertex,
                id,
                priority,
                WQ_SIZE,
            )?,
        });

        #[ver(G == G15)]
        let g15_frag_channel = g15_channel::G15RenderChannel::ver::new_slot()?;
        #[ver(G == G15)]
        let g15_frag_wq_lifetime =
            Some(g15_frag_channel.clone() as Arc<dyn workqueue::G15WorkQueueTransport>);
        #[ver(G != G15)]
        let g15_frag_wq_lifetime = None;

        ret.q_frag = Some(SubQueue::ver {
            #[ver(G == G15)]
            _g15_compute_channel: None,
            #[ver(G == G15)]
            _g15_render_channel: Some(g15_frag_channel),
            wq: workqueue::WorkQueue::ver::new(
                dev,
                alloc,
                event_manager.clone(),
                ret.inner.gpu_context.clone(),
                ret.inner.notifier_list.clone(),
                g15_frag_wq_lifetime,
                channel::PipeType::Fragment,
                id,
                priority,
                WQ_SIZE,
            )?,
        });

        // Compute structures. Exact 23J220 AGXCLWorkQueue owns its channel;
        // create only an empty lifetime slot here. E155 deliberately provides
        // no setter and makes no call to the unpublished channel assembler.
        #[ver(G == G15)]
        let g15_compute_channel = Arc::pin_init(
            new_mutex!(None, "g15_compute_channel_lifetime"),
            GFP_KERNEL,
        )?;
        #[ver(G == G15)]
        let g15_compute_wq_lifetime = Some(
            g15_compute_channel.clone() as Arc<dyn workqueue::G15WorkQueueTransport>
        );
        #[ver(G != G15)]
        let g15_compute_wq_lifetime = None;

        ret.q_comp = Some(SubQueue::ver {
            #[ver(G == G15)]
            _g15_compute_channel: Some(g15_compute_channel),
            #[ver(G == G15)]
            _g15_render_channel: None,
            wq: workqueue::WorkQueue::ver::new(
                dev,
                alloc,
                event_manager,
                ret.inner.gpu_context.clone(),
                ret.inner.notifier_list.clone(),
                g15_compute_wq_lifetime,
                channel::PipeType::Compute,
                id,
                priority,
                WQ_SIZE,
            )?,
        });

        mod_dev_dbg!(dev, "[Queue {}] Queue created\n", id);
        Ok(ret)
    }

    /// The G15 shape gate of `submit`: one bounded command, no syncs or
    /// barriers, except that Mesa's shape (`g15_mesa_shape`, I05 K6) may
    /// have syncs and barriers of 0. For the one G15 user render, also
    /// prepare it (channels, fixed sections) before the job exists, and
    /// return it with its user pointer. Not inlined: keeps its temporaries
    /// out of the submit frame.
    // G15-only; the other generations compile it without a caller.
    #[allow(dead_code, clippy::type_complexity)]
    #[inline(never)]
    fn g15_submit_gate(
        &self,
        gpu: &gpu::GpuManager::ver,
        syncs: &KVec<file::SyncItem>,
        in_sync_count: usize,
        cmdbuf_raw: &[u8],
    ) -> Result<
        Option<(
            u64,
            crate::render_input::G15UserRender,
            g15_render_job::G15PreparedRender::ver,
        )>,
    > {
        // Keep one bounded Compute command with no barriers, timestamps,
        // attachments or synthetic commands. Permit only the existing empty
        // sync form or one parsed binary output sync, with no input syncs.
        //
        // I05 (K6): Mesa's ordinary compute shape may also wait on input
        // syncs (`add_dependency` in `submit` is generic) and signal several
        // binary or timeline output syncs (`replace_fence` / `add_point` are
        // generic); the ioctl caps both at `G15_MESA_MAX_SYNCS`. Its barriers may be 0 as well as NONE;
        // see the barrier loop in `submit` for why 0 needs no command.
        let mesa_shape = g15_mesa_shape(cmdbuf_raw);
        if !mesa_shape
            && (in_sync_count != 0
                || syncs.len() > 1
                || syncs.iter().any(|sync| {
                    sync.timeline_value != 0
                        || sync.chain_fence.is_some()
                        || sync.fence.is_some()
                }))
        {
            return Err(ENODEV);
        }
        // I09 R8: Mesa's render shape may put SET_FRAGMENT_ATTACHMENTS
        // first. Check its attachments, then parse the render from its own
        // header as for the other shapes.
        let (attachments, render_at) = g15_mesa_render_split(cmdbuf_raw).unwrap_or((0..0, 0));
        if !attachments.is_empty() {
            self.g15_check_attachments(&cmdbuf_raw[attachments.clone()])?;
        }
        let attachments = &cmdbuf_raw[attachments];
        let cmdbuf_raw = &cmdbuf_raw[render_at..];
        let mut shape = Reader::new(cmdbuf_raw);
        let header: uapi::drm_asahi_cmd_header = shape.read()?;
        let barrier_ok =
            |index: u16| index == uapi::DRM_ASAHI_BARRIER_NONE as u16 || (mesa_shape && index == 0);
        if !barrier_ok(header.vdm_barrier) || !barrier_ok(header.cdm_barrier) {
            return Err(ENODEV);
        }
        // I04: exactly one CMD_RENDER whose flags are exactly
        // DRM_ASAHI_RENDER_G15_USER, or (I09 R1) G15_USER | G15_HYBRID, or
        // (I09 R5) G15_USER | G15_HYBRID | G15_USER_RT; (I09 R3) either
        // HYBRID shape may add G15_USER_REGS.
        // Every other render shape stays ENODEV.
        if header.cmd_type as u32 == uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER {
            let hdr = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
            if cmdbuf_raw.len() != hdr + header.size as usize {
                return Err(ENODEV);
            }
            // I09 R8b: a plain render (only in Mesa's shape, with attachments)
            // runs on a copy of the bridge bundle, its first attachment the
            // render target.
            if !attachments.is_empty() {
                let flags = cmdbuf_raw.get(hdr..hdr + 4).ok_or(EINVAL)?;
                let flags = u32::from_le_bytes(flags.try_into().map_err(|_| EINVAL)?);
                if g15_plain_render(flags) {
                    let mut user = self.g15_bridge_render(cmdbuf_raw, attachments)?;
                    user.set_long_lists(flags & uapi::DRM_ASAHI_RENDER_G15_LONG_LISTS != 0);
                    let prepared = self.g15_prepare_user_render(gpu, &user)?;
                    return Ok(Some((0, user, prepared)));
                }
            }
            let cmd = crate::render_input::command_input(&cmdbuf_raw[hdr..])
                .map_err(|_| ENODEV)?;
            // I09 R1: the HYBRID flag (VDM stream in a user BO) only with
            // `g15_render_user_vdm`; I09 R5: a user render target only with
            // `g15_render_user_rt` as well.
            if cmd.user_vdm.is_some() && *module_parameters::g15_render_user_vdm.value() == 0 {
                return Err(ENODEV);
            }
            if cmd.user_rt.is_some() && *module_parameters::g15_render_user_rt.value() == 0 {
                return Err(ENODEV);
            }
            // I09 R3: register values from the command only with
            // `g15_render_user_regs` as well.
            if cmd.user_regs.is_some() && *module_parameters::g15_render_user_regs.value() == 0 {
                return Err(ENODEV);
            }
            let pointer = cmd.pointer;
            let user = crate::render_input::G15UserRender::read_with(
                pointer,
                cmd.user_vdm,
                cmd.user_rt,
                cmd.user_regs,
            )?;
            // The TA/3D channels are assembled before the job exists,
            // as the Compute channel is.
            let prepared = self.g15_prepare_user_render(gpu, &user)?;
            return Ok(Some((pointer, user, prepared)));
        } else if header.cmd_type as u32 != uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE
            || header.size as usize != core::mem::size_of::<uapi::drm_asahi_cmd_compute>()
        {
            return Err(ENODEV);
        }
        Ok(None)
    }

    /// `entity.new_job(1, job())`. Not inlined: the QueueJob (~800 bytes)
    /// is built in this frame, not in the submit frame that stays live while
    /// the submit builds the commands.
    #[inline(never)]
    fn new_queue_job<'a>(
        entity: &'a mut sched::Entity<QueueJob::ver>,
        job: impl FnOnce() -> QueueJob::ver,
    ) -> Result<sched::PendingJob<'a, QueueJob::ver>> {
        entity.new_job(1, job())
    }

    /// I05 (K1, K3): the bounds of an ordinary CDM stream, and its mapping:
    /// `[base, end + 4)`, terminator included, must lie in VAs this VM bound
    /// with VM_BIND READ. This turns an unbound stream into EINVAL before
    /// publication instead of a GPU fault (R17). It does not check the
    /// addresses the stream and its shaders use, and a racing VM_BIND unbind
    /// can still remove the stream after the check. Not inlined.
    // G15-only; the other generations compile it without a caller.
    #[allow(dead_code)]
    #[inline(never)]
    fn g15_check_ordinary_stream(&self, compute: &uapi::drm_asahi_cmd_compute) -> Result {
        #[ver(G != G15)]
        {
            let _ = compute;
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let (base, end) = (compute.cdm_ctrl_stream_base, compute.cdm_ctrl_stream_end);
            if end <= base || (base | end) & 3 != 0 || end - base > G15_ORDINARY_MAX_CDM {
                return Err(EINVAL);
            }
            let range = base..end.checked_add(4).ok_or(EINVAL)?;
            // VM_BIND keeps user mappings out of the kernel range; the render
            // windows are kernel mappings in the user range with the same
            // PTE classes, so exclude both before looking at the PTEs.
            let windows = self.inner.g15_render_windows.as_ref().ok_or(EINVAL)?;
            let outside = windows.lock().outside_kernel_vas(&range);
            if !outside || !self.vm.user_range_readable(range.clone())? {
                dev_err!(
                    self.dev.as_ref(),
                    "G15 I05: CDM stream {:#x}..{:#x} is not in a VM_BIND READ mapping\n",
                    range.start,
                    range.end
                );
                return Err(EINVAL);
            }
            Ok(())
        }
    }

    /// I09 R8: a Mesa render's SET_FRAGMENT_ATTACHMENTS payload. G15 has no
    /// attachment microsequence, so the kernel only checks each attachment:
    /// nonzero size, pad and flags 0, and `[pointer, pointer + size)` in VAs
    /// this VM bound with VM_BIND READ|WRITE, outside the kernel windows. A
    /// racing VM_BIND unbind can still remove it after the check (G15 soft
    /// faults drop the writes). Not inlined.
    // G15-only; the other generations compile it without a caller.
    #[allow(dead_code)]
    #[inline(never)]
    fn g15_check_attachments(&self, raw: &[u8]) -> Result {
        #[ver(G != G15)]
        {
            let _ = raw;
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let windows = self.inner.g15_render_windows.as_ref().ok_or(EINVAL)?;
            let mut attachments = Reader::new(raw);
            while !attachments.is_empty() {
                let a: uapi::drm_asahi_attachment = attachments.read()?;
                if a.size == 0 || a.pad != 0 || a.flags != 0 {
                    return Err(EINVAL);
                }
                let range = a.pointer..a.pointer.checked_add(a.size).ok_or(EINVAL)?;
                let outside = windows.lock().outside_kernel_vas(&range);
                if !outside || !self.vm.user_range_writable(range.clone())? {
                    dev_err!(
                        self.dev.as_ref(),
                        "G15 I09 R8: attachment {:#x}..{:#x} is not in a VM_BIND READ|WRITE mapping\n",
                        range.start,
                        range.end
                    );
                    return Err(EINVAL);
                }
            }
            Ok(())
        }
    }

    /// I09 R8b: the render input for a plain render (`cmd`: its header and
    /// command) on the installed bridge bundle, with `attachments[0]` as the
    /// render target. ENODEV unless every R8b module parameter is set and a
    /// bundle is installed. Not inlined.
    // G15-only; the other generations compile it without a caller.
    #[allow(dead_code)]
    #[inline(never)]
    fn g15_bridge_render(
        &self,
        cmd: &[u8],
        attachments: &[u8],
    ) -> Result<crate::render_input::G15UserRender> {
        if *module_parameters::g15_render_user_vdm.value() == 0
            || *module_parameters::g15_render_user_rt.value() == 0
            || *module_parameters::g15_render_user_regs.value() == 0
        {
            return Err(ENODEV);
        }
        let hdr = core::mem::size_of::<uapi::drm_asahi_cmd_header>();
        let (vdm, regs) = crate::render_input::plain_command(cmd.get(hdr..).ok_or(EINVAL)?)?;
        if regs.depth_base != 0 {
            Self::g15_check_depth(&regs, attachments)?;
        }
        if regs.stencil_base != 0 {
            Self::g15_check_stencil(&regs, attachments)?;
        }
        let rt: uapi::drm_asahi_attachment = Reader::new(attachments).read()?;
        let target = crate::render_input::G15UserTarget {
            base: rt.pointer,
            size: rt.size,
        };
        let bridge = {
            let mut installed = self.dev.g15_render_bridge.lock();
            match installed.clone() {
                Some(b) => b,
                // R9: no bundle installed, so build the kernel's own once.
                None if *module_parameters::g15_render_builtin.value() != 0 => {
                    let profile = crate::g15_builtin_profile::g15_builtin_kprofile()?;
                    let b = Arc::new(crate::render_input::G15UserRender::builtin(profile)?, GFP_KERNEL)?;
                    dev_info!(self.dev.as_ref(), "G15 R9: built-in render profile and sections in use\n");
                    *installed = Some(b.clone());
                    b
                }
                None => return Err(ENODEV),
            }
        };
        bridge.instantiate(vdm, target, regs)
    }

    /// Bridge depth: the D32F image at `depth.base` (GPU tiling, one 16 KiB
    /// page per tile), counted in whole pages, must lie inside one of the
    /// command's attachments, which `g15_check_attachments` checked against
    /// the VM. A target under one page per side is allowed (plan row 5):
    /// Mesa pads its buffer to hold whole pages, so the store stays inside it
    /// whatever layout the depth unit uses for that size. Multisampled depth
    /// (run R) keeps a pixel's samples together, so a page holds fewer
    /// pixels ([`g15_zs_page_px`]); 256x256 D32F at 4x is 1 MiB, as natively.
    // G15-only; the other generations compile it without a caller.
    #[allow(dead_code)]
    fn g15_check_depth(regs: &crate::render_input::G15UserRegFields, attachments: &[u8]) -> Result {
        // ZLS control Z format (bits 25-26): 0 = 32F, 2 = 16; others are
        // ENODEV.
        let bytes_px = match (regs.zls_ctrl >> 25) & 3 {
            0 => 4,
            2 => 2,
            _ => return Err(ENODEV),
        };
        Self::g15_check_zs(regs, regs.depth_base, bytes_px, attachments)
    }

    /// Bridge stencil: the S8 image at `stencil.base`, as for depth (128x128
    /// pixels per page at one sample).
    #[allow(dead_code)]
    fn g15_check_stencil(regs: &crate::render_input::G15UserRegFields, attachments: &[u8]) -> Result {
        Self::g15_check_zs(regs, regs.stencil_base, 1, attachments)
    }

    /// The image at `base` of `bytes_px` bytes per sample, counted in whole
    /// pages, lies inside one of the command's attachments.
    #[allow(dead_code)]
    fn g15_check_zs(
        regs: &crate::render_input::G15UserRegFields,
        base: u64,
        bytes_px: u32,
        attachments: &[u8],
    ) -> Result {
        let (w, h) = (u64::from(regs.width_px), u64::from(regs.height_px));
        if w == 0 || h == 0 {
            return Err(EINVAL);
        }
        let px_bytes = bytes_px * u32::from(regs.samples.max(1));
        let (page_w, page_h) = g15_zs_page_px(px_bytes).ok_or(ENODEV)?;
        // Level 0 as ail lays it out: whole 16 KiB tiles when the image
        // covers at least one tile in both directions, otherwise the
        // power-of-two miptree (w and h rounded up to powers of two, smaller
        // square tiles), which can be far smaller than whole pages.
        let bytes = if w >= page_w && h >= page_h {
            w.div_ceil(page_w) * h.div_ceil(page_h) * 0x4000
        } else {
            w.next_power_of_two() * h.next_power_of_two() * u64::from(px_bytes)
        };
        let end = base.checked_add(bytes).ok_or(EINVAL)?;
        let mut list = Reader::new(attachments);
        while !list.is_empty() {
            let a: uapi::drm_asahi_attachment = list.read()?;
            if a.pointer <= base && a.pointer.checked_add(a.size).is_some_and(|e| end <= e) {
                return Ok(());
            }
        }
        Err(EINVAL)
    }

    /// E190 exact command-queue teardown primitive. This remains zero-caller:
    /// a later lifecycle state must prove the selected scheduler resource was
    /// firmware-published before Queue Drop is allowed to invoke it.
    #[allow(dead_code)]
    fn g15_release_selected_scheduler_resource(
        &self,
        gpu: &gpu::GpuManager::ver,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = gpu;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let resources = self.inner._g15_fw_queue_resources.as_ref().ok_or(EIO)?;
            let info = resources.scheduler_release_info()?;
            gpu.g15_release_resource_fwva_now(
                info.fwva,
                info.ctx_27,
                info.ctx_0,
                info.ctx_1,
                info.ctx_4,
            )
        }
    }

    /// E156 definition-only lazy first-CL transaction. Exact 23J220 constructs
    /// the WorkQueue/channel pair privately and publishes the new CL WorkQueue
    /// in the command-queue array only after channel init/priority succeeds.
    /// Linux already owns the inherited Compute WorkQueue, so serialize on its
    /// E155 child slot, construct the complete channel into a local RAII value,
    /// and publish `Some` only after every constructor step succeeds.
    #[allow(dead_code)]
    fn g15_ensure_unpublished_nonforeground_compute_channel(
        &self,
        gpu: &gpu::GpuManager::ver,
    ) -> Result<u64> {
        #[ver(G != G15)]
        {
            let _ = gpu;
            return Err(EINVAL);
        }

        #[ver(G == G15)]
        {
            let subqueue = self.q_comp.as_ref().ok_or(EINVAL)?;
            let slot = subqueue._g15_compute_channel.as_ref().ok_or(EINVAL)?;
            let mut channel = slot.lock();
            if let Some(channel) = channel.as_ref() {
                return Ok(channel.pool_id());
            }

            // Keep the slot lock across construction. This prevents duplicate
            // pool/resource/channel acquisition if a later activation boundary
            // permits concurrent first-use attempts. No existing lock path can
            // reach this private slot in reverse; E156 adds no caller.
            let new_channel = self
                .inner
                .g15_assemble_unpublished_nonforeground_compute_channel(gpu)?;
            let pool_id = new_channel.pool_id();
            *channel = Some(new_channel);
            Ok(pool_id)
        }
    }
}

const SQ_RENDER: usize = 0;
const SQ_COMPUTE: usize = 1;
const SQ_COUNT: usize = 2;

// SAFETY: All bit patterns are valid by construction.
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_header {}
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_render {}
unsafe impl AnyBitPattern for uapi::drm_asahi_cmd_compute {}
unsafe impl AnyBitPattern for uapi::drm_asahi_attachment {}

fn build_attachments(reader: &mut Reader<'_>, size: usize) -> Result<microseq::Attachments> {
    const STRIDE: usize = core::mem::size_of::<uapi::drm_asahi_attachment>();
    let count = size / STRIDE;

    if count > microseq::MAX_ATTACHMENTS {
        return Err(EINVAL);
    }

    let mut attachments: microseq::Attachments = Default::default();
    attachments.count = count as u32;

    for i in 0..count {
        let att: uapi::drm_asahi_attachment = reader.read()?;

        if att.flags != 0 || att.pad != 0 {
            return Err(EINVAL);
        }

        // Some kind of power-of-2 exponent related to attachment size, in
        // bounds [1, 6]? We don't know what this is exactly yet.
        let unk_e = 1;

        let cache_lines = (att.size + 127) >> 7;
        attachments.list[i as usize] = microseq::Attachment {
            address: U64(att.pointer),
            size: cache_lines.try_into()?,
            unk_c: 0x17,
            unk_e: unk_e as u16,
        };
    }

    Ok(attachments)
}

#[versions(AGX)]
impl Queue for Queue::ver {
    fn g15_readback(&self, out: &mut [u8]) -> Result<G15Readback> {
        let status = &self.inner.g15_user_status;
        if status.busy.load(Ordering::Acquire) != 0 {
            return Err(EBUSY);
        }
        let seq = status.seq.load(Ordering::Acquire);
        if seq == 0 {
            return Err(ENODATA);
        }
        if out.len() > status.output_size.load(Ordering::Acquire) as usize {
            return Err(EINVAL);
        }
        if let Some(rt) = self.inner.g15_last_render_target.as_ref() {
            // I04: both pipes retired (busy is clear), so the target is stable.
            rt.read(out)?;
        } else {
            let src = self.inner.g15_user_output.as_ref().ok_or(ENODATA)?;
            out.copy_from_slice(&src.as_slice()[..out.len()]);
        }
        Ok(G15Readback {
            seq,
            gpu_start: status.gpu_start.load(Ordering::Acquire),
            gpu_end: status.gpu_end.load(Ordering::Acquire),
            status: status.status.load(Ordering::Acquire),
        })
    }

    fn submit(
        &mut self,
        id: u64,
        mut syncs: KVec<file::SyncItem>,
        in_sync_count: usize,
        cmdbuf_raw: &[u8],
        objects: Pin<&xarray::XArray<KBox<file::Object>>>,
    ) -> Result {
        #[ver(G == G15)]
        if *module_parameters::g15_job_timing.value() != 0 {
            g15_render_job::G15_T_SUBMIT_IN.store(g15_render_job::g15_now_ns(), Ordering::Relaxed);
        }
        let gpu = match (*self.dev)
            .gpu
            .clone()
            .arc_as_any()
            .downcast::<gpu::GpuManager::ver>()
        {
            Ok(gpu) => gpu,
            Err(_) => {
                dev_crit!(self.dev.as_ref(), "GpuManager mismatched with JobImpl!\n");
                return Err(EIO);
            }
        };

        mod_dev_dbg!(self.dev, "[Submission {}] Submit job\n", id);

        if gpu.is_crashed() {
            dev_err!(
                self.dev.as_ref(),
                "[Submission {}] GPU is crashed, cannot submit\n",
                id
            );
            return Err(ENODEV);
        }

        // I04 W8h: closes the render stage sequence after every local below,
        // the job included, has dropped.
        #[ver(G == G15)]
        let _g15_stage_scope = crate::debug::G15StageScope;
        #[ver(G == G15)]
        let mut g15_render_pointer: Option<u64> = None;
        #[ver(G == G15)]
        let mut g15_render: Option<(
            crate::render_input::G15UserRender,
            g15_render_job::G15PreparedRender::ver,
        )> = None;
        #[ver(G == G15)]
        if let Some((pointer, user, prepared)) =
            self.g15_submit_gate(&gpu, &syncs, in_sync_count, cmdbuf_raw)?
        {
            g15_render_pointer = Some(pointer);
            g15_render = Some((user, prepared));
        }

        #[ver(G == G15)]
        if g15_render_pointer.is_none() {
            let mut shape = Reader::new(cmdbuf_raw);
            let header: uapi::drm_asahi_cmd_header = shape.read()?;
            let compute: uapi::drm_asahi_cmd_compute =
                shape.read_up_to(header.size as usize)?;
            let user_launch = compute.flags == uapi::DRM_ASAHI_COMPUTE_G15_USER_LAUNCH;
            // I05: flags 0 with a CDM base is the ordinary mode, only with
            // `g15_ordinary_compute`. Its stream end is checked below.
            let ordinary = g15_is_ordinary(&compute);
            if ordinary && *module_parameters::g15_ordinary_compute.value() == 0 {
                return Err(ENODEV);
            }
            if !shape.is_empty()
                || (compute.flags != 0 && !user_launch)
                || compute.sampler_count != 0
                || (user_launch && compute.cdm_ctrl_stream_base == 0)
                || (!ordinary && compute.cdm_ctrl_stream_end != 0)
                || compute.sampler_heap != 0
                || compute.helper.binary != 0
                || compute.helper.cfg != 0
                || compute.helper.data != 0
                || compute.ts.start.handle != 0
                || compute.ts.start.offset != 0
                || compute.ts.end.handle != 0
                || compute.ts.end.offset != 0
            {
                return Err(ENODEV);
            }
            if ordinary {
                self.g15_check_ordinary_stream(&compute)?;
            }

            // Match the proven E169/E181 ownership order: construct the lazy
            // CL channel before publishing this VM context.
            //
            // I04 W8j control: with `g15_compute_stop_stage` the shared
            // constructor checkpoints count and can stop here too; a stop
            // unwinds the partly built channel (q22 unmap, drain, PTE removal,
            // TLBI) inside this call. `_g15_stage_scope` above closes the
            // sequence after the ioctl locals drop.
            let compute_staged = crate::debug::g15_compute_stage_begin();
            let pool_id = self.g15_ensure_unpublished_nonforeground_compute_channel(&gpu)?;
            if compute_staged {
                crate::debug::g15_stage(format_args!(
                    "compute: channel ensured (pool {}); compute sequence ends",
                    pool_id
                ))?;
                crate::debug::g15_stage_end();
            }
        }

        // G15 takes no early op guard, not even for a Mesa-shaped submit with
        // input syncs (I05 K6). Elsewhere it only raises the legacy pending
        // count while the job waits on its syncs, so firmware wakes early;
        // `run` raises it again anyway. On G15, `start_op` is ENODEV and the
        // selected `run` paths fail an op guard with EIO. Their count is the
        // q4 +0x074 one, raised by `g15_begin_submission` in `run`, after the
        // scheduler has resolved every dependency, and that raise must see
        // 0 (one job per publication). An early raise would break it.
        #[ver(G == G15)]
        let op_guard = None;
        #[ver(G != G15)]
        let op_guard = if in_sync_count > 0 {
            Some(gpu.start_op()?)
        } else {
            None
        };

        let mut events: [KVec<Option<workqueue::QueueEventInfo::ver>>; SQ_COUNT] =
            Default::default();

        events[SQ_RENDER].push(
            self.q_frag.as_ref().and_then(|a| a.wq.event_info()),
            GFP_KERNEL,
        )?;
        events[SQ_COMPUTE].push(
            self.q_comp.as_ref().and_then(|a| a.wq.event_info()),
            GFP_KERNEL,
        )?;

        let vm_bind = gpu.bind_vm(&self.vm)?;
        let vm_slot = vm_bind.slot();

        mod_dev_dbg!(self.dev, "[Submission {}] Creating job\n", id);

        // FIXME: I think this can violate the fence seqno ordering contract.
        // If we have e.g. a render submission with no barriers and then a compute submission
        // with no barriers, it's possible for the compute submission to complete first, and
        // therefore its fence. Maybe we should have separate fence contexts for render
        // and compute, and then do a ? (Vert+frag should be fine since there is no vert
        // without frag, and frag always serializes.)
        let fence: UserFence<JobFence::ver> = self
            .fence_ctx
            .new_fence::<JobFence::ver>(
                0,
                JobFence::ver {
                    id,
                    pending: Default::default(),
                },
            )?
            .into();

        let mut cmdbuf = Reader::new(cmdbuf_raw);

        // First, parse the headers to determine the number of compute/render
        // commands. This will be used to determine when to flush stamps.
        //
        // We also use it to determine how many notifications the job will
        // generate. We could calculate that in the second pass since we don't
        // need until much later, but it's convenient to gather everything at
        // the same time.
        let mut nr_commands = 0;
        let mut last_compute = 0;
        let mut last_render = 0;
        let mut nr_render = 0;
        let mut nr_compute = 0;

        while !cmdbuf.is_empty() {
            let header: uapi::drm_asahi_cmd_header = cmdbuf.read()?;
            cmdbuf.skip(header.size as usize);
            nr_commands += 1;

            match header.cmd_type as u32 {
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER => {
                    last_render = nr_commands;
                    nr_render += 1;
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE => {
                    last_compute = nr_commands;
                    nr_compute += 1;
                }
                _ => {}
            }
        }

        // I09 R8: Mesa's render shape adds one SET_FRAGMENT_ATTACHMENTS
        // command, which the gate has already checked.
        #[ver(G == G15)]
        let g15_attachments =
            g15_mesa_render_split(cmdbuf_raw).is_some_and(|(a, _)| !a.is_empty());
        #[ver(G == G15)]
        if nr_commands != 1 + usize::from(g15_attachments)
            || (nr_compute, nr_render)
                != (if g15_render_pointer.is_some() { (0, 1) } else { (1, 0) })
        {
            return Err(ENODEV);
        }

        let (q_vtx, q_frag, q_comp) = (&mut self.q_vtx, &mut self.q_frag, &mut self.q_comp);
        let mut job = Self::new_queue_job(&mut self.entity, || {
            QueueJob::ver {
                dev: self.dev.clone(),
                vm_bind,
                op_guard,
                #[ver(G == G15)]
                _g15_compute_channel: q_comp
                    .as_ref()
                    .and_then(|subqueue| subqueue._g15_compute_channel.clone()),
                #[ver(G == G15)]
                _g15_stock_empty_assets: None,
                #[ver(G == G15)]
                g15_stock_empty_selected: g15_render_pointer.is_none(),
                #[ver(G == G15)]
                g15_selected_prepare_failed: false,
                #[ver(G == G15)]
                g15_render_selected: g15_render_pointer.is_some(),
                #[ver(G == G15)]
                g15_render_leases: None,
                #[ver(G == G15)]
                g15_render_dump_ta: None,
                #[ver(G == G15)]
                g15_render_payload_snapshot: None,
                #[ver(G == G15)]
                g15_relink: None,
                g15_serial_job: false,
                g15_relink_job: false,
                g15_serial: None,
                #[ver(G == G15)]
                g15_publish_gate: Some(self.inner.g15_publish_gate.clone()),
                g15_user_status: None,
                g15_job_slot: None,
                #[ver(G == G15)]
                g15_ordinary: false,
                g15_submission: None,
                sj_vtx: q_vtx.as_mut().map(|a| a.new_job(Fence::from_fence(&fence))),
                sj_frag: q_frag.as_mut().map(|a| a.new_job(Fence::from_fence(&fence))),
                sj_comp: q_comp.as_mut().map(|a| a.new_job(Fence::from_fence(&fence))),
                fence,
                notifier: self.inner.notifier.clone(),

                // Each render command generates 2 notifications: 1 for the
                // vertex part, 1 for the fragment part. Each compute command
                // generates 1 notification. Sum up to calculate the total
                // notification count for the job.
                notification_count: (2 * nr_render) + nr_compute,

                did_run: false,
                id,
            }
        })?;

        mod_dev_dbg!(
            self.dev,
            "[Submission {}] Adding {} in_syncs\n",
            id,
            in_sync_count
        );
        for sync in syncs.drain(0..in_sync_count) {
            if let Some(fence) = sync.fence {
                job.add_dependency(fence)?;
            }
        }

        // Validate the number of hardware commands, ignoring software commands
        let nr_hw_commands = nr_render + nr_compute;
        if nr_hw_commands == 0 || nr_hw_commands > MAX_COMMANDS_PER_SUBMISSION {
            cls_pr_debug!(
                Errors,
                "submit: Command count {} out of valid range [1, {}]\n",
                nr_hw_commands,
                MAX_COMMANDS_PER_SUBMISSION - 1
            );
            return Err(EINVAL);
        }

        cmdbuf.rewind();

        let mut command_index = 0;
        // G15: the gate admits exactly one Render or Compute command; the
        // only attachment command it admits (I09 R8) is skipped below, so
        // the sets would stay empty.
        // Leaving them out keeps the submit frame small.
        #[ver(G != G15)]
        let mut vertex_attachments: microseq::Attachments = Default::default();
        #[ver(G != G15)]
        let mut fragment_attachments: microseq::Attachments = Default::default();
        #[ver(G != G15)]
        let mut compute_attachments: microseq::Attachments = Default::default();

        // Parse the full command buffer submitting as we go
        while !cmdbuf.is_empty() {
            let header: uapi::drm_asahi_cmd_header = cmdbuf.read()?;
            let header_size = header.size as usize;

            // Pre-increment command index to match last_compute/last_render
            command_index += 1;

            for (queue_idx, index) in [header.vdm_barrier, header.cdm_barrier].iter().enumerate() {
                if *index == uapi::DRM_ASAHI_BARRIER_NONE as u16 {
                    continue;
                }
                // I05 (K6): the G15 gate admits only NONE, or 0 for Mesa's
                // ordinary compute shape and (I09 R8) its render shape. Index 0 waits on earlier submits to
                // this subqueue. On G15 those have all retired by the time
                // the command below is built: it is built only after taking
                // the device-wide `G15JobSlot` (K7: waiting for it), and every
                // G15 job keeps that slot from submit until the end of its
                // completion callback, so no earlier job can still be queued
                // or running. The G15 `Barrier` (with `wait_stamp_2`) is
                // untested, so build none.
                #[ver(G == G15)]
                if *index == 0 {
                    continue;
                }
                if let Some(event) = events[queue_idx].get(*index as usize).ok_or_else(|| {
                    cls_pr_debug!(Errors, "Invalid barrier #{}: {}\n", queue_idx, index);
                    EINVAL
                })? {
                    let mut alloc = gpu.alloc();
                    let queue_job = match header.cmd_type as u32 {
                        uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER => job.get_vtx()?,
                        uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE => job.get_comp()?,
                        _ => return Err(EINVAL),
                    };
                    mod_dev_dbg!(self.dev, "[Submission {}] Create Explicit Barrier\n", id);
                    let barrier = alloc.private.new_init(
                        pin_init::zeroed::<fw::workqueue::Barrier::ver>(),
                        |_inner, _p| {
                            let queue_job = &queue_job;
                            try_init!(fw::workqueue::raw::Barrier::ver {
                                tag: fw::workqueue::CommandType::Barrier,
                                wait_stamp: event.fw_stamp_pointer,
                                #[ver(G == G15)]
                                wait_stamp_2: event.fw_stamp_pointer,
                                wait_value: event.value,
                                wait_slot: event.slot,
                                stamp_self: queue_job.event_info().value.next(),
                                uuid: 0xffffbbbb,
                                external_barrier: 0,
                                internal_barrier_type: 1,
                                padding: Default::default(),
                            })
                        },
                    )?;
                    mod_dev_dbg!(self.dev, "[Submission {}] Add Explicit Barrier\n", id);
                    queue_job.add(barrier, vm_slot)?;
                } else {
                    assert!(*index == 0);
                }
            }

            match header.cmd_type as u32 {
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_RENDER => {
                    let render: uapi::drm_asahi_cmd_render = cmdbuf.read_up_to(header_size)?;

                    #[ver(G == G15)]
                    {
                        let _ = &render;
                        let _ = (last_render, command_index);
                        // I09 R1: a HYBRID command is longer than
                        // drm_asahi_cmd_render; step over its input pointer
                        // (and, I09 R5, its user render target).
                        cmdbuf.skip(
                            header_size
                                .saturating_sub(core::mem::size_of::<uapi::drm_asahi_cmd_render>()),
                        );
                        let (user, prepared) = g15_render.take().ok_or(ENODEV)?;
                        self.inner
                            .g15_submit_user_render(&self.vm, &mut job, &gpu, &user, prepared, id)
                            .inspect_err(|e| {
                                crate::debug::g15_trace(format_args!(
                                    "caller: submit returned {:?}; job/fence teardown follows",
                                    e
                                ))
                            })?;
                    }
                    #[ver(G != G15)]
                    self.inner.submit_render(
                        &mut job,
                        &render,
                        &vertex_attachments,
                        &fragment_attachments,
                        objects,
                        id,
                        command_index == last_render,
                    )?;
                    events[SQ_RENDER].push(
                        Some(
                            job.sj_frag
                                .as_ref()
                                .expect("No frag queue?")
                                .job
                                .as_ref()
                                .expect("No frag job?")
                                .event_info(),
                        ),
                        GFP_KERNEL,
                    )?;
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_CMD_COMPUTE => {
                    let compute: uapi::drm_asahi_cmd_compute = cmdbuf.read_up_to(header_size)?;

                    #[ver(G == G15)]
                    self.inner.g15_submit_compute(&mut job, &compute, objects, id)?;
                    #[ver(G != G15)]
                    self.inner.submit_compute(
                        &mut job,
                        &compute,
                        &compute_attachments,
                        objects,
                        id,
                        command_index == last_compute,
                    )?;
                    events[SQ_COMPUTE].push(
                        Some(
                            job.sj_comp
                                .as_ref()
                                .expect("No comp queue?")
                                .job
                                .as_ref()
                                .expect("No comp job?")
                                .event_info(),
                        ),
                        GFP_KERNEL,
                    )?;
                }
                // Unreachable on G15 (see the attachment sets above).
                uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_VERTEX_ATTACHMENTS => {
                    #[ver(G != G15)]
                    {
                        vertex_attachments = build_attachments(&mut cmdbuf, header_size)?;
                    }
                    #[ver(G == G15)]
                    return Err(EINVAL);
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS => {
                    #[ver(G != G15)]
                    {
                        fragment_attachments = build_attachments(&mut cmdbuf, header_size)?;
                    }
                    // I09 R8: checked by the gate; no microsequence on G15.
                    #[ver(G == G15)]
                    {
                        if !g15_attachments {
                            return Err(EINVAL);
                        }
                        cmdbuf.skip(header_size);
                    }
                }
                uapi::drm_asahi_cmd_type_DRM_ASAHI_SET_COMPUTE_ATTACHMENTS => {
                    #[ver(G != G15)]
                    {
                        compute_attachments = build_attachments(&mut cmdbuf, header_size)?;
                    }
                    #[ver(G == G15)]
                    return Err(EINVAL);
                }
                _ => {
                    cls_pr_debug!(Errors, "Unknown command type {}\n", header.cmd_type);
                    return Err(EINVAL);
                }
            }
        }

        mod_dev_dbg!(
            self.dev,
            "Queue {}: Committing job {}\n",
            self.inner.id,
            job.id
        );
        job.commit()?;

        #[ver(G == G15)]
        {
            // R37 isolates the missing publication barrier hypothesis: all
            // command/resource mappings exist at this point, while job.push()
            // has not yet made the RunCmdQueue producer visible.
            let notifier = self.inner._g15_mapping_notifier.as_ref().ok_or(EIO)?;
            notifier.lock().drain_before_submit()?;
        }

        mod_dev_dbg!(self.dev, "Queue {}: Arming job {}\n", self.inner.id, job.id);
        let mut job = job.arm();
        let out_fence = job.fences().finished();
        mod_dev_dbg!(
            self.dev,
            "Queue {}: Pushing job {}\n",
            self.inner.id,
            job.id
        );
        job.push();

        mod_dev_dbg!(
            self.dev,
            "Queue {}: Adding {} out_syncs\n",
            self.inner.id,
            syncs.len()
        );
        for mut sync in syncs {
            if let Some(chain) = sync.chain_fence.take() {
                sync.syncobj
                    .add_point(chain, &out_fence, sync.timeline_value);
            } else {
                sync.syncobj.replace_fence(Some(&out_fence));
            }
        }

        Ok(())
    }
}

#[versions(AGX)]
impl Drop for Queue::ver {
    fn drop(&mut self) {
        mod_dev_dbg!(self.dev, "[Queue {}] Dropping queue\n", self.inner.id);

        // Wait for any publication in flight, then refuse new ones: releasing
        // the queue's firmware resources mid-pair would strand the pair.
        #[ver(G == G15)]
        {
            *self.inner.g15_publish_gate.lock() = true;
        }

        #[ver(G == G15)]
        {
            // A client killed mid-render closes its queue while a render
            // (its own or another client's) is on the GPU; a firmware
            // teardown command under a running job hangs it until the
            // watchdog. Hold the job slot across the release and the drop of
            // the queue's firmware-visible objects (see `claim_for_teardown`).
            let max_ms = G15_TEARDOWN_WAIT_MAX_MS;
            let dev = self.dev.clone();
            self.g15_teardown_slot =
                G15JobGate::claim_for_teardown(&self.dev.g15_job_gate, max_ms, &|| dev.gpu.is_crashed(), 0);
            // No slot (timeout, or a fail-stopped GPU that may still run an
            // uncancelable job): send no firmware command and retain every
            // firmware-visible resource.
            if self.g15_teardown_slot.is_none() {
                dev_warn!(
                    self.dev.as_ref(),
                    "G15 queue {} teardown: no job slot (timeout or fail-stop after up to {} ms); retaining resources\n",
                    self.inner.id,
                    max_ms
                );
            }
            let mut retain_selected = self.g15_teardown_slot.is_none();
            if !retain_selected { match self.inner._g15_scheduler_publication.state() {
                G15SchedulerPublicationState::Unpublished
                | G15SchedulerPublicationState::Released => {}
                G15SchedulerPublicationState::Published => {
                    let gpu = (*self.dev)
                        .gpu
                        .clone()
                        .arc_as_any()
                        .downcast::<gpu::GpuManager::ver>();
                    let release = gpu
                        .map_err(|_| EIO)
                        .and_then(|gpu| self.g15_release_selected_scheduler_resource(&gpu));
                    match release {
                        Ok(()) => {
                            if self.inner._g15_scheduler_publication.mark_released().is_err() {
                                self.inner._g15_scheduler_publication.mark_uncertain();
                                retain_selected = true;
                            }
                        }
                        Err(err) => {
                            self.inner._g15_scheduler_publication.mark_uncertain();
                            retain_selected = true;
                            dev_err!(
                                self.dev.as_ref(),
                                "G15 queue {} selected scheduler release failed: {:?}; retaining firmware-visible resources\n",
                                self.inner.id,
                                err
                            );
                        }
                    }
                }
                G15SchedulerPublicationState::Publishing
                | G15SchedulerPublicationState::Uncertain => {
                    retain_selected = true;
                }
            } }

            if self.inner.gpu_context.is_published_to_firmware() {
                // Legacy E170/E171 registration-surrogate uncertainty remains
                // independent from the real selected scheduler-resource state.
                retain_selected = true;
            }

            if retain_selected {
                dev_err!(
                    self.dev.as_ref(),
                    "G15 queue {} has uncertain firmware publication; retaining selected queue resources\n",
                    self.inner.id
                );
                core::mem::forget(self.q_comp.take());
                // W5: an assembled TA/3D channel may be firmware-visible too.
                core::mem::forget(self.q_vtx.take());
                core::mem::forget(self.q_frag.take());
                // The PB descriptor and PM objects may still be referenced.
                if let Some(render) = self.inner.g15_render_queue.take() {
                    core::mem::forget(render);
                }
                if let Some(resources) = self.inner._g15_fw_queue_resources.take() {
                    core::mem::forget(resources);
                }
            } else if let Some(render) = self.inner.g15_render_queue.take() {
                // Experiment (trace 8e): macOS unmaps the PB block list, then
                // the page list, from the dead client's slot with the handoff
                // user-slot protocol, after the exit ContextOp.
                if *crate::module_parameters::g15_pb_unmap.value() != 0 && self.g15_teardown_slot.is_some() {
                    let (bva, bsize) = self.inner.buffer.g15_block_list_range();
                    let mut ranges = [(bva, bsize), (0, 0)];
                    if let Some((pva, plen)) = render.tvb_page_list() {
                        ranges[1] = (pva, plen as u64);
                    }
                    for (va, size) in ranges.iter().copied().filter(|r| r.1 != 0) {
                        match self.vm.g15_pb_unmap(va, size) {
                            Ok((slot, n)) => pr_info!("G15 PB unmap: {:#x}+{:#x} slot {} zeroed {}\n", va, size, slot as i64, n),
                            Err(e) => pr_err!("G15 PB unmap: {:#x}+{:#x} failed: {:?}\n", va, size, e),
                        }
                    }
                }
                // W6: zero g15_pb_desc_table[slot] before the per-queue
                // resources can drop. A pass still in flight holds its own
                // reference, so the slot lease outlives it either way.
                let keep_records = *crate::module_parameters::g15_pb_bind.value() & 4 != 0;
                let cleared = match render.published_pb_slot() {
                    None => Ok(()),
                    Some(_) if keep_records => Ok(()),
                    Some(slot) => (*self.dev)
                        .gpu
                        .clone()
                        .arc_as_any()
                        .downcast::<gpu::GpuManager::ver>()
                        .map_err(|_| EIO)
                        .and_then(|gpu| gpu.g15_set_pb_descriptor(slot, Default::default())),
                };
                if let Err(err) = cleared {
                    dev_err!(
                        self.dev.as_ref(),
                        "G15 queue {} PB descriptor clear failed: {:?}; retaining render resources\n",
                        self.inner.id,
                        err
                    );
                    core::mem::forget(render);
                }
            }
            // Still holding the slot: the channels and queue resources go
            // before any other job may start.
            drop(self.q_comp.take());
            drop(self.q_vtx.take());
            drop(self.q_frag.take());
            drop(self.inner._g15_fw_queue_resources.take());
            // Experiment (trace 8d): free the client's render memory now,
            // after the firmware release, still holding the job slot.
            if !retain_selected
                && self.g15_teardown_slot.is_some()
                && *crate::module_parameters::g15_teardown_release.value() != 0
            {
                if let Some(w) = self.inner.g15_render_windows.take() {
                    let mode = *crate::module_parameters::g15_teardown_release.value();
                    g15_render_job::g15_teardown_release_windows(w, &self.vm, mode);
                }
                // Fallback for the deferred TVB free (keep_tvb=2): exits also
                // reap old entries, not only render submits. Job slot held.
                g15_render_job::g15_reap_dead_windows(&self.dev);
            }
        }

        // The inner state (TA payload, PM arrays, notifier, ...) is
        // firmware-visible too: if the slot could not be taken, leak it
        // instead of dropping it with the other fields.
        #[ver(G == G15)]
        if self.g15_teardown_slot.is_none() {
            self.inner.retain();
        }
    }
}

/// Pixels per 16 KiB page of a GPU-tiled image with `bytes` per pixel (all
/// of a pixel's samples), as Mesa lays it out (`ail_get_max_tile_size`).
#[allow(dead_code)]
const fn g15_zs_page_px(bytes: u32) -> Option<(u64, u64)> {
    match bytes {
        1 => Some((128, 128)),
        2 => Some((128, 64)),
        4 => Some((64, 64)),
        8 => Some((64, 32)),
        16 => Some((32, 32)),
        _ => None,
    }
}
