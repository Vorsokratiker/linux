// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! G15 user render submission (I04 W8): one DRM_ASAHI_CMD_RENDER whose flags
//! are exactly `DRM_ASAHI_RENDER_G15_USER`.
//!
//! Flow, all inside `Queue::submit` before the job is armed:
//!
//! 1. Read and validate the user input and its kernel profile (W9,
//!    `render_input.rs` / `render_profile.rs`).
//! 2. Take the device-wide G15 job slot, assemble or reuse the queue's TA and
//!    3D channels (W5), reserve the profile's native VA windows in the VM.
//! 3. Build or reuse the per-queue resources (W6 PM pool, FW page list, PB
//!    descriptor); allocate this pass's resources
//!    (W6) and the GPU timing record; place, copy and relocate every user
//!    section.
//! 4. Lease one event-control/SKU/UMA set per pipe (W5), which arms one
//!    fence reference per command.
//! 5. Build Barrier, 3D, InitBuffer and TA (W4 `build_g15_render`) and write
//!    both SKU streams into their leased slots.
//! 6. Dump the pass to debugfs `asahi/g15_render_last` (G15RDMP1) when
//!    `g15_render_dump` or `g15_render_dry_run` is set. With
//!    `g15_render_dry_run` the submit stops here with ECANCELED: nothing was
//!    written to a firmware-visible ring or table, and the render UMA pool's
//!    coherency epoch was not advanced (W8f). An evidence-only profile always
//!    stops here; a TRIAL profile goes on only while `g15_render_trial` is
//!    set (W8t, `G15KernelProfile::may_publish`). A published pass appends
//!    `publish.uma_epoch_frag` / `publish.uma_epoch_ta`, the epoch written
//!    right before each engine's publication, to its dump.
//! 7. Write the PB descriptor, queue [Barrier, Fragment] on the 3D WorkQueue
//!    job and [InitBuffer, Vertex] on the TA one. `QueueJob::run` publishes
//!    both through `GpuManager::run_g15_selected_render_pair` in
//!    [`G15_RENDER_PUBLISH_ORDER`], under one q4 pending-submission raise.
//!
//! Completion: each pipe's command callback records its error and its
//! command's inline completion stamp; whichever of the two runs last reads
//! GPU start/end from the pass's timing record, releases the q4
//! reservation, fills `g15_user_status` (through the job's `G15UserBusy`
//! guard, which clears `busy` on its own if the pair never completes),
//! frees the job slot and sets the fence error, and only then drops its
//! leases (the last fence reference), so the fence signals after the slot is
//! free. Per-pass resources drop at that point too, after both pipes retired.
//!
//! I09 R5 (`DRM_ASAHI_RENDER_G15_USER_RT`, `g15_render_user_rt`): the pass
//! has no driver-owned render target and no canary fill; the user payload
//! addresses a user BO. The fence error is then the only result (the I05 K4
//! analogue: completion is verified on the TA/3D transports only), and
//! `G15_READBACK` has no output for the job.
//!
//! I09 R3 (`DRM_ASAHI_RENDER_G15_USER_REGS`, `g15_render_user_regs`): nine
//! ISP/PPP/ZLS/merge/bgobj register values come from the render command
//! (`fw::g15_render::g15_user_reg_overrides`) and replace the profile's N
//! entries after each list is emitted; a value that differs from the profile
//! gets a g15_trace line.

use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use kernel::drm::sched::Job;
use kernel::prelude::*;
use kernel::sync::{Arc, Mutex};
use kernel::{new_mutex, uapi};

use super::g15_channel::G15RenderLeases;
use super::g15_render::{
    build_g15_render, dump_g15_render, G15EngineInputs, G15Identity, G15PassRefs,
    G15PayloadRefs, G15RegFormulas, G15RenderInputs, G15UmaFields,
};
use super::g15_resources::*;
use super::{common, G15Join, G15JobSlot, G15UserBusy, G15UserStatus};
use kernel::dma_fence::{RawDmaFence, UserFence};
use crate::channel::PipeType;
use crate::driver::{AsahiDevRef, AsahiDevice};
use crate::fw::types::*;
use crate::render_input::{G15UserRender, RenderAddresses, Role};
use crate::render_profile::G15KernelProfile;

// The UAPI fixed-placement windows are the mmu.rs geometry.
const _: () = assert!(
    uapi::DRM_ASAHI_G15_RENDER_FIXED_RANGE5_START as u64 == mmu::G15_GART_RANGE5.start
        && uapi::DRM_ASAHI_G15_RENDER_FIXED_RANGE5_END as u64 == mmu::G15_GART_RANGE5.end
        && uapi::DRM_ASAHI_G15_RENDER_FIXED_ALIGN as usize == mmu::UAT_PGSZ
);
/// I09 R1: the G15 render-context aperture. TA VDM_CTRL_STREAM_BASE holds
/// the VDM stream's offset from its start; a HYBRID render's user VDM stream
/// must lie inside it.
const G15_RENDER_CONTEXT: Range<u64> = uapi::DRM_ASAHI_G15_RENDER_CONTEXT_START as u64
    ..uapi::DRM_ASAHI_G15_RENDER_CONTEXT_END as u64;
/// I09 R1: bytes from a HYBRID VDM base that must be bound READ.
const G15_HYBRID_VDM_SPAN: u64 = uapi::DRM_ASAHI_G15_RENDER_HYBRID_VDM_SPAN as u64;
// The aperture lies in the ordinary VM_BIND range, so binding there needs no
// G15 exception, and its offsets fit the register's 32-bit field.
const _: () = assert!(
    G15_RENDER_CONTEXT.start >= mmu::IOVA_USER_USABLE_RANGE.start
        && G15_RENDER_CONTEXT.end <= mmu::IOVA_USER_USABLE_RANGE.end
        && G15_RENDER_CONTEXT.end - G15_RENDER_CONTEXT.start <= 1 << 32
);
use crate::gpu::GpuManager as _;
use crate::workqueue::WorkError;
use crate::{fw, gpu, mmu, module_parameters};
use crate::debug::{g15_stage, g15_stage_begin, G15StageMark};

static G15_TVB_PA_PROBE_JOBS: AtomicU64 = AtomicU64::new(0);

pub(crate) struct G15TvbPaProbe {
    tpc: super::g15_relink::G15RelinkView,
    pages: KVec<(u64, u64, u64)>,
}

impl G15TvbPaProbe {
    fn log(&self, dev: &AsahiDevRef, job_id: u64) {
        super::g15_resources::g15_invalidate_from_poc(self.tpc.cpu, self.tpc.len);
        let mut active = 0usize;
        let mut logged = 0usize;
        for entry_index in 0..self.tpc.len / 8 {
            let entry = self.tpc.cpu + entry_index * 8;
            // SAFETY: `tpc` is retained by the render resources, and each
            // entry is two naturally aligned u32 words.
            let head = unsafe { (entry as *const u32).read_volatile() };
            // SAFETY: the second word is within the same retained entry.
            let tail = unsafe { ((entry + 4) as *const u32).read_volatile() };
            if head == 0 || tail >> 28 != 0xb {
                continue;
            }
            active += 1;
            if logged == 16 {
                continue;
            }
            logged += 1;
            let gpuva = super::g15_relink::G15_TVB_BASE + u64::from(head) * 0x80;
            let page = gpuva & !(mmu::UAT_PGMSK as u64);
            match self.pages.iter().find(|&&(p, _, _)| p == page) {
                Some(&(_, pte, phys)) => dev_info!(
                    dev.as_ref(),
                    "G15 TVB PA probe job={} phase=finish entry={} head={:#x} tail={:#x} gpuva={:#x} page={:#x} pte={:#018x} phys={:#x} color={:#x}\n",
                    job_id,
                    entry_index,
                    head,
                    tail,
                    gpuva,
                    page,
                    pte,
                    phys,
                    (phys >> mmu::UAT_PGBIT) & 0xfff,
                ),
                None => dev_info!(
                    dev.as_ref(),
                    "G15 TVB PA probe job={} phase=finish entry={} head={:#x} tail={:#x} gpuva={:#x} page={:#x} prewalk-miss\n",
                    job_id,
                    entry_index,
                    head,
                    tail,
                    gpuva,
                    page,
                ),
            }
        }
        dev_info!(
            dev.as_ref(),
            "G15 TVB PA probe job={} phase=finish active={} logged={} cap=16\n",
            job_id,
            active,
            logged,
        );
    }
}

/// THE publication-order decision point for one TA/3D pair.
///
/// Both orders put the same commands in the same rings: [Barrier, Fragment]
/// on the 3D channel and [InitBuffer, Vertex] on the TA channel. The Barrier
/// waits for the TA stamp, so it carries the TA->3D dependency either way;
/// the order only decides which channel firmware sees first. The submit
/// takes the per-pipe leases (fence and UMA references) and writes the UMA
/// descriptor in the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) enum G15RenderPublishOrder {
    /// Native (capture-triangle-1): 3D channel first (Barrier index 0,
    /// Fragment index 1), then the TA channel (InitBuffer index 2, Vertex
    /// index 3).
    FragmentFirst,
    /// TA channel first, then the 3D channel.
    TaFirst,
}

/// The order `QueueJob::run` publishes in. See [`G15RenderPublishOrder`].
pub(super) const G15_RENDER_PUBLISH_ORDER: G15RenderPublishOrder =
    G15RenderPublishOrder::FragmentFirst;

/// Most commands one render WorkQueue job holds (prelude + command).
pub(super) const G15_RENDER_COMMANDS_PER_PIPE: usize = 2;

/// Per-VM native VA windows (W6 `G15RenderVaWindow`), for example the
/// eGartRange-1 window at 0x10_0000_0000 that natively holds the VDM stream,
/// TVB, TPC, ctxswitch and PM scene, or a range-5 window for the PM backing.
///
/// One instance per client VM, shared by all of its queues, so a window is
/// created at most once per VM. A window must not overlap the VM's kernel
/// range, any other window, or the fixed range-5 heaps. G15 VM_BIND is still
/// refused (`gem_bind_object` returns ENODEV), so no user mapping can enter a
/// window; lifting that gate must also check these windows.
/// F2 (`g15_persist_fixed`): the R9 built-in fixed sections of one VM,
/// reserved and cleared once, then kept for every later render. macOS never
/// changes these bytes across renders (native capture), and Linux renders
/// leave them zero; re-reserving and clearing ~7 MiB per render cost most of
/// the kernel build time. Jobs hold an `Arc` so the ranges outlive any job.
pub(crate) struct G15PersistentFixed {
    /// (section index, GPU VA, length), in section order.
    pub(crate) vas: KVec<(usize, u64, usize)>,
    /// Locked only to clear them (`g15_persist_fixed=2`) or audit them.
    _res: Pin<KBox<Mutex<KVec<G15Resource>>>>,
}

impl G15PersistentFixed {
    /// F2 (`g15_persist_fixed=2`): clear every section with ordinary stores.
    /// Under the device slot only (no job reads them meanwhile).
    pub(crate) fn clear(&self) -> Result {
        let mask = *module_parameters::g15_persist_clear_mask.value();
        for (&(i, _, _), r) in self.vas.iter().zip(self._res.lock().iter_mut()) {
            if i >= 32 || mask & (1 << i) != 0 {
                r.zero_with_stores()?;
            }
        }
        Ok(())
    }

    /// F2 audit: (section index, first nonzero offset, nonzero bytes) of
    /// every section that is no longer all zero.
    pub(crate) fn dirty(&self) -> KVec<(usize, usize, usize, usize)> {
        let mut out = KVec::new();
        let res = self._res.lock();
        for (&(i, _, _), r) in self.vas.iter().zip(res.iter()) {
            if let (Some((first, last)), count) = r.nonzero() {
                let _ = out.push((i, first, last, count), GFP_KERNEL);
            }
        }
        out
    }

    /// Whether `user`'s fixed sections are exactly these (index, native VA,
    /// length); a different zeroed layout must not reuse them.
    fn matches(&self, user: &G15UserRender) -> bool {
        let mut fixed = user.sections().iter().enumerate().filter_map(|(i, s)| s.fixed_va().map(|va| (i, va, s.len())));
        self.vas.iter().all(|&(i, va, len)| fixed.next() == Some((i, va, len))) && fixed.next().is_none()
    }
}

pub(crate) struct G15VmRenderWindows {
    /// F2: this VM's persistent R9 fixed sections (`g15_persist_fixed`).
    persistent_fixed: Option<Arc<G15PersistentFixed>>,
    kernel_range: Range<u64>,
    windows: KVec<G15RenderVaWindow>,
    profiles: KVec<G15VaWindowProfile>,
    /// Backing heap of this VM's render UMA pool
    /// (`mmu::G15_GART_RANGE5_RENDER_UMA`), created on first use.
    render_uma: Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    /// Row 8: this VM's compute UMA pool backing heap and compute heaps
    /// (code, data), see `mmu::G15_GART_RANGE5_COMPUTE_POOL`. Created with
    /// the VM.
    compute_pool: Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    compute_lists: Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    compute: (
        Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
        Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    ),
    /// The device, set on first use: on drop the windows go to its
    /// dead-windows list instead of being released (see `Drop`).
    dev: Option<AsahiDevRef>,
}

/// What a dropped `G15VmRenderWindows` leaves to release: its persistent
/// fixed sections, its window heaps and its render UMA heap. Released by
/// [`g15_reap_dead_windows`] in a later submit, with the job slot held.
pub(crate) struct G15DeadWindows {
    died: kernel::time::Instant<kernel::time::Monotonic>,
    persistent_fixed: Option<Arc<G15PersistentFixed>>,
    windows: KVec<G15RenderVaWindow>,
    render_uma: Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    /// Row 15: a retired render UMA pool (page list, Page Pool State). After
    /// overlapped renders the GPU writes the pool's last returned pages
    /// back into its page list only when the next pool runs (~100 ms after
    /// the client's exit), so the list must stay mapped a while.
    uma_pool: Option<crate::buffer::G15SharedComputeUmaPoolOwner>,
}

/// Device-wide list of dropped VMs' render windows awaiting release.
pub(crate) type G15DeadWindowsList = Arc<Mutex<KVec<G15DeadWindows>>>;

pub(crate) fn new_dead_windows_list() -> Result<G15DeadWindowsList> {
    Arc::pin_init(new_mutex!(KVec::new(), "g15_dead_windows"), GFP_KERNEL)
}

/// Debugfs `g15_accounting`: dead render windows waiting, released, leaked.
static G15_DEAD_WINDOWS_PENDING: AtomicU64 = AtomicU64::new(0);
static G15_DEAD_WINDOWS_REAPED: AtomicU64 = AtomicU64::new(0);
static G15_DEAD_WINDOWS_LEAKED: AtomicU64 = AtomicU64::new(0);
/// Row 15: joined renders that left the dead-client reap to a later render
/// alone (g15_accounting `render_joined_skipped_reap`).
pub(crate) static G15_JOINED_SKIPPED_GC: AtomicU64 = AtomicU64::new(0);

/// Row 15: render UMA pools handed to the reap instead of dropped.
pub(crate) static G15_DEFERRED_UMA_POOLS: AtomicU64 = AtomicU64::new(0);

/// Row 15: keep a retired render UMA pool (descriptor already cleared) until
/// the reap, at least `g15_reap_min_age_ms` later. On any failure the pool is
/// leaked, never dropped early.
pub(crate) fn g15_defer_retired_uma_pool(dev: &AsahiDevice, pool: crate::buffer::G15SharedComputeUmaPoolOwner) {
    let dead = G15DeadWindows {
        died: kernel::time::Instant::<kernel::time::Monotonic>::now(),
        persistent_fixed: None,
        windows: KVec::new(),
        render_uma: None,
        uma_pool: Some(pool),
    };
    let mut list = dev.g15_dead_windows.lock();
    if list.reserve(1, GFP_KERNEL).is_err() {
        G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
        core::mem::forget(dead);
        return;
    }
    if let Err(err) = list.push_within_capacity(dead) {
        G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
        core::mem::forget(err.0);
        return;
    }
    G15_DEAD_WINDOWS_PENDING.fetch_add(1, Ordering::Relaxed);
    G15_DEFERRED_UMA_POOLS.fetch_add(1, Ordering::Relaxed);
}

/// (pending, reaped, leaked) dead render windows.
pub(crate) fn g15_dead_windows_counts() -> (u64, u64, u64) {
    (
        G15_DEAD_WINDOWS_PENDING.load(Ordering::Relaxed),
        G15_DEAD_WINDOWS_REAPED.load(Ordering::Relaxed),
        G15_DEAD_WINDOWS_LEAKED.load(Ordering::Relaxed),
    )
}

impl Drop for G15VmRenderWindows {
    fn drop(&mut self) {
        // The window heaps are keep-garbage heaps: their freed nodes wait in
        // the heap's inner allocator and hold it, so a heap dropped with
        // garbage pending would keep its backing (about 4.5 MB per client)
        // forever. Releasing it here instead fail-stopped the GPU: the
        // windows are firmware-visible and this drop runs at any time, also
        // while another client's job is on the GPU. So hand everything to
        // the device's dead-windows list; the next submit releases it with
        // the job slot held, as it collects a live VM's garbage.
        let dead = G15DeadWindows {
            died: kernel::time::Instant::<kernel::time::Monotonic>::now(),
            persistent_fixed: self.persistent_fixed.take(),
            windows: core::mem::take(&mut self.windows),
            render_uma: self.render_uma.take(),
            uma_pool: None,
        };
        if dead.persistent_fixed.is_none() && dead.windows.is_empty() && dead.render_uma.is_none() {
            return;
        }
        let Some(dev) = self.dev.as_ref() else {
            G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
            core::mem::forget(dead);
            return;
        };
        let mut list = dev.g15_dead_windows.lock();
        // `push` would drop the entry on allocation failure, releasing it
        // here after all; reserve first, and on failure keep the old
        // behaviour (leak), never release outside the job slot.
        if list.reserve(1, GFP_KERNEL).is_err() {
            G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
            core::mem::forget(dead);
            return;
        }
        if let Err(err) = list.push_within_capacity(dead) {
            G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
            core::mem::forget(err.0);
            return;
        }
        G15_DEAD_WINDOWS_PENDING.fetch_add(1, Ordering::Relaxed);
    }
}

/// Counters for `g15_teardown_release`: freed at teardown, and left to the
/// reap (another holder, or live allocations).
static G15_TD_RELEASED: AtomicU64 = AtomicU64::new(0);
static G15_TD_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// macOS order (trace 8d): a client's render memory is unmapped after its
/// firmware release and before its context goes, then freed. Called from the
/// queue teardown with the job slot held, right after the release: if this
/// queue holds the last reference to the VM's windows, free them now while
/// the VM (still referenced by the heaps' mappings) keeps its context.
/// Otherwise, or with allocations still live, leave them to the normal path
/// (windows `Drop` -> dead-windows list -> reap).
pub(crate) fn g15_teardown_release_windows(
    w: Arc<Mutex<G15VmRenderWindows>>,
    vm: &crate::mmu::Vm,
    mode: u32,
) {
    let Some(unique) = Arc::into_unique_or_drop(w) else {
        let n = G15_TD_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
        pr_info!("G15 teardown release: windows still shared, left to the reap (deferred {})\n", n);
        return;
    };
    if mode == 2 {
        // Unmap only: zero the PTEs of every window and the render UMA heap,
        // then leak the heaps (backing pages and their mapping objects stay
        // allocated, never reused, never unmapped again).
        let mut guard = unique.lock();
        let wins = &mut *guard;
        let parts = *crate::module_parameters::g15_teardown_unmap_parts.value();
        let mut ranges: KVec<Range<u64>> = KVec::new();
        for w in wins.windows.iter() {
            if parts & 1 != 0 {
                let _ = ranges.push(w.va_range(), GFP_KERNEL);
            }
        }
        if parts & 2 != 0 && wins.render_uma.is_some() {
            let _ = ranges.push(crate::mmu::G15_GART_RANGE5_RENDER_UMA, GFP_KERNEL);
        }
        let mut zeroed = 0usize;
        for r in ranges.iter() {
            match vm.g15_zero_ptes(r.clone()) {
                Ok(n) => zeroed += n,
                Err(e) => pr_err!("G15 teardown unmap-only: {:#x?} failed: {:?}\n", r, e),
            }
        }
        core::mem::forget(wins.persistent_fixed.take());
        core::mem::forget(core::mem::take(&mut wins.windows));
        core::mem::forget(wins.render_uma.take());
        drop(guard);
        let n = G15_TD_RELEASED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 5 || n % 50 == 0 {
            pr_info!("G15 teardown unmap-only: zeroed {} PTEs in {} ranges, pages kept ({} so far)\n", zeroed, ranges.len(), n);
        }
        return;
    }
    {
        let mut guard = unique.lock();
        let wins = &mut *guard;
        drop(wins.persistent_fixed.take());
        for w in wins.windows.iter() {
            w.collect_garbage();
        }
        if let Some(heap) = wins.render_uma.as_ref() {
            super::g15_resources::g15_collect_garbage(heap);
        }
        let live = wins.windows.iter().map(|w| w.allocated_bytes()).sum::<usize>()
            + wins.render_uma.as_ref().map_or(0, |h| h.lock().allocated_bytes());
        if live > 0 {
            let n = G15_TD_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
            pr_info!("G15 teardown release: {} bytes still allocated, left to the reap (deferred {})\n", live, n);
            return; // dropping `unique` hands the rest to the dead-windows list
        }
        let keep_tvb = *crate::module_parameters::g15_teardown_keep_tvb.value();
        if keep_tvb == 2 && wins.dev.is_some() {
            // Trace 8f: macOS unmaps a dead client's PB blocks only 1-3 s
            // after its exit ContextOp. Hand the windows below range 5 to
            // the dead-windows list (died = now); the reap frees them once
            // g15_reap_min_age_ms has passed, with the job slot held.
            let all = core::mem::take(&mut wins.windows);
            let mut deferred: KVec<G15RenderVaWindow> = KVec::new();
            let mut others: KVec<G15RenderVaWindow> = KVec::new();
            if deferred.reserve(all.len(), GFP_KERNEL).is_err()
                || others.reserve(all.len(), GFP_KERNEL).is_err()
            {
                // Cannot sort them: keep everything mapped (leak), as keep_tvb=1.
                core::mem::forget(all);
            } else {
                let mut bytes = 0u64;
                for w in all.into_iter() {
                    let r = w.va_range();
                    if r.start < 0x100_0000_0000 {
                        bytes += r.end - r.start;
                        if let Err(e) = deferred.push_within_capacity(w) {
                            core::mem::forget(e.0);
                        }
                    } else if let Err(e) = others.push_within_capacity(w) {
                        core::mem::forget(e.0);
                    }
                }
                drop(others);
                let n_def = deferred.len();
                let dead = G15DeadWindows {
                    died: kernel::time::Instant::<kernel::time::Monotonic>::now(),
                    persistent_fixed: None,
                    windows: deferred,
                    render_uma: None,
                    uma_pool: None,
                };
                if let Some(dev) = wins.dev.as_ref() {
                    let mut list = dev.g15_dead_windows.lock();
                    if list.reserve(1, GFP_KERNEL).is_err() {
                        G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                        core::mem::forget(dead);
                    } else if let Err(err) = list.push_within_capacity(dead) {
                        G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                        core::mem::forget(err.0);
                    } else {
                        G15_DEAD_WINDOWS_PENDING.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if G15_TD_RELEASED.load(Ordering::Relaxed) < 3 {
                    pr_info!(
                        "G15 teardown defer-TVB: {} window(s), {:#x} bytes of VA to the reap\n",
                        n_def,
                        bytes
                    );
                }
            }
        } else if keep_tvb != 0 {
            // Fault forensics: the TE writes into the dead client's TVB
            // (eGartRange-1 window, 0x10_xxxx_xxxx) after teardown. Leak the
            // windows below range 5 (left mapped, never freed), free the rest.
            let mut kept = 0usize;
            let mut kept_bytes = 0u64;
            for w in core::mem::take(&mut wins.windows).into_iter() {
                let r = w.va_range();
                if r.start < 0x100_0000_0000 {
                    kept += 1;
                    kept_bytes += r.end - r.start;
                    core::mem::forget(w);
                } else {
                    drop(w);
                }
            }
            let n = G15_TD_RELEASED.load(Ordering::Relaxed);
            if n < 3 {
                pr_info!("G15 teardown keep-TVB: kept {} window(s), {:#x} bytes of VA\n", kept, kept_bytes);
            }
        } else {
            drop(core::mem::take(&mut wins.windows));
        }
        drop(wins.render_uma.take());
    }
    let n = G15_TD_RELEASED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 5 || n % 50 == 0 {
        pr_info!("G15 teardown release: freed render windows at teardown ({} so far)\n", n);
    }
}

/// Release the render windows of dropped VMs. Call with the device's job
/// slot held (no G15 job in flight), like `G15VmRenderWindows::collect_garbage`.
/// Order: drop the persistent fixed sections (their allocations go to the
/// window heaps' garbage), collect every heap's garbage, then drop the heaps,
/// which unmaps and frees their backing. An entry whose heaps still have live
/// allocations (held by a retired job or another holder of the fixed
/// sections) stays on the list for a later submit: dropping its heaps now
/// would let those allocations, freed later, recreate the garbage cycle.
pub(crate) fn g15_reap_dead_windows(dev: &AsahiDevice) {
    let mut dead = core::mem::take(&mut *dev.g15_dead_windows.lock());
    if dead.is_empty() {
        return;
    }
    let mut keep: KVec<G15DeadWindows> = KVec::new();
    if keep.reserve(dead.len(), GFP_KERNEL).is_err() {
        // Cannot hold back busy entries: put everything back, try next time
        // (or leak them if even that fails; never release them unchecked).
        let mut list = dev.g15_dead_windows.lock();
        if list.reserve(dead.len(), GFP_KERNEL).is_err() {
            let n = dead.len() as u64;
            G15_DEAD_WINDOWS_PENDING.fetch_sub(n, Ordering::Relaxed);
            G15_DEAD_WINDOWS_LEAKED.fetch_add(n, Ordering::Relaxed);
            core::mem::forget(dead);
            return;
        }
        for d in dead.drain_all() {
            if let Err(err) = list.push_within_capacity(d) {
                G15_DEAD_WINDOWS_PENDING.fetch_sub(1, Ordering::Relaxed);
                G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                core::mem::forget(err.0);
            }
        }
        return;
    }
    let mut reaped = 0u64;
    let parts = *crate::module_parameters::g15_reap_parts.value();
    let min_age = kernel::time::Delta::from_millis(
        (*crate::module_parameters::g15_reap_min_age_ms.value()).into(),
    );
    for mut d in dead.drain_all() {
        if d.died.elapsed() < min_age {
            if let Err(err) = keep.push_within_capacity(d) {
                G15_DEAD_WINDOWS_PENDING.fetch_sub(1, Ordering::Relaxed);
                G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                core::mem::forget(err.0);
            }
            continue;
        }
        // Experiment: leak the parts not selected (as without the reap).
        if parts & 1 == 0 {
            core::mem::forget(d.persistent_fixed.take());
            core::mem::forget(core::mem::take(&mut d.windows));
        }
        if parts & 2 == 0 {
            core::mem::forget(d.render_uma.take());
        }
        drop(d.persistent_fixed.take());
        for w in d.windows.iter() {
            w.collect_garbage();
        }
        if let Some(heap) = d.render_uma.as_ref() {
            g15_collect_garbage(heap);
        }
        let live = d.windows.iter().map(|w| w.allocated_bytes()).sum::<usize>()
            + d.render_uma.as_ref().map_or(0, |h| h.lock().allocated_bytes());
        if live > 0 {
            if let Err(err) = keep.push_within_capacity(d) {
                G15_DEAD_WINDOWS_PENDING.fetch_sub(1, Ordering::Relaxed);
                G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                core::mem::forget(err.0);
            }
            continue;
        }
        drop(d);
        reaped += 1;
    }
    if !keep.is_empty() {
        let mut list = dev.g15_dead_windows.lock();
        if list.reserve(keep.len(), GFP_KERNEL).is_err() {
            let n = keep.len() as u64;
            G15_DEAD_WINDOWS_PENDING.fetch_sub(n, Ordering::Relaxed);
            G15_DEAD_WINDOWS_LEAKED.fetch_add(n, Ordering::Relaxed);
            core::mem::forget(keep);
        } else {
            for d in keep.drain_all() {
                if let Err(err) = list.push_within_capacity(d) {
                    G15_DEAD_WINDOWS_PENDING.fetch_sub(1, Ordering::Relaxed);
                    G15_DEAD_WINDOWS_LEAKED.fetch_add(1, Ordering::Relaxed);
                    core::mem::forget(err.0);
                }
            }
        }
    }
    G15_DEAD_WINDOWS_PENDING.fetch_sub(reaped, Ordering::Relaxed);
    G15_DEAD_WINDOWS_REAPED.fetch_add(reaped, Ordering::Relaxed);
}

impl G15VmRenderWindows {
    pub(crate) fn new(kernel_range: Range<u64>) -> Self {
        Self {
            persistent_fixed: None,
            kernel_range,
            windows: KVec::new(),
            profiles: KVec::new(),
            render_uma: None,
            compute_pool: None,
            compute_lists: None,
            compute: (None, None),
            dev: None,
        }
    }

    /// Row 8: create this VM's compute heaps, in the classes the compute job
    /// used before (code: the range-5 code arena's RO class; data: the PPL308
    /// arena's RW class), so only the addresses change.
    pub(crate) fn init_compute_heaps(&mut self, dev: &AsahiDevice, vm: &mmu::Vm) -> Result {
        let heap = |range: Range<u64>, prot: mmu::Prot, name: &str| -> Result<Arc<Mutex<crate::alloc::DefaultAllocator>>> {
            Arc::pin_init(
                new_mutex!(crate::alloc::DefaultAllocator::new(
                    dev,
                    vm,
                    range,
                    crate::buffer::PAGE_SIZE,
                    prot,
                    64 * 1024,
                    true,
                    fmt!("G15 compute {}", name),
                    false,
                )?),
                GFP_KERNEL,
            )
        };
        self.compute_pool =
            Some(heap(mmu::G15_GART_RANGE5_COMPUTE_POOL, mmu::PROT_GPU_SHARED_RW, "pool")?);
        self.compute_lists =
            Some(heap(mmu::G15_GART_RANGE5_COMPUTE_LISTS, mmu::PROT_G15_RANGE5_CODE, "lists")?);
        self.compute = (
            Some(heap(mmu::G15_GART_RANGE5_COMPUTE_CODE, mmu::PROT_GPU_SHARED_RO, "code")?),
            Some(heap(mmu::G15_GART_RANGE5_COMPUTE_DATA, mmu::PROT_GPU_SHARED_RW, "data")?),
        );
        Ok(())
    }

    /// Row 8: this VM's compute UMA pool backing heap.
    pub(crate) fn compute_pool_heap(&self) -> Option<Arc<Mutex<crate::alloc::DefaultAllocator>>> {
        self.compute_pool.clone()
    }

    /// Row 8: this VM's heap for the compute pool's page lists.
    pub(crate) fn compute_lists_heap(&self) -> Option<Arc<Mutex<crate::alloc::DefaultAllocator>>> {
        self.compute_lists.clone()
    }

    /// Row 8: this VM's compute heaps (code, data).
    pub(crate) fn compute_heaps(
        &self,
    ) -> (
        Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
        Option<Arc<Mutex<crate::alloc::DefaultAllocator>>>,
    ) {
        (self.compute.0.clone(), self.compute.1.clone())
    }

    /// Release what the VM's earlier renders freed in its windows and render
    /// UMA heap. Without this, a VM's first render keeps its windows full and
    /// the next one fails with ENOSPC. Call with the device's job slot held.
    pub(crate) fn collect_garbage(&self) {
        for w in self.windows.iter() {
            w.collect_garbage();
        }
        if let Some(heap) = self.render_uma.as_ref() {
            super::g15_resources::g15_collect_garbage(heap);
        }
    }

    /// I05: whether `range` stays clear of every kernel-owned VA of this VM
    /// that lies in the user range (the kernel range and the render windows),
    /// so a PTE found there was made by VM_BIND.
    pub(crate) fn outside_kernel_vas(&self, range: &Range<u64>) -> bool {
        let overlaps = |r: &Range<u64>| range.start < r.end && r.start < range.end;
        !overlaps(&self.kernel_range) && !self.profiles.iter().any(|p| overlaps(&(p.start..p.end)))
    }

    /// The VM's render UMA pool backing heap, created on first use with the
    /// Compute pool backing's class (PROT_GPU_SHARED_RW, like the "prime
    /// PPL308" arena; native backing PTEs are AP=2 uncached, 0xc8b).
    pub(crate) fn render_uma_heap(
        &mut self,
        dev: &AsahiDevice,
        vm: &mmu::Vm,
    ) -> Result<Arc<Mutex<crate::alloc::DefaultAllocator>>> {
        if self.dev.is_none() {
            self.dev = Some(dev.into());
        }
        if let Some(heap) = self.render_uma.as_ref() {
            return Ok(heap.clone());
        }
        let heap = Arc::pin_init(
            new_mutex!(crate::alloc::DefaultAllocator::new(
                dev,
                vm,
                mmu::G15_GART_RANGE5_RENDER_UMA,
                crate::buffer::PAGE_SIZE,
                mmu::PROT_GPU_SHARED_RW,
                64 * 1024,
                true,
                fmt!("G15 render UMA pool"),
                false,
            )?),
            GFP_KERNEL,
        )?;
        self.render_uma = Some(heap.clone());
        Ok(heap)
    }

    fn ensure(&mut self, dev: &AsahiDevice, vm: &mmu::Vm, want: &[G15VaWindowProfile]) -> Result {
        if self.dev.is_none() {
            self.dev = Some(dev.into());
        }
        for w in want {
            let same = |p: &G15VaWindowProfile| {
                p.start == w.start && p.end == w.end && p.class == w.class
            };
            if self.profiles.iter().any(same) {
                continue;
            }
            let overlaps = |r: &Range<u64>| w.start < r.end && r.start < w.end;
            if self.profiles.iter().any(|p| overlaps(&(p.start..p.end))) {
                return Err(EBUSY);
            }
            let fixed_range5 =
                mmu::G15_GART_RANGE5_CODE.start..mmu::G15_GART_RANGE5_RENDER_UMA.end;
            let in_user = w.start >= mmu::IOVA_USER_BASE && w.end <= mmu::IOVA_UNK_PAGE;
            let in_range5 =
                w.start >= mmu::G15_GART_RANGE5.start && w.end <= mmu::G15_GART_RANGE5.end;
            if !(in_user || in_range5) || overlaps(&self.kernel_range) || overlaps(&fixed_range5) {
                pr_err!(
                    "G15 render: VA window {:#x}..{:#x} collides with a fixed VM range\n",
                    w.start,
                    w.end
                );
                return Err(EINVAL);
            }
            let window = G15RenderVaWindow::new(dev, vm, G15Profiled::Resolved(*w))?;
            self.windows.reserve(1, GFP_KERNEL)?;
            self.profiles.push(*w, GFP_KERNEL)?;
            self.windows.push(window, GFP_KERNEL)?;
        }
        Ok(())
    }
}

/// Row 15: timing records per render queue (one more than the most renders
/// `g15_render_inflight` allows in flight).
const G15_TIMING_RECORDS: usize = 5;

/// Queue-lifetime render state, built by the first user render.
pub(super) struct G15QueueRenderState {
    /// `G15KernelProfile::queue_key` of the profile that built it.
    key: u64,
    res: Arc<G15RenderQueueResources>,
    /// Whether `g15_pb_desc_table[slot]` holds this queue's descriptor.
    pb_published: bool,
    /// The GPU timing records the passes of this queue rotate over (macOS:
    /// 3-4, Pi run O). The firmware may still write one after a pass's
    /// completion is signalled; freeing it per pass raced that and left q22
    /// unserviced (firmware crash on the unmap), so they live with the
    /// queue. Row 15: at most 4 renders are in flight, so passes in flight
    /// never share one.
    timing: KVec<Arc<G15RenderTimingRecord>>,
    /// Index of the next pass's record.
    timing_next: usize,
}

impl G15QueueRenderState {
    /// PB descriptor-table slot to clear at queue teardown, if this queue
    /// ever wrote it.
    pub(super) fn published_pb_slot(&self) -> Option<u8> {
        self.pb_published.then(|| self.res.pb().slot())
    }

    /// The TVB page list `(GPU VA, bytes)` the PB Info names, if any.
    pub(super) fn tvb_page_list(&self) -> Option<(u64, usize)> {
        self.res.tvb().page_list()
    }
}

/// One pipe's leases, shared by `QueueJob` (to mark them published) and the
/// pipe's completion callback (which drops them). Boxed: the submit moves
/// them several times before they get here.
/// C9 (`g15_fw_sched_probe=2`): log the TVB page list's first 64 entries,
/// read from memory (the CPU alias is write-back, the GPU writes uncached).
fn g15_page_list_rows(when: &str, list: &[u8]) {
    // Clean+invalidate: before the first publication the kernel's own
    // writes may still be dirty and must not be discarded.
    super::g15_resources::g15_clean_to_poc(list.as_ptr() as usize, list.len().min(256));
    for (r, c) in list.chunks_exact(64).take(4).enumerate() {
        let mut w = [0u32; 16];
        for (k, x) in w.iter_mut().enumerate() {
            // SAFETY: inside the CPU-mapped list.
            *x = unsafe { core::ptr::read_volatile(c.as_ptr().add(4 * k) as *const u32) };
        }
        pr_info!("G15 pagelist {} [{}..]: {:x?}\n", when, r * 16, w);
    }
}

#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
pub(super) type G15RenderLeaseSlot =
    Arc<Mutex<Option<KBox<super::g15_channel::G15RenderJobLeases::ver>>>>;

/// One selected installed allocation and its preallocated dump payload.
struct G15PayloadSelection {
    index: usize,
    gpuva: u64,
    len: usize,
    heap: G15Heap,
    class: G15PteClass,
    offset: usize,
    output: Range<usize>,
}

/// Prepared only for the native triangle entry family while render dumps are
/// enabled. All storage is allocated during submit, before state publication.
struct G15PreparedPayloadSnapshot {
    selections: [G15PayloadSelection; 5],
    meta: Range<usize>,
    bytes: KVec<u8>,
    ta: u64,
}

impl G15PreparedPayloadSnapshot {
    #[inline(never)]
    fn new(
        res: &G15RenderResources, user: &G15UserRender, indices: &[usize],
        id: u64, vm_slot: u32, ta: u64, frag: u64,
    ) -> Result<Self> {
        use super::g15_render::{G15DumpEngine as E, G15RenderDump};
        let aux = user.sections().iter().position(|s|
            s.role == Role::AuxCode && s.native_va == mmu::G15_GART_RANGE5.start
                && s.len() == 0x4000).ok_or(EINVAL)?;
        let si = [aux, user.find(Role::VsUsc).ok_or(EINVAL)?,
            user.find(Role::FsUsc).ok_or(EINVAL)?, user.find(Role::Vdm).ok_or(EINVAL)?,
            user.find(Role::Ppp).ok_or(EINVAL)?];
        let mut dump = G15RenderDump::new()?;
        let meta = dump.object_storage(E::None, "publish.payload_meta", 0, 512)?;
        let prepare = |dump: &mut G15RenderDump, n: usize, name: &str, e: E,
                       offset: usize, size: usize| -> Result<G15PayloadSelection> {
            let index = *indices.get(si[n]).ok_or(EINVAL)?;
            let r = res.selected_user_payload(index)?;
            let section = &user.sections()[si[n]];
            if r.len() != section.len() || size == 0
                || offset.checked_add(size).ok_or(EINVAL)? > r.len() {
                return Err(EINVAL);
            }
            // Contiguous CPU ownership is required by this narrow diagnostic;
            // do not silently substitute input bytes or a split staging copy.
            let _ = r.as_slice()?;
            let output = dump.object_storage(e, name,
                r.gpu_va().checked_add(offset as u64).ok_or(EINVAL)?, size)?;
            Ok(G15PayloadSelection { index, gpuva: r.gpu_va(), len: r.len(),
                heap: r.heap(), class: r.class(), offset, output })
        };
        // The full two USC allocations cover the opaque entry tails as well.
        if user.sections()[si[1]].len() != 0x8000
            || user.sections()[si[2]].len() != 0x8000 { return Err(EINVAL); }
        let selections = [
            prepare(&mut dump, 0, "publish.aux_code", E::None, 0, 0x4000)?,
            prepare(&mut dump, 1, "publish.vs_usc", E::Ta, 0, 0x8000)?,
            prepare(&mut dump, 2, "publish.fs_usc", E::Frag, 0, 0x8000)?,
            prepare(&mut dump, 3, "publish.vdm_link", E::Ta, 0x0c, 4)?,
            prepare(&mut dump, 4, "publish.ppp_link", E::Frag, 0x914, 4)?,
        ];
        let mut bytes = dump.finish();
        let m = &mut bytes[meta.clone()];
        m[..8].copy_from_slice(b"G15PAYL1");
        let put = |m: &mut [u8], off: usize, v: u64| m[off..off + 8].copy_from_slice(&v.to_le_bytes());
        for (off, value) in [(8, 1), (24, id), (32, u64::from(vm_slot)), (40, ta),
                             (48, frag), (56, 2), (112, 5)] { put(m, off, value); }
        for (n, s) in selections.iter().enumerate() {
            let heap = match s.heap {
                G15Heap::Range5Code => 0, G15Heap::Range5Ppl308 => 1,
                G15Heap::Range5Uncached => 2, G15Heap::Range5Cached => 3,
                G15Heap::Range5PrimeCode => 4, G15Heap::Range5PrimePpl308 => 5,
                G15Heap::Bank1Range7 => 6, G15Heap::Bank1Range7Uncached => 7,
                G15Heap::Bank1Range8 => 8, G15Heap::Window(i) => 0x100 + i as u64,
            };
            for (field, value) in [si[n] as u64, s.index as u64, s.gpuva, s.len as u64,
                s.offset as u64, s.output.len() as u64, heap,
                u64::from(s.class.gart_range), s.class.pte_attr].iter().enumerate() {
                put(m, 128 + n * 72 + field * 8, *value);
            }
        }
        Ok(Self { selections, meta, bytes, ta })
    }

    #[inline(never)]
    fn read(&mut self, res: &G15RenderResources) -> Result {
        for s in &self.selections {
            let r = res.selected_user_payload(s.index)?;
            if r.gpu_va() != s.gpuva || r.len() != s.len || r.heap() != s.heap
                || r.class() != s.class { return Err(EIO); }
            r.read_selected(s.offset, &mut self.bytes[s.output.clone()])?;
        }
        let word = |n: usize| -> Result<u32> {
            Ok(u32::from_le_bytes(self.bytes[self.selections[n].output.clone()]
                .try_into().map_err(|_| EINVAL)?))
        };
        // Fixture-scoped observed entry selectors, not a general graphics ABI.
        let base = mmu::G15_GART_RANGE5.start;
        let vs_entry = base.checked_add(u64::from(word(3)?) << 6).ok_or(EINVAL)?;
        let fs_entry = base.checked_add(u64::from(word(4)?) << 6).ok_or(EINVAL)?;
        let body = |n: usize, entry: u64, relative: usize| -> Result<u64> {
            let s = &self.selections[n];
            let off = usize::try_from(entry.checked_sub(s.gpuva).ok_or(EINVAL)?)
                .map_err(|_| EINVAL)?.checked_add(relative).ok_or(EINVAL)?;
            let b = self.bytes[s.output.clone()].get(off..off.checked_add(10).ok_or(EINVAL)?)
                .ok_or(EINVAL)?;
            if b[..2] != [0x77, 0x01] { return Err(EINVAL); }
            let raw = u64::from_le_bytes(b[2..].try_into().map_err(|_| EINVAL)?);
            let target = base.checked_add(((raw & 0x1_ffff_ff80) >> 7) << 6).ok_or(EINVAL)?;
            let aux = &self.selections[0];
            if target < aux.gpuva || target >= aux.gpuva + aux.len as u64 {
                return Err(EINVAL);
            }
            Ok(target)
        };
        for (n, entry, selected_len) in [(1, vs_entry, 96), (2, fs_entry, 48)] {
            let off = usize::try_from(entry.checked_sub(self.selections[n].gpuva)
                .ok_or(EINVAL)?).map_err(|_| EINVAL)?;
            if off.checked_add(selected_len).ok_or(EINVAL)? > self.selections[n].output.len() {
                return Err(EINVAL);
            }
        }
        let vs_body = body(1, vs_entry, 0x26)?;
        let fs_body = body(2, fs_entry, 8)?;
        let m = &mut self.bytes[self.meta.clone()];
        for (off, value) in [(64, vs_entry), (72, fs_entry), (80, vs_body), (88, fs_body),
            (96, vs_entry.checked_add(0x26).ok_or(EINVAL)?),
            (104, fs_entry.checked_add(8).ok_or(EINVAL)?), (16, 1)] {
            m[off..off + 8].copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

/// Narrow read token: completion keeps the same resources alive; consuming
/// this extra Arc at the first callback does not move or unmap a payload.
#[versions(AGX)]
#[allow(dead_code)]
pub(super) struct G15SelectedPayloadSnapshot {
    done: Arc<Mutex<Option<G15RenderPairFinal::ver>>>,
    prepared: G15PreparedPayloadSnapshot,
}

#[versions(AGX)]
#[allow(dead_code)]
impl G15SelectedPayloadSnapshot::ver {
    #[inline(never)]
    pub(super) fn capture(mut self, dev: &AsahiDevice, pipe: PipeType) -> Result {
        if !matches!(pipe, PipeType::Fragment) { return Err(EINVAL); }
        {
            let done = self.done.lock();
            let final_state = (&*done).as_ref().ok_or(EIO)?;
            if final_state.dump_ta_command != Some(self.prepared.ta) { return Err(EIO); }
            self.prepared.read(&final_state._resources)?;
        }
        // Never nest the final-state, lease, and debugfs locks.
        let mut last = dev.g15_render_last.lock();
        super::g15_render::G15RenderDump::append_selected(
            &mut *last, self.prepared.ta, &self.prepared.bytes)
    }
}

/// `g15_job_timing`: CLOCK_MONOTONIC ns of the latest render submit's entry
/// (one G15 job at a time, so the next build reads its own).
pub(crate) static G15_T_SUBMIT_IN: AtomicU64 = AtomicU64::new(0);

/// `g15_reseed_min_age_us` statistics: waits, total ns, max ns.
pub(crate) static G15_RETIRE_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// CLOCK_MONOTONIC ns of the latest render job's finish (`g15_min_gap_us`).
pub(crate) static G15_T_LAST_FIN: AtomicU64 = AtomicU64::new(0);

/// The ARM system counter (CNTVCT_EL0, 24 MHz), the clock of the firmware's
/// completion stamps.
pub(crate) fn g15_cntvct() -> u64 {
    let v: u64;
    // SAFETY: reading the virtual counter has no side effects.
    // 1 GHz on this machine (both counters); the firmware's stamps share its
    // epoch at 24 MHz: stamp = ticks * 24 / 1000.
    unsafe { core::arch::asm!("isb", "mrs {0}, cntpct_el0", out(reg) v) };
    v
}

/// CLOCK_MONOTONIC in ns, as userspace's clock_gettime reads it.
pub(crate) fn g15_now_ns() -> u64 {
    // SAFETY: plain time read.
    unsafe { kernel::bindings::ktime_get() as u64 }
}

/// `g15_sleep_until` statistics: sleeps, ns woken past the sleep target
/// (total, max), and spins.
pub(crate) static G15_AGE_SLEEP: [AtomicU64; 4] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Wait until `g15_now_ns()` reaches `ready_ns`: sleep with no timer slack
/// until `g15_retire_spin_us` before it, then spin the rest, so the CPU is
/// free for most of the wait without paying the full wake-up latency.
/// Process context only: every caller runs in a submit or teardown path
/// that may sleep. Oversleeping only delays the caller.
fn g15_sleep_until(ready_ns: u64) {
    let spin_ns = u64::from(*module_parameters::g15_retire_spin_us.value()) * 1000;
    let now = g15_now_ns();
    if ready_ns > now + spin_ns {
        let target = ready_ns - spin_ns;
        let us = (target - now) / 1000;
        if us > 0 {
            // SAFETY: sleeping is allowed in every caller's context.
            unsafe {
                kernel::bindings::usleep_range_state(
                    us as _,
                    us as _,
                    kernel::bindings::TASK_UNINTERRUPTIBLE,
                )
            };
            let late = g15_now_ns().saturating_sub(target);
            G15_AGE_SLEEP[0].fetch_add(1, Ordering::Relaxed);
            G15_AGE_SLEEP[1].fetch_add(late, Ordering::Relaxed);
            G15_AGE_SLEEP[2].fetch_max(late, Ordering::Relaxed);
        }
    }
    let now = g15_now_ns();
    if ready_ns > now {
        G15_AGE_SLEEP[3].fetch_add(1, Ordering::Relaxed);
        kernel::time::delay::udelay(kernel::time::Delta::from_micros(
            (ready_ns - now).div_ceil(1000) as i64,
        ));
    }
}

/// F2 containment (`g15_reseed_min_age_us`): the firmware keeps retiring the
/// previous render for ~100-300 us after its completion callback. Called right
/// after the device slot is taken, before anything is collected, allocated,
/// placed or reseeded, so nothing the previous render used is reused inside
/// that window. The firmware writes the finished 3D event control 26..187 us
/// after the callback, and seeding the channel's next state inside that
/// window hangs the next job; no completion field that holds across
/// workloads is known yet (research/g15-ship-goal.md, F3).
pub(crate) fn g15_wait_retire_age() {
    g15_wait_retire_age_us(*module_parameters::g15_reseed_min_age_us.value());
}

/// `g15_wait_retire_age` with an explicit age (compute has its own,
/// `g15_compute_reseed_min_age_us`).
pub(crate) fn g15_wait_retire_age_us(age_us: u32) {
    let age = u64::from(age_us.min(10_000)) * 1000;
    if age == 0 {
        return;
    }
    let ready = G15_T_LAST_FIN.load(Ordering::Acquire).saturating_add(age);
    let now = g15_now_ns();
    if ready > now {
        G15_RETIRE_WAITS[0].fetch_add(1, Ordering::Relaxed);
        G15_RETIRE_WAITS[1].fetch_add(ready - now, Ordering::Relaxed);
        G15_RETIRE_WAITS[2].fetch_max(ready - now, Ordering::Relaxed);
        g15_sleep_until(ready);
    }
}

/// G15 teardown/unbind arm (`g15_teardown_age_us`): wait until that long
/// after the last job's completion before a teardown or unmap proceeds (the
/// previous job's work can continue after its completion callback).
/// Counters: [waits, total ns, max ns] for debugfs.
pub(crate) static G15_TEARDOWN_AGE: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Renders whose 3D pass ran partial renders, and the partials they ran
/// (debugfs).
pub(crate) static G15_PARTIALS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Teardown claims, queue then Vm: [claims, smallest ns since the last
/// job's completion, claims under 500 us, claims under 2 ms] (debugfs).
pub(crate) static G15_TEARDOWN_GAP: [[AtomicU64; 4]; 2] = [
    [AtomicU64::new(0), AtomicU64::new(u64::MAX), AtomicU64::new(0), AtomicU64::new(0)],
    [AtomicU64::new(0), AtomicU64::new(u64::MAX), AtomicU64::new(0), AtomicU64::new(0)],
];

/// Record how long after the last job's completion a teardown (`who`: 0
/// queue, 1 Vm) took the job slot.
pub(crate) fn g15_note_teardown_gap(who: usize) {
    let fin = G15_T_LAST_FIN.load(Ordering::Acquire);
    let Some(g) = G15_TEARDOWN_GAP.get(who) else {
        return;
    };
    if fin == 0 {
        return;
    }
    let gap = g15_now_ns().saturating_sub(fin);
    g[0].fetch_add(1, Ordering::Relaxed);
    g[1].fetch_min(gap, Ordering::Relaxed);
    if gap < 500_000 {
        g[2].fetch_add(1, Ordering::Relaxed);
    }
    if gap < 2_000_000 {
        g[3].fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn g15_wait_teardown_age() {
    let age = u64::from((*module_parameters::g15_teardown_age_us.value()).min(10_000)) * 1000;
    if age == 0 {
        return;
    }
    let ready = G15_T_LAST_FIN.load(Ordering::Acquire).saturating_add(age);
    let now = g15_now_ns();
    if ready > now {
        G15_TEARDOWN_AGE[0].fetch_add(1, Ordering::Relaxed);
        G15_TEARDOWN_AGE[1].fetch_add(ready - now, Ordering::Relaxed);
        G15_TEARDOWN_AGE[2].fetch_max(ready - now, Ordering::Relaxed);
        g15_sleep_until(ready);
    }
}

/// Pair state handed to the completion callbacks.
#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
struct G15RenderPairFinal {
    dev: AsahiDevRef,
    job_id: u64,
    remaining: u32,
    error: Option<WorkError>,
    /// Inline completion stamps read from the commands at completion
    /// (TA +0x900, 3D +0xc48: SKU timing +0x08). Dump only.
    ta_complete: u64,
    frag_complete: u64,
    /// `g15_job_timing` CPU stamps (ns): submit in, slot taken, published,
    /// TA callback, 3D callback.
    t: [u64; 5],
    /// The same as system counter ticks: published, TA callback, 3D callback.
    c: [u64; 3],
    /// 3D +0xb64 `tvb_overflow_count` at completion (the kernel zeroes it
    /// when it builds the command), logged; it stays 0 on G15.
    frag_tvb_overflow: u32,
    /// 3D +0xb74: partial renders the firmware ran for the pass (native
    /// capture), logged.
    frag_partials: u32,
    /// This job wrote the current G15RDMP1 dump; its first record is the
    /// TA command at this FWVA. The completion values are appended to it.
    dump_ta_command: Option<u64>,
    /// W8f: dropped uncalled (the pair never completes), it clears `busy`
    /// before `job_slot` frees the device slot, as `finish` does.
    user_busy: Option<G15UserBusy>,
    job_slot: Option<G15JobSlot>,
    reservation: Arc<gpu::G15SubmissionReservation>,
    fence: UserFence<super::JobFence::ver>,
    channels: [Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>; 2],
    // Dropped last, after both pipes retired.
    /// GPU start (+0) and end (+8), written by the firmware.
    timing: Arc<G15RenderTimingRecord>,
    /// The queue's TVB buffer, for the watchdog snapshot.
    snapshot_buffer: crate::buffer::Buffer::ver,
    /// C53: pre-publication leaf PTE cache plus the retained TPC view.
    tvb_pa_probe: Option<G15TvbPaProbe>,
    _resources: KBox<G15RenderResources>,
}

#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
impl G15RenderPairFinal::ver {
    /// Returns the device slot; the caller frees it after the last pipe's
    /// leases (K7).
    fn finish(mut self) -> Option<G15JobSlot> {
        let state = |c: &Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>| {
            let slot = c.lock();
            (&*slot).as_ref().map(|c| c.transport_state())
        };
        let (ta_state, frag_state) = (state(&self.channels[0]), state(&self.channels[1]));
        let retired = |s: &Option<Result<crate::buffer::G15ChannelTransportState>>| {
            // Row 15: with renders in flight the next pass may already sit on
            // both rings; this pass's stamps have signalled.
            matches!(s, Some(Ok(s)) if s.doneptr == s.wptr || super::g15_overlap_enabled())
        };
        let verified = self.error.is_none() && retired(&ta_state) && retired(&frag_state);
        if self.frag_partials > 0 {
            G15_PARTIALS[0].fetch_add(1, Ordering::Relaxed);
            G15_PARTIALS[1].fetch_add(u64::from(self.frag_partials), Ordering::Relaxed);
        }
        if self.error.is_some() || crate::debug::g15_verbose() {
        dev_info!(
            self.dev.as_ref(),
            "J613 G15 render completion job={} error={:?} ta={:?} frag={:?} verified={} tvb_overflow={} partials={}\n",
            self.job_id,
            self.error,
            ta_state,
            frag_state,
            verified,
            self.frag_tvb_overflow,
            self.frag_partials
        );
        }
        // Diagnostic: the UMA page-pool rings after the pass (their
        // cursors in dynamic_state show the pages the pass took and gave
        // back; natively they advance every job).
        if !crate::debug::g15_verbose() {
        } else if let Some(gpu) = (*self.dev).gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
            for (id, d) in gpu.g15_uma_descriptors_in_use() {
                dev_info!(
                    self.dev.as_ref(),
                    "J613 G15 render job={} uma descriptor {}: {:x?}\n",
                    self.job_id,
                    id,
                    d
                );
            }
        }
        // The pass's GPU start/end are in its timing record (TA +0x8b0, 3D
        // +0xbf8/+0xc00). Reported as read; 0 only means "not written".
        let (gpu_start, gpu_end) = self.timing.read();
        if let Some(probe) = self.tvb_pa_probe.as_ref() {
            probe.log(&self.dev, self.job_id);
        }
        G15_T_LAST_FIN.store(g15_now_ns(), Ordering::Release);
        // G2 diagnostic (`g15_fw_sched_probe`): how far the PM walked the TVB
        // free-page list (entries no longer holding the kernel's initial
        // page IDs), and the live BufferInfo words, for the first 400 renders.
        if *module_parameters::g15_fw_sched_probe.value() != 0 && self.job_id < 400 {
            let tvb = self._resources.queue().tvb();
            if let Some(list) = tvb.page_list_bytes() {
                let mut ids = KVec::new();
                for id in tvb.ids() {
                    let _ = ids.push(id, GFP_KERNEL);
                }
                // The CPU alias is write-back; the GPU writes uncached. The
                // kernel last wrote the list at queue creation and cleaned it
                // (pre snapshot), so clean+invalidate loses nothing.
                super::g15_resources::g15_clean_to_poc(list.as_ptr() as usize, list.len());
                let mut changed = 0usize;
                let mut first = usize::MAX;
                let mut last = 0usize;
                for (i, w) in list.chunks_exact(4).take(ids.len() * crate::buffer::PAGES_PER_BLOCK).enumerate() {
                    // SAFETY: inside the CPU-mapped list.
                    let v = unsafe { core::ptr::read_volatile(w.as_ptr() as *const u32) };
                    let block = i / crate::buffer::PAGES_PER_BLOCK;
                    let want = ids.get(block).map(|&b| b + (i % crate::buffer::PAGES_PER_BLOCK) as u32);
                    if Some(v) != want {
                        changed += 1;
                        first = first.min(i);
                        last = i;
                    }
                }
                let first = if first == usize::MAX { 0 } else { first };
                // C9 (`g15_fw_sched_probe=2`): the list's first 64 entries
                // after this render (= before the next one).
                if *module_parameters::g15_fw_sched_probe.value() == 2 {
                    g15_page_list_rows("post", list);
                }
                dev_info!(
                    self.dev.as_ref(),
                    "G15 tvb job={} verified={} pagelist changed={} first={} last={} info={:x?}\n",
                    self.job_id, verified, changed, first, last,
                    &self.snapshot_buffer.g15_info_words()[..24]
                );
            }
            // `g15_fw_sched_probe=2`: the non-zero 16-byte lines of the
            // first TVB blocks (tile lists and vertex data).
            if *module_parameters::g15_fw_sched_probe.value() == 2 {
                let tvb = self._resources.queue().tvb();
                let mut lines = 0usize;
                for i in 0..4 {
                    let Some((id, b)) = tvb.block_bytes(i) else { break };
                    for (j, l) in b.chunks_exact(16).enumerate() {
                        let mut w = [0u32; 4];
                        for (k, x) in w.iter_mut().enumerate() {
                            // SAFETY: inside the CPU-mapped block.
                            *x = unsafe { core::ptr::read_volatile((l.as_ptr() as *const u32).add(k)) };
                        }
                        if w != [0; 4] && lines < 3000 {
                            lines += 1;
                            dev_info!(self.dev.as_ref(), "G15 tvbdump job={} page={:#x} +{:#06x}: {:08x} {:08x} {:08x} {:08x}\n",
                                self.job_id, id, j * 16, w[0], w[1], w[2], w[3]);
                        }
                    }
                }
            }
            // PM record words +0x10 / +0x48 of every record (native: both 9
            // after TA for the hotspot), and the first scene-stats words.
            {
                let pm = self._resources.queue().pm();
                if let Ok(pool) = pm.pool_bytes() {
                    let rd = |o: usize| -> u32 {
                        if o + 4 > pool.len() {
                            return 0;
                        }
                        // SAFETY: inside the CPU-mapped pool.
                        unsafe { core::ptr::read_volatile(pool.as_ptr().add(o) as *const u32) }
                    };
                    for i in 0..36u32 {
                        let o = crate::buffer::g15_j615_pm_record_offset(i) as usize;
                        let (a, b) = (rd(o + 0x10), rd(o + 0x48));
                        if a != 0 || b != 0 {
                            dev_info!(self.dev.as_ref(), "G15 pm job={} record {} +10={:#x} +48={:#x}\n", self.job_id, i, a, b);
                        }
                    }
                }
                let st = pm.scene_stats_bytes();
                let mut w = [0u32; 32];
                for (k, x) in w.iter_mut().enumerate() {
                    if (k + 1) * 4 <= st.len() {
                        // SAFETY: inside the CPU-mapped scene stats.
                        *x = unsafe { core::ptr::read_volatile((st.as_ptr() as *const u32).add(k)) };
                    }
                }
                dev_info!(self.dev.as_ref(), "G15 pm job={} scene stats {:x?}\n", self.job_id, w);
            }
            for (name, b) in self._resources.tile_state() {
                let Ok(b) = b else { continue };
                let mut nz = KVec::new();
                let mut count = 0usize;
                for (i, w) in b.chunks_exact(4).enumerate() {
                    // SAFETY: inside the CPU-mapped resource.
                    let v = unsafe { core::ptr::read_volatile(w.as_ptr() as *const u32) };
                    if v != 0 {
                        count += 1;
                        if nz.len() < 48 {
                            let _ = nz.push((i * 4, v), GFP_KERNEL);
                        }
                    }
                }
                dev_info!(
                    self.dev.as_ref(),
                    "G15 tvb job={} {} len={:#x} nonzero={} first={:x?}\n",
                    self.job_id, name, b.len(), count, &nz[..]
                );
            }
        }
        // G2: all 14 R9 fixed sections stay zero before and after both
        // passing and failing renders (g2payload-113507).
        if *module_parameters::g15_persist_audit.value() != 0 && self.job_id < 64 {
            if let Some(p) = self._resources.persistent_fixed() {
                for (i, first, last, count) in p.dirty().iter() {
                    dev_info!(self.dev.as_ref(), "G15 persist audit job={} section {} dirty: +{:#x}..+{:#x}, {} bytes\n", self.job_id, i, first, last, count);
                }
            }
        }
        if *module_parameters::g15_job_timing.value() == 1 {
            let t = self.t;
            dev_info!(
                self.dev.as_ref(),
                "G15T job={} in={} slot={} pub={} ta={} frag={} fin={} gpu_start={} gpu_end={} ta_stamp={} frag_stamp={} cpub={} cta={} cfrag={}\n",
                self.job_id, t[0], t[1], t[2], t[3], t[4], g15_now_ns(),
                gpu_start, gpu_end, self.ta_complete, self.frag_complete,
                self.c[0], self.c[1], self.c[2]
            );
        }
        if let Some(ta_command) = self.dump_ta_command {
            let mut last = (*self.dev).g15_render_last.lock();
            let appended = super::g15_render::G15RenderDump::append_scalars(
                &mut *last,
                ta_command,
                &[
                    ("done.gpu_start", gpu_start),
                    ("done.gpu_end", gpu_end),
                    ("done.ta_complete", self.ta_complete),
                    ("done.frag_complete", self.frag_complete),
                ],
            );
            if let Err(err) = appended {
                dev_err!(
                    self.dev.as_ref(),
                    "J613 G15 render job={}: completion dump append failed: {:?}\n",
                    self.job_id,
                    err
                );
            }
        }
        if *module_parameters::g15_pb_bind.value() & 1 != 0 {
            self.snapshot_buffer.g15_set_last_id(-1);
        }
        if let Some(busy) = self.user_busy.take() {
            busy.complete(gpu_start, gpu_end, if verified { 0 } else { EIO.to_errno() });
        }
        if let Some(gpu) = (*self.dev).gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
            gpu.g15_release_submission(&self.reservation);
            gpu.g15_note_completion(!verified);
        }
        let G15RenderPairFinal::ver {
            job_slot,
            fence,
            error,
            ..
        } = self;
        if let Some(err) = error {
            fence.set_error(err.into());
        } else if !verified {
            fence.set_error(EIO);
        }
        job_slot
    }
}

#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
impl G15RenderPairFinal::ver {
/// Completion callback for one pipe of the pair. `timing` is the CPU
/// address of the pipe's command SKU timing state.
fn callback(
    done: Arc<Mutex<Option<G15RenderPairFinal::ver>>>,
    leases: G15RenderLeaseSlot::ver,
    timing: G15CommandTiming,
) -> impl FnOnce(Option<WorkError>) + Send + Sync + 'static {
    move |error| {
        let stamp = timing.read();
        let last = {
            let mut guard = done.lock();
            match (&mut *guard).as_mut() {
                Some(state) => {
                    if state.error.is_none() {
                        state.error = error;
                    }
                    match timing.pipe {
                        PipeType::Vertex => {
                            state.ta_complete = stamp;
                            gpu::G15_SERIAL_TA_FAILED.store(error.is_some(), Ordering::Release);
                            gpu::G15_SERIAL_TA_RETIRED.store(true, Ordering::Release);
                            state.t[3] = g15_now_ns();
                            state.c[1] = g15_cntvct();
                            // C9: the page list at TA retirement, the same
                            // phase in passing and failing renders.
                            if *module_parameters::g15_fw_sched_probe.value() == 2 {
                                let frag_done = state.remaining < 2;
                                pr_info!("G15 pagelist job={} phase=ta-callback frag_already_done={} bufinfo={:x?}\n",
                                    state.job_id, u32::from(frag_done), state.snapshot_buffer.g15_info_words());
                                if let Some(list) = state._resources.queue().tvb().page_list_bytes() {
                                    g15_page_list_rows("ta", list);
                                }
                            }
                        }
                        _ => {
                            state.frag_complete = stamp;
                            state.t[4] = g15_now_ns();
                            state.c[2] = g15_cntvct();
                            state.frag_tvb_overflow = timing.read_overflow();
                            state.frag_partials = timing.read_partials();
                        }
                    }
                    state.remaining -= 1;
                    if state.remaining == 0 {
                        guard.take()
                    } else {
                        None
                    }
                }
                None => None,
            }
        };
        let job_slot = last.and_then(|state| state.finish());
        // This pipe's command retired: return its leases. This drops the
        // command's fence reference; for the last pipe it signals the fence.
        let leases = leases.lock().take();
        core::mem::drop(leases);
        // K7: free the device slot last, once both pipes returned their
        // leases, so a waiting submit finds the channels released.
        core::mem::drop(job_slot);
    }
}
}

/// Whether this render is relinked (G2): `g15_relink=2` every render,
/// `g15_relink=1` only renders Mesa marked `DRM_ASAHI_RENDER_G15_LONG_LISTS`.
/// Row 15 (`g15_render_inflight` > 1): whether this render may join renders
/// of its queue that are still in flight, and the queue's join key. Only a
/// Mesa render with its own target (nothing for READBACK) whose fixed
/// sections are the VM's persistent set; no relinker or serial TA -> 3D
/// (both work on per-queue state between the two commands), no dump or
/// dry run.
pub(crate) fn g15_render_join(user: &G15UserRender, status: &Arc<G15UserStatus>) -> G15Join {
    let p = |v: &u32| *v != 0;
    let ok = super::g15_render_inflight_limit() > 1
        && user.user_rt().is_some()
        && user.sections_zeroed()
        && p(module_parameters::g15_persist_fixed.value())
        && !p(module_parameters::g15_render_payload_dump.value())
        && !p(module_parameters::g15_render_serial.value())
        && !p(module_parameters::g15_render_dump.value())
        && !p(module_parameters::g15_render_dry_run.value())
        && !g15_relink_wanted(user);
    if ok {
        G15Join::Render(Arc::as_ptr(status) as u64)
    } else {
        G15Join::No
    }
}

pub(crate) fn g15_relink_wanted(user: &G15UserRender) -> bool {
    match *module_parameters::g15_relink.value() {
        0 => false,
        1 => user.long_lists(),
        _ => true,
    }
}

/// Where one command's firmware SKU timing state
/// (`fw::job::raw::G15SkuTimingState`) lives in its CPU-mapped command
/// object. Its completion stamp goes to the dump only.
#[derive(Clone, Copy)]
struct G15CommandTiming {
    pipe: PipeType,
    /// CPU address of the timing state; 0 if unavailable.
    addr: usize,
    /// CPU address of the 3D command's `tvb_overflow_count`; 0 for TA.
    overflow_addr: usize,
    /// CPU address of the 3D command's partial render count; 0 for TA.
    partials_addr: usize,
}

impl G15CommandTiming {
    /// Completion stamp (+0x08) of either pipe's command.
    fn read(&self) -> u64 {
        let off = core::mem::offset_of!(fw::job::raw::G15SkuTimingState, complete_timestamp);
        let addr = self.addr + off;
        if self.addr == 0 || addr % 8 != 0 {
            return 0;
        }
        // SAFETY: the callback runs from `SubmittedWork::complete()`, while
        // the WorkQueue still owns this command object; its CPU mapping is
        // valid and the firmware has finished with the command.
        unsafe { core::ptr::read_volatile(addr as *const u64) }
    }

    /// The 3D command's `tvb_overflow_count` (+0xb64), 0 for TA.
    fn read_overflow(&self) -> u32 {
        if self.overflow_addr == 0 || self.overflow_addr % 4 != 0 {
            return 0;
        }
        // SAFETY: as for `read`.
        unsafe { core::ptr::read_volatile(self.overflow_addr as *const u32) }
    }

    /// The 3D command's partial render count (+0xb74), 0 for TA.
    fn read_partials(&self) -> u32 {
        if self.partials_addr == 0 || self.partials_addr % 4 != 0 {
            return 0;
        }
        // SAFETY: as for `read`.
        unsafe { core::ptr::read_volatile(self.partials_addr as *const u32) }
    }
}

#[allow(dead_code)]
fn engine_inputs(
    l: &G15RenderLeases,
    evctl_fwva: u64,
    stamp_fwva: u64,
    fw_stamp_fwva: u64,
    stamp_value: u32,
    stamp_slot: u32,
    event_seq: u64,
) -> Result<G15EngineInputs> {
    Ok(G15EngineInputs {
        evctl_fwva,
        evctl_index: l.evctl_index,
        state_sequence: l.state_sequence,
        sku_slot_fwva: l.sku_slot_fwva,
        sku_slot_bytes: l.sku_slot_bytes,
        channel_state_fwva: l.channel_state_fwva,
        firmware_state_fwva: l.firmware_state_fwva,
        command_region_fwva: l.command_region_fwva,
        uma: G15UmaFields {
            page_pool_state_fwva: l.uma.page_pool_state_fwva,
            prepared: l.uma.prepared,
            min_pool_size: l.uma.min_pool_size,
            ideal_pool_size: l.uma.ideal_pool_size,
        },
        hwmetrics_fwva: l.hwmetrics_fwva,
        stamp_fwva,
        fw_stamp_fwva,
        stamp_value,
        stamp_slot,
        event_seq: u32::try_from(event_seq)?,
    })
}

/// The TA and 3D channel slots of a queue (W5).
#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
pub(super) type G15RenderChannels =
    [Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>; 2];

/// What `g15_prepare_user_render` set up before the job exists.
#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
pub(super) struct G15PreparedRender {
    /// The parsed kernel profile of the user input, shared with the queue's
    /// profile cache (row 19).
    pub(super) profile: Arc<G15CachedProfile>,
    pub(super) channels: G15RenderChannels::ver,
    /// Fixed-VA sections, already mapped: (section index, resource).
    pub(super) fixed: KVec<(usize, G15Resource)>,
    /// F2: the VM's persistent R9 fixed sections instead of `fixed`.
    pub(super) persistent: Option<Arc<G15PersistentFixed>>,
}


/// I09 R3: the USER_REGS override table, boxed. Not inlined: keeps the
/// table out of `g15_build_render_pair`'s frame.
#[inline(never)]
fn boxed_user_reg_overrides(
    f: &crate::render_input::G15UserRegFields,
) -> Result<KVec<fw::g15_render::G15RegOverride>> {
    let mut overrides =
        KVec::with_capacity(fw::g15_render::G15_USER_REG_COUNT + 6, GFP_KERNEL)?;
    overrides.extend_from_slice(&fw::g15_render::g15_user_reg_overrides(f), GFP_KERNEL)?;
    for (eot, program) in [(false, f.bg), (true, f.eot)] {
        if let Some(program) = program {
            let regs = fw::g15_render::g15_user_tile_program_overrides(eot, program);
            overrides.extend_from_slice(&regs, GFP_KERNEL)?;
        }
    }
    if let Some([scissor, dbias]) = f.isp_arrays {
        for (reg, value) in [(0x15109, scissor), (0x15101, dbias)] {
            overrides.push(
                fw::g15_render::G15RegOverride {
                    reg: fw::g15_render::G15RegRef {
                        engine: fw::g15_render::G15Engine::Frag,
                        reg,
                    },
                    value,
                    mask: u64::MAX,
                },
                GFP_KERNEL,
            )?;
        }
    }
    Ok(overrides)
}

/// `kp.render(dry_run, trial_enabled)`, boxed: the view is kept for the
/// whole submit.
#[inline(never)]
fn render_profile(
    kp: &G15KernelProfile,
    dry_run: bool,
    trial_enabled: bool,
) -> Result<KBox<fw::g15_render::G15RenderProfile<'_>>> {
    Ok(KBox::new(kp.render(dry_run, trial_enabled)?, GFP_KERNEL)?)
}

/// `Arc::pin_init(new_mutex!(t, name), GFP_KERNEL)` with the caller's lock
/// name and class. Not inlined: `t` (leases, the pair state) is moved in
/// once instead of through several inlined initializer copies.
#[inline(never)]
fn arc_mutex<T>(
    t: T,
    name: &'static kernel::str::CStr,
    key: core::pin::Pin<&'static kernel::sync::LockClassKey>,
) -> Result<Arc<Mutex<T>>> {
    Arc::pin_init(Mutex::new(t, name, key), GFP_KERNEL)
}

/// Row 19: a parsed kernel profile and the bytes it came from. A queue keeps
/// its last one and reuses it while the submitted bytes are unchanged:
/// parsing and validating the ~3 KiB profile took about 40 us of CPU per
/// render, a quarter of a small render's submit (glmark2 `clear`).
pub(crate) struct G15CachedProfile {
    blob: KVec<u8>,
    /// Whether TA 0x1c880 was relocated to a user VDM stream (I09 R1).
    vdm: bool,
    /// Boxed: it is ~3 KiB and would otherwise sit in every submit frame
    /// down to the allocators.
    pub(super) profile: KBox<G15KernelProfile>,
    /// The rendered profile passed `G15RenderProfile::validate` outside a
    /// dry run and without the trial switch. Validation reads nothing but
    /// the profile, so it need not run again for the same profile.
    validated: AtomicBool,
}

/// The cache slot a queue owns (`Queue::g15_profile_cache`).
pub(crate) type G15ProfileCache = Arc<Mutex<Option<Arc<G15CachedProfile>>>>;

/// Parse `blob` straight into a heap profile, never a by-value one: the
/// profile is ~3 KiB.
#[inline(never)]
fn parse_kernel_profile(blob: &[u8]) -> Result<KBox<G15KernelProfile>> {
    let mut p = KBox::write(KBox::new_uninit(GFP_KERNEL)?, G15KernelProfile::blank());
    p.parse_into(blob)?;
    Ok(p)
}

#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
impl super::Queue::ver {
    /// Before the job exists: map the fixed-VA sections, then assemble or
    /// reuse this queue's TA and 3D channels from the profile's W5
    /// constructor values.
    ///
    /// Fixed sections go first so the per-render kernel objects (channels,
    /// UMA pool, PM, TVB, render target) allocate around them. Objects the
    /// queue or an earlier submit already placed in the same VM are not
    /// moved: a collision with one of them fails with EBUSY.
    pub(super) fn g15_prepare_user_render(
        &self,
        gpu: &gpu::GpuManager::ver,
        user: &G15UserRender,
    ) -> Result<G15PreparedRender::ver> {
        #[ver(G != G15)]
        {
            let _ = (gpu, user);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
        g15_stage_begin();
        let cached = self.g15_cached_profile(user)?;
        let profile: &G15KernelProfile = &cached.profile;
        g15_stage(format_args!(
            "prepare: profile parsed (evidence_only={})",
            profile.evidence_only()
        ))?;
        // Evidence-only blobs never get past a dry run; refuse them before
        // anything is allocated. The submit re-checks with its own read.
        if profile.evidence_only() && *module_parameters::g15_render_dry_run.value() == 0 {
            return Err(EINVAL);
        }
        // Likewise a TRIAL blob outside a dry run without the trial switch.
        if profile.trial()
            && *module_parameters::g15_render_dry_run.value() == 0
            && *module_parameters::g15_render_trial.value() == 0
        {
            return Err(EINVAL);
        }
        if profile.evidence_only() {
            // Dry run of an evidence blob with unknown required items: dump
            // which ones (G15RDMP1 scalars "unres.<name>" = 0) instead of
            // building, before anything is allocated.
            let missing = profile.missing_required()?;
            if !missing.is_empty() {
                let mut d = super::g15_render::G15RenderDump::new()?;
                for name in missing.iter() {
                    let mut n = KVec::new();
                    n.extend_from_slice(b"unres.", GFP_KERNEL)?;
                    n.extend_from_slice(name.as_bytes(), GFP_KERNEL)?;
                    d.scalar(core::str::from_utf8(&n).map_err(|_| EINVAL)?, 0)?;
                }
                *(*self.dev).g15_render_last.lock() = d.finish();
                dev_info!(
                    self.dev.as_ref(),
                    "J613 G15 render: evidence-only profile, {} required item(s) unresolved; list in debugfs asahi/g15_render_last\n",
                    missing.len()
                );
                return Err(ECANCELED);
            }
        }
        // I09 R1 (HYBRID): check the user VDM stream before anything is
        // allocated, then let TA 0x1c880 relocate to it.
        if let Some(vdm) = user.user_vdm() {
            // The relocation was applied when the profile was parsed
            // (`g15_cached_profile`); the check reads only the VA windows.
            self.g15_check_user_vdm(profile, vdm)?;
            g15_stage(format_args!(
                "prepare: user VDM stream {:#x} checked, TA 0x1c880 = offset {:#x}",
                vdm,
                vdm - G15_RENDER_CONTEXT.start
            ))?;
        }
        // I09 R3: every register USER_REGS writes must be N in the profile.
        if let Some(fields) = user.user_regs() {
            profile.check_user_regs(fields)?;
            g15_stage(format_args!(
                "prepare: R3 user registers checked ({}x{}, ppp_ctrl {:#x}, zls_ctrl {:#x})",
                fields.width_px, fields.height_px, fields.ppp_ctrl, fields.zls_ctrl
            ))?;
        }
        // I09 R5: the user render target, checked as early.
        if let Some(rt) = user.user_rt() {
            self.g15_check_user_rt(profile, rt.base, rt.size)?;
            g15_stage(format_args!(
                "prepare: user render target {:#x} ({:#x} bytes) checked",
                rt.base, rt.size
            ))?;
        }
        let kp = profile;
        let mut fixed = KVec::new();
        let mut persistent = None;
        let persist = user.sections_zeroed()
            && *module_parameters::g15_persist_fixed.value() != 0
            && *module_parameters::g15_render_payload_dump.value() == 0;
        if user.sections().iter().any(|s| s.fixed) {
            let dev: &AsahiDevice = &self.dev;
            let windows_owner = self.inner.g15_render_windows.as_ref().ok_or(EINVAL)?.clone();
            // Row 15: a render that may join renders of its queue reuses the
            // VM's persistent fixed set as it is; nothing is reclaimed, so it
            // need not wait for the jobs in flight.
            let reuse = g15_render_join(user, &self.inner.g15_user_status) != G15Join::No
                && windows_owner.lock().persistent_fixed.as_ref().is_some_and(|p| p.matches(user));
            if !reuse {
                // The previous render of this VM holds the same fixed VAs
                // until it completes. Wait until no G15 job is in flight (a
                // job frees its resources before it releases the slot), then
                // reclaim them.
                core::mem::drop(G15JobSlot::acquire(dev, self.inner.g15_vm_id, G15Join::No)?);
                g15_wait_retire_age();
            }
            let mut windows = windows_owner.lock();
            windows.ensure(dev, &self.vm, kp.windows())?;
            if !reuse {
                windows.collect_garbage();
            }
            g15_stage(format_args!("prepare: VA windows ensured, garbage collected"))?;
            if persist {
                persistent = windows.persistent_fixed.clone().filter(|p| p.matches(user));
            }
            if reuse && persistent.is_none() {
                // Only this VM's own submits replace the set; one with a
                // different layout raced this one. Mesa's layout is fixed.
                return Err(EAGAIN);
            }
            if persistent.is_none() && windows.persistent_fixed.take().is_some() {
                // A different layout (or the knob off): the old set was just
                // released (no job holds it: the slot wait above saw every
                // job retire, and a job drops its resources before the
                // slot). Collect again so its ranges are free before the
                // new placement. Zeroed inputs are kernel built-in only, so
                // index, VA and length imply the role and class.
                windows.collect_garbage();
            }
            let heaps = G15RenderHeaps {
                dev,
                range5_code: &self.inner._g15_range5_code,
                range5_ppl308: &self.inner._g15_range5_ppl308,
                range5_uncached: &self.inner._g15_range5_uncached,
                range5_cached: &self.inner._g15_range5_cached,
                range5_prime_code: &self.inner._g15_range5_prime_code,
                range5_prime_ppl308: &self.inner._g15_range5_prime_ppl308,
                bank1: &self.inner._g15_shared_bank1,
                mapping_notifier: &self.inner._g15_mapping_notifier,
                windows: &windows.windows,
                vm: Some(&self.vm),
            };
            for (index, s) in user.sections().iter().enumerate() {
                if persistent.is_some() {
                    break;
                }
                let Some(va) = s.fixed_va() else { continue };
                let class = kp.placement(s.role, s.len(), s.align).class;
                // Exactly the profile's native class for this role: USC
                // launcher pages are RW, shader bodies RO executable, PPP
                // RW and auxiliary data RO (AuxData) or RW (AuxDataRw),
                // each under its own role.
                let res = heaps.alloc_fixed(
                    class,
                    va,
                    s.len(),
                    G15FixedUse::Native,
                    "user section",
                )?;
                let (va, len) = (res.gpu_va(), res.len());
                fixed.push((index, res), GFP_KERNEL)?;
                g15_stage(format_args!(
                    "prepare: fixed section {} ({:?}) placed {:#x}+{:#x}",
                    index, s.role, va, len
                ))?;
            }
            if persist && persistent.is_none() && !fixed.is_empty() {
                // First R9 render of this VM: clear with ordinary stores (a
                // DC ZVA memset is not seen by the GPU; F2) and keep them.
                let mut vas = KVec::with_capacity(fixed.len(), GFP_KERNEL)?;
                let mut res = KVec::with_capacity(fixed.len(), GFP_KERNEL)?;
                for (index, mut r) in core::mem::take(&mut fixed).into_iter() {
                    r.zero_with_stores()?;
                    vas.push((index, r.gpu_va(), r.len()), GFP_KERNEL)?;
                    res.push(r, GFP_KERNEL)?;
                }
                let res = KBox::pin_init(new_mutex!(res, "g15_persistent_fixed"), GFP_KERNEL)?;
                let p = Arc::new(G15PersistentFixed { vas, _res: res }, GFP_KERNEL)?;
                windows.persistent_fixed = Some(p.clone());
                persistent = Some(p);
            }
        }
        g15_stage(format_args!("prepare: all fixed sections placed; TA channel ensure next"))?;
        let ta = super::g15_channel::G15RenderChannel::ver::ensure(
            self,
            gpu,
            &kp.pipe(PipeType::Vertex)?,
        )?;
        g15_stage(format_args!("prepare: TA channel ensured"))?;
        let frag = super::g15_channel::G15RenderChannel::ver::ensure(
            self,
            gpu,
            &kp.pipe(PipeType::Fragment)?,
        )?;
        g15_stage(format_args!("prepare: 3D channel ensured; prepare done"))?;
        Ok(G15PreparedRender::ver {
            profile: cached.clone(),
            channels: [ta, frag],
            fixed,
            persistent,
        })
        }
    }

    /// Row 19: this queue's parsed profile for `user`, from the cache when
    /// the profile bytes (and the user-VDM relocation) match the last one.
    fn g15_cached_profile(&self, user: &G15UserRender) -> Result<Arc<G15CachedProfile>> {
        let blob = user.profile_blob();
        let vdm = user.user_vdm().is_some();
        let use_cache = *module_parameters::g15_profile_cache.value() != 0;
        let mut slot = self.inner.g15_profile_cache.lock();
        if use_cache {
            if let Some(c) = slot.as_ref() {
                if c.vdm == vdm && c.blob[..] == blob[..] {
                    return Ok(c.clone());
                }
            }
        }
        let mut profile = parse_kernel_profile(blob)?;
        if vdm {
            profile.relocate_ta_vdm_base(G15_RENDER_CONTEXT.start)?;
        }
        let mut copy = KVec::with_capacity(blob.len(), GFP_KERNEL)?;
        copy.extend_from_slice(blob, GFP_KERNEL)?;
        let c = Arc::new(
            G15CachedProfile {
                blob: copy,
                vdm,
                profile,
                validated: AtomicBool::new(false),
            },
            GFP_KERNEL,
        )?;
        *slot = if use_cache { Some(c.clone()) } else { None };
        Ok(c)
    }

    /// I09 R1 (HYBRID render): `[base, base + G15_HYBRID_VDM_SPAN)` must be
    /// 4-byte aligned at `base`, inside the user part of the render-context
    /// aperture (from `DRM_ASAHI_G15_RENDER_CONTEXT_USER_START`), clear of
    /// the VM's kernel range and of its native VA windows (those created and
    /// those `kp` will create), and in VM_BIND READ mappings: the I05 K3
    /// checks. EINVAL otherwise. Like K3, it does not check what the stream
    /// addresses, and a racing unbind can still remove it after the check.
    /// Not inlined.
    #[inline(never)]
    fn g15_check_user_vdm(&self, kp: &G15KernelProfile, base: u64) -> Result {
        let range = base..base.checked_add(G15_HYBRID_VDM_SPAN).ok_or(EINVAL)?;
        // I09 R8: the user part of the aperture, as GET_PARAMS advertises.
        let ok = base & 3 == 0
            && uapi::DRM_ASAHI_G15_RENDER_CONTEXT_USER_START as u64 <= range.start
            && range.end <= G15_RENDER_CONTEXT.end
            && self.g15_user_range_ok(kp, &range, false)?;
        if !ok {
            dev_err!(
                self.dev.as_ref(),
                "G15 I09: user VDM stream {:#x}..{:#x} is not a VM_BIND READ mapping in the render context aperture\n",
                range.start,
                range.end
            );
            return Err(EINVAL);
        }
        Ok(())
    }

    /// I09 R5 (HYBRID render with a user render target): `[base, base +
    /// size)` must be clear of the VM's kernel range and of its native VA
    /// windows (those created and those `kp` will create), and in VM_BIND
    /// READ|WRITE mappings (the user range or the USC window). The command
    /// parser already checked alignment and size. EINVAL otherwise. As for
    /// the VDM stream, what the payload writes is not checked, and a racing
    /// unbind can still remove the target after the check. Not inlined.
    #[inline(never)]
    fn g15_check_user_rt(&self, kp: &G15KernelProfile, base: u64, size: u64) -> Result {
        let range = base..base.checked_add(size).ok_or(EINVAL)?;
        if !self.g15_user_range_ok(kp, &range, true)? {
            dev_err!(
                self.dev.as_ref(),
                "G15 I09: user render target {:#x}..{:#x} is not a VM_BIND READ|WRITE mapping outside the kernel VAs\n",
                range.start,
                range.end
            );
            return Err(EINVAL);
        }
        Ok(())
    }

    /// The I05 K3 checks shared by the HYBRID user ranges: `range` lies
    /// clear of the profile's native VA windows and the VM's kernel VAs and
    /// is bound READ (`writable`: READ|WRITE) throughout. Not inlined.
    #[inline(never)]
    fn g15_user_range_ok(
        &self,
        kp: &G15KernelProfile,
        range: &Range<u64>,
        writable: bool,
    ) -> Result<bool> {
        #[ver(G != G15)]
        {
            let _ = (kp, range, writable);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let overlaps = |r: &Range<u64>| range.start < r.end && r.start < range.end;
            if kp.windows().iter().any(|w| overlaps(&(w.start..w.end))) {
                return Ok(false);
            }
            let windows = self.inner.g15_render_windows.as_ref().ok_or(EINVAL)?;
            if !windows.lock().outside_kernel_vas(range) {
                return Ok(false);
            }
            if writable {
                self.vm.user_range_writable(range.clone())
            } else {
                self.vm.user_range_readable(range.clone())
            }
        }
    }
}

#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
impl super::QueueInner::ver {
    /// Build one G15 user render into `job` (see the module documentation).
    pub(super) fn g15_submit_user_render(
        &mut self,
        vm: &mmu::Vm,
        job: &mut Job<super::QueueJob::ver>,
        gpu: &gpu::GpuManager::ver,
        user: &G15UserRender,
        prepared: G15PreparedRender::ver,
        id: u64,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (vm, job, gpu, user, prepared, id);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let _m_fn = G15StageMark("submit fn locals all dropped (channel refs, profile)");
            let G15PreparedRender::ver {
                profile: kernel_profile,
                channels: [ta_channel, frag_channel],
                fixed,
                persistent,
            } = prepared;
            let kp: &G15KernelProfile = &kernel_profile.profile;
            // One read of each switch for the whole submit: they decide both
            // the evidence-only/TRIAL bypass and the publication decision
            // below, so neither can change mid-submit.
            let dry_run = *module_parameters::g15_render_dry_run.value() != 0;
            let trial_enabled = *module_parameters::g15_render_trial.value() != 0;
            let mut profile = render_profile(kp, dry_run, trial_enabled)?;
            if let Some(b) = kp.trial_binding() {
                // `b` is a core::fmt::Display (render_profile.rs is host-built).
                dev_info!(self.dev.as_ref(), "G15 render TRIAL {}\n", format_args!("{}", b));
            }
            // Row 19: a cached profile is validated once (outside dry runs and
            // the trial switch, whose views differ).
            let plain = !dry_run && !trial_enabled;
            if !(plain && kernel_profile.validated.load(Ordering::Acquire)) {
                profile.validate()?;
                if plain {
                    kernel_profile.validated.store(true, Ordering::Release);
                }
            }
            // The TA, 3D and pair builders below validate again; this
            // profile has passed.
            profile.checked = true;
            g15_stage(format_args!("submit: entry, profile rendered and validated"))?;
            // Program/USC addresses are offsets from the range-5 base
            // (0x100_0000_0000); VDM/TVB use their own range-1 window base,
            // which only the profile's relocations name.
            if self.usc_exec_base != mmu::G15_GART_RANGE5.start {
                return Err(EINVAL);
            }
            // K7: waits while any other G15 job is in flight. A job's
            // completion clears this queue's `busy` before it frees the slot,
            // so the check after the wait fails only on a lost guard.
            // Row 15: a render may join renders of its queue in flight.
            let join = g15_render_join(user, &self.g15_user_status);
            let slot = G15JobSlot::acquire(&self.dev, self.g15_vm_id, join)?;
            let joined = slot.joined();
            job.g15_job_slot = Some(slot);
            if !joined {
                g15_wait_retire_age();
            }
            let t_slot = g15_now_ns();
            if !joined && self.g15_user_status.busy.load(Ordering::Acquire) != 0 {
                return Err(EBUSY);
            }
            g15_stage(format_args!("submit: job slot acquired"))?;

            let dev: &AsahiDevice = &self.dev;
            let _m_windows = G15StageMark("VA windows ref dropped");
            let windows_owner = self.g15_render_windows.as_ref().ok_or(EINVAL)?.clone();
            let mut windows = windows_owner.lock();
            windows.ensure(dev, vm, kp.windows())?;
            // Only allocations of retired jobs are garbage; this VM's renders
            // still in flight (row 15: joined) hold theirs.
            windows.collect_garbage();
            // Exited clients' windows need no G15 job in flight at all
            // (their unmap). Row 15: a render that joined renders of its
            // queue runs beside them, so it leaves the reap to the next
            // render that holds the slot alone, or to a teardown.
            if !joined {
                g15_reap_dead_windows(dev);
            } else {
                G15_JOINED_SKIPPED_GC.fetch_add(1, Ordering::Relaxed);
            }
            g15_stage(format_args!("submit: VA windows ensured, garbage collected"))?;
            let heaps = G15RenderHeaps {
                dev,
                range5_code: &self._g15_range5_code,
                range5_ppl308: &self._g15_range5_ppl308,
                range5_uncached: &self._g15_range5_uncached,
                range5_cached: &self._g15_range5_cached,
                range5_prime_code: &self._g15_range5_prime_code,
                range5_prime_ppl308: &self._g15_range5_prime_ppl308,
                bank1: &self._g15_shared_bank1,
                mapping_notifier: &self._g15_mapping_notifier,
                windows: &windows.windows,
                vm: Some(vm),
            };

            Self::g15_render_queue_state(
                &mut self.g15_render_queue,
                &self.buffer,
                &(*self.dev).g15_pb_slots,
                &heaps,
                kp,
            )?;
            let _m_queue_res = G15StageMark("queue resources ref dropped (queue keeps them)");
            let queue_res = self.g15_render_queue.as_ref().ok_or(EIO)?.res.clone();
            g15_stage(format_args!("submit: queue resources ready"))?;

            // Breadcrumb slot: declared here so it drops where the mark
            // always did; the stage arms it right before the allocation.
            let mut _m_res = None;
            let mut res = Self::g15_pass_resources(
                &mut self.g15_last_render_target,
                &heaps,
                &queue_res,
                kp,
                user,
                &mut _m_res,
            )?;
            g15_stage(format_args!("submit: pass resources built"))?;
            // I09 R5: no driver-owned target for a user render target.
            let rt = res.render_target();
            if let Some(rt) = rt.as_ref() {
                if rt.bytes_per_row() as usize != user.stride()
                    || rt.height() != u32::from(user.height())
                {
                    return Err(EINVAL);
                }
            }

            // W9 sections: place all (they may point at each other), then
            // copy and relocate each into its allocation. Fixed sections were
            // mapped at their native VA before anything else.
            let sections = user.sections();
            let mut section_vas = KVec::with_capacity(sections.len(), GFP_KERNEL)?;
            let mut payload_index = KVec::with_capacity(sections.len(), GFP_KERNEL)?;
            let _m_fixed = G15StageMark("unadopted fixed sections dropped");
            Self::g15_place_sections(
                &mut res,
                &heaps,
                kp,
                user,
                fixed,
                persistent.as_deref(),
                &mut section_vas,
                &mut payload_index,
            )?;
            // F2 discriminator (`g15_evict_kib`): write this much unrelated
            // kernel memory before publish (cache pressure only).
            // F2 diagnostic (`g15_retire_trace`): what firmware-shared state
            // changes in the 300 us after the previous job completed.
            if *module_parameters::g15_retire_trace.value() != 0 {
                static N: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 24 {
                    let mut a = KVec::new();
                    let mut b = KVec::new();
                    gpu.g15_retire_words(&mut a)?;
                    for step in 0..6 {
                        kernel::time::delay::udelay(kernel::time::Delta::from_micros(50));
                        b.clear();
                        gpu.g15_retire_words(&mut b)?;
                        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                            if x != y {
                                dev_info!(self.dev.as_ref(), "G15 retire job={} +{}us word {} ({}): {:#x} -> {:#x}\n",
                                    id, 50 * (step + 1), i,
                                    if i < 0x154 { "q22" } else { "q4" }, x, y);
                            }
                        }
                        core::mem::swap(&mut a, &mut b);
                    }
                }
            }
            // `g15_pre_delay_us`: the same position, time only (no memory).
            let us = (*module_parameters::g15_pre_delay_us.value()).min(10_000);
            if us != 0 {
                kernel::time::delay::udelay(kernel::time::Delta::from_micros(us.into()));
            }
            let kib = (*module_parameters::g15_evict_kib.value()).min(65536) as usize;
            if kib != 0 {
                let mut scratch = KVVec::<u8>::with_capacity(kib * 1024, GFP_KERNEL)?;
                scratch.resize(kib * 1024, 0x5a, GFP_KERNEL)?;
                for (i, b) in scratch.iter_mut().enumerate().step_by(64) {
                    // SAFETY: a valid exclusive reference.
                    unsafe { core::ptr::write_volatile(b, i as u8) };
                }
            }
            if let Some(p) = persistent {
                // F2 split: mode 2 still clears them each pass, here under
                // the device slot, after the previous job retired.
                if *module_parameters::g15_persist_fixed.value() == 2 {
                    p.clear()?;
                }
                res.hold_persistent_fixed(p);
            }
            let rt_va = res.render_target_va();
            let payload = Self::g15_relocate_sections(
                &mut res,
                user,
                &section_vas,
                &payload_index,
                rt_va,
            )?;

            // GPU timing record (TA +0x8b0, 3D +0xbf8/+0xc00): owned here,
            // per pass, zeroed, placed by the profile; kept until both
            // commands retired.
            let _m_timing = G15StageMark("timing record dropped");
            let timing = {
                let st = self.g15_render_queue.as_mut().ok_or(EIO)?;
                let i = st.timing_next % st.timing.len();
                st.timing_next = (i + 1) % st.timing.len();
                st.timing[i].clone()
            };
            g15_stage(format_args!("submit: timing record at {:#x}", timing.gpu_va()))?;
            core::mem::drop(windows);

            // W5 phase 1: one lease set per pipe, each arming one fence
            // reference and taking the pipe's UMA reference, in
            // publication order (native takes the 3D reference first).
            // W8f: taking the reference does not write the shared pool's
            // coherency epoch; `QueueJob::run` writes it per command just
            // before that command's publication, so a dry run or a submit
            // that fails before publication leaves it untouched.
            let new_leases = |channel: &Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>,
                              name: &str| {
                // The box first, so that no allocation can fail once the
                // leases are armed.
                let slot = KBox::new_uninit(GFP_KERNEL)?;
                let l = KBox::write(
                    slot,
                    super::g15_channel::G15RenderJobLeases::ver::new(channel.clone(), &job.fence)?,
                );
                // A stop here drops `l`, which aborts the lease.
                g15_stage(format_args!("submit: {} leases taken", name))?;
                Ok::<_, Error>(l)
            };
            let _m_leases = G15StageMark("both lease sets dropped (aborted)");
            let (ta_leases, frag_leases) = match G15_RENDER_PUBLISH_ORDER {
                G15RenderPublishOrder::FragmentFirst => {
                    let frag = new_leases(&frag_channel, "3D")?;
                    (new_leases(&ta_channel, "TA")?, frag)
                }
                G15RenderPublishOrder::TaFirst => {
                    let ta = new_leases(&ta_channel, "TA")?;
                    (ta, new_leases(&frag_channel, "3D")?)
                }
            };
            // Breadcrumb slot, armed by the stage (see `_m_res`).
            let mut _m_pair = None;
            let (pair, tables, [ta_sku, frag_sku]) = self.g15_build_render_pair(
                job,
                gpu,
                kp,
                &profile,
                &res,
                &queue_res,
                &timing,
                (&ta_leases, &frag_leases),
                &payload,
                user.user_regs(),
                user.long_lists(),
                &mut _m_pair,
            )?;
            let vm_slot = job.vm_bind.slot();
            g15_stage(format_args!(
                "submit: commands built (TA {:#x} 3D {:#x})",
                pair.ta.command_fwva, pair.frag.command_fwva
            ))?;
            // W5 phase 2: the SKU streams embed the command FWVAs.
            let mut ta_leases = ta_leases;
            let mut frag_leases = frag_leases;
            if pair.ta.sku_fwva != ta_sku || pair.frag.sku_fwva != frag_sku {
                return Err(EIO);
            }
            ta_leases.write_sku(&pair.ta.sku)?;
            g15_stage(format_args!("submit: TA SKU written"))?;
            frag_leases.write_sku(&pair.frag.sku)?;
            g15_stage(format_args!("submit: 3D SKU written"))?;

            let payload_dump_enabled = *module_parameters::g15_render_dump.value() != 0
                && *module_parameters::g15_render_payload_dump.value() != 0;
            let mut dump_ta_command = None;
            if dry_run || *module_parameters::g15_render_dump.value() != 0 {
                dump_ta_command = Some(self.g15_dump_render(id, &pair, &tables, &queue_res)?);
            }
            g15_stage(format_args!("submit: built; dry-run cancel/publish decision next"))?;
            if !kp.may_publish(dry_run, trial_enabled) {
                // Nothing reached a firmware-visible ring or table. Dropping
                // the leases aborts them and releases their fence references.
                // An evidence-only profile, or a TRIAL one without the trial
                // switch, can only reach this point in a dry run; this test
                // also keeps them from ever publishing.
                crate::debug::g15_trace(format_args!("submit: dry-run cancel, rollback begins"));
                return Err(ECANCELED);
            }
            let prepared_payload = if payload_dump_enabled {
                let p = G15PreparedPayloadSnapshot::new(&res, user, &payload_index,
                    id, vm_slot, pair.ta.command_fwva, pair.frag.command_fwva)?;
                super::g15_render::G15RenderDump::reserve_selected(
                    &mut *self.dev.g15_render_last.lock(), p.ta, p.bytes.len() - 16)?;
                Some(p)
            } else { None };
            if *module_parameters::g15_render_dump.value() != 0 {
                gpu.g15_recovery_snapshot("before render publish");
            }
            // F2 experiment (`g15_min_gap_us`): publish no sooner than this
            // long after the previous render job finished.
            // Capped at 10 ms: the wait busy-loops in the submit ioctl.
            let gap = u64::from((*module_parameters::g15_min_gap_us.value()).min(10_000)) * 1000;
            if gap != 0 {
                let ready = G15_T_LAST_FIN.load(Ordering::Acquire).saturating_add(gap);
                let now = g15_now_ns();
                if ready > now {
                    kernel::time::delay::udelay(kernel::time::Delta::from_micros(
                        (ready - now).div_ceil(1000) as i64,
                    ));
                }
            }
            Self::g15_publish_render_state(
                &mut self.g15_render_queue,
                gpu,
                &queue_res,
                &ta_channel,
                &frag_channel,
                &self.buffer,
            )?;
            let t_pub = g15_now_ns();
            let c_pub = g15_cntvct();

            let ta_slot: G15RenderLeaseSlot::ver = arc_mutex(
                Some(ta_leases),
                kernel::c_str!("g15_render_ta_leases"),
                kernel::static_lock_class!(),
            )?;
            let frag_slot: G15RenderLeaseSlot::ver = arc_mutex(
                Some(frag_leases),
                kernel::c_str!("g15_render_frag_leases"),
                kernel::static_lock_class!(),
            )?;
            let reservation = gpu::G15SubmissionReservation::new()?;
            // W8f: `busy` is set from here on. The guard lives in the pair
            // state the completion callbacks share; if the job fails or is
            // dropped before both callbacks ran, the pair state drops and
            // the guard clears `busy` again.
            // I09 R5 (the I05 K4 analogue): a user render target has no
            // kernel output; completion is the fence's alone, so READBACK
            // returns nothing for it.
            let output_size = if rt.is_some() { user.target_size() as u32 } else { 0 };
            let user_busy = G15UserBusy::arm(&self.g15_user_status, output_size, join != G15Join::No)?;
            // G2 workaround: what the relinker reads and writes for this pass.
            // Enabled but unbuildable fails the submit here, before anything
            // is published, rather than silently skipping the relink.
            let relink = if g15_relink_wanted(user) {
                let [tilemap, tpc] = res.relink_views().ok_or(EINVAL)?;
                let blocks = res.queue().tvb().views();
                let arena = res.queue().tvb().arena_views();
                if blocks.is_empty() || arena.is_empty() {
                    return Err(EINVAL);
                }
                Some(KBox::new(
                    super::g15_relink::G15RelinkPlan { tilemap, tpc, blocks, arena },
                    GFP_KERNEL,
                )?)
            } else {
                None
            };
            // C53: cache every possible TVB leaf PTE before either pipe is
            // published. The mappings cannot change while this job retains
            // VmBind; finish() later reads TPC and selects the consumed page.
            let tvb_pa_probe = {
                let limit = u64::from((*module_parameters::g15_tvb_pa_probe.value()).min(8));
                if limit != 0 && G15_TVB_PA_PROBE_JOBS.fetch_add(1, Ordering::Relaxed) < limit {
                    let [_, tpc] = res.relink_views().ok_or(EINVAL)?;
                    let blocks = res.queue().tvb().views();
                    if blocks.is_empty() {
                        return Err(EINVAL);
                    }
                    let page_count = blocks.len().checked_mul(2).ok_or(EOVERFLOW)?;
                    let mut pages = KVec::with_capacity(page_count, GFP_KERNEL)?;
                    for block in blocks.iter() {
                        if block.gpu & mmu::UAT_PGMSK as u64 != 0
                            || block.len % mmu::UAT_PGSZ != 0
                        {
                            return Err(EINVAL);
                        }
                        for off in (0..block.len).step_by(mmu::UAT_PGSZ) {
                            let page = block.gpu.checked_add(off as u64).ok_or(EOVERFLOW)?;
                            let (pte, phys) = job.vm_bind.leaf_pte(page)?.ok_or(EIO)?;
                            pages.push((page, pte, phys), GFP_KERNEL)?;
                        }
                    }
                    Some(G15TvbPaProbe { tpc, pages })
                } else {
                    None
                }
            };
            let done = arc_mutex(
                Some(G15RenderPairFinal::ver {
                    dev: self.dev.clone(),
                    job_id: id,
                    remaining: 2,
                    error: None,
                    ta_complete: 0,
                    frag_complete: 0,
                    t: [G15_T_SUBMIT_IN.load(Ordering::Relaxed), t_slot, t_pub, 0, 0],
                    c: [c_pub, 0, 0],
                    frag_tvb_overflow: 0,
                    frag_partials: 0,
                    dump_ta_command,
                    user_busy: Some(user_busy),
                    job_slot: job.g15_job_slot.take(),
                    reservation: reservation.clone(),
                    fence: job.fence.clone(),
                    channels: [ta_channel, frag_channel],
                    timing,
                    snapshot_buffer: self.buffer.clone(),
                    tvb_pa_probe,
                    _resources: res,
                }),
                kernel::c_str!("g15_render_pair"),
                kernel::static_lock_class!(),
            )?;

            let payload_snapshot = prepared_payload.map(|prepared| G15SelectedPayloadSnapshot::ver {
                done: done.clone(), prepared,
            });
            job.g15_serial_job = relink.is_some()
                || *module_parameters::g15_render_serial.value() != 0;
            job.g15_relink_job = relink.is_some();
            Self::g15_queue_render_commands(job, vm_slot, pair, done, &ta_slot, &frag_slot)?;
            job.g15_render_payload_snapshot = payload_snapshot;
            job.g15_relink = relink;

            job.g15_render_leases = Some([ta_slot, frag_slot]);
            job.g15_render_dump_ta = dump_ta_command;
            job.g15_submission = Some(reservation);
            self.g15_last_render_target = rt;
            Ok(())
        }
    }
}

/// Stages of `g15_submit_user_render`, each run once in its order. Not
/// inlined: their temporaries stay out of the submit frame, which is live
/// down to the allocators. Locals with an observable drop (breadcrumb marks,
/// GPU resources) stay in the caller, so the rollback order is unchanged.
#[versions(AGX)]
// G15-only; the other generations compile it without a caller.
#[allow(dead_code)]
impl super::QueueInner::ver {
    /// W6 per-queue objects, built once; a later submit must carry the same
    /// queue-scoped profile.
    #[inline(never)]
    fn g15_render_queue_state(
        state: &mut Option<G15QueueRenderState>,
        buffer: &crate::buffer::Buffer::ver,
        pb_slots: &G15PbSlotAllocator,
        heaps: &G15RenderHeaps<'_>,
        kp: &G15KernelProfile,
    ) -> Result {
        match state.as_ref() {
            Some(state) if state.key != kp.queue_key() => return Err(EBUSY),
            Some(_) => {}
            None => {
                g15_stage(format_args!("submit: building queue resources"))?;
                // The profile view (~570 bytes) stays off the stack.
                let profile = KBox::write(KBox::new_uninit(GFP_KERNEL)?, kp.queue_resources());
                let res =
                    G15RenderQueueResources::new(heaps, pb_slots, buffer.info_fwva(), &profile)?;
                // BufferInfo names the native TVB blocks by page ID,
                // with the profile's max_blocks and page_list_size, and
                // +0x1c points at the queue's TVB page list (RESOURCE
                // 12), which `res` keeps alive for every pass.
                g15_stage(format_args!("submit: queue resources built"))?;
                let (max_blocks, page_list_size) = kp.buffer_info_limits()?;
                buffer.g15_install_native_blocks(
                    res.tvb().ids(),
                    max_blocks,
                    page_list_size,
                    res.tvb().page_list(),
                )?;
                g15_stage(format_args!("submit: BufferInfo native TVB blocks installed"))?;
                let w = buffer.g15_info_words();
                pr_info!("G15 BufferInfo after install: {:x?}\n", &w[..]);
                // C9 (`g15_fw_sched_probe=2`): the page list as the GPU will
                // first see it, before any TA publication of this queue.
                if *module_parameters::g15_fw_sched_probe.value() == 2 {
                    if let Some(list) = res.tvb().page_list_bytes() {
                        g15_page_list_rows("pre", list);
                    }
                }
                let mut timing = KVec::with_capacity(G15_TIMING_RECORDS, GFP_KERNEL)?;
                for _ in 0..G15_TIMING_RECORDS {
                    timing.push(
                        Arc::new(G15RenderTimingRecord::new(heaps, &kp.timing_record())?, GFP_KERNEL)?,
                        GFP_KERNEL,
                    )?;
                }
                *state = Some(G15QueueRenderState {
                    timing,
                    timing_next: 0,
                    key: kp.queue_key(),
                    res,
                    pb_published: false,
                });
            }
        }
        Ok(())
    }

    /// Release the previous render target, then allocate this pass's
    /// resources. The caller's `m_res` breadcrumb slot is armed right before
    /// the allocation, where the submit declared it.
    #[inline(never)]
    fn g15_pass_resources(
        last_render_target: &mut Option<Arc<G15RenderTargetBo>>,
        heaps: &G15RenderHeaps<'_>,
        queue_res: &Arc<G15RenderQueueResources>,
        kp: &G15KernelProfile,
        user: &G15UserRender,
        m_res: &mut Option<G15StageMark>,
    ) -> Result<KBox<G15RenderResources>> {
        // W6 consistency check only: the profile sizes are what gets
        // allocated. 32x32 utiles give the smallest tree minimum; 4x MSAA's
        // 32x16 utiles (two per tile) double the tile map and TPC.
        // SAFETY: drm_asahi_cmd_render is plain old data (AnyBitPattern).
        let mut shape: uapi::drm_asahi_cmd_render = unsafe { core::mem::zeroed() };
        shape.width_px = user.width();
        shape.height_px = user.height();
        shape.layers = 1;
        shape.utile_width_px = 32;
        shape.utile_height_px =
            32 / user.user_regs().map_or(1, |f| f.utiles_per_tile_y.max(1));
        let tile_info = super::QueueInner::ver::get_tiling_params(&shape, 1)?;
        // The render target sits at its fixed native VA; the previous
        // pass's target (kept for READBACK) must release that range
        // first. The previous pass has retired (`busy` is clear).
        *last_render_target = None;
        g15_stage(format_args!("submit: previous render target released"))?;
        *m_res = Some(G15StageMark(
            "pass resources dropped (payloads incl. fixed, RT, TPC, tilemap, heapmeta, preempt, ctxswitch)",
        ));
        // The profile view (~700 bytes) stays off the stack.
        let profile = KBox::write(KBox::new_uninit(GFP_KERNEL)?, kp.pass_resources());
        // I09 R5: a user render target replaces the driver-owned one (and
        // its canary fill); the profile's RESOURCE 10 / VALUE 14 go unused.
        let target = match user.user_rt() {
            Some(rt) => G15PassTarget::User(rt.base),
            None => G15PassTarget::Driver {
                canary: Some(user.canary()),
            },
        };
        G15RenderResources::new(heaps, queue_res.clone(), &tile_info, &profile, target)
    }

    /// W9 sections: place all (they may point at each other). Fixed sections
    /// were mapped at their native VA before anything else and are adopted
    /// here; one that is not adopted drops on return, as the caller's
    /// iterator over them did.
    #[inline(never)]
    fn g15_place_sections(
        res: &mut G15RenderResources,
        heaps: &G15RenderHeaps<'_>,
        kp: &G15KernelProfile,
        user: &G15UserRender,
        fixed: KVec<(usize, G15Resource)>,
        persistent: Option<&G15PersistentFixed>,
        section_vas: &mut KVec<u64>,
        payload_index: &mut KVec<usize>,
    ) -> Result {
        let mut fixed = fixed.into_iter().peekable();
        for (i, s) in user.sections().iter().enumerate() {
            // F2: a persistent fixed section has no payload of this pass
            // (index usize::MAX: nothing is written to it).
            if let Some(&(_, va, _)) = persistent.and_then(|p| p.vas.iter().find(|(fi, _, _)| *fi == i)) {
                section_vas.push(va, GFP_KERNEL)?;
                payload_index.push(usize::MAX, GFP_KERNEL)?;
                continue;
            }
            let (index, va) = match fixed.next_if(|(fi, _)| *fi == i) {
                Some((_, r)) => {
                    let va = r.gpu_va();
                    (res.adopt_user_payload(r)?, va)
                }
                None => {
                    let req = kp.placement(s.role, s.len(), s.align);
                    res.add_user_payload_zeroed(heaps, &req, s.len())?
                }
            };
            section_vas.push(va, GFP_KERNEL)?;
            payload_index.push(index, GFP_KERNEL)?;
            g15_stage(format_args!(
                "submit: section {} ({:?}, {}) placed at {:#x}",
                i,
                s.role,
                if s.fixed { "fixed, adopted" } else { "heap" },
                va
            ))?;
        }
        if fixed.next().is_some() {
            return Err(EIO);
        }
        Ok(())
    }

    /// W9 sections: copy and relocate each placed section into its
    /// allocation.
    #[inline(never)]
    fn g15_relocate_sections(
        res: &mut G15RenderResources,
        user: &G15UserRender,
        section_vas: &KVec<u64>,
        payload_index: &KVec<usize>,
        render_target: u64,
    ) -> Result<G15PayloadRefs> {
        let addresses = RenderAddresses {
            sections: section_vas,
            render_target,
            usc_exec_base: mmu::G15_GART_RANGE5.start,
        };
        for (section, &index) in payload_index.iter().enumerate() {
            if index == usize::MAX {
                // F2: persistent, already clear.
                continue;
            }
            if user.sections_zeroed() && *module_parameters::g15_legacy_relocate.value() == 0 {
                // R9 built-in sections are all zero. Clear in place: a split
                // placement's staging copy cost ~250 us per render (F1).
                // Not skippable: without this second write the firmware
                // crashed after ~4,000 mixed renders (f2ab-ec11d30bf); the
                // cause (stale GPU writes or write visibility) is open.
                res.zero_user_payload(index)?;
            } else {
                res.write_user_payload(index, |dst| user.apply_section(section, &addresses, dst))?;
            }
            // G2: natively the CPU leaves AXFB (0x16461/0x16090, 0x100_0073_8000)
            // +0x600 = 00 00 00 60 5b 03 00 00; reproducing it was negative
            // (g2axfbab-114212). DC CVAC of every kernel-written pass input
            // did not move the per-tile cliff either (g2clean-123544).
            g15_stage(format_args!(
                "submit: section {} copied/relocated (scatter if split)",
                section
            ))?;
        }
        let first = |role: Role| user.find(role).map(|i| section_vas[i]);
        Ok(G15PayloadRefs {
            // I09 R1: a HYBRID render has no VDM section.
            vdm_stream: user.user_vdm().or(first(Role::Vdm)),
            usc_vertex: first(Role::VsUsc),
            usc_fragment: first(Role::FsUsc),
            usc_background: first(Role::BgUsc),
            usc_eot: first(Role::EotUsc),
            eot_state_loader: None,
            pbe_descriptors: first(Role::Pbe),
            uniforms: first(Role::Uniforms),
        })
    }

    /// Read both lease sets, build the engine inputs, then Barrier, 3D,
    /// InitBuffer and TA (W4). The caller's `m_pair` breadcrumb slot is armed
    /// right before the build, where the submit declared it. Also returns
    /// the TA and 3D SKU slot FWVAs of the leases.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn g15_build_render_pair(
        &self,
        job: &mut Job<super::QueueJob::ver>,
        gpu: &gpu::GpuManager::ver,
        kp: &G15KernelProfile,
        profile: &fw::g15_render::G15RenderProfile<'_>,
        res: &G15RenderResources,
        queue_res: &G15RenderQueueResources,
        timing: &G15RenderTimingRecord,
        (ta_leases, frag_leases): (
            &super::g15_channel::G15RenderJobLeases::ver,
            &super::g15_channel::G15RenderJobLeases::ver,
        ),
        payload: &G15PayloadRefs,
        user_regs: Option<&crate::render_input::G15UserRegFields>,
        long_lists: bool,
        m_pair: &mut Option<G15StageMark>,
    ) -> Result<(
        KBox<super::g15_render::G15RenderPair>,
        KBox<super::g15_render::G15RenderTables>,
        [u64; 2],
    )> {
        #[ver(G != G15)]
        {
            let _ = (job, gpu, kp, profile, res, queue_res, timing, ta_leases, frag_leases);
            let _ = (payload, user_regs, long_lists, m_pair);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            let (tl, fl) = (ta_leases.leases()?, frag_leases.leases()?);
            g15_stage(format_args!(
                "submit: leases read (TA sku {:#x} evctl {:#x}; 3D sku {:#x} evctl {:#x})",
                tl.sku_slot_fwva, tl.evctl_fwva, fl.sku_slot_fwva, fl.evctl_fwva
            ))?;

            let ev_ta = job.get_vtx()?.event_info();
            let ev_frag = job.get_frag()?.event_info();
            let vm_slot = job.vm_bind.slot();

            // Native TA +0x14 and 3D +0x20 name one event-control block for
            // the pair; use the 3D lease's (3D is published first). TODO(W5):
            // the TA lease still binds a state of its own.
            let evctl = fl.evctl_fwva;
            let ta = engine_inputs(
                &tl,
                evctl,
                ev_ta.stamp_pointer.into(),
                ev_ta.fw_stamp_pointer.into(),
                ev_ta.value.next().raw(),
                ev_ta.slot,
                ev_ta.event_seq,
            )?;
            let frag = engine_inputs(
                &fl,
                evctl,
                ev_frag.stamp_pointer.into(),
                ev_frag.fw_stamp_pointer.into(),
                ev_frag.value.next().raw(),
                ev_frag.slot,
                ev_frag.event_seq,
            )?;

            g15_stage(format_args!("submit: engine inputs built"))?;
            let pm_index = {
                let current = self
                    .g15_pm_record_index
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                        Some(crate::buffer::g15_j615_pm_next_record_index(c))
                    })
                    .map_err(|_| EIO)?;
                crate::buffer::g15_j615_pm_next_record_index(current)
            };
            let refs = res.refs();
            let pm = queue_res.pm();
            let pass = G15PassRefs {
                buffer_info: self.buffer.info_fwva(),
                pm_record: pm.record_va(pm_index),
                pm_state: refs.pm_state,
                pm_scene_slice: Some(pm.scene_slice_va(pm_index)?),
                pm_page_metrics: Some(pm.page_metrics_va(pm_index)),
                ctxswitch: refs.ctxswitch,
                ctxswitch_secondary: refs.ctxswitch_secondary,
                tilemap: refs.tilemap,
                heapmeta: refs.heapmeta,
                layermeta: None,
                tpc: refs.tpc.0,
                tpc_size: refs.tpc.1 as u64,
                ta_payload: Some(self.g15_ta_object_payload.gpu_pointer().into()),
                render_target: refs.render_target,
                timing_record: timing.gpu_va(),
                uma_uncached_state: None,
                stats_ta: gpu.initdata.runtime_pointers.g15_stats_vtx.weak_pointer().into(),
                stats_frag: gpu.initdata.runtime_pointers.g15_stats_frag.weak_pointer().into(),
            };
            // Apple allocates the 3D descriptor before the TA descriptor from
            // one sequence; the 3D counter is n and TA n + 1.
            let uuid_frag = common::next_g15_command_uuid();
            let uuid_ta = common::next_g15_command_uuid();
            let counter_frag = self.counter.fetch_add(2, Ordering::Relaxed);
            // I09 R3: USER_REGS register values, written over the profile's
            // N entries by the builder.
            let mut user_overrides = user_regs.map(boxed_user_reg_overrides).transpose()?;
            // Every consumer of the PB descriptor names this queue's leased
            // slot, as native does (TA 0x1c830 / 3D 0x1c838 here; RunVertex
            // +0x1c and InitBuffer +0x8 below). The profile has them all 0;
            // with several clients every queue then read slot 0's descriptor
            // and the fragment pass used another queue's PB base (the
            // multi-process faults, tppbfix-191227).
            {
                let slot = u64::from(res.refs().pb_slot);
                let mut v = user_overrides.take().unwrap_or_default();
                for (engine, reg) in [(fw::g15_render::G15Engine::Ta, 0x1c830u32), (fw::g15_render::G15Engine::Frag, 0x1c838)] {
                    v.push(
                        fw::g15_render::G15RegOverride {
                            reg: fw::g15_render::G15RegRef { engine, reg },
                            value: slot,
                            mask: u64::MAX,
                        },
                        GFP_KERNEL,
                    )?;
                }
                // G2 (`g15_frag_15021_bit0`, default 0): native long-list
                // renders have 0x15021 bit 0 clear; with it set (the profile's
                // 0xc001, from small native renders) a tile list past byte 0x40
                // of its chunk times out. The JobParameters3 +0x9c0 mirror
                // follows the override. Native uses 0xc001 only on small
                // warm-up renders: 3 clears the bit only on renders Mesa marks
                // DRM_ASAHI_RENDER_G15_LONG_LISTS, 4 keeps the profile's value
                // on each queue's first render.
                let bit0 = match *module_parameters::g15_frag_15021_bit0.value() {
                    v @ (0 | 1) => Some(v),
                    3 => long_lists.then_some(0),
                    4 => (counter_frag != 0).then_some(0),
                    _ => None,
                };
                if let Some(bit0) = bit0 {
                    v.push(
                        fw::g15_render::G15RegOverride {
                            reg: fw::g15_render::G15RegRef {
                                engine: fw::g15_render::G15Engine::Frag,
                                reg: 0x15021,
                            },
                            value: bit0.into(),
                            mask: 1,
                        },
                        GFP_KERNEL,
                    )?;
                }
                user_overrides = Some(v);
            }
            if user_overrides.is_some() {
                g15_stage(format_args!(
                    "submit: R3 user registers on ({} overrides)",
                    user_overrides.as_ref().map_or(0, |o| o.len())
                ))?;
            }
            let user_partial = user_regs.map_or([None, None], |f| [f.partial_bg, f.partial_eot]);
            if user_partial.iter().any(Option::is_some) {
                g15_stage(format_args!(
                    "submit: partial programs from the command (bg {}, eot {})",
                    user_partial[0].is_some(),
                    user_partial[1].is_some()
                ))?;
            }
            let inputs = G15RenderInputs {
                profile,
                ta,
                frag,
                pass,
                payload: *payload,
                id: G15Identity {
                    counter_frag,
                    context_id: vm_slot,
                    ctx_generation: job.vm_bind.generation(),
                    uuid_ta,
                    uuid_frag,
                    // TODO(W1): no Linux producer is known; replay the native
                    // value from the profile.
                    // G2 experiment (`g15_submission_tag`, 0: profile value):
                    // the native x192 tag is 0x1000065 where the profile has 0x1e.
                    submission_tag: match *module_parameters::g15_submission_tag.value() {
                        0 => kp.submission_tag()?,
                        t => u64::from(t),
                    },
                },
                formulas: G15RegFormulas {
                    pb_slot: Some(refs.pb_slot.into()),
                    ..Default::default()
                },
                user_regs: user_overrides.as_deref().unwrap_or(&[]),
                user_partial,
                prelude: Some({
                    // InitBuffer announces the installed TVB blocks
                    // (native 2560x1664: 40), not the small profile's 11.
                    let mut pre = kp.prelude()?;
                    pre.init_buffer_block_count = queue_res.tvb().ids().count() as u32;
                    pre.init_buffer_slot = u32::from(refs.pb_slot);
                    pre
                }),
            };

            g15_stage(format_args!("submit: inputs assembled; building commands"))?;
            *m_pair = Some(G15StageMark("built commands and tables dropped"));
            let mut alloc = gpu.alloc();
            let (pair, tables) = build_g15_render(&mut alloc, &inputs)?;
            Ok((pair, tables, [tl.sku_slot_fwva, fl.sku_slot_fwva]))
        }
    }

    /// The pass's G15RDMP1 dump to debugfs. Returns the TA command FWVA the
    /// dump starts with.
    #[inline(never)]
    fn g15_dump_render(
        &self,
        id: u64,
        pair: &super::g15_render::G15RenderPair,
        tables: &super::g15_render::G15RenderTables,
        queue_res: &G15RenderQueueResources,
    ) -> Result<u64> {
        let mut dump = dump_g15_render(pair, tables)?;
        queue_res.pm().dump(&mut dump)?;
        if let Some((va, len)) = queue_res.tvb().page_list() {
            dump.resource("tvb_page_list", va, len as u64)?;
        }
        let pb = queue_res.pb().descriptor();
        for (i, name) in ["pb_desc_w0", "pb_desc_w1", "pb_desc_w2", "pb_desc_w3"]
            .into_iter()
            .enumerate()
        {
            dump.scalar(name, u64::from(pb.words[i].0))?;
        }
        *(*self.dev).g15_render_last.lock() = dump.finish();
        dev_info!(
            self.dev.as_ref(),
            "J613 G15 render {}: built TA {:#x} 3D {:#x}, dump in debugfs asahi/g15_render_last\n",
            id,
            pair.ta.command_fwva,
            pair.frag.command_fwva
        );
        g15_stage(format_args!("submit: debugfs dump written"))?;
        Ok(pair.ta.command_fwva)
    }

    /// After the dry-run decision: the first firmware-visible writes of this
    /// queue's render state.
    #[inline(never)]
    fn g15_publish_render_state(
        state: &mut Option<G15QueueRenderState>,
        gpu: &gpu::GpuManager::ver,
        queue_res: &G15RenderQueueResources,
        ta_channel: &Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>,
        frag_channel: &Arc<Mutex<Option<super::g15_channel::G15RenderChannel::ver>>>,
        buffer: &crate::buffer::Buffer::ver,
    ) -> Result {
        #[ver(G != G15)]
        {
            let _ = (state, gpu, queue_res, ta_channel, frag_channel, buffer);
            return Err(ENODEV);
        }

        #[ver(G == G15)]
        {
            // A PB record with the literal native word 0 would name Apple's
            // TVB page list; the parser already refuses such replay blobs.
            if !queue_res.pb().publishable() {
                return Err(EINVAL);
            }

            // First firmware-visible writes of this queue's render state:
            // the render UMA pool's descriptor-table entry (TA and 3D share
            // the pool; the leases above hold its reference, so its
            // HardwareBuffer ID is fixed) and the PB descriptor.
            let published_order = match G15_RENDER_PUBLISH_ORDER {
                G15RenderPublishOrder::FragmentFirst => [frag_channel, ta_channel],
                G15RenderPublishOrder::TaFirst => [ta_channel, frag_channel],
            };
            for channel in published_order {
                (&*channel.lock()).as_ref().ok_or(EIO)?.publish_uma_descriptor(gpu)?;
            }
            let state = state.as_mut().ok_or(EIO)?;
            let bind = *module_parameters::g15_pb_bind.value();
            if bind & 1 != 0 {
                // macOS: BufferInfo +0x8 = the PB slot, then the PB record.
                buffer.g15_set_last_id(state.res.pb().slot().into());
            }
            if !state.pb_published {
                gpu.g15_set_pb_descriptor(state.res.pb().slot(), state.res.pb().descriptor())?;
                state.pb_published = true;
            } else if bind & 2 != 0 {
                gpu.g15_rewrite_pb_descriptor_head(state.res.pb().slot(), state.res.pb().descriptor())?;
            }
            Ok(())
        }
    }

    // G2 (per-tile list limit). G15 tile lists are 128-byte chunks starting at
    // TPC head x 0x80 from the TVB base (0x10_0000_0000). A TPC entry is 8
    // bytes: head (128-byte units), then 0xb0000000 | tail, where tail = 2 x the
    // 0xa8 terminator's byte offset in the final chunk. The TA fills a chunk to
    // +0x77 and links at +0x78 with a qword (target & 0xffffffff) | 0x69, target
    // 0x80-aligned. macOS's fragment pass consumes a chunk's second 64-byte
    // half; Linux's does not: a list whose content runs past byte 0x40 of a
    // chunk hangs the fragment unit (firmware Timeout, no fault). Serializing
    // TA->3D does not help (g2serA-170644); shortening the list or inserting a
    // link at +0x38 to a fresh 128-byte chunk makes x168/x192 pass with every
    // record (g2edit2-170931, g2link8b-173436). The OS discriminator remains
    // unknown; firmware/internal state or physical backing remain possible.
    /// Queue [Barrier, Fragment] on the 3D WorkQueue job and [InitBuffer,
    /// Vertex] on the TA one, each command with its completion callback.
    #[inline(never)]
    fn g15_queue_render_commands(
        job: &mut Job<super::QueueJob::ver>,
        vm_slot: u32,
        pair: KBox<super::g15_render::G15RenderPair>,
        done: Arc<Mutex<Option<G15RenderPairFinal::ver>>>,
        ta_slot: &G15RenderLeaseSlot::ver,
        frag_slot: &G15RenderLeaseSlot::ver,
    ) -> Result {
        let super::super::queue::g15_render::G15RenderPair {
            barrier,
            frag: frag_cmd,
            init_buffer,
            ta: ta_cmd,
        } = KBox::into_inner(pair);
        let ta_timing = G15CommandTiming {
            pipe: PipeType::Vertex,
            addr: ta_cmd
                .cmd
                .with(|raw, _| core::ptr::addr_of!(raw.g15_sku_timing_8f8) as usize),
            overflow_addr: 0,
            partials_addr: 0,
        };
        // G2 `g15_render_serial`: the pair loop publishes 3D only after the
        // TA command's completion stamp changes.
        if job.g15_serial_job {
            let off = core::mem::offset_of!(fw::job::raw::G15SkuTimingState, complete_timestamp);
            // A relinked render waits for the TA's callback (its notification
            // is armed on its own); plain serial mode waits for the stamp.
            job.g15_serial = Some((ta_timing.addr + off, job.g15_relink_job));
        }
        let frag_timing = G15CommandTiming {
            pipe: PipeType::Fragment,
            addr: frag_cmd
                .cmd
                .with(|raw, _| core::ptr::addr_of!(raw.g15_sku_timing_c40) as usize),
            overflow_addr: frag_cmd
                .cmd
                .with(|raw, _| core::ptr::addr_of!(raw.tvb_overflow_count) as usize),
            partials_addr: frag_cmd
                .cmd
                .with(|raw, _| core::ptr::addr_of!(raw.g15_encoder_state.partial_render_count_b74) as usize),
        };
        // Partial-render diagnostic: if the watchdog fires while this pair
        // is in flight, dump what the firmware wrote (read only; a
        // fail-stop frees nothing, so every object is still mapped).
        let rf_base = frag_cmd.cmd.with(|raw, _| raw as *const _ as usize);
        let rf_len = frag_cmd.cmd.with(|raw, _| core::mem::size_of_val(raw));
        if let Some(gpu) = (*job.dev).gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
            let snap_done = done.clone();
            let snap_dev = job.dev.clone();
            let f = move || {
                let guard = snap_done.lock();
                let Some(st) = (&*guard).as_ref() else { return };
                let dump = |what: &str, base: usize, start: usize, end: usize| {
                    for off in (start..end).step_by(16) {
                        let mut w = [0u32; 4];
                        for (i, x) in w.iter_mut().enumerate() {
                            // SAFETY: inside the live, CPU-mapped object.
                            *x = unsafe { core::ptr::read_volatile((base + off + 4 * i) as *const u32) };
                        }
                        if w.iter().any(|&x| x != 0) {
                            dev_info!(snap_dev.as_ref(), "G15 watchdog snapshot job={} {} +{:#05x}: {:08x?}\n", st.job_id, what, off, w);
                        }
                    }
                };
                if rf_base != 0 && rf_len >= 0xc60 {
                    dump("RunFragment", rf_base, 0x400, 0x560);
                    dump("RunFragment", rf_base, 0xb60, 0xb80);
                    // GPU start/end (+0xbf8/+0xc00): did the 3D pass start?
                    dump("RunFragment", rf_base, 0xbf0, 0xc10);
                    dump("RunFragment", rf_base, 0xc40, 0xc60);
                }
                dev_info!(snap_dev.as_ref(), "G15 watchdog snapshot job={} BufferInfo: {:08x?}\n", st.job_id, st.snapshot_buffer.g15_info_words());
                // G2 (`g15_fw_sched_probe`): RGX state-3 status/enable/ack.
                // Only here: the job is still running, so the GPU is powered;
                // reading these while it is off raises an SError.
                if *module_parameters::g15_fw_sched_probe.value() != 0 {
                    let r = |o| snap_dev.resources.g15_sgx_peek32(o);
                    dev_info!(snap_dev.as_ref(), "G15 watchdog snapshot job={} rgx 10a08={:#x} 10a10={:#x} 10a30={:#x} 10a38={:#x}\n",
                        st.job_id, r(0x10a08), r(0x10a10), r(0x10a30), r(0x10a38));
                }
                for (name, b) in st._resources.tile_state() {
                    if let Ok(b) = b {
                        dump(name, b.as_ptr() as usize, 0, b.len().min(0x400) & !0xf);
                    }
                }
                if let Some(list) = st._resources.queue().tvb().page_list_bytes() {
                    super::g15_resources::g15_clean_to_poc(list.as_ptr() as usize, list.len());
                    dump("TVB page list", list.as_ptr() as usize, 0, list.len() & !0xf);
                }
                if let Some(gpu) = (*snap_dev).gpu.as_any().downcast_ref::<gpu::GpuManager::ver>() {
                    let sv = gpu.g15_stats_vtx_bytes(0x610);
                    dump("stats vtx", sv.as_ptr() as usize, 0, sv.len() & !0xf);
                    for (id, d) in gpu.g15_uma_descriptors_in_use() {
                        dev_info!(snap_dev.as_ref(), "G15 watchdog snapshot job={} uma descriptor {}: {:x?}\n", st.job_id, id, d);
                    }
                }
                let stats = st._resources.queue().pm().scene_stats_bytes();
                dump("PM scene stats", stats.as_ptr() as usize, 0, stats.len().min(0x80) & !0xf);
                let metrics = st._resources.queue().pm().page_metrics_bytes();
                dump("PM page metrics", metrics.as_ptr() as usize, 0, metrics.len().min(0x140) & !0xf);
                if let Ok(pool) = st._resources.queue().pm().pool_bytes() {
                    let base = pool.as_ptr() as usize;
                    dump("PM pool", base, 0, pool.len() & !0xf);
                }
            };
            gpu.g15_set_watchdog_snapshot(KBox::new(f, GFP_KERNEL)?);
        }
        {
            let frag_job = job.get_frag()?;
            frag_job.add(barrier, vm_slot)?;
            frag_job.add_cb(
                frag_cmd.cmd,
                vm_slot,
                G15RenderPairFinal::ver::callback(done.clone(), frag_slot.clone(), frag_timing),
            )?;
            frag_job.next_seq();
        }
        {
            let ta_job = job.get_vtx()?;
            ta_job.add(init_buffer, vm_slot)?;
            ta_job.add_cb(
                ta_cmd.cmd,
                vm_slot,
                G15RenderPairFinal::ver::callback(done, ta_slot.clone(), ta_timing),
            )?;
            ta_job.next_seq();
        }
        Ok(())
    }
}
