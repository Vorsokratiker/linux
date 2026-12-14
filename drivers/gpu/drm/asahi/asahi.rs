// SPDX-License-Identifier: GPL-2.0-only OR MIT
#![recursion_limit = "2048"]

//! Driver for the Apple AGX GPUs found in Apple Silicon SoCs.

mod alloc;
mod buffer;
mod channel;
mod debug;
mod driver;
mod event;
mod file;
mod float;
mod fw;
mod g15_builtin_profile;
mod gem;
mod gpu;
mod hw;
mod initdata;
mod mem;
mod microseq;
mod mmu;
mod object;
mod pgtable;
mod queue;
mod regs;
mod render_input;
mod render_profile;
mod slotalloc;
mod util;
#[cfg(CONFIG_DRM_ASAHI_MAPLE_TREE)]
mod vm;
mod workqueue;

kernel::module_platform_driver! {
    type: driver::AsahiDriver,
    name: "asahi",
    description: "AGX GPU driver for Apple silicon SoCs",
    license: "Dual MIT/GPL",
    params: {
        debug_flags: u64 {
            default: 0,
            // permissions: 0o644,
            description: "Debug flags",
        },
        fault_control: u32 {
            default: 0xb,
            // permissions: 0,
            description: "Fault control (0x0: hard faults, 0xb: macOS default)",
        },
        initial_tvb_size: usize {
            default: 0x8,
            // permissions: 0o644,
            description: "Initial TVB size in blocks",
        },
        robust_isolation: u32 {
            default: 0,
            // permissions: 0o644,
            description: "Fully isolate GPU contexts (limits performance)",
        },
        g15_render_dump: u32 {
            default: 0,
            description: "G15 render: write each built pass to debugfs asahi/g15_render_last (G15RDMP1)",
        },
        g15_render_dry_run: u32 {
            default: 0,
            description: "G15 render: build and dump each pass, then fail it with ECANCELED instead of publishing",
        },
        g15_render_trial: u32 {
            default: 0,
            description: "G15 render (W8t): let an explicitly flagged TRIAL profile (native gaps pinned by a reviewed policy) publish, for bounded hardware experiments",
        },
        g15_render_stop_stage: u32 {
            default: 0,
            description: "G15 render (W8h/W8i): abort the submit with ECANCELED at the first stop-capable stage numbered N or later (0: off)",
        },
        g15_compute_stop_stage: u32 {
            default: 0,
            description: "G15 compute (W8j): number the Compute channel construction checkpoints and abort the submit with ECANCELED at the first stop-capable one numbered N or later (0: off)",
        },
        g15_stage_delay_ms: u32 {
            default: 0,
            description: "G15 (W8k): busy-wait this many ms after each printed stage breadcrumb, so a remote log stream catches up before a hard reset (0: off)",
        },
        g15_render_trace: u32 {
            default: 0,
            description: "G15 render (W8h): print a pr_emerg breadcrumb at every submit stage; also the per-job compute submit and completion lines (about 21 per job)",
        },
        g15_recovery: u32 {
            default: 0,
            description: "G15 (#16): after a GPU fault/timeout, fail the pending work and resume the firmware (0: leave it halted and in flight)",
        },
        g15_ordinary_compute: u32 {
            default: 0,
            description: "G15 (I05): accept a flags-0 compute whose CDM stream lies in a user-bound BO (0: ENODEV, as before)",
        },
        g15_render_user_vdm: u32 {
            default: 0,
            description: "G15 (I09 R1): accept a DRM_ASAHI_RENDER_G15_HYBRID user render whose VDM stream lies in a user-bound BO (0: ENODEV)",
        },
        g15_render_user_rt: u32 {
            default: 0,
            description: "G15 (I09 R5): with g15_render_user_vdm, accept a HYBRID render whose render target is a user-bound RW BO; completion on the fence only (0: ENODEV)",
        },
        g15_render_user_regs: u32 {
            default: 0,
            description: "G15 (I09 R3): with g15_render_user_vdm, accept a HYBRID render with DRM_ASAHI_RENDER_G15_USER_REGS, whose ISP/PPP/ZLS register values come from the render command (0: ENODEV)",
        },
        g15_render_mesa_shape: u32 {
            default: 0,
            description: "G15 (I09 R8): with g15_render_user_vdm, admit Mesa's render submit shape for a HYBRID render: an optional SET_FRAGMENT_ATTACHMENTS prefix, input syncs, several or timeline output syncs and barriers of 0 (0: one render, one binary out sync)",
        },
        g15_render_bridge: u32 {
            default: 0,
            description: "G15 (I09 R8b): accept DRM_IOCTL_ASAHI_G15_BRIDGE (root) and run a plain Mesa render on the installed bridge bundle; also needs g15_render_user_vdm, _user_rt, _user_regs and _mesa_shape (0: ENODEV)",
        },
        g15_render_user_bgeot: u32 {
            default: 0,
            description: "G15 (I09 R7): with g15_render_bridge, a plain render with a nonzero bg.usc (eot.usc) uses its own background (end-of-tile) program instead of the bundle's (0: always the bundle's)",
        },
        g15_retire_spin_us: u32 {
            default: 50,
            description: "G15: the age waits (g15_reseed_min_age_us, g15_teardown_age_us) sleep with no slack until this many us before the deadline, then spin the rest (0: sleep all the way; >= the wait: spin all of it)",
        },
        g15_teardown_age_us: u32 {
            default: 0,
            description: "G15 teardown arm (0: off): queue/Vm teardown and the GEM unbind of a VM whose job just finished wait until this many us after the last job's completion (max 10000)",
        },
        g15_job_timeout_ms: u32 {
            default: 0,
            description: "G15 (#16) watchdog: a job still running after this many ms, with no firmware timeout, fail-stops the GPU like a firmware crash: pending fences fail, new submits get ENODEV, firmware-visible memory is kept (0: the scheduler's 100 s timeout, which only logs)",
        },
        g15_render_user_isp_arrays: u32 {
            default: 1,
            description: "G15 R9: take 3D 0x15109/0x15101 (ISP scissor and depth-bias array bases) from the command instead of the bridge bundle (0: the bundle's)",
        },
        g15_render_builtin: u32 {
            default: 1,
            description: "G15 R9: with no bridge bundle installed, plain renders use the kernel's built-in profile and zeroed sections (0: ENODEV without a bridge)",
        },
        g15_render_max_dim: u32 {
            default: 8192,
            description: "G15: largest plain-render target side, 256..16384 (0: 256); 8192 default (5120x3328 and 8192x8192 exact)",
        },
        g15_idle_off_delay_ms: u32 {
            default: 0,
            description: "G15 experiment: GPU idle power-off delay in ms written to q4 +0x9a0 (0: the 2 ms default)",
        },
        g15_pmp_report_gfx: u32 {
            default: 0,
            description: "G2 step 3: report the GPU active to the running PMP (SOC-DEV-PS-REQ bit 8) before the GFX ASC RUN; requires g15_pmp READY; 2: same steps without the write",
        },
        g15_pmp_report_diag_ms: u32 {
            default: 0,
            description: "G2 diagnostic: sleep this long (<= 1000 ms) after each PMP report marker so it reaches the host before the next step",
        },
        g15_pmp_sram_export: u32 {
            default: 0,
            description: "G2 (read-only): copy the PMP SRAM at probe (only if powered and not running) to debugfs asahi/g15_pmp_sram",
        },
        g15_pmp_sram_objects: u32 {
            default: 0,
            description: "G2 (read-only): log fixed PMP SRAM object words of the running PMP (READY) before any AGX vote; 2: also read the GPU words its AGX callbacks write (paused by g15_pmp_report_diag_ms)",
        },
        g15_agx_report_slot0: u32 {
            default: 0,
            description: "G2 experiment (writes): with the PMP running and no vote, program slot 0 of the AGX report bank (0x2_90d14400) as the PMP's vote callback does, enable it, read back, disable; markers paused by g15_pmp_report_diag_ms",
        },
        g15_single_start: u32 {
            default: 0,
            description: "G2 experiment: start the GFX ASC once, as natively (skip the temporary UAT preflight RUN/stop)",
        },
        g15_fabric_tunables: u32 {
            default: 0,
            description: "G2 experiment: replay the native 24-register GPU fabric-port tunable sequence (pmgr[54], bit 31 on +0x200..+0x254) before each GFX ASC RUN; 2: read-only preflight at both; 3: write only before the persistent RUN; 4: write only before the first (preflight) RUN",
        },
        g15_render_stencil: u32 {
            default: 1,
            description: "G15: bridge stencil (uncompressed level-0 S8). 1 (default): 3D 0x15339/0x15341/0x15229 from stencil.base; 2: also TA 0x1c1b9 (experiment); 0: stencil is ENODEV",
        },
        g15_legacy_relocate: u32 {
            default: 0,
            description: "G15 F2 fallback (default 0): 1 writes R9 built-in sections through the old staged apply_section copy instead of the in-place clear",
        },
        g15_reseed_min_age_us: u32 {
            default: 0,
            description: "G15: hold a render's lease/reseed until the previous render finished at least this many us ago (F2; default 0: with g15_evctl_count bit 1 renders run back to back; 300 was needed without it)",
        },
        g15_retire_trace: u32 {
            default: 0,
            description: "G15 F2 diagnostic: for 24 renders, log q22/q4 shared words that change in the 300 us after the previous job completed",
        },
        g15_evctl_trace: u32 {
            default: 0,
            description: "G15 F2 diagnostic: log the firmware-written event-control words of the first 80 reseeded states",
        },
        g15_pre_delay_us: u32 {
            default: 0,
            description: "G15 F2 discriminator: busy-wait this many us at the g15_evict_kib point (before channel lease/reseed)",
        },
        g15_evict_kib: u32 {
            default: 0,
            description: "G15 F2 discriminator: write this many KiB of unrelated kernel memory before each render publish",
        },
        g15_perf_boost: u32 {
            default: 0,
            description: "G15 clock experiment: at the first submission write the ADT performance-boost words into q4 (+0x98 min util, +0x9c CE step, +0xa4 valid); 2 also sets +0x90 target to g15_perf_target",
        },
        g15_perf_target: u32 {
            default: 0,
            description: "G15 clock experiment: q4 +0x90 performance target written when g15_perf_boost=2",
        },
        g15_inflight: u32 {
            default: 3,
            description: "G15: most ordinary compute jobs of one client (VM) in flight at once, queued on the firmware ring behind the running one as macOS does; renders and other clients still run one job at a time and stop further joins while they wait. Above 1 also holds q4 +0x074 at 1 (macOS: active clients). 1 = one G15 job device-wide (before patch 0015). Runtime override: debugfs asahi/g15_inflight (1-4; 0 = this value). Default 3",
        },
        g15_render_inflight: u32 {
            default: 2,
            description: "G15: most renders of one queue in flight at once (macOS on one TA/3D queue pair: the next pass's TA runs while the previous 3D still runs). Only Mesa renders with their own render target join, with g15_relink=0, g15_render_serial=0 and persistent fixed sections. 1 = one render at a time (before patch 0016). Runtime override: debugfs asahi/g15_render_inflight (1-4; 0 = this value). Default 2",
        },
        g15_q4_hold: u32 {
            default: 0,
            description: "G15: 1 holds q4 +0x074 at 1 also with g15_inflight=1, instead of 0 -> 1 -> 0 around every job",
        },
        g15_ut_engagement: u32 {
            default: 1,
            description: "G15: q4 +0x7d0 UT engagement (macOS writes 1). The firmware's clock-check limiter (HwDataA +0xbe0, limiter id 4) only raises the performance state while the measured GPU clock reaches nominal; that needs the pms_c1ppt power domain on (device tree, 0025). 0 turns the check off. Default 1",
        },
        g15_evctl_clean: u32 {
            default: 0,
            description: "G15 F2 experiment: DC CVAC each reseeded event-control stamp and control block",
        },
        g15_evctl_count: u32 {
            default: 3,
            description: "G15 F2: after reseeding an event-control state, set its stamp to the number of commands that use the state (1 per Linux command; macOS raises it once per queued command). Bit 0: compute (1), bit 1: render (2 on the 3D lease's state, which the TA and 3D commands share; 0 on the TA lease's unused one); 0: leave it at 0 (old behaviour)",
        },
        g15_compute_reseed_min_age_us: u32 {
            default: 0,
            description: "G15: like g15_reseed_min_age_us, for compute submissions (default 0: with g15_evctl_count bit 0 set, 8500 back-to-back compute jobs ran without the wait)",
        },
        g15_sku_clean: u32 {
            default: 0,
            description: "G15 F2 experiment: DC CIVAC each written SKU slot to the point of coherency",
        },
        g15_persist_audit: u32 {
            default: 0,
            description: "G15 F2 diagnostic: after each of the first 64 render jobs, log which persistent fixed sections are no longer zero",
        },
        g15_persist_clear_mask: u32 {
            default: 0xffffffff,
            description: "G15 F2 experiment: with g15_persist_fixed=2, the sections (bit = index) cleared every render",
        },
        g15_persist_fixed: u32 {
            default: 1,
            description: "G15: keep the R9 built-in fixed sections per VM instead of reserving them every render; 1 (default): clear them once per VM (renders leave them zero, as on macOS); 2: also clear them before every render under the device slot (~235 us per render, the F2 containment before 0010); 0: reserve every render",
        },
        g15_zero_mode: u32 {
            default: 2,
            description: "G15: how R9 built-in sections are cleared in place: 1 (default) ordinary stores; 0 memset, whose DC ZVA zeros the GPU does not see (hangs within ~30-90k heavy renders, F2); 2 memset then DC CIVAC to PoC",
        },
        g15_min_gap_us: u32 {
            default: 0,
            description: "G15 F2 experiment: publish a render no sooner than this many us after the previous render job finished (0: off)",
        },
        g15_profile_cache: u32 {
            default: 1,
            description: "G15 row 19: 1 (default) keeps each queue's last parsed render profile and reuses it while the submitted profile bytes are unchanged, validating it once; 0 parses and validates the profile on every render (~40 us CPU per render)",
        },
        g15_job_timing: u32 {
            default: 0,
            description: "G15 diagnostic: 1 logs one G15T line per render job with CLOCK_MONOTONIC ns stamps (submit in, slot, published, TA done, 3D done, finish) and the GPU timing record; 2 also sums each submit stage's ns per ordinal (g15_accounting stage_ns); 3 logs each stage (G15S) instead",
        },
        g15_fw_sched_probe: u32 {
            default: 0,
            description: "G15 diagnostic: any nonzero value logs non-Flag events, scheduler and TVB/BufferInfo state and the watchdog RGX words; 1 reads the firmware scheduler master/pending words (FW VA 0xfffffc000010e580..+0x18) through the UAT tables in g15_accounting and recovery snapshots; 2 also samples them 2M times from RAM (cache line invalidated per read) on every g15_accounting read and dumps the TVB page list and blocks; 6 reads the fragment unit's RGX status (c020/c028/c038/c120/c128) at a firmware timeout while parked in the fragment wait; 7 dumps the RGX status page (sgx +0xc000..+0xd000 except +0xc100/+0xc128) at a firmware timeout and in g15_accounting while parked in the fragment wait; 12 reads the park vector (c020/c028/c038/c120) once at the first stable fragment park after each render publication; 17 instead reads the 29 RGX registers the firmware initialization reads plus 0x1c058/0x1c858 (64-bit each), only at a park held for 10 ms; 18 traces the firmware unit table for 2 ms after each of the first 8 render publications (firmware RAM only, no MMIO)",
        },
        g15_fault_walk: u32 {
            default: 0,
            description: "G15 multi-process diagnostic (read-only): on every reported GPU fault, walk the faulting slot's page table for the fault address and log each level's entry through cached and uncached mappings",
        },
        g15_submission_tag: u32 {
            default: 0,
            description: "G15 G2 experiment (0: profile value): per-submission tag written at TA +0x840 and 3D +0xb88 (native x192: 0x1000065)",
        },
        g15_relink_clone: u32 {
            default: 0,
            description: "G15 G2 discriminator (0: off; needs g15_relink, e.g. 2): instead of relinking, copy each single-chunk list ending past +0x3f byte for byte to a fresh arena chunk and repoint only its tilemap root and TPC head",
        },
        g15_tvb_fill: u32 {
            default: 0,
            description: "G15 G2 discriminator (0: off; needs g15_relink, e.g. 2): fill every TVB block with this byte (low 8 bits) and clean it to PoC before each TA publication, and skip relinking",
        },
        g15_tvb_pa_probe: u32 {
            default: 0,
            description: "G15 G2 diagnostic (read-only, capped at 8 jobs): cache the TVB leaf PTEs before publication, then after both pipes finish log the cached PTEs for up to 16 active TPC heads",
        },
        g15_ta_psg_bits: u32 {
            default: 0,
            description: "G15 G2 experiment (0: off): bits ORed into the TA's TE_PSG registers 0x1c0b1 and 0x1c850 (0x4000 = Rogue cache_bypass, bit 14)",
        },
        g15_relink_pad_b1: u32 {
            default: 0,
            description: "G15 G2 discriminator (0: keep): with g15_relink_pad, the value written into byte 1 (encoded primitive base) of each padded copy",
        },
        g15_relink_pad: u32 {
            default: 0,
            description: "G15 G2 discriminator (0: off; needs g15_relink, e.g. 2): instead of relinking, insert this many copies of a single-chunk list's last 6-byte record, mask byte cleared, before its terminal and move its TPC tail, so the same records end 6 bytes per copy later",
        },
        g15_hwdatab_ae: u32 {
            default: 0,
            description: "G15 G2 experiment: 1 writes the native HwDataB pair +0xae0 = 0, +0xae4 = 0x31 (firmware then leaves RGX 0x12020 bit 42 clear, as native)",
        },
        g15_rgx_set_off: u32 {
            default: 0,
            description: "G15 G2 experiment (0: off): RGX word offset (one of the 29 firmware-read offsets or its high word) to set to (old & !g15_rgx_set_mask) | (g15_rgx_set_val & mask) after each render publication, once the TA is active and the fragment unit idle",
        },
        g15_rgx_set_at_park: u32 {
            default: 0,
            description: "G15 G2 experiment: 1 applies g15_rgx_set_off/_mask/_val at the probe-17 durable park (after its reads) instead of during each TA; 2 applies it once before the GFX ASC starts, after an acknowledged g15_pmp_report_gfx=1 vote",
        },
        g15_rgx_set_mask: u32 {
            default: 0,
            description: "G15 G2 experiment: bit mask for g15_rgx_set_off",
        },
        g15_rgx_set_val: u32 {
            default: 0,
            description: "G15 G2 experiment: bit values for g15_rgx_set_off (within g15_rgx_set_mask)",
        },
        g15_relink: u32 {
            default: 0,
            description: "G15 G2 workaround, superseded by g15_frag_15021_bit0=0: publish 3D only after the TA completes and rewrite every tile list with content past byte 0x40 of a chunk into chunks that end by +0x40: 1 only renders Mesa marks DRM_ASAHI_RENDER_G15_LONG_LISTS, 2 every render, 0 off (default)",
        },
        g15_frag_15021_bit0: u32 {
            default: 0,
            description: "G15: Fragment register 0x15021 (ISP control) bit 0: 0 (default) clear in every render, as native long-list renders have it (0xc000); with it set, a tile list past byte 0x40 of its chunk times out (G2). 1 sets it, 2 keeps the profile's 0xc001, 3 clears it only on renders Mesa marks DRM_ASAHI_RENDER_G15_LONG_LISTS, 4 keeps the profile's value on each queue's first render and clears it after",
        },
        g15_tilemap_zero: u32 {
            default: 1,
            description: "G15: zero each pass's TVB tilemap with plain stores and clean it before the TA (the TA writes only touched tiles; the fragment pass reads every nonzero entry) (0: off)",
        },
        g15_relink_log: u32 {
            default: 0,
            description: "G15 G2 workaround diagnostic: log every relink snapshot (roots, TPC heads)",
        },
        g15_relink_raw: u32 {
            default: 1,
            description: "G15 G2 workaround: split long tile lists every g15_relink_cap bytes regardless of record boundaries (1), instead of at token boundaries of the known grammar (0); multi-draw lists are always cut between their 9-byte records",
        },
        g15_relink_settle_us: u32 {
            default: 200,
            description: "G15 G2 workaround: wait this many us after the TA completion stamp before reading the tilemap/TPC (the stamp precedes their visibility)",
        },
        g15_relink_cap: u32 {
            default: 0x38,
            description: "G15 G2 workaround: largest payload (bytes, whole tokens) ahead of a link in a relinked chunk, 0x30..0x3c; with g15_relink_raw=1 the split offset (default 0x38)",
        },
        g15_render_serial: u32 {
            default: 0,
            description: "G2 experiment: publish the TA command first and the 3D command only after the TA completion stamp changes (bounded 1 s), instead of 3D first with its Barrier waiting on TA (0: off)",
        },
        g15_q22_drain_ms: u32 {
            default: 2000,
            description: "G15 experiment: q22 drain deadline before a shared bank-1 unmap, in ms (0: Apple's 150)",
        },
        g15_q22_apple_release: u32 {
            default: 1,
            description: "G15: release a range-8 kernel object as macOS 14.8.3 does: PTEs uncached, one q22 record {va, 0, ctx 0x40, 1, flags 2}, kick, wait drained, then clear PTEs (0: old per-page records with phys pages)",
        },
        g15_q22_map_records: u32 {
            default: 1,
            description: "G15 experiment: post a q22 record when a bank-1 object is mapped (0: no map records, as macOS 14.8.3 in the 2026-12-04 traces)",
        },
        g15_bank1_va_rest_ms: u32 {
            default: 0,
            description: "G15 experiment: keep a freed range-7 bank-1 VA reserved this many ms before another object may get it (0: reuse at once)",
        },
        g15_bank1_release_defer_ms: u32 {
            default: 0,
            description: "G15 experiment: keep a dropped bank-1 object mapped this many ms before its q22 release/unmap runs (0: release at once). macOS keeps the parameter-buffer Info of an exited client 5-8 s",
        },
        g15_q22_range7_unmap_records: u32 {
            default: 1,
            description: "G15 experiment: post a q22 unmap record when a range-7 bank-1 object is freed (0: none, as macOS 14.8.3 posts only range-8 release records; the PTEs are still cleared after a drain)",
        },
        g15_reap_parts: u32 {
            default: 3,
            description: "G15 experiment: which parts of a dead client's render memory the reap frees: bit0 window heaps (TVB, TPC, ctx-switch) with their fixed sections, bit1 render UMA heap; parts not selected stay leaked",
        },
        g15_pb_bind: u32 {
            default: 0,
            description: "G15 experiment, PB slot protocol as macOS 14.8.3: bit0 BufferInfo +0x8 (last_id) = PB slot before each render job, -1 after its completion (and -1 when the TVB blocks are installed); bit1 rewrite the PB descriptor record's first qword before every render job; bit2 leave the PB descriptor and UMA page-pool records as they are at queue teardown (no zeroing; the next owner rewrites them)",
        },
        g15_teardown_release: u32 {
            default: 1,
            description: "G15 experiment (macOS 8d order): the last queue of a client frees the VM's render windows and render UMA heap in its teardown, after the firmware release and with the job slot held, while the VM still owns its context (1); 2: only zero their PTEs and keep (leak) the pages; 0: hand them to the dead-windows reap at a later submit",
        },
        g15_teardown_unmap_parts: u32 {
            default: 3,
            description: "G15 experiment, with g15_teardown_release=2: which ranges get their PTEs zeroed: bit0 the window heaps, bit1 the render UMA heap (pages always kept)",
        },
        g15_bind_flush: u32 {
            default: 0,
            description: "G15 experiment: bit0 flush the whole GPU TLB (tlbi_all) instead of the slot's ASID when a VM takes a slot; bit1 also flush it all on every bind, even of the same VM to its old slot; bit2 flush it all after the teardown unmap (g15_teardown_release=2)",
        },
        g15_pb_unmap: u32 {
            default: 0,
            description: "G15 experiment (macOS 8e): at queue teardown, after the firmware release, unmap the parameter buffer's block list and then its page list from the client's context with the user-slot handoff protocol (AttrIndex 2, flush[slot] addr/size/0xdead-tagged addr, state 2, PTEs 0, state 0)",
        },
        g15_gptbat_inval_low32: u32 {
            default: 0,
            description: "G15 experiment (macOS 8e context invalidate): when a VM is dropped, its GPTBAT entry keeps only the low 32 bits of each qword with the valid bit clear (0: clear only the valid bit)",
        },
        g15_teardown_keep_tvb: u32 {
            default: 2,
            description: "G15 experiment, with g15_teardown_release=1: 1 keep (leak, mapped) the render windows below range 5 (eGartRange-1 TVB/TPC/ctxswitch at 0x10_xxxx_xxxx), free the other windows and the render UMA heap; 2 hand those windows to the reap, freed after g15_reap_min_age_ms",
        },
        g15_reap_min_age_ms: u32 {
            default: 1100,
            description: "G15 experiment: the reap frees a dead client's render memory only when the client died at least this many ms ago (0: at the next submit)",
        },
        g15_q22_wake_kick: u32 {
            default: 1,
            description: "G15 experiment: send the firmware kick doorbell before each q22 drain note (0: the note alone, as Apple)",
        },
        g15_omit_ane_doorbell: u32 {
            default: 0,
            description: "G15 experiment: leave HwDataB io_mappings[25] (ANE doorbell, ANE_SYS domain off under Linux) empty",
        },
        g15_tvb_blocks_native40: u32 {
            default: 1,
            description: "G15: install the native 2560x1664 render's 40 TVB blocks (0: the small profile's 11, which overflow at ~8 full-panel layers per render)",
        },
        g15_render_payload_dump: u32 {
            default: 0,
            description: "G15 (I09): with g15_render_dump, append the installed AUX_CODE/VS/FS USC payloads and VDM/PPP entry selectors to g15_render_last at the first Fragment publish (native triangle layout only; anything else fails the submit)",
        },
    },
}
