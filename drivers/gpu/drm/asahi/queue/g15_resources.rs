// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! G15 (J613/J615, firmware V14_7) render resource owners (I04 work item W6).
//!
//! This module allocates and owns the kernel-side objects that one native
//! clear or one native triangle pass references, as described by the
//! `resources[]` records of the shared `g15-render-bundle-v1` contract:
//!
//! * per queue ([`G15RenderQueueResources`]): the PM record pool together with
//!   its trailing PM state (3D `+0x38` / TA `+0x34` target), the PM scene,
//!   page-metrics and scene-statistics objects the records point at, the
//!   "Firmware Page List Entries" resource, the native TVB blocks with their
//!   page list (BufferInfo `+0x1c`), and the PB descriptor-table entry;
//! * per pass ([`G15RenderResources`]): the render context-switch region, the
//!   optional legacy preemption buffers, the TVB tilemap, heap/layer metadata
//!   and tail pointer cache, the kernel-owned render target and the validated
//!   user payload sections (VDM, USC programs, PBE, uniforms).
//!
//! Nothing here builds or publishes firmware commands, and nothing here
//! writes device-global firmware tables. Integration (W8) moves a
//! [`G15RenderResources`] into the job and publishes the PB descriptor.
//!
//! Every size, alignment, address class and initialization rule that is only
//! known from the native capture comes from a profile field typed
//! [`G15Profiled`]. An unresolved field fails the constructor with `EINVAL`.
//! Values recovered from the Apple host driver and already present in the
//! tree (`buffer::G15_J615_PM_*`) are not re-derived; the profile is checked
//! against them and a disagreement also fails with `EINVAL`.
//!
//! # Placement
//!
//! A native resource is described by its Apple eGartRange and the attribute
//! bits of its leaf PTE ([`G15PteClass`]). Each Linux heap that already
//! exists for the compute path has exactly one such class (see
//! [`G15RenderHeaps`]). A resource is placed in the first heap whose class is
//! equal to the profile's class; if that is a profile window and it is full
//! (ENOSPC), the next window of the same class is tried. Native classes that
//! no existing heap realizes (for example the eGartRange-1 user window that
//! holds the native TVB) need a [`G15RenderVaWindow`], which the integrator
//! creates once per VM from a profile window and passes in. No heap matches
//! means `EINVAL`.
//!
//! # Lifetime and drop order
//!
//! The firmware may touch every object here until both the TA and the 3D
//! command of a pass have retired. Rules:
//!
//! 1. A [`G15RenderResources`] is moved into the job that publishes the pass
//!    and dropped only from the completion path, after both pipes report
//!    completion (doneptr == wptr on the TA and on the 3D queue), exactly as
//!    the compute path keeps its per-launch assets.
//! 2. It holds an `Arc` to the per-queue [`G15RenderQueueResources`], so the PM
//!    pool, FW page list and PB entry outlive every pass that references them,
//!    even if the DRM queue is destroyed first.
//! 3. The render target is an `Arc` so the integrator may keep it past
//!    retirement for `G15_READBACK`. An I09 R5 pass has none: its target is
//!    a user BO that the driver neither allocates nor keeps.
//! 4. Fields drop in declaration order. Per-pass objects drop user payloads
//!    first, then the render target reference, TVB objects, preempt buffers,
//!    the context-switch region, and finally the per-queue reference. The
//!    per-queue object drops the PB lease first, then the FW page list, the
//!    record pool, and last the scene/metrics/statistics objects the records
//!    point to. The PB table entry itself lives in InitData: the integrator
//!    must zero it before the last reference to [`G15RenderQueueResources`]
//!    goes away.
//!
//! The heaps are `keep_garbage` heaps, so a dropped allocation is not reused
//! until the allocator's garbage collection runs.

#![allow(dead_code)]

use core::ops::Range;
use core::sync::atomic::{
    AtomicU64,
    Ordering, //
};

use kernel::prelude::*;
use kernel::sync::{Arc, Mutex};

use crate::alloc::{self, Allocator};
use crate::driver::AsahiDevice;
use crate::fw::types::*;
use crate::{buffer, fw, mmu};

/// Leaf-PTE attribute bits compared between the native capture and a Linux
/// heap: AP (bits 6..7), memory attribute (bits 2..4) and the high attribute
/// field (bits 52..63: PXN, UXN, GPU access and the OS bits). Address, type,
/// AF and non-global bits are excluded. This is the UAT PTE layout used by
/// `pgtable.rs` (`UAT_PROT_BITS`), not a capture-derived value.
pub(crate) const G15_PTE_ATTR_MASK: u64 = (0xfff << 52) | (3 << 6) | (7 << 2);

/// One value from a `g15-render-bundle-v1` profile.
///
/// The exporter writes `Unresolved` for every value it could not prove from
/// the capture, and lists the value under the bundle's `unresolved[]` key.
#[derive(Clone, Copy, Debug)]
pub(crate) enum G15Profiled<T> {
    /// Value proven by the capture.
    Resolved(T),
    /// Value listed in the bundle's `unresolved[]`.
    Unresolved,
}

impl<T: Copy> G15Profiled<T> {
    /// Return the resolved value, or fail closed with `EINVAL`.
    fn need(&self, what: &str) -> Result<T> {
        match self {
            G15Profiled::Resolved(v) => Ok(*v),
            G15Profiled::Unresolved => {
                pr_err!("G15 render resources: profile value {} is unresolved\n", what);
                Err(EINVAL)
            }
        }
    }
}

fn reject(what: &str) -> Error {
    pr_err!("G15 render resources: profile value {} is inconsistent\n", what);
    EINVAL
}

/// Native placement class of one resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15PteClass {
    /// Apple eGartRange of the native GPUVA (`AGXGart::returnGartRange()`).
    /// From g15-render-bundle-v1 `resources[].address_space`.
    pub(crate) gart_range: u8,
    /// Native leaf PTE masked with [`G15_PTE_ATTR_MASK`].
    /// From g15-render-bundle-v1 `resources[].pte_evidence`.
    pub(crate) pte_attr: u64,
}

impl G15PteClass {
    const fn of(gart_range: u8, prot: mmu::Prot) -> Self {
        Self {
            gart_range,
            pte_attr: prot.as_pte() & G15_PTE_ATTR_MASK,
        }
    }
}

/// Initial contents of a resource.
#[derive(Clone, Copy, Debug)]
pub(crate) enum G15ResourceInit<'a> {
    /// Zero-filled.
    Zero,
    /// Captured bytes copied to offset 0. They must fit in the resource.
    /// Only for kernel-object roles whose initialization rule the bundle
    /// proves; live control bytes are never accepted here.
    Bytes(&'a [u8]),
}

/// One `resources[]` record of g15-render-bundle-v1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15ResourceReq<'a> {
    /// From g15-render-bundle-v1 `resources[].size` (bytes).
    pub(crate) size: G15Profiled<usize>,
    /// From g15-render-bundle-v1 `resources[].alignment` (bytes, power of two).
    pub(crate) alignment: G15Profiled<usize>,
    /// From g15-render-bundle-v1 `resources[].address_space` and
    /// `resources[].pte_evidence`.
    pub(crate) class: G15Profiled<G15PteClass>,
    /// From g15-render-bundle-v1 `resources[].initialization`.
    pub(crate) init: G15Profiled<G15ResourceInit<'a>>,
}

/// A native VA window that no existing Linux heap covers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15VaWindowProfile {
    /// First GPUVA of the window. From g15-render-bundle-v1
    /// `resources[].address_space` (the native window of the resources that
    /// use this class).
    pub(crate) start: u64,
    /// End GPUVA (exclusive). Same source.
    pub(crate) end: u64,
    /// Class of every mapping in the window.
    pub(crate) class: G15PteClass,
}

/// Relocation encodings from g15-render-bundle-v1 `relocations[].encoding`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum G15RelocEncoding {
    /// Write target GPUVA plus addend, little endian.
    FullAddress,
    /// `((target + addend - address_base) >> address_shift) << field_shift`,
    /// inserted under `mask` into the native word.
    Bitfield {
        address_base: u64,
        address_shift: u8,
        field_shift: u8,
        mask: u64,
    },
}

/// Targets a PB descriptor relocation may name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15PbRelocTarget {
    /// The queue's TVB buffer Info object (TA `+0x24` / 3D `+0x28`).
    BufferInfo,
    /// The PM record pool base.
    PmPool,
    /// The FW page list resource.
    FwPageList,
    /// The queue's TVB page list (BufferInfo `+0x1c`, RESOURCE 12). Capture
    /// 5: word 0 = `(VA - 0x10_0000_0000) >> 4` (0x22800 for the native list
    /// at 0x10_0022_8000), a bitfield relocation against the eGartRange-1
    /// window base.
    TvbPageList,
}

/// One relocation inside the 16-byte PB descriptor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15PbReloc {
    /// Byte offset inside the descriptor. From `relocations[].offset`.
    pub(crate) offset: usize,
    /// 4 or 8. From `relocations[].width`.
    pub(crate) width: usize,
    /// From `relocations[].target_resource`.
    pub(crate) target: G15PbRelocTarget,
    /// From `relocations[].addend`.
    pub(crate) addend: i64,
    /// From `relocations[].encoding`.
    pub(crate) encoding: G15RelocEncoding,
}

/// Captured PB descriptor-table record for the render buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15PbDescriptorProfile {
    /// Native record words, before relocation. From the captured
    /// PB descriptor-table section (`sections[]`, role pb_descriptor).
    pub(crate) words: [u32; 4],
    /// Relocations applied to `words`, in order.
    pub(crate) relocs: [Option<G15PbReloc>; 4],
}

impl G15PbDescriptorProfile {
    /// Whether word 0 (natively the TVB page list) comes from a TVB page
    /// list relocation that keeps none of the native word's bits. A replay
    /// profile needs this: the literal native word names Apple's page list,
    /// which this driver does not own. Evidence-only dumps may carry the
    /// literal word.
    pub(crate) fn word0_relocated(&self) -> bool {
        self.relocs.iter().flatten().any(|r| {
            r.target == G15PbRelocTarget::TvbPageList
                && r.offset == 0
                && (r.width == 4 || r.width == 8)
                && match r.encoding {
                    G15RelocEncoding::FullAddress => true,
                    G15RelocEncoding::Bitfield { mask, .. } => {
                        u64::from(self.words[0]) & !mask == 0
                    }
                }
        })
    }
}

/// Per-queue resource profile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15QueueResourceProfile<'a> {
    /// PM record pool, records plus trailing PM state, as one extent.
    /// From g15-render-bundle-v1 `resources[]` role `pm_record_pool`.
    pub(crate) pm_pool: G15ResourceReq<'a>,
    /// Offset of the PM state inside the pool: `FR.u64@0x38 - PMPOOL`
    /// (checklist F07). From g15-render-bundle-v1 `fields[]`/`relocations[]`
    /// for 3D `+0x38`. Must equal the tree's 80 x 0x80 record bytes.
    pub(crate) pm_state_offset: G15Profiled<usize>,
    /// PM state size. From g15-render-bundle-v1 `resources[]` role
    /// `pm_state` (the declared extent, not a mapped run).
    pub(crate) pm_state_bytes: G15Profiled<usize>,
    /// "Firmware Page List Entries". From g15-render-bundle-v1 `resources[]`
    /// role `pm_fw_page_list`.
    pub(crate) fw_page_list: G15ResourceReq<'a>,
    /// PB descriptor record. From g15-render-bundle-v1 `sections[]` and
    /// `relocations[]` of the PB descriptor table (initial resource
    /// registration under `publication`).
    pub(crate) pb_descriptor: G15Profiled<G15PbDescriptorProfile>,
    /// Native TVB blocks. From g15-render-bundle-v1 BufferInfo block list
    /// (`+0x38`) and page list (`+0x1c`).
    pub(crate) tvb_blocks: G15Profiled<G15TvbBlockProfile<'a>>,
    /// TVB page list (BufferInfo `+0x1c`): the page IDs of `tvb_blocks`, u32
    /// each, in a separate object with its own class (capture 5: eGartRange
    /// 1, attr 0xe0000000000000, at 0x10_0022_8000). From RESOURCE 12;
    /// `None` when the profile has no such record (evidence-only dumps only:
    /// the Info then keeps its own list, and no PB relocation may target it).
    pub(crate) tvb_page_list: Option<G15ResourceReq<'a>>,
    /// PM record scene words (`+0x28`/`+0x30`) and the scene page placement
    /// (TVB base + offset). From the PM records' `+0x28`/`+0x30` (capture
    /// 5: offset 0x220000, stride 0x40, 36 slots).
    pub(crate) pm_scene: G15Profiled<buffer::G15PmSceneGeometry>,
}

/// Native TVB blocks addressed by hardware page ID (32-KiB pages,
/// `buffer::PAGES_PER_BLOCK` pages per block): block `id` covers
/// `base + (id << buffer::PAGE_SHIFT)` for one block size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15TvbBlockProfile<'a> {
    /// GPUVA of page ID 0 (capture-triangle-1: the eGartRange-1 window
    /// base 0x10_0000_0000).
    pub(crate) base: u64,
    /// First page ID of every block, strictly increasing, non-overlapping
    /// (capture-triangle-1: 13, 18, ..., 63).
    pub(crate) ids: &'a [u32],
}

/// TVB blocks mapped at their native block-ID addresses, each a fixed
/// placement in the profile VA window that covers it, with that window's
/// class. Owned per queue with the PM pool (Apple: the parameter buffer).
pub(crate) struct G15TvbBlocks {
    blocks: KVec<(u32, G15Resource)>,
    relink_arena: KVec<G15Resource>,
    /// The page list BufferInfo `+0x1c` points at, when the profile has one.
    page_list: Option<G15Resource>,
}

/// TVB block IDs to install: the profile's (the small native captures'
/// 11) plus, by default, the 29 more of the native 2560x1664 render
/// (95, 100, ..., 235), 40 in all: native installs
/// `max(11, align(ceil(tiles / 128), 8))` blocks up front and does not
/// grow them. With only 11, a render with ~8 full-panel layers overflows
/// the TVB and needs a partial render. `g15_tvb_blocks_native40=0`: the
/// profile's 11 only.
/// G2 relinker arena: one placement of just under 2 MiB in profile VA window 5, reserved for it
/// (same PTE class as the TVB blocks).
const G15_RELINK_ARENA_VA: u64 = 0x10_0080_0000;
/// 2 MiB, half of window 5 (a heap guard may follow the placement).
const G15_RELINK_ARENA_BYTES: usize = 0x10_0000 * 2 - 0x4000;

pub(crate) fn g15_tvb_block_ids(profile_ids: &[u32]) -> Result<KVec<u32>> {
    let mut ids = KVec::with_capacity(40, GFP_KERNEL)?;
    // G2: the native hotspot's layout (TVB block IDs 15 + 5n, PM scene at
    // +0x230000, native tilemap/heapmeta/TPC VAs) reproduced exactly left the
    // per-tile cliff unchanged (g2natlayout-115852, g2tvbid-114849, g2areaCE2-095212).
    for &id in profile_ids {
        ids.push(id, GFP_KERNEL)?;
    }
    if *crate::module_parameters::g15_tvb_blocks_native40.value() != 0 {
        for id in (95..=235u32).step_by(5) {
            if !ids.contains(&id) {
                ids.push(id, GFP_KERNEL)?;
            }
        }
    }
    Ok(ids)
}

impl G15TvbBlocks {
    // Not inlined: keeps its temporaries out of the queue-resources frame.
    #[inline(never)]
    fn new(
        heaps: &G15RenderHeaps<'_>,
        profile: G15Profiled<G15TvbBlockProfile<'_>>,
        page_list: Option<G15ResourceReq<'_>>,
    ) -> Result<Self> {
        let page_list_req = page_list;
        let p = profile.need("tvb_blocks")?;
        let all_ids = g15_tvb_block_ids(p.ids)?;
        let mut blocks = KVec::with_capacity(all_ids.len(), GFP_KERNEL)?;
        for &id in all_ids.iter() {
            let va = p
                .base
                .checked_add(u64::from(id) << buffer::PAGE_SHIFT)
                .ok_or(EINVAL)?;
            let res = heaps.alloc_in_window(va, buffer::BLOCK_SIZE, "tvb_block")?;
            blocks.push((id, res), GFP_KERNEL)?;
            crate::debug::g15_stage(format_args!("queue res: TVB block {} placed at {:#x}", id, va))?;
        }
        let page_list = match page_list {
            None => None,
            Some(req) => {
                // The kernel writes the whole list; captured bytes would be
                // Apple's page IDs.
                if !matches!(req.init, G15Profiled::Resolved(G15ResourceInit::Zero)) {
                    return Err(reject("tvb_page_list.init"));
                }
                let entries = all_ids.len().checked_mul(buffer::PAGES_PER_BLOCK).ok_or(EINVAL)?;
                let mut list = heaps.alloc(&req, "tvb_page_list", b"TVPL", entries * 4)?;
                let dst = list.as_mut_slice()?;
                for (i, &id) in all_ids.iter().enumerate() {
                    for j in 0..buffer::PAGES_PER_BLOCK {
                        let page = id.checked_add(j as u32).ok_or(EINVAL)?;
                        let off = (i * buffer::PAGES_PER_BLOCK + j) * 4;
                        dst[off..off + 4].copy_from_slice(&page.to_le_bytes());
                    }
                }
                crate::debug::g15_stage(format_args!(
                    "queue res: TVB page list at {:#x} filled",
                    list.gpu_va()
                ))?;
                Some(list)
            }
        };
        let _ = page_list_req;
        // G2 workaround: the relinker's continuation chunks, inside the TVB
        // window (links carry only the low 32 bits) and outside the page
        // list, so the PM never hands them out.
        let mut relink_arena = KVec::new();
        // One placement: adjacent fixed placements in a window heap collide
        // (EBUSY on the second).
        if *crate::module_parameters::g15_relink.value() != 0 {
            relink_arena.push(
                heaps.alloc_in_window(G15_RELINK_ARENA_VA, G15_RELINK_ARENA_BYTES, "relink_arena")?,
                GFP_KERNEL,
            )?;
        }
        Ok(Self {
            blocks,
            page_list,
            relink_arena,
        })
    }

    /// CPU view of the TVB page list, for diagnostic dumps.
    /// G2 diagnostic: block `i`'s first page ID and CPU bytes, invalidated
    /// first (the GPU writes the TVB uncached).
    pub(crate) fn block_bytes(&self, i: usize) -> Option<(u32, &[u8])> {
        let (id, r) = self.blocks.get(i)?;
        let b = r.as_slice().ok()?;
        g15_invalidate_from_poc(b.as_ptr() as usize, b.len());
        Some((*id, b))
    }


    pub(crate) fn page_list_bytes(&self) -> Option<&[u8]> {
        self.page_list.as_ref().and_then(|r| r.as_slice().ok())
    }

    /// `(GPUVA, bytes)` of the TVB page list object, if the profile has one.
    pub(crate) fn page_list(&self) -> Option<(u64, usize)> {
        self.page_list.as_ref().map(|r| (r.gpu_va(), r.len()))
    }

    /// G2 relinker: `(GPU VA, CPU address, length)` of every TVB block, no
    /// cache maintenance.
    pub(crate) fn views(&self) -> KVec<super::g15_relink::G15RelinkView> {
        Self::views_of(self.blocks.iter().map(|(_, r)| r))
    }

    /// G2 relinker: the arena blocks, as [`Self::views`].
    pub(crate) fn arena_views(&self) -> KVec<super::g15_relink::G15RelinkView> {
        Self::views_of(self.relink_arena.iter())
    }

    fn views_of<'b>(rs: impl Iterator<Item = &'b G15Resource>) -> KVec<super::g15_relink::G15RelinkView> {
        let mut v = KVec::new();
        for r in rs {
            if let Ok(b) = r.as_slice() {
                let _ = v.push(
                    super::g15_relink::G15RelinkView { gpu: r.gpu_va(), cpu: b.as_ptr() as usize, len: b.len() },
                    GFP_KERNEL,
                );
            }
        }
        v
    }

    /// First page ID of every block, in profile order.
    pub(crate) fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.blocks.iter().map(|(id, _)| *id)
    }

    /// `(first page ID, GPUVA)` of every block.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        self.blocks.iter().map(|(id, r)| (*id, r.gpu_va()))
    }
}

/// Per-pass resource profile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15PassResourceProfile<'a> {
    /// Render context-switch region (TA regs 0x10119/0x1c9b8, checklist T05).
    /// From g15-render-bundle-v1 `resources[]` role `ctxswitch`.
    pub(crate) ctxswitch: G15ResourceReq<'a>,
    /// Offset of the secondary context-switch pointer (TA reg 0x10111 and TA
    /// `+0x7a8`) from the base. From g15-render-bundle-v1 `relocations[]`
    /// addend of those fields.
    pub(crate) ctxswitch_secondary_offset: G15Profiled<usize>,
    /// Legacy preemption buffers 1..3. `size == Resolved(0)` records that the
    /// native pass has no such object; nothing is allocated then. These
    /// replace `hw/t8122.rs` `preempt{1,2,3}_size` for the G15 render path.
    /// From g15-render-bundle-v1 `resources[]` roles `preempt1..3`.
    pub(crate) preempt: [G15ResourceReq<'a>; 3],
    /// TVB tilemap (FR reg 0x16429 / `+0x40`, TA 0x1c039, checklist T03).
    /// From g15-render-bundle-v1 `resources[]` role `tvb_tilemap`.
    pub(crate) tvb_tilemap: G15ResourceReq<'a>,
    /// TVB heap/layer metadata, one object (TA 0x1c031 == 0x1c079, FR 0x16098
    /// == 0x16060, checklist T04). From `resources[]` role `tvb_heapmeta`.
    pub(crate) tvb_heapmeta: G15ResourceReq<'a>,
    /// Tail pointer cache (TA `+0x760/+0x768`, checklist V08).
    /// From `resources[]` role `tvb_tpc`.
    pub(crate) tvb_tpc: G15ResourceReq<'a>,
    /// Kernel-owned render target (checklist A01). From `resources[]` role
    /// `render_target`.
    pub(crate) render_target: G15ResourceReq<'a>,
    /// Render target row pitch in bytes. From g15-render-bundle-v1
    /// `pass.bytes_per_row`.
    pub(crate) rt_bytes_per_row: G15Profiled<u32>,
    /// Render target height in rows. From g15-render-bundle-v1 `pass.height`.
    pub(crate) rt_height: G15Profiled<u32>,
    /// Native GPUVA of the render target (capture-triangle-1:
    /// 0x100_0005_8000, eGartRange 5, inside the code arena). The first
    /// replay places the target exactly there with its own class.
    pub(crate) rt_native_va: G15Profiled<u64>,
}

/// Linux backing of one resource.
pub(crate) enum G15Backing {
    /// DefaultAllocator heap (range-5 heaps and native VA windows).
    Heap(GpuArray<u8>),
    /// Accelerator-shared UAT bank 1 (eGartRange 7/8).
    Bank1(alloc::G15SharedGpuArray<u8>),
    /// Exact native VA reserved with its own PTE class
    /// ([`G15RenderHeaps::alloc_fixed`]): one piece per owning heap, in VA
    /// order, contiguous in GPU VA. Never empty. Only a single piece has a
    /// contiguous CPU view; several pieces are written through
    /// [`G15Resource::write_with`].
    Fixed(KVec<alloc::HeapFixedRange>),
}

impl G15Backing {
    /// GPUVA of the first byte.
    pub(crate) fn gpu_va(&self) -> u64 {
        match self {
            G15Backing::Heap(a) => a.gpu_va().get(),
            G15Backing::Bank1(a) => a.gpu_va().get(),
            G15Backing::Fixed(p) => p.first().map_or(0, |a| a.gpu_va()),
        }
    }

    /// Usable size in bytes.
    pub(crate) fn len(&self) -> usize {
        match self {
            G15Backing::Heap(a) => a.len(),
            G15Backing::Bank1(a) => a.len(),
            G15Backing::Fixed(p) => p.iter().map(|a| a.len()).sum(),
        }
    }

    /// Contiguous CPU view. EINVAL for a fixed placement of several pieces.
    fn as_slice(&self) -> Result<&[u8]> {
        match self {
            G15Backing::Heap(a) => Ok(a.as_slice()),
            G15Backing::Bank1(a) => Ok(a.as_slice()),
            G15Backing::Fixed(p) => match &p[..] {
                [a] => Ok(a.as_slice()),
                _ => Err(EINVAL),
            },
        }
    }

    /// Contiguous mutable CPU view. EINVAL for a fixed placement of several
    /// pieces.
    fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        match self {
            G15Backing::Heap(a) => Ok(a.as_mut_slice()),
            G15Backing::Bank1(a) => Ok(a.as_mut_slice()),
            G15Backing::Fixed(p) => match &mut p[..] {
                [a] => Ok(a.as_mut_slice()),
                _ => Err(EINVAL),
            },
        }
    }

    /// Run `f` on a mutable view of the whole resource. A fixed placement of
    /// several pieces (one section over adjacent arenas) has no contiguous
    /// CPU mapping: `f` then sees a vmalloc'd copy, gathered from the pieces
    /// before and scattered back after a successful `f`.
    fn write_with(&mut self, f: impl FnOnce(&mut [u8]) -> Result) -> Result {
        let len = self.len();
        let G15Backing::Fixed(p) = self else {
            return f(self.as_mut_slice()?);
        };
        if let [a] = &mut p[..] {
            return f(a.as_mut_slice());
        }
        let mut staging = KVVec::from_elem(0u8, len, GFP_KERNEL)?;
        let mut off = 0;
        for a in p.iter() {
            staging[off..off + a.len()].copy_from_slice(a.as_slice());
            off += a.len();
        }
        f(&mut staging)?;
        off = 0;
        for a in p.iter_mut() {
            let n = a.len();
            a.as_mut_slice().copy_from_slice(&staging[off..off + n]);
            off += n;
        }
        Ok(())
    }

    /// Zero the whole resource in place, piece by piece (no staging copy);
    /// `stores`: ordinary stores whatever `g15_zero_mode` says.
    fn zero(&mut self, stores: bool) -> Result {
        if let G15Backing::Fixed(p) = self {
            for a in p.iter_mut() {
                g15_zero_bytes(a.as_mut_slice(), stores);
            }
            return Ok(());
        }
        g15_zero_bytes(self.as_mut_slice()?, stores);
        Ok(())
    }

    /// F2 audit: (first nonzero offset, nonzero byte count), across pieces.
    /// Lines are cleaned and invalidated first, so the scan sees memory, not
    /// stale CPU cache lines (the GPU writes these pages uncached).
    fn nonzero(&self) -> (Option<(usize, usize)>, usize) {
        let mut first = None;
        let mut last = 0;
        let mut count = 0;
        let mut base = 0;
        let mut scan = |s: &[u8], base: usize| {
            g15_clean_to_poc(s.as_ptr() as usize, s.len());
            for i in 0..s.len() {
                // SAFETY: `i` is inside the slice; volatile so memory (not a
                // copy) is read after the invalidate.
                let b = unsafe { core::ptr::read_volatile(s.as_ptr().add(i)) };
                if b != 0 {
                    first.get_or_insert(base + i);
                    count += 1;
                    last = base + i;
                }
            }
        };
        if let G15Backing::Fixed(p) = self {
            for a in p.iter() {
                scan(a.as_slice(), base);
                base += a.len();
            }
        } else if let Ok(s) = self.as_slice() {
            scan(s, 0);
        }
        (first.map(|f| (f, last)), count)
    }

    /// Copy the first `out.len()` bytes out, across pieces. EINVAL if `out`
    /// is longer than the resource.
    fn read_into(&self, out: &mut [u8]) -> Result {
        if out.len() > self.len() {
            return Err(EINVAL);
        }
        if let G15Backing::Fixed(p) = self {
            let mut off = 0;
            for a in p.iter() {
                let n = a.len().min(out.len() - off);
                out[off..off + n].copy_from_slice(&a.as_slice()[..n]);
                off += n;
            }
            return Ok(());
        }
        out.copy_from_slice(&self.as_slice()?[..out.len()]);
        Ok(())
    }
}

/// A resource placed at a verified native class.
pub(crate) struct G15Resource {
    backing: G15Backing,
    heap: G15Heap,
    /// Class validated and applied by this resource's allocation path; not a live PTE read.
    class: G15PteClass,
}

impl G15Resource {
    /// GPUVA of the first byte.
    pub(crate) fn gpu_va(&self) -> u64 {
        self.backing.gpu_va()
    }

    /// Size in bytes (the profile size).
    pub(crate) fn len(&self) -> usize {
        self.backing.len()
    }

    /// Heap that realized the native class (for a fixed placement over
    /// several arenas, the owner of its first piece).
    pub(crate) fn heap(&self) -> G15Heap {
        self.heap
    }

    /// Mapping policy this allocation actually applied (not sampled PTE bytes).
    pub(crate) fn class(&self) -> G15PteClass {
        self.class
    }

    /// Read-only contiguous installed payload. Split fixed placements reject;
    /// the selected diagnostic deliberately does not invent a piece owner.
    pub(crate) fn read_selected(&self, offset: usize, out: &mut [u8]) -> Result {
        let end = offset.checked_add(out.len()).ok_or(EINVAL)?;
        out.copy_from_slice(self.as_slice()?.get(offset..end).ok_or(EINVAL)?);
        Ok(())
    }

    /// CPU view. Kernel objects only: after publication the firmware owns the
    /// contents. EINVAL for a fixed placement of several pieces (use
    /// [`Self::write_with`]).
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.backing.as_mut_slice()
    }

    /// CPU view for dumps and readback. EINVAL for a fixed placement of
    /// several pieces.
    pub(crate) fn as_slice(&self) -> Result<&[u8]> {
        self.backing.as_slice()
    }

    /// Run `f` on a mutable view of the whole resource, whatever its pieces
    /// (see [`G15Backing::write_with`]). Before publication only.
    pub(crate) fn write_with(&mut self, f: impl FnOnce(&mut [u8]) -> Result) -> Result {
        self.backing.write_with(f)
    }

    /// Zero the resource in place (a split fixed placement too).
    pub(crate) fn zero(&mut self) -> Result {
        self.backing.zero(false)
    }

    /// F2 audit: ((first, last) nonzero offsets, nonzero byte count).
    pub(crate) fn nonzero(&self) -> (Option<(usize, usize)>, usize) {
        self.backing.nonzero()
    }

    /// Zero with ordinary stores (never DC ZVA), for memory the GPU reads
    /// through an uncached mapping (F2).
    pub(crate) fn zero_with_stores(&mut self) -> Result {
        self.backing.zero(true)
    }
}

/// DC CVAC (clean only) over [start, start + len), then DSB SY.
pub(crate) fn g15_clean_only_to_poc(start: usize, len: usize) {
    let ctr: u64;
    // SAFETY: CTR_EL0 is readable at EL1.
    unsafe { core::arch::asm!("mrs {0}, ctr_el0", out(reg) ctr) };
    let line = 4usize << ((ctr >> 16) & 0xf);
    let mut a = start & !(line - 1);
    let end = start + len;
    while a < end {
        // SAFETY: cache maintenance on a mapped kernel address.
        unsafe { core::arch::asm!("dc cvac, {0}", in(reg) a, options(nostack, preserves_flags)) };
        a += line;
    }
    // SAFETY: barrier only.
    unsafe { core::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
}

pub(crate) fn g15_clean_to_poc(start: usize, len: usize) {
    let ctr: u64;
    // SAFETY: CTR_EL0 is readable at EL1.
    unsafe { core::arch::asm!("mrs {0}, ctr_el0", out(reg) ctr) };
    let line = 4usize << ((ctr >> 16) & 0xf);
    let mut a = start & !(line - 1);
    let end = start + len;
    while a < end {
        // SAFETY: cache maintenance on a mapped kernel address.
        unsafe { core::arch::asm!("dc civac, {0}", in(reg) a, options(nostack, preserves_flags)) };
        a += line;
    }
    // SAFETY: barrier only.
    unsafe { core::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
}

/// Invalidate (without clean) every line of `[start, start+len)` so the next
/// CPU reads come from memory the GPU wrote through uncached PTEs. Any dirty
/// CPU line in the range is discarded.
pub(crate) fn g15_invalidate_from_poc(start: usize, len: usize) {
    let ctr: u64;
    // SAFETY: CTR_EL0 is readable at EL1.
    unsafe { core::arch::asm!("mrs {0}, ctr_el0", out(reg) ctr) };
    let line = 4usize << ((ctr >> 16) & 0xf);
    let mut a = start & !(line - 1);
    let end = start + len;
    while a < end {
        // SAFETY: cache maintenance on a mapped kernel address.
        unsafe { core::arch::asm!("dc ivac, {0}", in(reg) a, options(nostack, preserves_flags)) };
        a += line;
    }
    // SAFETY: barrier only.
    unsafe { core::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
}

/// F2 experiment (`g15_zero_mode`): 0 clears with `fill` (memset, which uses
/// DC ZVA for large ranges), 1 with volatile u64 stores (ordinary stores, as
/// the staged write-back's memcpy did).
#[inline(never)]
fn g15_zero_bytes(dst: &mut [u8], stores: bool) {
    let mode = *crate::module_parameters::g15_zero_mode.value();
    if mode == 2 {
        // memset (DC ZVA), then clean+invalidate every line to the point of
        // coherency: the CPU view is write-back cached while the GPU reads
        // these pages uncached (F2).
        dst.fill(0);
        g15_clean_to_poc(dst.as_ptr() as usize, dst.len());
        return;
    }
    if !stores && mode == 0 {
        dst.fill(0);
        return;
    }
    let (head, words, tail) = {
        // SAFETY: u64 has no invalid bit patterns; align_to splits exactly.
        unsafe { dst.align_to_mut::<u64>() }
    };
    for b in head.iter_mut() {
        // SAFETY: a valid exclusive reference.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    for b in tail.iter_mut() {
        // SAFETY: a valid exclusive reference.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    // 64 bytes per iteration with STP pairs (ordinary stores, never DC ZVA),
    // then the remaining words one by one.
    let (blocks, rest) = words.split_at_mut(words.len() & !7);
    let mut p = blocks.as_mut_ptr();
    // SAFETY: `blocks` is u64-aligned with a multiple of 8 words.
    let end = unsafe { p.add(blocks.len()) };
    while p < end {
        // SAFETY: writes 64 bytes inside `blocks`.
        unsafe {
            core::arch::asm!(
                "stp xzr, xzr, [{p}]",
                "stp xzr, xzr, [{p}, #16]",
                "stp xzr, xzr, [{p}, #32]",
                "stp xzr, xzr, [{p}, #48]",
                p = in(reg) p,
                options(nostack, preserves_flags),
            );
            p = p.add(8);
        }
    }
    for w in rest.iter_mut() {
        // SAFETY: a valid exclusive reference.
        unsafe { core::ptr::write_volatile(w, 0) };
    }
}

/// What a fixed placement holds (see [`G15RenderHeaps::alloc_fixed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15FixedUse {
    /// A user section or TVB block: exactly the profile's native class.
    /// Capture-triangle-1 mixes classes within one role family (USC
    /// launcher pages RW 0xc0000000000088, shader body/library pages RO
    /// executable 0x80000000000088), so the role implies nothing.
    Native,
    /// The kernel-owned render target: the profile's class, which must
    /// also be GPU-writable.
    RenderTarget,
}

/// Classes a fixed placement may use: existing protection constants only,
/// none of them writable and executable at once (`g15_attr_write_exec`).
/// Cached non-coherent classes are listed for completeness but the in-place
/// reprotection refuses them.
const G15_FIXED_PROTS: [mmu::Prot; 7] = [
    // AP=2 uxn=0 pxn=0: GPU read-only, executable (code arena, shader
    // bodies), attr 0x80000000000088.
    mmu::PROT_GPU_SHARED_RO,
    // AP=2 uxn=1 pxn=0: GPU read-write, not executable (USC launchers,
    // render target), attr 0xc0000000000088.
    mmu::PROT_GPU_SHARED_RW,
    mmu::PROT_G15_RANGE5_CODE,
    mmu::PROT_G15_RANGE5_UNCACHED,
    mmu::PROT_G15_RANGE5_CACHED,
    mmu::PROT_GPU_FW_SHARED_RW,
    mmu::PROT_GPU_FW_PRIV_RW,
];

/// Whether a masked leaf attribute is GPU-writable and executable under
/// the driver's `pgtable.rs` encoding. For AP=2 (GPU-only) the two
/// permission bits are (UXN, PXN): (0,0) read-only, (0,1) write-only,
/// (1,0) read-write, (1,1) none, and UXN clear means executable, so only
/// the write-only encoding (`PROT_GPU_SHARED_WO`) is writable and
/// executable. For AP=0/1 the OS permission table (`PROT_TO_PERMS_OS`)
/// grants no execute.
const fn g15_attr_write_exec(attr: u64) -> bool {
    let ap = (attr >> 6) & 3;
    let high = attr >> 52;
    let (uxn, pxn) = (high & 0x4 != 0, high & 0x2 != 0);
    ap == 2 && !uxn && pxn
}

const fn g15_attr_gpu_writable(attr: u64) -> bool {
    let ap = (attr >> 6) & 3;
    let high = attr >> 52;
    let (uxn, pxn) = (high & 0x4 != 0, high & 0x2 != 0);
    match ap {
        2 => pxn != uxn,
        0 => uxn,
        _ => false,
    }
}

const _: () = {
    let mut i = 0;
    while i < G15_FIXED_PROTS.len() {
        assert!(!g15_attr_write_exec(G15_FIXED_PROTS[i].as_pte() & G15_PTE_ATTR_MASK));
        i += 1;
    }
    // The capture's two range-5 USC/code classes and their meaning.
    assert!(mmu::PROT_GPU_SHARED_RO.as_pte() & G15_PTE_ATTR_MASK == 0x0080_0000_0000_0088);
    assert!(mmu::PROT_GPU_SHARED_RW.as_pte() & G15_PTE_ATTR_MASK == 0x00c0_0000_0000_0088);
    assert!(!g15_attr_gpu_writable(0x0080_0000_0000_0088));
    assert!(g15_attr_gpu_writable(0x00c0_0000_0000_0088));
    assert!(g15_attr_write_exec(mmu::PROT_GPU_SHARED_WO.as_pte() & G15_PTE_ATTR_MASK));
};

/// Existing Linux heaps that can realize a native class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15Heap {
    /// `file.rs` "G15 Range 5 Code": `G15_GART_RANGE5_CODE`, `PROT_GPU_SHARED_RO`.
    Range5Code,
    /// `file.rs` "G15 Range 5 PPL308": `G15_GART_RANGE5_PPL308`, `PROT_GPU_SHARED_RW`.
    Range5Ppl308,
    /// `file.rs` "G15 Range 5 Uncached": `G15_GART_RANGE5_UNCACHED`, `PROT_GPU_SHARED_RW`.
    Range5Uncached,
    /// `file.rs` "G15 Range 5 Cached": `G15_GART_RANGE5_CACHED`, `PROT_G15_RANGE5_CODE`.
    Range5Cached,
    /// `file.rs` "G15 Range 5 Prime Code": `G15_GART_RANGE5_PRIME_CODE`,
    /// `PROT_GPU_SHARED_RO`. Fixed placements only.
    Range5PrimeCode,
    /// `file.rs` "G15 Range 5 Prime PPL308": `G15_GART_RANGE5_PRIME_PPL308`,
    /// `PROT_GPU_SHARED_RW`. Fixed placements only.
    Range5PrimePpl308,
    /// `G15SharedBank1Allocator::new_range7_event`: eGartRange 7, `PROT_G15_RANGE7_FW`.
    Bank1Range7,
    /// `G15SharedBank1Allocator::new_range7_timestamp_queue`: eGartRange 7,
    /// `PROT_G15_RANGE7_QUEUE_STATE` (uncached normal memory). Capture 5 maps
    /// the per-pass timing record with this class, not the device-memory one
    /// of [`G15Heap::Bank1Range7`].
    Bank1Range7Uncached,
    /// `G15SharedBank1Allocator::new_range8`: eGartRange 8, `PROT_G15_RANGE8_FW`.
    Bank1Range8,
    /// A [`G15RenderVaWindow`] passed by the integrator (index into the slice).
    Window(usize),
}

/// Heap search order and the class each existing heap maps with. The range-5
/// rows must stay equal to the `DefaultAllocator::new` calls in `file.rs`
/// (Vm creation); every allocation is also checked against the VA range.
const G15_FIXED_HEAPS: [(G15Heap, G15PteClass, Range<u64>); 7] = [
    (
        G15Heap::Range5Code,
        G15PteClass::of(5, mmu::PROT_GPU_SHARED_RO),
        mmu::G15_GART_RANGE5_CODE,
    ),
    (
        G15Heap::Range5Ppl308,
        G15PteClass::of(5, mmu::PROT_GPU_SHARED_RW),
        mmu::G15_GART_RANGE5_PPL308,
    ),
    (
        G15Heap::Range5Uncached,
        G15PteClass::of(5, mmu::PROT_GPU_SHARED_RW),
        mmu::G15_GART_RANGE5_UNCACHED,
    ),
    (
        G15Heap::Range5Cached,
        G15PteClass::of(5, mmu::PROT_G15_RANGE5_CODE),
        mmu::G15_GART_RANGE5_CACHED,
    ),
    (
        G15Heap::Bank1Range7,
        G15PteClass::of(7, mmu::PROT_G15_RANGE7_FW),
        mmu::G15_GART_RANGE7,
    ),
    (
        G15Heap::Bank1Range7Uncached,
        G15PteClass::of(7, mmu::PROT_G15_RANGE7_QUEUE_STATE),
        mmu::G15_GART_RANGE7,
    ),
    (
        G15Heap::Bank1Range8,
        G15PteClass::of(8, mmu::PROT_G15_RANGE8_FW),
        mmu::G15_GART_RANGE8,
    ),
];

/// Existing protection constants a native VA window may use. A window whose
/// class is none of these is rejected; adding a protection class is a
/// separate, evidence-backed change to `pgtable.rs`.
const G15_WINDOW_PROTS: [mmu::Prot; 7] = [
    mmu::PROT_G15_RANGE5_UNCACHED,
    mmu::PROT_G15_RANGE5_CACHED,
    mmu::PROT_G15_RANGE5_CODE,
    mmu::PROT_GPU_SHARED_RW,
    mmu::PROT_GPU_SHARED_RO,
    mmu::PROT_GPU_FW_SHARED_RW,
    mmu::PROT_GPU_FW_PRIV_RW,
];

/// A per-VM heap over a native VA window that no existing heap covers, e.g.
/// the eGartRange-1 window holding the native TVB, TPC and context-switch
/// region. Create at most one per VM and window: two heaps over the same
/// VA range in one VM would map the same addresses twice. The integrator
/// must also keep the window out of the userspace VM_BIND range.
pub(crate) struct G15RenderVaWindow {
    heap: Arc<Mutex<alloc::DefaultAllocator>>,
    range: Range<u64>,
    class: G15PteClass,
}

/// Live `G15RenderVaWindow`s across all VMs (debugfs `g15_accounting`).
static G15_RENDER_WINDOWS_LIVE: AtomicU64 = AtomicU64::new(0);

/// Number of live per-VM render VA windows.
pub(crate) fn g15_render_windows_live() -> u64 {
    G15_RENDER_WINDOWS_LIVE.load(Ordering::Relaxed)
}

impl Drop for G15RenderVaWindow {
    fn drop(&mut self) {
        G15_RENDER_WINDOWS_LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

impl G15RenderVaWindow {
    /// The window's VA range.
    pub(crate) fn va_range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// Create the window heap from a resolved profile window.
    pub(crate) fn new(
        dev: &AsahiDevice,
        vm: &mmu::Vm,
        window: G15Profiled<G15VaWindowProfile>,
    ) -> Result<Self> {
        let w = window.need("va_window")?;
        let page = buffer::PAGE_SIZE as u64;
        if w.start >= w.end || w.start % page != 0 || w.end % page != 0 {
            return Err(reject("va_window"));
        }
        let prot = G15_WINDOW_PROTS
            .iter()
            .copied()
            .find(|p| (p.as_pte() & G15_PTE_ATTR_MASK) == w.class.pte_attr)
            .ok_or_else(|| reject("va_window.class"))?;
        let heap = Arc::pin_init(
            kernel::new_mutex!(alloc::DefaultAllocator::new(
                dev,
                vm,
                w.start..w.end,
                buffer::PAGE_SIZE,
                prot,
                64 * 1024,
                true,
                fmt!("G15 render window {:#x}", w.start),
                true,
            )?),
            GFP_KERNEL,
        )?;
        G15_RENDER_WINDOWS_LIVE.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            heap,
            range: w.start..w.end,
            class: w.class,
        })
    }

    /// Bytes of the window heap's allocations not yet released.
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.heap.lock().allocated_bytes()
    }

    /// Window GPUVA range.
    pub(crate) fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// Release the allocations freed since the last render. Their objects
    /// were dropped after their job retired (see `HeapAllocation::drop`), so
    /// the caller only needs to hold the device's job slot.
    pub(crate) fn collect_garbage(&self) {
        g15_collect_garbage(&self.heap);
    }
}

/// [`G15RenderVaWindow::collect_garbage`] for any keep-garbage heap.
pub(crate) fn g15_collect_garbage(heap: &Arc<Mutex<alloc::DefaultAllocator>>) {
    let mut heap = heap.lock();
    let (count, _) = heap.garbage();
    if count > 0 {
        heap.collect_garbage(count);
    }
}

/// Split the fixed range `[va, end)` at owner boundaries: one
/// `(owner index, piece)` per owner it crosses, in VA order. `owners` lists
/// the Linux range-5 arenas and the profile VA windows; the first owner that
/// contains a piece's start owns it, up to its own end. The pieces cover the
/// range exactly. EINVAL if the range is empty or any byte of it lies in no
/// owner. Pure; the host tests (tools/g15-render-input-test) run it.
pub(crate) fn g15_fixed_pieces(
    owners: &[Range<u64>],
    va: u64,
    end: u64,
) -> Result<KVec<(usize, Range<u64>)>> {
    if va >= end {
        return Err(EINVAL);
    }
    let mut pieces = KVec::new();
    let mut cur = va;
    while cur < end {
        let i = owners
            .iter()
            .position(|r| r.start <= cur && cur < r.end)
            .ok_or(EINVAL)?;
        let stop = owners[i].end.min(end);
        pieces.push((i, cur..stop), GFP_KERNEL)?;
        cur = stop;
    }
    Ok(pieces)
}

/// The allocators one render resource set may use. W8 builds this from the
/// queue's existing fields (`_g15_range5_*`, `_g15_shared_bank1`,
/// `_g15_mapping_notifier`) and the VM's windows.
pub(crate) struct G15RenderHeaps<'a> {
    pub(crate) dev: &'a AsahiDevice,
    pub(crate) range5_code: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    pub(crate) range5_ppl308: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    pub(crate) range5_uncached: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    pub(crate) range5_cached: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    /// Only for fixed placements inside these arenas; never selected by
    /// class.
    pub(crate) range5_prime_code: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    pub(crate) range5_prime_ppl308: &'a Option<Arc<Mutex<alloc::DefaultAllocator>>>,
    pub(crate) bank1: &'a Option<mmu::G15SharedBank1>,
    pub(crate) mapping_notifier: &'a Option<Arc<Mutex<mmu::G15MappingNotifier>>>,
    pub(crate) windows: &'a [G15RenderVaWindow],
    /// The queue's VM, for the dedicated block-list mapping.
    pub(crate) vm: Option<&'a crate::mmu::Vm>,
}

impl G15RenderHeaps<'_> {
    fn heap_alloc(
        heap: &Option<Arc<Mutex<alloc::DefaultAllocator>>>,
        size: usize,
        align: usize,
        tag: &[u8; 4],
    ) -> Result<G15Backing> {
        let raw = heap
            .as_ref()
            .ok_or(EINVAL)?
            .lock()
            .alloc_generic::<u8>(size, align, Some(u32::from_le_bytes(*tag)))?;
        Ok(G15Backing::Heap(GpuArray::<u8>::empty(raw, size)?))
    }

    fn bank1_alloc(&self, heap: G15Heap, size: usize, align: usize, tag: &[u8; 4]) -> Result<G15Backing> {
        let bank1 = self.bank1.as_ref().ok_or(EINVAL)?.clone();
        let notifier = self.mapping_notifier.clone();
        let new = match heap {
            G15Heap::Bank1Range7 => alloc::G15SharedBank1Allocator::new_range7_event,
            G15Heap::Bank1Range7Uncached => alloc::G15SharedBank1Allocator::new_range7_timestamp_queue,
            G15Heap::Bank1Range8 => alloc::G15SharedBank1Allocator::new_range8,
            _ => return Err(EINVAL),
        };
        let mut a = new(self.dev, bank1, buffer::PAGE_SIZE, true, notifier);
        let raw = a.alloc_generic::<u8>(size, align, Some(u32::from_le_bytes(*tag)))?;
        Ok(G15Backing::Bank1(alloc::G15SharedGpuArray::<u8>::empty(raw, size)?))
    }

    fn alloc_on(&self, heap: G15Heap, size: usize, align: usize, tag: &[u8; 4]) -> Result<G15Backing> {
        match heap {
            G15Heap::Range5Code => Self::heap_alloc(self.range5_code, size, align, tag),
            G15Heap::Range5Ppl308 => Self::heap_alloc(self.range5_ppl308, size, align, tag),
            G15Heap::Range5Uncached => Self::heap_alloc(self.range5_uncached, size, align, tag),
            G15Heap::Range5Cached => Self::heap_alloc(self.range5_cached, size, align, tag),
            G15Heap::Range5PrimeCode | G15Heap::Range5PrimePpl308 => Err(EINVAL),
            G15Heap::Bank1Range7 | G15Heap::Bank1Range7Uncached | G15Heap::Bank1Range8 => {
                self.bank1_alloc(heap, size, align, tag)
            }
            G15Heap::Window(i) => {
                let w = self.windows.get(i).ok_or(EINVAL)?;
                let raw = w
                    .heap
                    .lock()
                    .alloc_generic::<u8>(size, align, Some(u32::from_le_bytes(*tag)))?;
                Ok(G15Backing::Heap(GpuArray::<u8>::empty(raw, size)?))
            }
        }
    }

    fn heap_range(&self, heap: G15Heap) -> Result<Range<u64>> {
        match heap {
            G15Heap::Window(i) => Ok(self.windows.get(i).ok_or(EINVAL)?.range()),
            h => G15_FIXED_HEAPS
                .iter()
                .find(|(fh, _, _)| *fh == h)
                .map(|(_, _, r)| r.clone())
                .ok_or(EINVAL),
        }
    }

    /// First heap whose class equals `class`. A heap that is not available
    /// on this VM (`None`) is skipped.
    fn select(&self, class: G15PteClass) -> Option<G15Heap> {
        for (heap, c, _) in G15_FIXED_HEAPS.iter() {
            let present = match heap {
                G15Heap::Range5Code => self.range5_code.is_some(),
                G15Heap::Range5Ppl308 => self.range5_ppl308.is_some(),
                G15Heap::Range5Uncached => self.range5_uncached.is_some(),
                G15Heap::Range5Cached => self.range5_cached.is_some(),
                G15Heap::Bank1Range7 | G15Heap::Bank1Range7Uncached | G15Heap::Bank1Range8 => {
                    self.bank1.is_some()
                }
                G15Heap::Range5PrimeCode | G15Heap::Range5PrimePpl308 | G15Heap::Window(_) => {
                    false
                }
            };
            if present && *c == class {
                return Some(*heap);
            }
        }
        self.windows
            .iter()
            .position(|w| w.class == class)
            .map(G15Heap::Window)
    }

    /// The next profile window after `heap` (a window) with class `class`,
    /// in declaration order.
    fn next_window(&self, heap: G15Heap, class: G15PteClass) -> Option<G15Heap> {
        let G15Heap::Window(i) = heap else {
            return None;
        };
        self.windows
            .iter()
            .enumerate()
            .skip(i + 1)
            .find(|(_, w)| w.class == class)
            .map(|(j, _)| G15Heap::Window(j))
    }

    /// Map `size` bytes at exactly `va`, zeroed, with the PTE class `class`
    /// (a G15 fixed native section or the native render target).
    ///
    /// The Linux heap whose VA range covers `[va, va + size)` reserves the
    /// range and the pages get `class`, whatever class the heap itself maps
    /// with (`HeapAllocator::reserve_fixed`). Range-5 arenas and the profile
    /// VA windows can do this; bank-1 heaps and addresses no heap covers
    /// cannot (EINVAL). EBUSY if a live heap object overlaps the range.
    ///
    /// A range over several adjacent owners (capture 5: the 4 MiB background
    /// library at 0x100_001e_8000 crosses PPL308 into prime PPL308, the
    /// 1 MiB EOT library at 0x100_000b_8000 crosses code into prime code) is
    /// split at the owner boundaries ([`g15_fixed_pieces`]); each owner
    /// reserves its piece and every piece gets the same `class`. Any failure
    /// releases the pieces already reserved (restoring their heap class), so
    /// nothing stays reserved. Such a resource has no contiguous CPU view
    /// ([`G15Resource::write_with`]).
    ///
    /// The mapping gets exactly the profile's native (eGartRange, PTE
    /// attribute) pair. The eGartRange must be the one Apple's classifier
    /// gives `va`, and the attribute one of the existing protection
    /// constants in [`G15_FIXED_PROTS`], none of which is writable and
    /// executable. A render target's class must also be GPU-writable.
    pub(crate) fn alloc_fixed(
        &self,
        class: G15Profiled<G15PteClass>,
        va: u64,
        size: usize,
        use_: G15FixedUse,
        what: &str,
    ) -> Result<G15Resource> {
        let class = class.need(what)?;
        let end = va.checked_add(size as u64).ok_or(EINVAL)?;
        if size == 0
            || mmu::g15_apple_gart_range(va) != class.gart_range
            || mmu::g15_apple_gart_range(end - 1) != class.gart_range
        {
            pr_err!(
                "G15 render resources: fixed {} {:#x}..{:#x} is not in eGartRange {}\n",
                what,
                va,
                end,
                class.gart_range
            );
            return Err(EINVAL);
        }
        let prot = G15_FIXED_PROTS
            .iter()
            .copied()
            .find(|p| (p.as_pte() & G15_PTE_ATTR_MASK) == class.pte_attr)
            .ok_or_else(|| reject("fixed placement class"))?;
        let class_ok = !g15_attr_write_exec(class.pte_attr)
            && match use_ {
                G15FixedUse::Native => true,
                G15FixedUse::RenderTarget => g15_attr_gpu_writable(class.pte_attr),
            };
        if !class_ok {
            pr_err!(
                "G15 render resources: fixed {} class attr {:#x} not allowed for {:?}\n",
                what,
                class.pte_attr,
                use_
            );
            return Err(EINVAL);
        }

        let range5: [(G15Heap, &Option<Arc<Mutex<alloc::DefaultAllocator>>>, Range<u64>); 6] = [
            (G15Heap::Range5Code, self.range5_code, mmu::G15_GART_RANGE5_CODE),
            (G15Heap::Range5PrimeCode, self.range5_prime_code, mmu::G15_GART_RANGE5_PRIME_CODE),
            (G15Heap::Range5Ppl308, self.range5_ppl308, mmu::G15_GART_RANGE5_PPL308),
            (
                G15Heap::Range5PrimePpl308,
                self.range5_prime_ppl308,
                mmu::G15_GART_RANGE5_PRIME_PPL308,
            ),
            (G15Heap::Range5Uncached, self.range5_uncached, mmu::G15_GART_RANGE5_UNCACHED),
            (G15Heap::Range5Cached, self.range5_cached, mmu::G15_GART_RANGE5_CACHED),
        ];
        // Owner table: the six arenas first, then the windows (which W8
        // keeps out of the arenas).
        let mut owners = KVec::with_capacity(range5.len() + self.windows.len(), GFP_KERNEL)?;
        for (_, _, r) in range5.iter() {
            owners.push(r.clone(), GFP_KERNEL)?;
        }
        for w in self.windows.iter() {
            owners.push(w.range.clone(), GFP_KERNEL)?;
        }
        let pieces = g15_fixed_pieces(&owners, va, end).inspect_err(|_| {
            pr_err!(
                "G15 render resources: fixed {} {:#x}..{:#x} is not covered by Linux heaps or profile windows\n",
                what,
                va,
                end
            );
        })?;
        let owner = |i: usize| -> Option<(G15Heap, &Arc<Mutex<alloc::DefaultAllocator>>)> {
            match range5.get(i) {
                Some((heap, a, _)) => a.as_ref().map(|a| (*heap, a)),
                None => self
                    .windows
                    .get(i - range5.len())
                    .map(|w| (G15Heap::Window(i - range5.len()), &w.heap)),
            }
        };

        // Dropping `parts` on any error below releases every piece reserved
        // so far (HeapFixedRange restores the heap class first).
        let mut parts = KVec::with_capacity(pieces.len(), GFP_KERNEL)?;
        let mut first_heap = None;
        for (i, piece) in pieces.iter() {
            let Some((heap, allocator)) = owner(*i) else {
                pr_err!(
                    "G15 render resources: fixed {} {:#x}..{:#x}: piece {:#x}..{:#x} has no heap on this VM\n",
                    what,
                    va,
                    end,
                    piece.start,
                    piece.end
                );
                return Err(EINVAL);
            };
            let len = (piece.end - piece.start) as usize;
            let reserved = {
                let mut a = allocator.lock();
                a.reserve_fixed(piece.start, len, prot)
            };
            let part = reserved.inspect_err(|e| {
                pr_err!(
                    "G15 render resources: fixed {} {:#x}..{:#x}: piece {:#x}..{:#x} in {:?} failed: {:?}\n",
                    what,
                    va,
                    end,
                    piece.start,
                    piece.end,
                    heap,
                    e
                );
            })?;
            parts.push(part, GFP_KERNEL)?;
            first_heap.get_or_insert(heap);
            crate::debug::g15_stage(format_args!(
                "alloc_fixed {}: piece {:#x}..{:#x} in {:?} reserved",
                what, piece.start, piece.end, heap
            ))?;
        }
        Ok(G15Resource {
            backing: G15Backing::Fixed(parts),
            heap: first_heap.ok_or(EINVAL)?,
            class,
        })
    }

    /// Map `size` bytes at exactly `va` inside the profile VA window that
    /// covers them, with that window's class (TVB blocks, PM scene page).
    fn alloc_in_window(&self, va: u64, size: usize, what: &str) -> Result<G15Resource> {
        let end = va.checked_add(size as u64).ok_or(EINVAL)?;
        let class = self
            .windows
            .iter()
            .find(|w| va >= w.range.start && end <= w.range.end)
            .map(|w| w.class)
            .ok_or_else(|| {
                pr_err!(
                    "G15 render resources: {} {:#x}..{:#x} is in no profile VA window\n",
                    what,
                    va,
                    end
                );
                EINVAL
            })?;
        // A fixed placement keeps whatever earlier objects left in the heap
        // memory under it; zeroing it (TVB blocks, PM scene) was negative (G2).
        self.alloc_fixed(G15Profiled::Resolved(class), va, size, G15FixedUse::Native, what)
    }

    /// Allocate one resource from its profile record. `min_size` is the
    /// smallest size the tree's own users of this object need (TileInfo's
    /// TPC, tilemap and heapmeta sizes): the profile size is a minimum, and
    /// a larger target gets the larger allocation (the TPC formula matches
    /// the native 128 and 513x257 commands).
    pub(crate) fn alloc(
        &self,
        req: &G15ResourceReq<'_>,
        what: &str,
        tag: &[u8; 4],
        min_size: usize,
    ) -> Result<G15Resource> {
        let size = req.size.need(what)?;
        let align = req.alignment.need(what)?;
        let class = req.class.need(what)?;
        let init = req.init.need(what)?;

        let size = size.max(min_size);
        if size == 0 || !align.is_power_of_two() {
            return Err(reject(what));
        }
        let mut heap = match self.select(class) {
            Some(h) => h,
            None => {
                pr_err!(
                    "G15 render resources: no heap realizes {} class range {} attr {:#x}\n",
                    what,
                    class.gart_range,
                    class.pte_attr
                );
                return Err(EINVAL);
            }
        };

        // A full window falls back to the next one of the same class (the
        // profile declares a later range-1 window for the per-pass objects
        // once the TVB fills the first). A failed heap allocation leaves the
        // heap unchanged, so the retry starts clean. Other errors are final.
        let mut backing = loop {
            match self.alloc_on(heap, size, align, tag) {
                Err(e) if e == ENOSPC => {
                    let Some(next) = self.next_window(heap, class) else {
                        return Err(e);
                    };
                    crate::debug::g15_trace(format_args!(
                        "G15 render resources: {} ({:#x} bytes) does not fit in window {:#x?}; trying window {:#x?}",
                        what,
                        size,
                        self.heap_range(heap)?,
                        self.heap_range(next)?
                    ));
                    heap = next;
                }
                r => break r?,
            }
        };
        let va = backing.gpu_va();
        let range = self.heap_range(heap)?;
        if va % align as u64 != 0 || va < range.start || va + size as u64 > range.end {
            pr_err!(
                "G15 render resources: {} landed at {:#x} outside {:?} or misaligned\n",
                what,
                va,
                range
            );
            return Err(EIO);
        }

        // GpuArray::empty() zero-fills; only captured bytes need a copy.
        if let G15ResourceInit::Bytes(bytes) = init {
            let dst = backing.as_mut_slice()?;
            if bytes.len() > dst.len() {
                return Err(reject(what));
            }
            dst[..bytes.len()].copy_from_slice(bytes);
        }

        Ok(G15Resource { backing, heap, class })
    }
}

/// Device-global PB descriptor-table slot allocator (256 records of 0x10,
/// `InitData` RuntimePointers `+0x2b0`). W8 creates one in `GpuManager`.
pub(crate) struct G15PbSlotAllocator(Arc<Mutex<G15PbSlotMap>>);

struct G15PbSlotMap {
    /// Leased slots, one bit each.
    used: [u64; 4],
    /// Where the search for the next slot starts (below `G15_PB_ROTATE`).
    next: u8,
}

/// New queues rotate over this many slots before the rest of the table is
/// used.
const G15_PB_ROTATE: usize = 32;

/// Number of PB descriptor-table records (`fw/initdata.rs` table length).
const G15_PB_DESC_SLOTS: usize = 0x100;
const _: [(); 0x10] = [(); core::mem::size_of::<fw::initdata::raw::G15PBDescriptor>()];

impl G15PbSlotAllocator {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self(Arc::pin_init(
            kernel::new_mutex!(G15PbSlotMap { used: [0u64; 4], next: 0 }, "g15_pb_desc_slots"),
            GFP_KERNEL,
        )?))
    }

    /// Debugfs: slots currently leased.
    pub(crate) fn in_use(&self) -> u32 {
        self.0.lock().used.iter().map(|w| w.count_ones()).sum()
    }

    /// Take the next free slot in rotation, so that a slot rests as long as
    /// possible after its queue is gone. The GPU keeps state of a slot until
    /// it is reset or powered off: with the lowest free slot, the first render
    /// of a new client got the slot of the client that had just exited, and
    /// faulted if the GPU had stayed busy in between. Such a fault can take
    /// the firmware down with it.
    pub(crate) fn acquire(&self) -> Result<G15PbSlotLease> {
        let mut map = self.0.lock();
        let start = usize::from(map.next);
        for i in 0..G15_PB_DESC_SLOTS {
            let slot = if i < G15_PB_ROTATE { (start + i) % G15_PB_ROTATE } else { i };
            let (w, b) = (slot / 64, slot % 64);
            if map.used[w] & (1u64 << b) == 0 {
                map.used[w] |= 1u64 << b;
                if slot < G15_PB_ROTATE {
                    map.next = ((slot + 1) % G15_PB_ROTATE) as u8;
                }
                return Ok(G15PbSlotLease {
                    map: self.0.clone(),
                    slot: slot as u8,
                });
            }
        }
        Err(EBUSY)
    }
}

/// One PB descriptor-table slot. Released on drop.
pub(crate) struct G15PbSlotLease {
    map: Arc<Mutex<G15PbSlotMap>>,
    slot: u8,
}

impl G15PbSlotLease {
    pub(crate) fn slot(&self) -> u8 {
        self.slot
    }
}

impl Drop for G15PbSlotLease {
    fn drop(&mut self) {
        let slot = self.slot as usize;
        self.map.lock().used[slot / 64] &= !(1u64 << (slot % 64));
    }
}

/// PB descriptor entry: slot lease plus the relocated record. The integrator
/// writes `descriptor` to `g15_pb_desc_table[slot]` before the first TA
/// publication that uses the buffer and zeroes it before dropping the entry.
pub(crate) struct G15PbEntry {
    lease: G15PbSlotLease,
    descriptor: fw::initdata::raw::G15PBDescriptor,
    word0_relocated: bool,
}

impl G15PbEntry {
    pub(crate) fn slot(&self) -> u8 {
        self.lease.slot()
    }

    pub(crate) fn descriptor(&self) -> fw::initdata::raw::G15PBDescriptor {
        self.descriptor
    }

    /// Whether the record may be published:
    /// [`G15PbDescriptorProfile::word0_relocated`]. A record that keeps the
    /// native word 0 is for evidence-only dumps.
    pub(crate) fn publishable(&self) -> bool {
        self.word0_relocated
    }
}

/// Apply one relocation to a native little-endian word.
fn g15_apply_reloc(native: u64, target: u64, r: &G15PbReloc) -> Result<u64> {
    let addr = target.checked_add_signed(r.addend).ok_or(EINVAL)?;
    let width_mask = if r.width == 8 { u64::MAX } else { 0xffff_ffff };
    match r.encoding {
        G15RelocEncoding::FullAddress => {
            if addr & !width_mask != 0 {
                return Err(EINVAL);
            }
            Ok(addr)
        }
        G15RelocEncoding::Bitfield {
            address_base,
            address_shift,
            field_shift,
            mask,
        } => {
            let rel = addr.checked_sub(address_base).ok_or(EINVAL)?;
            let shift = address_shift as u32;
            if shift >= 64 || field_shift >= 64 || mask & !width_mask != 0 {
                return Err(EINVAL);
            }
            // Lost low bits or high bits outside the mask reject the value.
            if rel & ((1u64 << shift) - 1) != 0 {
                return Err(EINVAL);
            }
            let field = (rel >> shift).checked_shl(field_shift as u32).ok_or(EINVAL)?;
            if (field >> field_shift) != (rel >> shift) || field & !mask != 0 {
                return Err(EINVAL);
            }
            Ok((native & !mask) | field)
        }
    }
}

/// Addresses a PB descriptor may reference.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15PbTargets {
    /// FWVA of the queue's TVB buffer Info (`buffer::Buffer` info object).
    pub(crate) buffer_info: u64,
    pub(crate) pm_pool: u64,
    pub(crate) fw_page_list: u64,
    /// GPUVA of the queue's TVB page list, if the profile has one.
    pub(crate) tvb_page_list: Option<u64>,
}

impl G15PbEntry {
    /// Lease a slot and build the record from the profile.
    pub(crate) fn new(
        slots: &G15PbSlotAllocator,
        profile: G15Profiled<G15PbDescriptorProfile>,
        targets: &G15PbTargets,
    ) -> Result<Self> {
        let p = profile.need("pb_descriptor")?;
        let mut bytes = [0u8; 16];
        for (i, w) in p.words.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut covered = 0u16;
        for r in p.relocs.iter().flatten() {
            if (r.width != 4 && r.width != 8) || r.offset + r.width > 16 {
                return Err(reject("pb_descriptor.relocs"));
            }
            let span = ((1u32 << r.width) - 1) as u16;
            if covered & (span << r.offset) != 0 {
                return Err(reject("pb_descriptor.relocs (overlap)"));
            }
            covered |= span << r.offset;
            let target = match r.target {
                G15PbRelocTarget::BufferInfo => targets.buffer_info,
                G15PbRelocTarget::PmPool => targets.pm_pool,
                G15PbRelocTarget::FwPageList => targets.fw_page_list,
                G15PbRelocTarget::TvbPageList => targets
                    .tvb_page_list
                    .ok_or_else(|| reject("pb_descriptor.relocs (no tvb_page_list)"))?,
            };
            let mut raw = [0u8; 8];
            raw[..r.width].copy_from_slice(&bytes[r.offset..r.offset + r.width]);
            let v = g15_apply_reloc(u64::from_le_bytes(raw), target, r)
                .map_err(|_| reject("pb_descriptor.relocs (encoding)"))?;
            bytes[r.offset..r.offset + r.width].copy_from_slice(&v.to_le_bytes()[..r.width]);
        }
        let mut words = [U32(0), U32(0), U32(0), U32(0)];
        for (i, w) in words.iter_mut().enumerate() {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[i * 4..i * 4 + 4]);
            *w = U32(u32::from_le_bytes(b));
        }
        Ok(Self {
            lease: slots.acquire()?,
            descriptor: fw::initdata::raw::G15PBDescriptor {
                words: Array::new(words),
            },
            word0_relocated: p.word0_relocated(),
        })
    }
}

/// G15 PM resources owned as one unit (Apple: AGXParameterManagement, owned
/// by AGX3DWorkQueue). Replaces the queue's separate `g15_pm_records` (which
/// lacks the trailing PM state) for the render path.
pub(crate) struct G15PmPool {
    // Drop order: the record pool first, then what the records point to.
    pool: G15Resource,
    state_offset: usize,
    state_bytes: usize,
    scene: G15Resource,
    scene_geometry: buffer::G15PmSceneGeometry,
    page_metrics: alloc::G15SharedGpuArray<u8>,
    scene_stats: alloc::G15SharedGpuArray<u8>,
}

impl G15PmPool {
    /// Allocate the PM objects. The page-metrics and scene-statistics
    /// objects use the same sizes and tags as `Queue::new`, but their native
    /// bank-1 classes (see `bank1_page_metrics`/`bank1_scene_stats`); the record
    /// pool's size, alignment and class come from the profile, and the scene
    /// page sits at the profile's offset from the TVB base, inside a profile
    /// VA window (capture 5: range-1 0x10_0022_0000).
    ///
    /// Checks the profile now and returns an in-place initializer (the pool
    /// is ~700 bytes) that allocates in order: scene, page metrics, scene
    /// statistics, record pool. A failure drops what was allocated in
    /// reverse order, as locals would.
    fn new<'a>(
        heaps: &'a G15RenderHeaps<'a>,
        profile: &'a G15QueueResourceProfile<'a>,
    ) -> Result<impl Init<Self, Error> + 'a> {
        let record_bytes = buffer::G15_J615_PM_GPU_RECORD_BYTES;
        let record_size = core::mem::size_of::<buffer::G15PmRecord>();
        let state_offset = profile.pm_state_offset.need("pm_state_offset")?;
        let state_bytes = profile.pm_state_bytes.need("pm_state_bytes")?;
        let pool_size = profile.pm_pool.size.need("pm_pool")?;
        if state_offset != record_bytes
            || state_bytes == 0
            || state_offset.checked_add(state_bytes).ok_or(EINVAL)? > pool_size
        {
            return Err(reject("pm_state_offset/pm_state_bytes"));
        }

        let geometry = profile.pm_scene.need("pm_scene")?;
        geometry.validate().map_err(|_| reject("pm_scene"))?;
        let tvb_base = profile.tvb_blocks.need("tvb_blocks")?.base;
        let scene_va = tvb_base.checked_add(geometry.offset).ok_or(EINVAL)?;
        let page = mmu::UAT_PGSZ;
        if scene_va % page as u64 != 0 {
            return Err(reject("pm_scene_offset (page alignment)"));
        }
        let scene_bytes = geometry.bytes()?.checked_add(page - 1).ok_or(EINVAL)? & !(page - 1);
        Ok(try_init!(Self {
            scene: heaps.alloc_in_window(scene_va, scene_bytes, "pm_scene")?,
            _: {
                crate::debug::g15_stage(format_args!(
                    "queue res: PM scene placed at {:#x}",
                    scene_va
                ))?;
            },
            page_metrics: Self::bank1_page_metrics(heaps)?
                .array_empty_tagged::<u8>(buffer::G15_J615_PM_PAGE_METRICS_BYTES, b"PMET")?,
            _: {
                crate::debug::g15_stage(format_args!(
                    "queue res: PM page metrics (bank1) at {:#x}",
                    page_metrics.gpu_va().get()
                ))?;
            },
            scene_stats: Self::bank1_scene_stats(heaps)?
                .array_empty_tagged::<u8>(buffer::G15_PM_PAGE_LIST_STATS_BYTES, b"PSTS")?,
            _: {
                crate::debug::g15_stage(format_args!(
                    "queue res: PM scene stats (bank1) at {:#x}",
                    scene_stats.gpu_va().get()
                ))?;
            },
            pool: heaps.alloc(&profile.pm_pool, "pm_pool", b"PMRC", state_offset + state_bytes)?,
            _: {
                crate::debug::g15_stage(format_args!(
                    "queue res: PM record pool at {:#x}",
                    pool.gpu_va()
                ))?;

                // Relocation bases of record +0x00/+0x08 (page-metrics array) and
                // +0x40 (scene-statistics half, +0x40, as in Queue::new).
                let metrics_base = page_metrics.gpu_va().get();
                let scene_stats_fwva: u64 = scene_stats.gpu_offset_pointer(0x40).into();
                let slice = pool.as_mut_slice()?;
                for i in 0..buffer::G15_J615_PM_RECORD_COUNT {
                    let rec = buffer::G15PmRecord::new_render(
                        &geometry,
                        i as u32,
                        metrics_base,
                        scene_stats_fwva,
                    )?;
                    let off = buffer::g15_j615_pm_record_offset(i as u32);
                    if off + record_size > state_offset {
                        return Err(EINVAL);
                    }
                    // SAFETY: `off + size_of::<G15PmRecord>() <= state_offset <= len`
                    // was checked above, the slice is CPU-mapped kernel memory and
                    // the write is unaligned-safe.
                    unsafe {
                        core::ptr::write_unaligned(
                            slice.as_mut_ptr().add(off) as *mut buffer::G15PmRecord,
                            rec,
                        )
                    };
                }
                crate::debug::g15_stage(format_args!("queue res: PM records written"))?;
            },
            state_offset,
            state_bytes,
            scene_geometry: geometry,
        }))
    }

    /// The bank-1 allocator of the page-metrics object. The GPU's parameter
    /// manager (gPM_SP) reads it, so it needs the native GPU-readable class:
    /// leaf 0x00e000000000040b, protection 0x00e0000000000008 (AP0, uncached,
    /// UXN+PXN), which is `PROT_GPU_FW_SHARED_RW` via the range-7 HWMetrics
    /// aperture. The FW-only range-7 class faulted (gPM_SP read, NoAccess).
    /// The native context-1 GPU walk and context-0 FW walk share root and
    /// leaf, so shared bank 1 is right and no per-VM mapping is needed. The
    /// allocator keeps no state between allocations.
    fn bank1_page_metrics(heaps: &G15RenderHeaps<'_>) -> Result<alloc::G15SharedBank1Allocator> {
        Ok(alloc::G15SharedBank1Allocator::new_range7_hwmetrics(
            heaps.dev,
            heaps.bank1.as_ref().ok_or(EINVAL)?.clone(),
            buffer::PAGE_SIZE,
            true,
            heaps.mapping_notifier.clone(),
        ))
    }

    /// The bank-1 allocator of the scene-statistics object. Native class:
    /// leaf 0x00c000000000044b, protection 0x00c0000000000048 (FW-only AP1,
    /// uncached), which is `PROT_G15_RANGE7_QUEUE_STATE` via the range-7
    /// queue-state aperture. Shared bank 1, as for the page metrics.
    fn bank1_scene_stats(heaps: &G15RenderHeaps<'_>) -> Result<alloc::G15SharedBank1Allocator> {
        Ok(alloc::G15SharedBank1Allocator::new_range7_timestamp_queue(
            heaps.dev,
            heaps.bank1.as_ref().ok_or(EINVAL)?.clone(),
            buffer::PAGE_SIZE,
            true,
            heaps.mapping_notifier.clone(),
        ))
    }

    /// CPU view of the PM scene statistics object, for diagnostic dumps.
    pub(crate) fn scene_stats_bytes(&self) -> &[u8] {
        self.scene_stats.as_slice()
    }

    /// CPU view of the PM page-metrics array (one u32 slot per record), for
    /// diagnostic dumps.
    pub(crate) fn page_metrics_bytes(&self) -> &[u8] {
        self.page_metrics.as_slice()
    }

    /// CPU view of the PM record pool (records plus trailing state), for
    /// diagnostic dumps.
    pub(crate) fn pool_bytes(&self) -> Result<&[u8]> {
        self.pool.as_slice()
    }

    /// PM record pool base (PMPOOL).
    pub(crate) fn pool_va(&self) -> u64 {
        self.pool.gpu_va()
    }

    /// Selected record (TA `+0x2c`, 3D `+0x30`).
    pub(crate) fn record_va(&self, index: u32) -> u64 {
        self.pool.gpu_va() + buffer::g15_j615_pm_record_offset(index) as u64
    }

    /// PM state (TA `+0x34`, 3D `+0x38`).
    pub(crate) fn state_va(&self) -> u64 {
        self.pool.gpu_va() + self.state_offset as u64
    }

    /// GPUVA of the scene slot that record `index` names in `+0x28`.
    pub(crate) fn scene_slice_va(&self, index: u32) -> Result<u64> {
        let rel = self.scene_geometry.slice(index)? - self.scene_geometry.offset;
        self.scene.gpu_va().checked_add(rel).ok_or(EINVAL)
    }

    /// Add the record pool (records only, without the PM state) and the
    /// relocation bases of the record words to a dump: `pm_scene` (+0x28 /
    /// +0x30 offsets resolve against it), `pm_page_metrics_array` (+0x00 /
    /// +0x08 = base + 4 * i) and `pm_scene_stats` (+0x40 = base + 0x40).
    pub(crate) fn dump(&self, d: &mut super::g15_render::G15RenderDump) -> Result {
        use super::g15_render::G15DumpEngine;
        let records = self.pool.as_slice()?.get(..self.state_offset).ok_or(EINVAL)?;
        d.object(G15DumpEngine::None, "pm_records", self.pool.gpu_va(), records)?;
        d.resource("pm_scene", self.scene.gpu_va(), self.scene.len() as u64)?;
        d.scalar("pm_scene_offset", self.scene_geometry.offset)?;
        d.resource(
            "pm_page_metrics_array",
            self.page_metrics.gpu_va().get(),
            self.page_metrics.len() as u64,
        )?;
        d.resource(
            "pm_scene_stats",
            self.scene_stats.gpu_va().get(),
            self.scene_stats.len() as u64,
        )
    }

    /// Selected page-metrics slot (PMR `+0x0`, TA reg 0x1c910 source).
    pub(crate) fn page_metrics_va(&self, index: u32) -> u64 {
        self.page_metrics.gpu_va().get()
            + buffer::g15_j615_pm_page_metrics_slot_offset(index) as u64
    }
}

/// Per-queue render resources. W8 creates this once per render queue (on
/// first render submission) and keeps an `Arc` in the queue; every pass
/// holds another `Arc` until retirement.
pub(crate) struct G15RenderQueueResources {
    // Drop order: PB lease, FW page list, PM pool, TVB blocks.
    pb: G15PbEntry,
    fw_page_list: G15Resource,
    pm: G15PmPool,
    tvb: G15TvbBlocks,
}

impl G15RenderQueueResources {
    /// `buffer_info` is the FWVA of the queue's TVB buffer Info object.
    ///
    /// Built in place in the `Arc` (allocated first), in allocation order:
    /// TVB, PM, FW page list, PB entry. A failure drops what was built in
    /// reverse order, as locals would.
    #[inline(never)]
    pub(crate) fn new(
        heaps: &G15RenderHeaps<'_>,
        pb_slots: &G15PbSlotAllocator,
        buffer_info: u64,
        profile: &G15QueueResourceProfile<'_>,
    ) -> Result<Arc<Self>> {
        Arc::try_init(
            try_init!(Self {
                tvb: G15TvbBlocks::new(heaps, profile.tvb_blocks, profile.tvb_page_list)?,
                _: {
                    crate::debug::g15_stage(format_args!("queue res: TVB done"))?;
                },
                pm <- G15PmPool::new(heaps, profile)?,
                _: {
                    crate::debug::g15_stage(format_args!("queue res: PM pool done"))?;
                },
                fw_page_list: heaps.alloc(&profile.fw_page_list, "fw_page_list", b"FWPL", 0)?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "queue res: FW page list at {:#x}",
                        fw_page_list.gpu_va()
                    ))?;
                },
                pb: G15PbEntry::new(
                    pb_slots,
                    profile.pb_descriptor,
                    &G15PbTargets {
                        buffer_info,
                        pm_pool: pm.pool_va(),
                        fw_page_list: fw_page_list.gpu_va(),
                        tvb_page_list: tvb.page_list().map(|(va, _)| va),
                    },
                )?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "queue res: PB entry slot {}",
                        pb.slot()
                    ))?;
                },
            }),
            GFP_KERNEL,
        )
    }

    pub(crate) fn pm(&self) -> &G15PmPool {
        &self.pm
    }

    pub(crate) fn pb(&self) -> &G15PbEntry {
        &self.pb
    }

    pub(crate) fn tvb(&self) -> &G15TvbBlocks {
        &self.tvb
    }

    pub(crate) fn fw_page_list_va(&self) -> u64 {
        self.fw_page_list.gpu_va()
    }
}

/// Kernel-owned render target. Shared so it can outlive the job for
/// `G15_READBACK`.
pub(crate) struct G15RenderTargetBo {
    res: G15Resource,
    bytes_per_row: u32,
    height: u32,
}

impl G15RenderTargetBo {
    pub(crate) fn gpu_va(&self) -> u64 {
        self.res.gpu_va()
    }

    pub(crate) fn bytes_per_row(&self) -> u32 {
        self.bytes_per_row
    }

    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    /// Copy the target out. Call only after both commands retired.
    pub(crate) fn read(&self, out: &mut [u8]) -> Result {
        self.res.backing.read_into(out)
    }
}

/// Per-pass GPU timing record (TA `+0x8b0`, 3D `+0xbf8`; W8 first called
/// it the segment resource list, and the relocation target keeps that
/// name). Capture 5 (native 0xfffffc2000024908): zero before publication;
/// the firmware writes qword 0 = GPU start (Metal start x 24 MHz + 1) and
/// qword 1 (`+0x08`, also 3D `+0xc00`) = GPU end. Size, alignment and
/// class come from profile RESOURCE 11; at least 16 bytes, always zeroed.
/// Owned by the pass until both commands retired.
pub(crate) struct G15RenderTimingRecord {
    res: G15Resource,
}

impl G15RenderTimingRecord {
    /// Bytes the firmware writes: start and end qwords.
    pub(crate) const BYTES: usize = 16;
    /// Offset of the end qword (3D `+0xc00` points here).
    pub(crate) const END_OFFSET: u64 = 8;

    /// Allocate from profile RESOURCE 11. A profile that initializes the
    /// record to anything but zero is rejected.
    pub(crate) fn new(heaps: &G15RenderHeaps<'_>, req: &G15ResourceReq<'_>) -> Result<Self> {
        if let G15ResourceInit::Bytes(b) = req.init.need("timing_record")? {
            if b.iter().any(|&x| x != 0) {
                return Err(reject("timing_record.init (not zero)"));
            }
        }
        let req = G15ResourceReq {
            init: G15Profiled::Resolved(G15ResourceInit::Zero),
            ..*req
        };
        Ok(Self {
            res: heaps.alloc(&req, "timing_record", b"TIME", Self::BYTES)?,
        })
    }

    /// GPUVA of the start qword (TA `+0x8b0`, 3D `+0xbf8`).
    pub(crate) fn gpu_va(&self) -> u64 {
        self.res.gpu_va()
    }

    /// GPUVA of the end qword (3D `+0xc00`).
    pub(crate) fn end_va(&self) -> u64 {
        self.res.gpu_va() + Self::END_OFFSET
    }

    /// `(GPU start, GPU end)` as the firmware left them; 0 means not written.
    /// Call only after both commands retired.
    pub(crate) fn read(&self) -> (u64, u64) {
        // A heap allocation (`G15RenderHeaps::alloc`): always contiguous.
        let Ok(b) = self.res.as_slice() else {
            return (0, 0);
        };
        let qword = |off: usize| -> u64 {
            let mut v = 0u64;
            for i in (0..8).rev() {
                // SAFETY: `off + 8 <= BYTES <= len` (checked at allocation);
                // a volatile byte read of CPU-mapped memory the firmware
                // wrote, after the commands retired.
                v = (v << 8) | u64::from(unsafe { core::ptr::read_volatile(b.as_ptr().add(off + i)) });
            }
            v
        };
        (qword(0), qword(Self::END_OFFSET as usize))
    }
}

/// GPUVAs a builder (W4) needs from one pass's resources.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15RenderResourceRefs {
    pub(crate) pm_pool: u64,
    pub(crate) pm_state: u64,
    pub(crate) fw_page_list: u64,
    pub(crate) pb_slot: u8,
    pub(crate) ctxswitch: u64,
    pub(crate) ctxswitch_secondary: u64,
    pub(crate) preempt: [Option<u64>; 3],
    pub(crate) tilemap: u64,
    pub(crate) heapmeta: u64,
    pub(crate) tpc: (u64, usize),
    pub(crate) render_target: u64,
}

/// The render target of one pass.
#[derive(Clone, Copy, Debug)]
pub(crate) enum G15PassTarget {
    /// Driver-owned, at the profile's native VA (RESOURCE 10, VALUE 14),
    /// filled with `canary` if set, and kept for `G15_READBACK`.
    Driver { canary: Option<u32> },
    /// I09 R5: a user BO at this GPU VA, already checked by the submit; the
    /// driver allocates and fills nothing.
    User(u64),
}

/// Per-pass render resources. Moved into the job; dropped after both TA and
/// 3D retire.
pub(crate) struct G15RenderResources {
    // Drop order is declaration order; see the module documentation.
    payloads: KVec<G15Resource>,
    /// F2: keeps the VM's persistent R9 fixed sections alive for this job.
    persistent_fixed: Option<Arc<super::g15_render_job::G15PersistentFixed>>,
    /// None for a user render target (I09 R5).
    render_target: Option<Arc<G15RenderTargetBo>>,
    /// GPU VA of the render target, either kind.
    render_target_va: u64,
    tpc: G15Resource,
    tilemap: G15Resource,
    heapmeta: G15Resource,
    preempt: [Option<G15Resource>; 3],
    ctxswitch: G15Resource,
    ctxswitch_secondary_offset: usize,
    queue: Arc<G15RenderQueueResources>,
}

impl G15RenderResources {
    /// The queue-lifetime objects this pass uses.
    pub(crate) fn queue(&self) -> &G15RenderQueueResources {
        &self.queue
    }

    /// G2 relinker: the tilemap and TPC as views, no cache maintenance.
    pub(crate) fn relink_views(&self) -> Option<[super::g15_relink::G15RelinkView; 2]> {
        let v = |r: &G15Resource| -> Option<super::g15_relink::G15RelinkView> {
            let b = r.as_slice().ok()?;
            Some(super::g15_relink::G15RelinkView { gpu: r.gpu_va(), cpu: b.as_ptr() as usize, len: b.len() })
        };
        Some([v(&self.tilemap)?, v(&self.tpc)?])
    }

    /// G2 diagnostic: the CPU view of this pass's TVB tilemap, heapmeta and
    /// TPC. Invalidates the CPU lines first: the GPU writes them uncached.
    pub(crate) fn tile_state(&self) -> [(&'static str, Result<&[u8]>); 3] {
        let r = [
            ("tilemap", self.tilemap.as_slice()),
            ("heapmeta", self.heapmeta.as_slice()),
            ("tpc", self.tpc.as_slice()),
        ];
        for (_, b) in r.iter() {
            if let Ok(b) = b {
                g15_invalidate_from_poc(b.as_ptr() as usize, b.len());
            }
        }
        r
    }

    /// Allocate one pass. `tile_info` is only a consistency check: the tree's
    /// tiling formulas are not verified for G15, so the profile sizes are
    /// allocated, and a TileInfo that needs more than the profile provides
    /// means the pass shape differs from the captured one.
    ///
    /// Built in place in a box (~1.3 KiB, kept by the job) allocated before
    /// any resource, in allocation order: ctxswitch, preempt, heapmeta,
    /// tilemap, TPC, render target (a driver-owned `target` only). A failure
    /// drops what was placed in reverse order, as locals would.
    #[inline(never)]
    pub(crate) fn new(
        heaps: &G15RenderHeaps<'_>,
        queue: Arc<G15RenderQueueResources>,
        tile_info: &buffer::TileInfo,
        profile: &G15PassResourceProfile<'_>,
        target: G15PassTarget,
    ) -> Result<KBox<Self>> {
        let secondary = profile
            .ctxswitch_secondary_offset
            .need("ctxswitch_secondary_offset")?;
        const PREEMPT: [(&str, &[u8; 4]); 3] = [("preempt1", b"PRM1"), ("preempt2", b"PRM2"), ("preempt3", b"PRM3")];
        KBox::try_init(
            try_init!(Self {
                ctxswitch: heaps.alloc(
                    &profile.ctxswitch,
                    "ctxswitch",
                    b"CTSW",
                    buffer::G15_RENDER_CTXSWITCH_BYTES,
                )?,
                _: {
                    if secondary >= ctxswitch.len() {
                        return Err(reject("ctxswitch_secondary_offset"));
                    }
                    crate::debug::g15_stage(format_args!(
                        "pass res: ctxswitch at {:#x}",
                        ctxswitch.gpu_va()
                    ))?;
                },
                preempt: [None, None, None],
                _: {
                    for (i, slot) in preempt.iter_mut().enumerate() {
                        let req = &profile.preempt[i];
                        if req.size.need(PREEMPT[i].0)? == 0 {
                            continue;
                        }
                        let r = heaps.alloc(req, PREEMPT[i].0, PREEMPT[i].1, 0)?;
                        let va = r.gpu_va();
                        *slot = Some(r);
                        crate::debug::g15_stage(format_args!(
                            "pass res: {} at {:#x}",
                            PREEMPT[i].0, va
                        ))?;
                    }
                },
                heapmeta: heaps.alloc(
                    &profile.tvb_heapmeta,
                    "tvb_heapmeta",
                    b"HMTA",
                    tile_info.layermeta_size,
                )?,
                _: {
                    crate::debug::g15_stage(format_args!(
                        "pass res: heapmeta at {:#x}",
                        heapmeta.gpu_va()
                    ))?;
                },
                // The TA writes only the tiles it touches and the fragment
                // pass reads every nonzero entry: a reused allocation must be
                // zeroed with plain stores and cleaned before the TA, or the
                // fragment pass walks lists left from earlier passes (G2,
                // g2capglmark2-205644; memset's DC ZVA is invisible, F2).
                tilemap: {
                    let mut t = heaps.alloc(
                        &profile.tvb_tilemap,
                        "tvb_tilemap",
                        b"TMAP",
                        tile_info.tilemap_size,
                    )?;
                    if *crate::module_parameters::g15_tilemap_zero.value() != 0 {
                        t.zero_with_stores()?;
                        if let Ok(b) = t.as_slice() {
                            g15_clean_to_poc(b.as_ptr() as usize, b.len());
                        }
                    }
                    t
                },
                _: {
                    crate::debug::g15_stage(format_args!(
                        "pass res: tilemap at {:#x}",
                        tilemap.gpu_va()
                    ))?;
                },
                tpc: heaps.alloc(&profile.tvb_tpc, "tvb_tpc", b"TPC ", tile_info.tpc_size)?,
                _: {
                    crate::debug::g15_stage(format_args!("pass res: TPC at {:#x}", tpc.gpu_va()))?;
                },
                render_target: match target {
                    G15PassTarget::Driver { canary } => {
                        Some(Self::new_render_target(heaps, profile, canary)?)
                    }
                    G15PassTarget::User(_) => None,
                },
                render_target_va: match target {
                    G15PassTarget::User(va) => va,
                    G15PassTarget::Driver { .. } => render_target.as_ref().ok_or(EINVAL)?.gpu_va(),
                },
                _: {
                    if let G15PassTarget::User(va) = target {
                        crate::debug::g15_stage(format_args!(
                            "pass res: user render target at {:#x}, none allocated",
                            va
                        ))?;
                    }
                },
                payloads: KVec::new(),
            persistent_fixed: None,
                ctxswitch_secondary_offset: secondary,
                queue,
            }),
            GFP_KERNEL,
        )
    }

    /// The pass's render target, at its native VA (the last allocation of
    /// [`Self::new`]).
    fn new_render_target(
        heaps: &G15RenderHeaps<'_>,
        profile: &G15PassResourceProfile<'_>,
        rt_canary: Option<u32>,
    ) -> Result<Arc<G15RenderTargetBo>> {
        let bytes_per_row = profile.rt_bytes_per_row.need("pass.bytes_per_row")?;
        let height = profile.rt_height.need("pass.height")?;
        let rt_min = (bytes_per_row as usize)
            .checked_mul(height as usize)
            .ok_or(EINVAL)?;
        // The first replay places the target at its native VA only: shader
        // and PBE words were captured against it. A collision is EBUSY (the
        // client retries on a fresh VM); there is no relocated fallback.
        let rt_va = profile.rt_native_va.need("render_target.native_va")?;
        let rt_req = &profile.render_target;
        let rt_size = rt_req.size.need("render_target")?;
        let rt_align = rt_req.alignment.need("render_target")?;
        // Checked for completeness; the canary fill below replaces any init.
        rt_req.init.need("render_target")?;
        let page = mmu::UAT_PGSZ;
        let rt_bytes = rt_size.checked_add(page - 1).ok_or(EINVAL)? & !(page - 1);
        if rt_size < rt_min || !rt_align.is_power_of_two() || rt_va % rt_align as u64 != 0 {
            return Err(reject("render_target"));
        }
        let mut rt = heaps.alloc_fixed(
            rt_req.class,
            rt_va,
            rt_bytes,
            G15FixedUse::RenderTarget,
            "render_target",
        )?;
        pr_info!(
            "G15 render resources: render target at native {:#x} ({:#x} bytes)\n",
            rt_va,
            rt_bytes
        );
        crate::debug::g15_stage(format_args!("pass res: render target placed at {:#x}", rt_va))?;
        if let Some(canary) = rt_canary {
            rt.write_with(|dst| {
                for word in dst.chunks_exact_mut(4) {
                    word.copy_from_slice(&canary.to_le_bytes());
                }
                Ok(())
            })?;
            crate::debug::g15_stage(format_args!("pass res: render target canary filled"))?;
        }
        Ok(Arc::new(
            G15RenderTargetBo {
                res: rt,
                bytes_per_row,
                height,
            },
            GFP_KERNEL,
        )?)
    }

    /// Place one validated user payload section (VDM, PPP, VS/FS USC and
    /// code, BG/EOT USC and code, PBE, uniforms) at its native class and
    /// return its GPUVA. The caller (W9 input validation) has already checked
    /// the bytes; the profile record decides size, alignment and class.
    pub(crate) fn add_user_payload(
        &mut self,
        heaps: &G15RenderHeaps<'_>,
        req: &G15ResourceReq<'_>,
        bytes: &[u8],
    ) -> Result<u64> {
        let req = G15ResourceReq {
            size: req.size,
            alignment: req.alignment,
            class: req.class,
            init: G15Profiled::Resolved(G15ResourceInit::Bytes(bytes)),
        };
        let res = heaps.alloc(&req, "user_payload", b"UPAY", bytes.len())?;
        let va = res.gpu_va();
        self.payloads.push(res, GFP_KERNEL)?;
        Ok(va)
    }

    /// Place one user payload section, zero-filled, at the class `req`
    /// names. Returns its index for [`Self::write_user_payload`] and its GPUVA.
    /// The integrator copies and relocates the bytes once every section has
    /// an address (sections may point at each other).
    pub(crate) fn add_user_payload_zeroed(
        &mut self,
        heaps: &G15RenderHeaps<'_>,
        req: &G15ResourceReq<'_>,
        min_size: usize,
    ) -> Result<(usize, u64)> {
        let req = G15ResourceReq {
            size: req.size,
            alignment: req.alignment,
            class: req.class,
            init: G15Profiled::Resolved(G15ResourceInit::Zero),
        };
        let res = heaps.alloc(&req, "user_payload", b"UPAY", min_size)?;
        let va = res.gpu_va();
        self.payloads.push(res, GFP_KERNEL)?;
        Ok((self.payloads.len() - 1, va))
    }

    /// F2 audit (`g15_persist_audit`): the persistent fixed sections.
    pub(crate) fn persistent_fixed(&self) -> Option<&super::g15_render_job::G15PersistentFixed> {
        self.persistent_fixed.as_deref()
    }

    /// F2: hold the VM's persistent fixed sections until this job retires.
    pub(crate) fn hold_persistent_fixed(&mut self, p: Arc<super::g15_render_job::G15PersistentFixed>) {
        self.persistent_fixed = Some(p);
    }

    /// Take ownership of a user payload placed earlier (a fixed section,
    /// mapped before any kernel-owned render object). Returns its index.
    pub(crate) fn adopt_user_payload(&mut self, res: G15Resource) -> Result<usize> {
        self.payloads.push(res, GFP_KERNEL)?;
        Ok(self.payloads.len() - 1)
    }

    /// Run `f` on a mutable view of user payload `index`, also a fixed
    /// section over several arenas ([`G15Resource::write_with`]). Before
    /// publication only.
    pub(crate) fn write_user_payload(
        &mut self,
        index: usize,
        f: impl FnOnce(&mut [u8]) -> Result,
    ) -> Result {
        self.payloads.get_mut(index).ok_or(EINVAL)?.write_with(f)
    }

    /// Zero user payload `index` in place (no staging for split placements).
    pub(crate) fn zero_user_payload(&mut self, index: usize) -> Result {
        self.payloads.get_mut(index).ok_or(EINVAL)?.zero()
    }

    /// Borrow an installed user payload, retaining this pass's actual allocation.
    pub(crate) fn selected_user_payload(&self, index: usize) -> Result<&G15Resource> {
        self.payloads.get(index).ok_or(EINVAL)
    }

    /// GPUVA and size of every user payload, in placement order.
    pub(crate) fn user_payloads(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        self.payloads.iter().map(|r| (r.gpu_va(), r.len()))
    }

    /// GPU VA of the render target, driver-owned or (I09 R5) user.
    pub(crate) fn render_target_va(&self) -> u64 {
        self.render_target_va
    }

    /// The driver-owned render target; None for a user one (I09 R5).
    pub(crate) fn render_target(&self) -> Option<Arc<G15RenderTargetBo>> {
        self.render_target.clone()
    }

    pub(crate) fn queue_resources(&self) -> &Arc<G15RenderQueueResources> {
        &self.queue
    }

    pub(crate) fn refs(&self) -> G15RenderResourceRefs {
        let ctxswitch = self.ctxswitch.gpu_va();
        G15RenderResourceRefs {
            pm_pool: self.queue.pm.pool_va(),
            pm_state: self.queue.pm.state_va(),
            fw_page_list: self.queue.fw_page_list_va(),
            pb_slot: self.queue.pb.slot(),
            ctxswitch,
            ctxswitch_secondary: ctxswitch + self.ctxswitch_secondary_offset as u64,
            preempt: [
                self.preempt[0].as_ref().map(|r| r.gpu_va()),
                self.preempt[1].as_ref().map(|r| r.gpu_va()),
                self.preempt[2].as_ref().map(|r| r.gpu_va()),
            ],
            tilemap: self.tilemap.gpu_va(),
            heapmeta: self.heapmeta.gpu_va(),
            tpc: (self.tpc.gpu_va(), self.tpc.len()),
            render_target: self.render_target_va,
        }
    }
}
