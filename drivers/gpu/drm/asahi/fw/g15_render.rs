// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! G15 (J613, V14_7) render profile types and pure serializers.
//!
//! The TA (vertex) and 3D (fragment) firmware commands are built from a
//! *render profile* extracted offline from a native capture
//! (`g15-render-bundle-v1`). This file holds only the kernel-side shape of
//! that profile and the pure functions that turn it into bytes:
//!
//! - ordered register lists, one entry per native register, each with a
//!   provenance class (N native, D derived, R relocated);
//! - byte templates (SKU streams, command images) with per-field patches;
//! - the relocation encodings from the bundle schema (`full_address`,
//!   `bitfield`, which also covers offset-from-base);
//! - the `ready`/`unresolved` gate.
//!
//! No native value lives in this file. Every value comes from the profile at
//! runtime, from a Linux lifecycle scalar, or from a Linux resource address.
//! Nothing here allocates: profiles borrow their storage and serializers
//! write into caller-provided buffers. Every error is `EINVAL` (malformed
//! profile or missing input) or `EOVERFLOW` (address arithmetic), and every
//! serializer clears its output before returning an error, so a half-built
//! image can never reach firmware.
//!
//! Consumers: `queue/g15_render.rs` (W4 builders) and the W7 dump. Until W4
//! lands, nothing calls into this module.
#![allow(dead_code)]

use super::job::raw::RegisterArray;
use kernel::prelude::*;

/// Capacity of `fw::job::raw::RegisterArray` (`Array<128, Register>`).
pub(crate) const G15_REG_LIST_MAX: usize = 128;

/// Upper bound for one byte template (SKU stream or command image): one
/// 16 KiB UAT page. This is a sanity limit, not a native size; the real size
/// is the template length, which comes from the profile.
pub(crate) const G15_TEMPLATE_MAX_BYTES: usize = 0x4000;

macro_rules! g15_named_enum {
    (
        $(#[$m:meta])*
        $name:ident { $($(#[$vm:meta])* $v:ident = $s:literal,)* }
    ) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub(crate) enum $name { $($(#[$vm])* $v,)* }

        impl $name {
            pub(crate) const ALL: &'static [$name] = &[$($name::$v,)*];
            pub(crate) const COUNT: usize = Self::ALL.len();

            /// Name used by the bundle/profile producer.
            pub(crate) const fn name(self) -> &'static str {
                match self { $($name::$v => $s,)* }
            }

            /// Map a producer name to the kernel enum. Unknown names fail
            /// closed: the kernel cannot supply a value it does not know.
            pub(crate) fn from_name(s: &str) -> Result<Self> {
                match s {
                    $($s => Ok($name::$v),)*
                    _ => Err(EINVAL),
                }
            }

            const fn idx(self) -> usize {
                self as usize
            }
        }
    };
}

/// Firmware pipe that owns a register list or SKU stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15Engine {
    /// Tiling accelerator, `RunVertexG15V14_7`.
    Ta,
    /// 3D, `RunFragmentG15V14_7`.
    Frag,
}

g15_named_enum! {
    /// Relocation target: a resource whose Linux address the builder supplies.
    /// Names are bundle `resources[].id` / section roles (see
    /// `research/reuse/i04-render-diff-format.md` section 1.2). Command and
    /// SKU targets are absolute, so a SKU back-pointer into its own command
    /// (for example `fragment_command + addend`) and a self-pointer into the
    /// stream (`fragment_sku + addend`) need no special case.
    G15RelocTarget {
        TaCommand = "ta_command",
        FragCommand = "fragment_command",
        TaSku = "ta_sku",
        FragSku = "fragment_sku",
        BarrierCommand = "barrier_command",
        InitBufferCommand = "initbuffer_command",
        EventControl = "event_control",
        StampTa = "stamp_ta",
        StampFrag = "stamp_frag",
        FwStampTa = "fw_stamp_ta",
        FwStampFrag = "fw_stamp_frag",
        ChannelStateTa = "channel_state_ta",
        ChannelStateFrag = "channel_state_frag",
        FirmwareStateTa = "firmware_state_ta",
        FirmwareStateFrag = "firmware_state_frag",
        ChannelCommandRegionTa = "channel_command_region_ta",
        ChannelCommandRegionFrag = "channel_command_region_frag",
        StatsTa = "stats_ta",
        StatsFrag = "stats_frag",
        BufferInfo = "buffer_info",
        PmRecord = "pm_record",
        PmState = "pm_state",
        PmSceneSlice = "pm_scene_slice",
        PmPageMetrics = "pm_page_metrics",
        UmaPoolState = "uma_pool_state",
        UmaMetrics = "uma_metrics",
        UmaUncachedState = "uma_uncached_state",
        HwMetrics = "hwmetrics",
        SegmentResourceList = "segment_resource_list",
        TvbTilemap = "tvb_tilemap",
        TvbHeapmeta = "tvb_heapmeta",
        TvbLayermeta = "tvb_layermeta",
        Tpc = "tpc",
        CtxSwitch = "ctxswitch",
        TaPayload = "ta_payload",
        RenderTarget = "render_target",
        VdmStream = "vdm_stream",
        UscVertex = "usc_vertex",
        UscFragment = "usc_fragment",
        UscBackground = "usc_background",
        UscEndOfTile = "usc_eot",
        EotStateLoader = "eot_state_loader",
        PbeDescriptors = "pbe_descriptors",
        Uniforms = "uniforms",
    }
}

g15_named_enum! {
    /// Linux-side scalar a derived (D) field reads. The first group are
    /// lifecycle values (names match the W7 dump scalars); the second group
    /// are register formulas that already exist in the tree and that the W4
    /// builder evaluates with Linux inputs. The profile names which one a
    /// field uses; this module never computes them.
    G15ScalarId {
        CounterFrag = "counter_frag",
        CounterTa = "counter_ta",
        UuidTa = "uuid_ta",
        UuidFrag = "uuid_frag",
        StampValueTa = "stamp_value_ta",
        StampValueFrag = "stamp_value_frag",
        StampSlotTa = "stamp_slot_ta",
        StampSlotFrag = "stamp_slot_frag",
        EventSeq = "event_seq",
        ContextId = "context_id",
        CtxGeneration = "ctx_generation",
        EvctlIndex = "evctl_index",
        StateSequence = "state_sequence",
        QueueEventSequence = "queue_event_sequence",
        /// Per-submission value at TA +0x840 == 3D +0xb88 (W7 section 3).
        SubmissionTag = "submission_tag",
        /// TA 0x1c830, `scene.slot()`.
        PbSlot = "pb_slot",
        /// 3D 0x10039, `g15_fragment_tile_config`.
        FragTileConfig = "frag_tile_config",
        /// 3D 0x16068, `g15_fragment_tilecfg`.
        FragTilecfg = "frag_tilecfg",
        /// TA 0x10169, `g15_ta_render_target_max`.
        TaRenderTargetMax = "ta_render_target_max",
        /// TA 0x101c9, `g15_ta_depth_level_reg`.
        TaDepthLevel = "ta_depth_level",
        /// TA 0xd471, `g15_ta_stencil_level_reg`.
        TaStencilLevel = "ta_stencil_level",
        /// TA 0x10799, `g15_ta_dynamic_reg_10799`.
        TaEncoderTag = "ta_encoder_tag",
        /// 0x1a099 / 0x1a0a9, `g15_render_clear_state`.
        ClearState = "clear_state",
        /// TA 0x1c910 PM page-metrics encoding (`buffer.rs`).
        PmMetricsReg = "pm_metrics_reg",
    }
}

/// Provenance class, as the W7 harness reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15Class {
    N,
    D,
    R,
    F,
    L,
    U,
}

/// `((src + add) & and) | or`, with a checked add. This one shape covers the
/// relations the native captures show (`| bit63`, `+ 0x10_0000_0000`,
/// `counter + 1`, `context_id - 1`); every constant comes from the profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15ValueOp {
    pub(crate) add: i64,
    pub(crate) and: u64,
    pub(crate) or: u64,
}

impl G15ValueOp {
    pub(crate) const IDENTITY: Self = Self {
        add: 0,
        and: !0,
        or: 0,
    };

    pub(crate) fn apply(&self, v: u64) -> Result<u64> {
        Ok((v.checked_add_signed(self.add).ok_or(EOVERFLOW)? & self.and) | self.or)
    }
}

/// One register in one engine's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15RegRef {
    pub(crate) engine: G15Engine,
    pub(crate) reg: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15DerivedSrc {
    /// A Linux scalar supplied by the builder.
    Scalar(G15ScalarId),
    /// The resolved value of another register, in either list. The source
    /// must itself be N, R or D-from-scalar; chains are rejected, so there
    /// are no cycles.
    Reg(G15RegRef),
}

/// D: a named source plus a data-driven transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15Derived {
    pub(crate) src: G15DerivedSrc,
    pub(crate) op: G15ValueOp,
}

/// Base for the bundle `bitfield` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15AddrBase {
    /// Evidence-backed literal from the profile.
    Literal(u64),
    /// The Linux address of a live resource.
    Target(G15RelocTarget),
}

/// Bundle relocation encodings. Anything else is rejected by the producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15Encoding {
    /// Target + addend, little endian. Width 4 requires the result to fit.
    FullAddress,
    /// `((target + addend - base) >> address_shift) << field_shift`, placed
    /// under `mask`; bits outside `mask` keep the native word. With
    /// `address_shift == field_shift == 0` this is offset-from-base (TA VDM
    /// register); with `address_shift == 6` it is the shifted USC program
    /// field; with base 0 and a mask that excludes tag bits it keeps native
    /// tag bits (for example bit 63). BG/EOT program registers use
    /// `FullAddress`. The legacy two-pointer USC packing is not used on G15
    /// and has no encoding.
    Bitfield {
        base: G15AddrBase,
        address_shift: u8,
        field_shift: u8,
        mask: u64,
    },
}

/// R: a relocated address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15Reloc {
    pub(crate) target: G15RelocTarget,
    pub(crate) addend: i64,
    pub(crate) encoding: G15Encoding,
}

/// Provenance and value rule of one field or register (bundle `fields[]`
/// provenance plus `relocations[]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15Prov {
    /// N: the native value, copied.
    Native,
    /// D: derived from Linux inputs.
    Derived(G15Derived),
    /// R: relocated Linux address.
    Reloc(G15Reloc),
    /// F: firmware-owned, written as zero at publish.
    FwOwned,
    /// L: live control, evidence only. Never serializable.
    LiveControl,
    /// U: unresolved. Never serializable.
    Unresolved,
}

impl G15Prov {
    pub(crate) fn class(&self) -> G15Class {
        match self {
            G15Prov::Native => G15Class::N,
            G15Prov::Derived(_) => G15Class::D,
            G15Prov::Reloc(_) => G15Class::R,
            G15Prov::FwOwned => G15Class::F,
            G15Prov::LiveControl => G15Class::L,
            G15Prov::Unresolved => G15Class::U,
        }
    }
}

/// One RegisterArray entry, in native order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15RegEntry {
    pub(crate) reg: u32,
    /// Native value; the result for N, the original word for R/bitfield,
    /// and the comparison value for W7.
    pub(crate) native: u64,
    pub(crate) prov: G15Prov,
}

/// One engine's ordered register list.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15RegList<'a> {
    pub(crate) engine: G15Engine,
    pub(crate) entries: &'a [G15RegEntry],
}

/// One patched field inside a byte template. Offsets may be unaligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15Patch {
    pub(crate) offset: u32,
    /// 1, 2, 4 or 8 bytes; relocations must be 4 or 8.
    pub(crate) width: u8,
    /// Native little-endian word; must equal the template bytes.
    pub(crate) native: u64,
    pub(crate) prov: G15Prov,
}

/// Native bytes of one section plus the fields that are not plain N.
/// Patches are sorted by offset and do not overlap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15ByteTemplate<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) patches: &'a [G15Patch],
}

/// A TA or 3D SKU stream template. The stream size published in the command
/// (TA +0x778, 3D +0x1c) is `image.bytes.len()`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15SkuTemplate<'a> {
    pub(crate) engine: G15Engine,
    pub(crate) image: G15ByteTemplate<'a>,
    /// Required alignment of the slot FWVA (bundle resource `alignment`).
    pub(crate) slot_align: u64,
}

impl G15SkuTemplate<'_> {
    pub(crate) fn own_target(&self) -> G15RelocTarget {
        match self.engine {
            G15Engine::Ta => G15RelocTarget::TaSku,
            G15Engine::Frag => G15RelocTarget::FragSku,
        }
    }
}

/// Which completeness rule [`G15RenderProfile::validate`] applies to a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G15ViewKind {
    /// Replay profile: `ready` and no unresolved items (the I03 gate).
    Replay,
    /// Evidence-only blob in a dry run, which never publishes.
    EvidenceDryRun,
    /// TRIAL blob: its unresolved items are native uncertainties whose Linux
    /// choices a reviewed policy ledger pins. It may publish, but only while
    /// the trial module switch is on. Not native readiness.
    Trial,
}

/// The kernel-owned part of one `g15-render-bundle-v1` profile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G15RenderProfile<'a> {
    /// Row 19: `validate()` already passed for this profile; the command
    /// builders' own calls then return at once (a render validated it four
    /// times).
    pub(crate) checked: bool,
    /// Bundle `ready`.
    pub(crate) ready: bool,
    /// Number of bundle `unresolved` items.
    pub(crate) unresolved: usize,
    /// Completeness rule: `validate()` counts `unresolved` only against a
    /// [`G15ViewKind::Replay`] view.
    pub(crate) kind: G15ViewKind,
    pub(crate) ta_regs: G15RegList<'a>,
    pub(crate) frag_regs: G15RegList<'a>,
    pub(crate) ta_sku: G15SkuTemplate<'a>,
    pub(crate) frag_sku: G15SkuTemplate<'a>,
    /// Command images with field provenance (`RunVertexG15V14_7`,
    /// `RunFragmentG15V14_7`), for builders that fill command bytes from the
    /// profile and for W7. The register arrays inside them come from
    /// `ta_regs`/`frag_regs`, not from these patches.
    pub(crate) ta_cmd: Option<G15ByteTemplate<'a>>,
    pub(crate) frag_cmd: Option<G15ByteTemplate<'a>>,
}

/// Linux address per relocation target. Zero means "not supplied".
#[derive(Clone, Debug)]
pub(crate) struct G15TargetTable {
    va: [u64; G15RelocTarget::COUNT],
}

impl G15TargetTable {
    pub(crate) const fn new() -> Self {
        Self {
            va: [0; G15RelocTarget::COUNT],
        }
    }

    /// Supply a target once. A zero address or a conflicting second value is
    /// rejected.
    pub(crate) fn set(&mut self, t: G15RelocTarget, va: u64) -> Result {
        let slot = &mut self.va[t.idx()];
        if va == 0 || (*slot != 0 && *slot != va) {
            return Err(EINVAL);
        }
        *slot = va;
        Ok(())
    }

    pub(crate) fn get(&self, t: G15RelocTarget) -> Result<u64> {
        match self.va[t.idx()] {
            0 => Err(EINVAL),
            va => Ok(va),
        }
    }
}

/// Linux scalar values for D fields.
#[derive(Clone, Debug)]
pub(crate) struct G15ScalarTable {
    val: [Option<u64>; G15ScalarId::COUNT],
}

impl G15ScalarTable {
    pub(crate) const fn new() -> Self {
        Self {
            val: [None; G15ScalarId::COUNT],
        }
    }

    pub(crate) fn set(&mut self, id: G15ScalarId, v: u64) -> Result {
        let slot = &mut self.val[id.idx()];
        if matches!(*slot, Some(old) if old != v) {
            return Err(EINVAL);
        }
        *slot = Some(v);
        Ok(())
    }

    pub(crate) fn get(&self, id: G15ScalarId) -> Result<u64> {
        self.val[id.idx()].ok_or(EINVAL)
    }
}

fn width_mask(width: u8) -> Result<u64> {
    match width {
        1 | 2 | 4 => Ok((1u64 << (width as u32 * 8)) - 1),
        8 => Ok(!0),
        _ => Err(EINVAL),
    }
}

impl G15Encoding {
    fn check(&self, width: u8) -> Result {
        let wmask = width_mask(width)?;
        if width != 4 && width != 8 {
            return Err(EINVAL);
        }
        if let G15Encoding::Bitfield {
            address_shift,
            field_shift,
            mask,
            ..
        } = *self
        {
            if address_shift >= 64 || field_shift >= 64 || mask == 0 || mask & !wmask != 0 {
                return Err(EINVAL);
            }
        }
        Ok(())
    }
}

impl G15Reloc {
    /// Encode this relocation for a `width`-byte word whose native value is
    /// `native`. Fails on a missing target, lost alignment bits, overflow
    /// past the mask or width, or a target below the base.
    pub(crate) fn encode(&self, native: u64, width: u8, t: &G15TargetTable) -> Result<u64> {
        self.encoding.check(width)?;
        let wmask = width_mask(width)?;
        let addr = t
            .get(self.target)?
            .checked_add_signed(self.addend)
            .ok_or(EOVERFLOW)?;
        let word = match self.encoding {
            G15Encoding::FullAddress => addr,
            G15Encoding::Bitfield {
                base,
                address_shift,
                field_shift,
                mask,
            } => {
                let base = match base {
                    G15AddrBase::Literal(b) => b,
                    G15AddrBase::Target(bt) => t.get(bt)?,
                };
                let off = addr.checked_sub(base).ok_or(EINVAL)?;
                if off & ((1u64 << address_shift) - 1) != 0 {
                    return Err(EINVAL);
                }
                let v = off >> address_shift;
                let f = v << field_shift;
                if f >> field_shift != v || f & !mask != 0 {
                    return Err(EINVAL);
                }
                (native & !mask) | f
            }
        };
        if word & !wmask != 0 {
            return Err(EINVAL);
        }
        Ok(word)
    }
}

/// Everything a serializer reads: the profile plus the builder's Linux
/// addresses and scalars.
#[derive(Clone, Copy)]
pub(crate) struct G15Resolver<'a> {
    pub(crate) profile: &'a G15RenderProfile<'a>,
    pub(crate) targets: &'a G15TargetTable,
    pub(crate) scalars: &'a G15ScalarTable,
}

impl<'a> G15Resolver<'a> {
    fn list(&self, e: G15Engine) -> &'a G15RegList<'a> {
        match e {
            G15Engine::Ta => &self.profile.ta_regs,
            G15Engine::Frag => &self.profile.frag_regs,
        }
    }

    fn find(&self, r: G15RegRef) -> Result<&'a G15RegEntry> {
        self.list(r.engine)
            .entries
            .iter()
            .find(|e| e.reg == r.reg)
            .ok_or(EINVAL)
    }

    /// Value one field or register gets, for a `width`-byte destination.
    /// `allow_reg_src` is false while resolving the source of a register
    /// reference, which rejects chains.
    fn eval(&self, native: u64, prov: &G15Prov, width: u8, allow_reg_src: bool) -> Result<u64> {
        let wmask = width_mask(width)?;
        let v = match prov {
            G15Prov::Native => native,
            G15Prov::FwOwned => 0,
            G15Prov::Reloc(r) => r.encode(native, width, self.targets)?,
            G15Prov::Derived(d) => {
                let src = match d.src {
                    G15DerivedSrc::Scalar(id) => self.scalars.get(id)?,
                    G15DerivedSrc::Reg(r) => {
                        if !allow_reg_src {
                            return Err(EINVAL);
                        }
                        let e = self.find(r)?;
                        self.eval(e.native, &e.prov, 8, false)?
                    }
                };
                d.op.apply(src)?
            }
            G15Prov::LiveControl | G15Prov::Unresolved => return Err(EINVAL),
        };
        if v & !wmask != 0 {
            return Err(EINVAL);
        }
        Ok(v)
    }

    /// Resolved value of one register. W4 uses this for command fields that
    /// mirror a register (for example a 3D RTM word equal to a 3D register).
    pub(crate) fn reg_value(&self, r: G15RegRef) -> Result<u64> {
        let e = self.find(r)?;
        self.eval(e.native, &e.prov, 8, true)
    }
}

/// Destination of a register list. `RegisterArray` implements it; tests and
/// the W7 dump can use their own.
pub(crate) trait G15RegSink {
    fn len(&self) -> usize;
    fn push(&mut self, reg: u32, value: u64);
    fn clear(&mut self);
}

impl G15RegSink for RegisterArray {
    fn len(&self) -> usize {
        self.count as usize
    }

    fn push(&mut self, reg: u32, value: u64) {
        self.add(reg, value);
    }

    fn clear(&mut self) {
        for i in 0..G15_REG_LIST_MAX {
            self.registers[i] = Default::default();
        }
        self.count = 0;
        self.length = 0;
    }
}

impl G15RegList<'_> {
    fn validate(&self, engine: G15Engine) -> Result {
        if self.engine != engine || self.entries.len() > G15_REG_LIST_MAX {
            return Err(EINVAL);
        }
        for (i, e) in self.entries.iter().enumerate() {
            if self.entries[..i].iter().any(|p| p.reg == e.reg) {
                return Err(EINVAL);
            }
            match e.prov {
                G15Prov::Native | G15Prov::Derived(_) => {}
                G15Prov::Reloc(r) => r.encoding.check(8)?,
                G15Prov::FwOwned | G15Prov::LiveControl | G15Prov::Unresolved => {
                    return Err(EINVAL)
                }
            }
        }
        Ok(())
    }

    /// Emit every entry, in profile order, into an empty `out`. On error,
    /// `out` is cleared.
    pub(crate) fn emit(&self, r: &G15Resolver<'_>, out: &mut impl G15RegSink) -> Result<usize> {
        if out.len() != 0 || self.entries.len() > G15_REG_LIST_MAX {
            return Err(EINVAL);
        }
        for e in self.entries {
            match r.eval(e.native, &e.prov, 8, true) {
                Ok(v) => out.push(e.reg, v),
                Err(err) => {
                    out.clear();
                    return Err(err);
                }
            }
        }
        Ok(self.entries.len())
    }

    /// I09 R3: the overrides for this list's engine, applied after
    /// [`Self::emit`]. Every override register must be in the list as a
    /// native (N) entry, else EINVAL. `set(index, reg, profile, user)` gets
    /// each one's position in the emitted list, the profile value `emit`
    /// wrote there and the user value to write instead.
    pub(crate) fn user_overrides(
        &self,
        overrides: &[G15RegOverride],
        mut set: impl FnMut(usize, u32, u64, u64),
    ) -> Result {
        for o in overrides.iter().filter(|o| o.reg.engine == self.engine) {
            let (index, e) = self
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.reg == o.reg.reg)
                .ok_or(EINVAL)?;
            if e.prov != G15Prov::Native {
                return Err(EINVAL);
            }
            set(index, e.reg, e.native, o.apply(e.native));
        }
        Ok(())
    }
}

/// I09 R3: one register value a HYBRID render takes from its
/// `drm_asahi_cmd_render` instead of the profile's native (N) value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct G15RegOverride {
    pub(crate) reg: G15RegRef,
    pub(crate) value: u64,
    /// Bits `value` replaces (I09 R4: the tile fields of 0x16068); the
    /// profile's value keeps the others.
    pub(crate) mask: u64,
}

impl G15RegOverride {
    /// The register value with this override applied to `profile`.
    pub(crate) fn apply(&self, profile: u64) -> u64 {
        (profile & !self.mask) | (self.value & self.mask)
    }
}

/// I09 R4: a `width` x `height` target's 32x32 tiles, `(tx, ty)`; both at
/// least 1.
pub(crate) fn g15_tiles(width: u16, height: u16) -> (u64, u64) {
    let t = |px: u16| u64::from(px.max(1)).div_ceil(32);
    (t(width), t(height))
}

/// Number of registers [`g15_user_reg_overrides`] writes.
pub(crate) const G15_USER_REG_COUNT: usize = 35;

/// I09 R3: `drm_asahi_cmd_render` field to G15 register, with the legacy
/// G15 arm's formulas (`queue/render.rs`): each field is the register value
/// unchanged, except 0x15211 = `height_px << 32 | width_px`. Only registers
/// that are native (N) in the I04 triangle profile and equal Mesa's value
/// there (research/g15-i09-ordinary-render.md section 2). The scissor and
/// depth-bias bases, 0x15021 and layers stay with the profile; the
/// tile-buffer blocks per utile (0x10051), the utile configuration (3D
/// 0x10009, TA 0x10149, 0x16068 bits 40-43) and the sample positions follow
/// the command's sample size, sample count and utile (run Q, MSAA included).
///
/// I09 R4: the size registers, as the native 128x128, 160x160, 256x256 and
/// 200x120 captures relate them to the target (32x32 tiles, `tx` by `ty`):
/// TA 0x10129 = `(height - 1) << 16 | (width - 1)`, TA 0x101b9 and 3D
/// 0x100d9 = `(ty - 1) << 12 | (tx - 1)`, and 3D 0x16068 keeps the profile's
/// value except `tx - 1` at bit 44 and `ty - 1` at bit 53.
///
/// Depth (the native D32F captures): 3D 0x15321 = `isp_zls_pixels` and
/// 0x15329/0x15331 (Z load/store base) = `depth.base`; all 0 without depth.
pub(crate) fn g15_user_reg_overrides(
    f: &crate::render_input::G15UserRegFields,
) -> [G15RegOverride; G15_USER_REG_COUNT] {
    let m = |engine, reg, value, mask| G15RegOverride {
        reg: G15RegRef { engine, reg },
        value,
        mask,
    };
    let o = |engine, reg, value| m(engine, reg, value, u64::MAX);
    use G15Engine::{Frag, Ta};
    let (w, h) = (u64::from(f.width_px), u64::from(f.height_px));
    let size = (h << 32) | w;
    let (tx, ty) = g15_tiles(f.width_px, f.height_px);
    let tiles = ((ty - 1) << 12) | (tx - 1);
    let tile_fields = ((ty - 1) << 53) | ((tx - 1) << 44);
    // Tiling geometry, as `get_tiling_params` derives it for one layer:
    // 4x4 macrotiles, each a multiple of 4 tiles per side. The native refs
    // (all <= 256 px) only show the 128x128 values, which these reproduce;
    // larger targets need their own. The region and TPC strides and the ISP
    // macrotile size count utiles: two per tile with 4x MSAA's 32x16 utiles
    // (run Q 256x256: 0x14 -> 0x28, 0x20 -> 0x40, 0x40004 -> 0x40008).
    let tpm_x = tx.div_ceil(4).next_multiple_of(4);
    let tpm_y = ty.div_ceil(4).next_multiple_of(4);
    let tiles_per_mtile = tpm_x * tpm_y;
    let upt = u64::from(f.utiles_per_tile_y.max(1));
    let rgn_size = (5 * tiles_per_mtile * upt).next_multiple_of(4) / 4;
    let mtile = |t: u64| (3 * t) | ((2 * t) << 9) | (t << 18);
    let isp_mtile = (tpm_y * upt) | (tpm_x << 16);
    let utile_config = u64::from(f.utile_config);
    // Tiler mode selectors (3D 0x10039 0x280, TA 0x10141 0x200, 3D 0x16068
    // bit 37) off, as both renders of the native 2560x1664 clear+store,
    // load+store pair have them; and 0x10039's process-empty-tiles bit from
    // the command flag (set only on that pair's clearing render). The
    // small-target profile has the selectors on; with them on, large
    // targets that load a full surface crash the firmware at the next GPU
    // power-down (the sustained-load SError).
    let pet = if f.load_pass { 0 } else { 0x1_0000 };
    let psg_bits = u64::from(*crate::module_parameters::g15_ta_psg_bits.value());
    let stencil_ta = *crate::module_parameters::g15_render_stencil.value() >= 2;
    [
        // G2: Rogue TE_PSG.cs_size candidate bit 21 set in TA 0x1c0b1/0x1c850
        // leaves the TA's tile lists byte-identical; not a live chunk-size
        // control on G15 (g2psg21-172138).
        // G2 (`g15_ta_psg_bits`): extra TE_PSG bits, e.g. 0x4000 = Rogue
        // cache_bypass (bit 14); native clears it.
        o(Ta, 0x1c0b1, rgn_size | psg_bits),
        o(Ta, 0x1c850, rgn_size | psg_bits),
        o(Frag, 0x16431, rgn_size << 26),
        o(Ta, 0x1c069, mtile(tpm_x)),
        o(Ta, 0x1c071, mtile(tpm_y)),
        o(Ta, 0x1c081, tiles_per_mtile),
        o(Ta, 0x1c0a9, 8 * tiles_per_mtile * upt / 4),
        o(Frag, 0x100b1, isp_mtile),
        o(Frag, 0x16030, isp_mtile),
        o(Ta, 0x10129, ((h - 1) << 16) | (w - 1)),
        o(Ta, 0x101b9, tiles),
        o(Frag, 0x100d9, tiles),
        m(
            Frag,
            0x16068,
            tile_fields | ((utile_config & 0xf000) << 28),
            (0x1ff << 53) | (0x1ff << 44) | (0xf << 40) | (1 << 37),
        ),
        o(Frag, 0x10009, utile_config),
        o(Ta, 0x10149, utile_config),
        o(Frag, 0x10039, pet),
        o(Ta, 0x10141, 0),
        o(Frag, 0x15131, f.isp_merge_upper_x.into()),
        o(Frag, 0x15139, f.isp_merge_upper_y.into()),
        o(Ta, 0x10121, f.ppp_ctrl.into()),
        o(Frag, 0x15319, f.zls_ctrl),
        o(Frag, 0x10019, f.ppp_multisamplectl),
        o(Ta, 0x10139, f.ppp_multisamplectl),
        o(Frag, 0x15301, f.isp_bgobjdepth.into()),
        o(Frag, 0x15309, f.isp_bgobjvals.into()),
        // ISP_OCLQRY_BASE: occlusion query results (0, the profile's
        // native value, without queries).
        o(Frag, 0x15311, f.oclqry_base),
        o(Frag, 0x15211, size),
        o(Frag, 0x15321, f.isp_zls_pixels.into()),
        // Tile-buffer blocks per utile and, for MSAA, the sample count above
        // them (run Q; `render_input::g15_tib`). The firmware parameter
        // desc_610_9b8 mirrors it.
        o(Frag, 0x10051, f.tib_blocks.into()),
        o(Frag, 0x15329, f.depth_base),
        o(Frag, 0x15331, f.depth_base),
        // Stencil (`g15_render_stencil`, uncompressed level-0 S8; Apple's
        // register producers, not yet seen in a native capture): S load and
        // store base, 0x15229 the base at 128-byte alignment, TA 0x1c1b9 at
        // 256-byte alignment (mode 2). All 0 without stencil, as natively.
        o(Frag, 0x15339, f.stencil_base),
        o(Frag, 0x15341, f.stencil_base),
        o(Frag, 0x15229, f.stencil_base & !0x7f),
        m(Ta, 0x1c1b9, f.stencil_base & !0xff, if stencil_ta { u64::MAX } else { 0 }),
    ]
}

/// I09 R7: the 3D registers of a background (`eot` false) or end-of-tile
/// program a command brings (`[usc, rsrc_spec]`, see `G15UserRegFields`).
/// The USC registers hold full addresses: the fixed 1-TiB USC base plus the
/// command's 32-bit offset, as the native triangle's 0x100_0062_0240 does.
pub(crate) fn g15_user_tile_program_overrides(eot: bool, program: [u32; 2]) -> [G15RegOverride; 2] {
    const USC_BASE: u64 = 1 << 40;
    let o = |reg, value| G15RegOverride {
        reg: G15RegRef {
            engine: G15Engine::Frag,
            reg,
        },
        value,
        mask: u64::MAX,
    };
    let (usc, rsrc) = if eot { (0x15381, 0x15379) } else { (0x15371, 0x15369) };
    [o(usc, USC_BASE | u64::from(program[0])), o(rsrc, program[1].into())]
}

impl G15Resolver<'_> {
    /// [`Self::reg_value`] after the I09 R3 `overrides`: the value
    /// [`G15RegList::user_overrides`] writes for an overridden register (which
    /// must be N in the profile), else the profile's.
    pub(crate) fn reg_value_with(&self, r: G15RegRef, overrides: &[G15RegOverride]) -> Result<u64> {
        match overrides.iter().find(|o| o.reg == r) {
            Some(o) => match self.find(r)? {
                e if e.prov == G15Prov::Native => Ok(o.apply(e.native)),
                _ => Err(EINVAL),
            },
            None => self.reg_value(r),
        }
    }
}

fn read_le(bytes: &[u8], off: usize, width: usize) -> u64 {
    bytes[off..off + width]
        .iter()
        .rev()
        .fold(0u64, |acc, b| (acc << 8) | *b as u64)
}

fn write_le(bytes: &mut [u8], off: usize, width: usize, v: u64) {
    for (i, b) in bytes[off..off + width].iter_mut().enumerate() {
        *b = (v >> (8 * i)) as u8;
    }
}

impl G15ByteTemplate<'_> {
    fn validate(&self, p: &G15RenderProfile<'_>) -> Result {
        let len = self.bytes.len();
        if len == 0 || len > G15_TEMPLATE_MAX_BYTES {
            return Err(EINVAL);
        }
        let mut end = 0usize;
        for f in self.patches {
            let off = f.offset as usize;
            let w = f.width as usize;
            width_mask(f.width)?;
            if off < end || off.checked_add(w).ok_or(EINVAL)? > len {
                return Err(EINVAL);
            }
            end = off + w;
            if read_le(self.bytes, off, w) != f.native {
                return Err(EINVAL);
            }
            match f.prov {
                G15Prov::Native | G15Prov::FwOwned => {}
                G15Prov::Reloc(r) => r.encoding.check(f.width)?,
                G15Prov::Derived(d) => {
                    if let G15DerivedSrc::Reg(rr) = d.src {
                        reg_src_ok(p, rr)?;
                    }
                }
                G15Prov::LiveControl | G15Prov::Unresolved => return Err(EINVAL),
            }
        }
        Ok(())
    }

    /// Copy the template into `out`, zero the rest of `out`, and apply every
    /// patch. On error `out` is all zero.
    pub(crate) fn serialize(&self, r: &G15Resolver<'_>, out: &mut [u8]) -> Result<usize> {
        out.fill(0);
        let res = self.serialize_inner(r, out);
        if res.is_err() {
            out.fill(0);
        }
        res
    }

    fn serialize_inner(&self, r: &G15Resolver<'_>, out: &mut [u8]) -> Result<usize> {
        let len = self.bytes.len();
        if len == 0 || len > G15_TEMPLATE_MAX_BYTES || out.len() < len {
            return Err(EINVAL);
        }
        out[..len].copy_from_slice(self.bytes);
        let mut end = 0usize;
        for f in self.patches {
            let off = f.offset as usize;
            let w = f.width as usize;
            if off < end || off.checked_add(w).ok_or(EINVAL)? > len {
                return Err(EINVAL);
            }
            end = off + w;
            let v = r.eval(f.native, &f.prov, f.width, true)?;
            write_le(out, off, w, v);
        }
        Ok(len)
    }
}

fn reg_src_ok(p: &G15RenderProfile<'_>, rr: G15RegRef) -> Result {
    let list = match rr.engine {
        G15Engine::Ta => &p.ta_regs,
        G15Engine::Frag => &p.frag_regs,
    };
    let e = list.entries.iter().find(|e| e.reg == rr.reg).ok_or(EINVAL)?;
    match e.prov {
        G15Prov::Derived(G15Derived {
            src: G15DerivedSrc::Reg(_),
            ..
        }) => Err(EINVAL),
        _ => Ok(()),
    }
}

impl G15RenderProfile<'_> {
    /// The I03 completeness gate plus structural checks. Builders call this
    /// once per profile and refuse to build from a profile that fails it.
    /// An evidence dry-run or TRIAL view skips only the unresolved count:
    /// its native uncertainties are recorded, not missing. An evidence view
    /// never publishes; a TRIAL view publishes only under the trial switch.
    /// `ready` and every structural check still apply.
    pub(crate) fn validate(&self) -> Result {
        if self.checked {
            return Ok(());
        }
        if !self.ready || (self.unresolved != 0 && self.kind == G15ViewKind::Replay) {
            return Err(EINVAL);
        }
        self.ta_regs.validate(G15Engine::Ta)?;
        self.frag_regs.validate(G15Engine::Frag)?;
        for e in Iterator::chain(self.ta_regs.entries.iter(), self.frag_regs.entries) {
            if let G15Prov::Derived(G15Derived {
                src: G15DerivedSrc::Reg(rr),
                ..
            }) = e.prov
            {
                reg_src_ok(self, rr)?;
            }
        }
        for (sku, engine) in [(&self.ta_sku, G15Engine::Ta), (&self.frag_sku, G15Engine::Frag)] {
            if sku.engine != engine || !sku.slot_align.is_power_of_two() {
                return Err(EINVAL);
            }
            sku.image.validate(self)?;
        }
        for cmd in [&self.ta_cmd, &self.frag_cmd].into_iter().flatten() {
            cmd.validate(self)?;
        }
        Ok(())
    }
}

/// Serialize one SKU stream into its leased slot.
///
/// `slot_fwva` must be aligned to the template's `slot_align` and equal the
/// address the resolver gives for the stream's own target, so self-pointers
/// and the published pointer agree. `out` is the CPU view of the whole slot;
/// bytes past the stream are zeroed. Returns the stream size for the command
/// (TA +0x778, 3D +0x1c).
pub(crate) fn g15_serialize_sku(
    t: &G15SkuTemplate<'_>,
    r: &G15Resolver<'_>,
    slot_fwva: u64,
    out: &mut [u8],
) -> Result<u32> {
    let ok = t.slot_align.is_power_of_two()
        && slot_fwva != 0
        && slot_fwva & (t.slot_align - 1) == 0
        && matches!(r.targets.get(t.own_target()), Ok(va) if va == slot_fwva);
    if !ok {
        out.fill(0);
        return Err(EINVAL);
    }
    let n = t.image.serialize(r, out)?;
    u32::try_from(n).map_err(|_| EINVAL)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VecSink(Vec<(u32, u64)>);

    impl G15RegSink for VecSink {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn push(&mut self, reg: u32, value: u64) {
            self.0.push((reg, value));
        }
        fn clear(&mut self) {
            self.0.clear();
        }
    }

    const BIT63: u64 = 1 << 63;
    const HI: i64 = 0x10_0000_0000;

    fn full(target: G15RelocTarget, addend: i64) -> G15Prov {
        G15Prov::Reloc(G15Reloc {
            target,
            addend,
            encoding: G15Encoding::FullAddress,
        })
    }

    fn from_reg(engine: G15Engine, reg: u32, add: i64, or: u64) -> G15Prov {
        G15Prov::Derived(G15Derived {
            src: G15DerivedSrc::Reg(G15RegRef { engine, reg }),
            op: G15ValueOp {
                add,
                and: !0,
                or,
            },
        })
    }

    fn scalar(id: G15ScalarId, add: i64) -> G15Prov {
        G15Prov::Derived(G15Derived {
            src: G15DerivedSrc::Scalar(id),
            op: G15ValueOp {
                add,
                ..G15ValueOp::IDENTITY
            },
        })
    }

    fn e(reg: u32, native: u64, prov: G15Prov) -> G15RegEntry {
        G15RegEntry { reg, native, prov }
    }

    fn p(offset: u32, width: u8, native: u64, prov: G15Prov) -> G15Patch {
        G15Patch {
            offset,
            width,
            native,
            prov,
        }
    }

    // Synthetic values only; no captured data.
    const N_TILEMAP: u64 = 0x11_2233_4000;
    const L_TILEMAP: u64 = 0x22_0000_8000;

    fn ta_entries() -> [G15RegEntry; 4] {
        [
            e(0x100, 0x55, G15Prov::Native),
            e(
                0x200,
                N_TILEMAP,
                G15Prov::Reloc(G15Reloc {
                    target: G15RelocTarget::TvbTilemap,
                    addend: 0,
                    encoding: G15Encoding::FullAddress,
                }),
            ),
            e(0x300, N_TILEMAP | BIT63, from_reg(G15Engine::Ta, 0x200, 0, BIT63)),
            e(0x400, 7, scalar(G15ScalarId::PbSlot, 0)),
        ]
    }

    fn frag_entries() -> [G15RegEntry; 2] {
        [
            e(0x10, 1, G15Prov::Native),
            e(0x20, N_TILEMAP + HI as u64, from_reg(G15Engine::Ta, 0x200, HI, 0)),
        ]
    }

    fn sku_bytes() -> [u8; 0x40] {
        let mut b = [0u8; 0x40];
        b[0] = 7;
        write_le(&mut b, 0x04, 8, 0xaaaa_0080);
        write_le(&mut b, 0x0c, 8, 0xbbbb_0010);
        write_le(&mut b, 0x14, 4, 0x3);
        write_le(&mut b, 0x18, 8, 0xdead_beef);
        b
    }

    fn sku_patches() -> [G15Patch; 4] {
        [
            // Unaligned back-pointer to the owning command.
            p(0x04, 8, 0xaaaa_0080, full(G15RelocTarget::FragCommand, 0x80)),
            // Self-pointer into the stream.
            p(0x0c, 8, 0xbbbb_0010, full(G15RelocTarget::FragSku, 0x10)),
            p(0x14, 4, 0x3, scalar(G15ScalarId::ContextId, -1)),
            p(0x18, 8, 0xdead_beef, G15Prov::FwOwned),
        ]
    }

    struct Fx {
        ta: [G15RegEntry; 4],
        fr: [G15RegEntry; 2],
        bytes: [u8; 0x40],
        patches: [G15Patch; 4],
        t: G15TargetTable,
        s: G15ScalarTable,
    }

    fn fx() -> Fx {
        let mut t = G15TargetTable::new();
        t.set(G15RelocTarget::TvbTilemap, L_TILEMAP).unwrap();
        t.set(G15RelocTarget::FragCommand, 0xffff_fc20_0100_0000).unwrap();
        t.set(G15RelocTarget::FragSku, 0xffff_fc20_0200_0000).unwrap();
        t.set(G15RelocTarget::TaSku, 0xffff_fc20_0300_0000).unwrap();
        let mut s = G15ScalarTable::new();
        s.set(G15ScalarId::PbSlot, 3).unwrap();
        s.set(G15ScalarId::ContextId, 2).unwrap();
        Fx {
            ta: ta_entries(),
            fr: frag_entries(),
            bytes: sku_bytes(),
            patches: sku_patches(),
            t,
            s,
        }
    }

    fn profile(f: &Fx) -> G15RenderProfile<'_> {
        let img = G15ByteTemplate {
            bytes: &f.bytes,
            patches: &f.patches,
        };
        G15RenderProfile {
            checked: false,
            ready: true,
            unresolved: 0,
            kind: G15ViewKind::Replay,
            ta_regs: G15RegList {
                engine: G15Engine::Ta,
                entries: &f.ta,
            },
            frag_regs: G15RegList {
                engine: G15Engine::Frag,
                entries: &f.fr,
            },
            ta_sku: G15SkuTemplate {
                engine: G15Engine::Ta,
                image: G15ByteTemplate {
                    bytes: &f.bytes,
                    patches: &[],
                },
                slot_align: 0x40,
            },
            frag_sku: G15SkuTemplate {
                engine: G15Engine::Frag,
                image: img,
                slot_align: 0x40,
            },
            ta_cmd: None,
            frag_cmd: None,
        }
    }

    #[test]
    fn reg_lists_in_order_with_relations() {
        let f = fx();
        let prof = profile(&f);
        prof.validate().unwrap();
        let r = G15Resolver {
            profile: &prof,
            targets: &f.t,
            scalars: &f.s,
        };
        let mut out = VecSink(Vec::new());
        assert_eq!(prof.ta_regs.emit(&r, &mut out), Ok(4));
        assert_eq!(
            out.0,
            [(0x100, 0x55), (0x200, L_TILEMAP), (0x300, L_TILEMAP | BIT63), (0x400, 3)]
        );
        let mut out = VecSink(Vec::new());
        prof.frag_regs.emit(&r, &mut out).unwrap();
        assert_eq!(out.0[1], (0x20, L_TILEMAP + HI as u64));
        // Native reconstruction: feeding native addresses back reproduces natives.
        let mut nt = G15TargetTable::new();
        nt.set(G15RelocTarget::TvbTilemap, N_TILEMAP).unwrap();
        let mut ns = G15ScalarTable::new();
        ns.set(G15ScalarId::PbSlot, 7).unwrap();
        let r = G15Resolver {
            profile: &prof,
            targets: &nt,
            scalars: &ns,
        };
        let mut out = VecSink(Vec::new());
        prof.ta_regs.emit(&r, &mut out).unwrap();
        for (i, en) in f.ta.iter().enumerate() {
            assert_eq!(out.0[i], (en.reg, en.native));
        }
    }

    #[test]
    fn missing_input_clears_output() {
        let f = fx();
        let prof = profile(&f);
        let s = G15ScalarTable::new();
        let r = G15Resolver {
            profile: &prof,
            targets: &f.t,
            scalars: &s,
        };
        let mut out = VecSink(Vec::new());
        assert_eq!(prof.ta_regs.emit(&r, &mut out), Err(EINVAL));
        assert!(out.0.is_empty());
    }

    #[test]
    fn sku_serializes_and_fails_closed() {
        let f = fx();
        let prof = profile(&f);
        let r = G15Resolver {
            profile: &prof,
            targets: &f.t,
            scalars: &f.s,
        };
        let slot = 0xffff_fc20_0200_0000;
        let mut out = [0x5au8; 0x80];
        assert_eq!(g15_serialize_sku(&prof.frag_sku, &r, slot, &mut out), Ok(0x40));
        assert_eq!(out[0], 7);
        assert_eq!(read_le(&out, 0x04, 8), 0xffff_fc20_0100_0080);
        assert_eq!(read_le(&out, 0x0c, 8), slot + 0x10);
        assert_eq!(read_le(&out, 0x14, 4), 1);
        assert_eq!(read_le(&out, 0x18, 8), 0);
        assert!(out[0x40..].iter().all(|b| *b == 0));
        // Slot mismatch, misalignment and short buffers fail and leave zeros.
        for (va, len) in [(slot + 0x40, 0x80), (slot + 4, 0x80), (slot, 0x3f)] {
            let mut out = [0x5au8; 0x80];
            assert_eq!(
                g15_serialize_sku(&prof.frag_sku, &r, va, &mut out[..len]),
                Err(EINVAL)
            );
            assert!(out[..len].iter().all(|b| *b == 0));
        }
    }

    #[test]
    fn bitfield_encoding() {
        let mut t = G15TargetTable::new();
        t.set(G15RelocTarget::Tpc, 0x12_3456_7000).unwrap();
        t.set(G15RelocTarget::RenderTarget, 0x12_0000_0000).unwrap();
        let enc = |base, ashift, fshift, mask| G15Reloc {
            target: G15RelocTarget::Tpc,
            addend: 0,
            encoding: G15Encoding::Bitfield {
                base,
                address_shift: ashift,
                field_shift: fshift,
                mask,
            },
        };
        // Offset from a literal base, keeping native tag bit 63.
        let rl = enc(G15AddrBase::Literal(HI as u64), 0, 0, (1 << 48) - 1);
        assert_eq!(rl.encode(BIT63 | 0xdead, 8, &t), Ok(BIT63 | 0x2_3456_7000));
        // Offset from a resource base, shifted into a 32-bit field.
        let rt = enc(G15AddrBase::Target(G15RelocTarget::RenderTarget), 12, 4, 0xffff_fff0);
        assert_eq!(rt.encode(0xf, 4, &t), Ok((0x3456_7 << 4) | 0xf));
        // Lost alignment bits.
        let ra = enc(G15AddrBase::Literal(0), 16, 0, !0);
        assert_eq!(ra.encode(0, 8, &t), Err(EINVAL));
        // Overflow past the mask.
        let ro = enc(G15AddrBase::Literal(0), 0, 0, 0xffff_ffff);
        assert_eq!(ro.encode(0, 4, &t), Err(EINVAL));
        // Target below the base.
        let rb = enc(G15AddrBase::Literal(u64::MAX), 0, 0, !0);
        assert_eq!(rb.encode(0, 8, &t), Err(EINVAL));
        // Full address does not fit in 4 bytes.
        let rf = G15Reloc {
            target: G15RelocTarget::Tpc,
            addend: 0,
            encoding: G15Encoding::FullAddress,
        };
        assert_eq!(rf.encode(0, 4, &t), Err(EINVAL));
    }

    // The three USC/VDM register shapes on G15 (synthetic addresses): an
    // offset from a literal user-VA base, the same offset stored >> 6, and a
    // full address. The legacy two-pointer USC packing has no encoding here.
    #[test]
    fn usc_vdm_register_shapes() {
        const BASE: u64 = 0x40_0000_0000;
        let mut t = G15TargetTable::new();
        t.set(G15RelocTarget::VdmStream, BASE + 0x2_4000).unwrap();
        t.set(G15RelocTarget::UscVertex, BASE + 0x7_1c40).unwrap();
        t.set(G15RelocTarget::UscBackground, 0xffff_fc20_0abc_0000).unwrap();
        let bf = |target, address_shift| G15Reloc {
            target,
            addend: 0,
            encoding: G15Encoding::Bitfield {
                base: G15AddrBase::Literal(BASE),
                address_shift,
                field_shift: 0,
                mask: 0xffff_ffff,
            },
        };
        assert_eq!(bf(G15RelocTarget::VdmStream, 0).encode(0, 8, &t), Ok(0x2_4000));
        assert_eq!(bf(G15RelocTarget::UscVertex, 6).encode(0, 8, &t), Ok(0x7_1c40 >> 6));
        // A loader that is not 64-byte aligned cannot be encoded >> 6.
        t.set(G15RelocTarget::UscFragment, BASE + 0x7_1c48).unwrap();
        assert_eq!(bf(G15RelocTarget::UscFragment, 6).encode(0, 8, &t), Err(EINVAL));
        let fa = G15Reloc {
            target: G15RelocTarget::UscBackground,
            addend: 0,
            encoding: G15Encoding::FullAddress,
        };
        assert_eq!(fa.encode(0, 8, &t), Ok(0xffff_fc20_0abc_0000));
    }

    #[test]
    fn validate_rejects() {
        let f = fx();
        let mut prof = profile(&f);
        prof.ready = false;
        assert_eq!(prof.validate(), Err(EINVAL));
        let mut prof = profile(&f);
        prof.unresolved = 1;
        assert_eq!(prof.validate(), Err(EINVAL));
        for kind in [G15ViewKind::EvidenceDryRun, G15ViewKind::Trial] {
            let mut prof = prof;
            prof.kind = kind;
            assert_eq!(prof.validate(), Ok(()));
            prof.ready = false;
            assert_eq!(prof.validate(), Err(EINVAL));
        }

        // Register chain: 0x500 -> 0x300 -> 0x200.
        let mut ta = ta_entries().to_vec();
        ta.push(e(0x500, 0, from_reg(G15Engine::Ta, 0x300, 0, 0)));
        let mut prof = profile(&f);
        prof.ta_regs.entries = &ta;
        assert_eq!(prof.validate(), Err(EINVAL));

        // Duplicate register.
        let mut ta = ta_entries().to_vec();
        ta.push(e(0x100, 0, G15Prov::Native));
        let mut prof = profile(&f);
        prof.ta_regs.entries = &ta;
        assert_eq!(prof.validate(), Err(EINVAL));

        // Unresolved register.
        let mut ta = ta_entries().to_vec();
        ta[0].prov = G15Prov::Unresolved;
        let mut prof = profile(&f);
        prof.ta_regs.entries = &ta;
        assert_eq!(prof.validate(), Err(EINVAL));

        // Overlapping, out-of-bounds, wrong-native and bad-width patches.
        let bad: [&[G15Patch]; 4] = [
            &[p(0x04, 8, 0xaaaa_0080, G15Prov::Native), p(0x08, 4, 0, G15Prov::Native)],
            &[p(0x3c, 8, 0, G15Prov::Native)],
            &[p(0x04, 8, 1, G15Prov::Native)],
            &[p(0x14, 2, 3, full(G15RelocTarget::Tpc, 0))],
        ];
        for patches in bad {
            let mut prof = profile(&f);
            prof.frag_sku.image.patches = patches;
            assert_eq!(prof.validate(), Err(EINVAL));
        }

        // Too many registers.
        let many = [e(0, 0, G15Prov::Native); G15_REG_LIST_MAX + 1];
        let mut prof = profile(&f);
        prof.frag_regs.entries = &many;
        assert_eq!(prof.validate(), Err(EINVAL));
    }

    #[test]
    fn names_round_trip() {
        for t in G15RelocTarget::ALL {
            assert_eq!(G15RelocTarget::from_name(t.name()), Ok(*t));
        }
        for s in G15ScalarId::ALL {
            assert_eq!(G15ScalarId::from_name(s.name()), Ok(*s));
        }
        assert_eq!(G15RelocTarget::from_name("nope"), Err(EINVAL));
    }

    #[test]
    fn tables_reject_conflicts() {
        let mut t = G15TargetTable::new();
        assert_eq!(t.set(G15RelocTarget::Tpc, 0), Err(EINVAL));
        t.set(G15RelocTarget::Tpc, 0x1000).unwrap();
        t.set(G15RelocTarget::Tpc, 0x1000).unwrap();
        assert_eq!(t.set(G15RelocTarget::Tpc, 0x2000), Err(EINVAL));
        assert_eq!(t.get(G15RelocTarget::Uniforms), Err(EINVAL));
    }
}
