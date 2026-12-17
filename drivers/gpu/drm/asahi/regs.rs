// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! GPU MMIO register abstraction
//!
//! Since the vast majority of the interactions with the GPU are brokered through the firmware,
//! there is very little need to interact directly with GPU MMIO register. This module abstracts
//! the few operations that require that, mainly reading the MMU fault status, reading GPU ID
//! information, and starting the GPU firmware coprocessor.

use crate::hw;
use kernel::{
    c_str,
    device::Core,
    devres::Devres,
    io::{
        mem::IoMem, //
        Io,
    },
    platform,
    prelude::*,
    sync::aref::ARef, //
};

/// Size of the ASC control MMIO region.
pub(crate) const ASC_CTL_SIZE: usize = 0x4000;

/// Size of the SGX MMIO region.
pub(crate) const SGX_SIZE: usize = 0x1000000;

const CPU_CONTROL: usize = 0x44;
const CPU_RUN: u32 = 0x1 << 4; // BIT(4)

const FAULT_INFO: usize = 0x17030;

const ID_VERSION: usize = 0xd04000;
const ID_UNK08: usize = 0xd04008;
const ID_COUNTS_1: usize = 0xd04010;
const ID_COUNTS_2: usize = 0xd04014;
const ID_UNK18: usize = 0xd04018;
const ID_CLUSTERS: usize = 0xd0401c;

const CORE_MASK_0: usize = 0xd01500;
const CORE_MASK_1: usize = 0xd01514;

const CORE_MASKS_G14X: usize = 0xe01500;
const FAULT_INFO_G14X: usize = 0xd8c0;
const FAULT_ADDR_G14X: usize = 0xd8c8;

// Apple G15 readChipInfo() derives its normal topology count from the same
// ID_COUNTS_1 fields used for the G14X clusters-per-die * dies calculation.
// Apple exposes this G15 value as AGXGPUCoreConfig +0x30 and labels it MGPUs.
// Keep this compile-only until the rest of generation-7 GPU-ID/core-mask
// decoding is independently closed; the live get_gpu_id() match still rejects 7.
const fn g15_mgpu_count_from_id_counts_1(id_counts_1: u32) -> u32 {
    ((id_counts_1 >> 8) & 0xff) * ((id_counts_1 >> 16) & 0xf)
}

// Apple G15 readChipInfo() has an explicit generation-7 core-ID switch.
// Core IDs are independently named by Apple's kAGXGPUCoreName[] table.
// Variant 1 deliberately remains unresolved here: the G15 subclass leaves
// the pre-existing CoreConfig value untouched for that case. Variant 4 is
// assigned G15C only when ID_COUNTS_1[19:16] == 1, exactly as Apple gates it.
const fn g15_core_from_ids(id_version: u32, id_counts_1: u32) -> Option<hw::GpuCore> {
    if (id_version >> 24) != 7 {
        return None;
    }

    match (id_version >> 16) & 0xff {
        0 => Some(hw::GpuCore::G15P),
        2 => Some(hw::GpuCore::G15G),
        3 => Some(hw::GpuCore::G15S),
        4 if ((id_counts_1 >> 16) & 0xf) == 1 => Some(hw::GpuCore::G15C),
        _ => None,
    }
}

const fn g15_core_id_or_zero(id_version: u32, id_counts_1: u32) -> u32 {
    match g15_core_from_ids(id_version, id_counts_1) {
        Some(core) => core as u32,
        None => 0,
    }
}

// CoreConfig +0x44 is the width of one MGPU's entry in Apple's exported
// `core_mask_list`. G15 normally takes ID_COUNTS_1[7:0]; the G15S case
// explicitly forces that width to 10 before publishing the topology.
const fn g15_cores_per_mgpu_from_ids(id_version: u32, id_counts_1: u32) -> u32 {
    if (id_version >> 24) == 7 && ((id_version >> 16) & 0xff) == 3 {
        10
    } else {
        id_counts_1 & 0xff
    }
}

// Exact J615 identification registers captured by the guarded E009 read-only
// probe. The gfx domain was restored fully off before the probe returned.
const J615_G15_ID_VERSION: u32 = 0x0702_2000;
const J615_G15_ID_COUNTS_1: u32 = 0x0011_010a;
const J615_G15_ID_COUNTS_2: u32 = 0x0004_0404;
const J615_G15_CORE_MASK_0: u32 = 0x0000_03ff;

const _: [(); 7] = [(); (J615_G15_ID_VERSION >> 24) as usize];
const _: [(); 2] = [(); ((J615_G15_ID_VERSION >> 16) & 0xff) as usize];
const _: [(); 0x20] = [(); ((J615_G15_ID_VERSION >> 8) & 0xff) as usize];
const _: [(); 1] = [(); g15_mgpu_count_from_id_counts_1(J615_G15_ID_COUNTS_1) as usize];
const _: [(); 10] = [(); g15_cores_per_mgpu_from_ids(J615_G15_ID_VERSION, J615_G15_ID_COUNTS_1) as usize];
const _: [(); 4] = [(); ((J615_G15_ID_COUNTS_2 >> 16) & 0xff) as usize];
const _: [(); 10] = [(); J615_G15_CORE_MASK_0.count_ones() as usize];
const _: [(); 0x3ff] = [(); (J615_G15_CORE_MASK_0 & ((1u32 << 10) - 1)) as usize];
// Pin Apple's G15S override independently of the low byte supplied here.
const _: [(); 10] = [(); g15_cores_per_mgpu_from_ids(0x0703_0000, 0x0011_0114) as usize];
// Pin Apple's generation-7 switch and exact kAGXGPUCoreName[] IDs without
// making get_gpu_id() accept generation 7 yet. The low 16 revision bits are
// immaterial to this decoder, hence zero in these compile-time probes.
const _: [(); 21] = [(); g15_core_id_or_zero(0x0700_0000, 0x0011_010a) as usize];
const _: [(); 22] = [(); g15_core_id_or_zero(J615_G15_ID_VERSION, J615_G15_ID_COUNTS_1) as usize];
const _: [(); 23] = [(); g15_core_id_or_zero(0x0703_0000, 0x0011_010a) as usize];
const _: [(); 24] = [(); g15_core_id_or_zero(0x0704_0000, 0x0011_010a) as usize];
const _: [(); 0] = [(); g15_core_id_or_zero(0x0701_0000, 0x0011_010a) as usize];
const _: [(); 0] = [(); g15_core_id_or_zero(0x0704_0000, 0x0012_010a) as usize];

/// Enum representing the unit that caused an MMU fault.
#[allow(non_camel_case_types)]
#[allow(clippy::upper_case_acronyms)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FaultUnit {
    /// Decompress / pixel fetch
    DCMP(u8),
    /// USC L1 Cache (device loads/stores)
    UL1C(u8),
    /// Compress / pixel store
    CMP(u8),
    GSL1(u8),
    IAP(u8),
    VCE(u8),
    /// Tiling Engine
    TE(u8),
    RAS(u8),
    /// Vertex Data Master
    VDM(u8),
    PPP(u8),
    /// ISP Parameter Fetch
    IPF(u8),
    IPF_CPF(u8),
    VF(u8),
    VF_CPF(u8),
    /// Depth/Stencil load/store
    ZLS(u8),

    /// Parameter Management
    dPM,
    /// Compute Data Master
    dCDM_KS(u8),
    dIPP,
    dIPP_CS,
    // Vertex Data Master
    dVDM_CSD,
    dVDM_SSD,
    dVDM_ILF,
    dVDM_ILD,
    dRDE(u8),
    FC,
    GSL2,

    /// Graphics L2 Cache Control?
    GL2CC_META(u8),
    GL2CC_MB,

    /// Parameter Management
    gPM_SP(u8),
    /// Vertex Data Master - CSD
    gVDM_CSD_SP(u8),
    gVDM_SSD_SP(u8),
    gVDM_ILF_SP(u8),
    gVDM_TFP_SP(u8),
    gVDM_MMB_SP(u8),
    /// Compute Data Master
    gCDM_CS_KS0_SP(u8),
    gCDM_CS_KS1_SP(u8),
    gCDM_CS_KS2_SP(u8),
    gCDM_KS0_SP(u8),
    gCDM_KS1_SP(u8),
    gCDM_KS2_SP(u8),
    gIPP_SP(u8),
    gIPP_CS_SP(u8),
    gRDE0_SP(u8),
    gRDE1_SP(u8),

    gCDM_CS,
    gCDM_ID,
    gCDM_CSR,
    gCDM_CSW,
    gCDM_CTXR,
    gCDM_CTXW,
    gIPP,
    gIPP_CS,
    gKSM_RCE,

    Unknown(u8),
}

/// Reason for an MMU fault.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FaultReason {
    Unmapped,
    AfFault,
    WriteOnly,
    ReadOnly,
    NoAccess,
    Unknown(u8),
}

/// Collection of information about an MMU fault.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct FaultInfo {
    pub(crate) address: u64,
    pub(crate) sideband: u8,
    pub(crate) vm_slot: u32,
    pub(crate) unit_code: u8,
    pub(crate) unit: FaultUnit,
    pub(crate) level: u8,
    pub(crate) unk_5: u8,
    pub(crate) read: bool,
    pub(crate) reason: FaultReason,
}

/// Device resources for this GPU instance.
pub(crate) struct Resources {
    dev: ARef<platform::Device>,
    sgx: Devres<IoMem<'static, SGX_SIZE>>,
}

impl Resources {
    /// Map the required resources given our platform device.
    pub(crate) fn new(pdev: &platform::Device<Core>) -> Result<Resources> {
        let sgx_req = pdev.io_request_by_name(c_str!("sgx")).ok_or(EINVAL)?;
        let sgx_iomem = sgx_req.iomap_sized::<SGX_SIZE>()?.into_devres()?;

        Ok(Resources {
            // SAFETY: This device does DMA via the UAT IOMMU.
            dev: pdev.into(),
            sgx: sgx_iomem,
        })
    }

    /// Read-only G15 diagnostic: one 32-bit register at runtime offset `off`
    /// of the SGX/RGX block (0 if unavailable or out of range).
    pub(crate) fn g15_sgx_peek32(&self, off: usize) -> u32 {
        match self.sgx.try_access() {
            Some(sgx) => (&*sgx).try_read32(off).unwrap_or(0),
            None => 0,
        }
    }

    fn sgx_read32<const OFF: usize>(&self) -> u32 {
        if let Some(sgx) = self.sgx.try_access() {
            (&*sgx).read32(OFF)
        } else {
            0
        }
    }

    /* Not yet used
    fn sgx_write32<OFF: usize>(&self, val: u32) {
        if let Some(sgx) = self.sgx.try_access() {
            sgx.write32_relaxed(val, OFF)
        }
    }
    */

    fn sgx_read64<const OFF: usize>(&self) -> u64 {
        if let Some(sgx) = self.sgx.try_access() {
            let lo = (&*sgx).read32(OFF) as u64;
            let hi = (&*sgx).read32(OFF + 4) as u64;
            lo | (hi << 32)
        } else {
            0
        }
    }

    /* Not yet used
    fn sgx_write64<OFF: usize>(&self, val: u64) {
        if let Some(sgx) = self.sgx.try_access() {
            sgx.write64_relaxed(val, OFF)
        }
    }
    */

    /// Initialize the MMIO registers for the GPU.
    pub(crate) fn init_mmio(&self) -> Result {
        // Nothing to do for now...

        Ok(())
    }

    /// G2 (`g15_rgx_set_at_park=2`): apply `g15_rgx_set_{off,mask,val}` once
    /// before the GFX ASC starts, after the PMP acknowledged the GPU vote. The
    /// GFX power state (PMGR +0x1e0, actual state 0xF) is re-read immediately
    /// before the read, the write and the readback; any other state stops
    /// with no further RGX access.
    pub(crate) fn g15_rgx_preasc_set(pdev: &platform::Device<Core<'_>>) {
        let Some((off, mask, val)) = crate::gpu::g15_rgx_set_params() else {
            dev_err!(pdev.as_ref(), "G15 rgx pre-ASC set: not a firmware-read RGX word; writing nothing\n");
            return;
        };
        let gfx_on = || {
            // SAFETY: maps one PMGR page for one read; unmapped below.
            let gp = unsafe { kernel::bindings::ioremap_np(0x2_d070_0000, 0x1000) } as *mut u8;
            if gp.is_null() {
                return false;
            }
            // SAFETY: +0x1e0 inside the mapped page.
            let v = unsafe { kernel::bindings::readl(gp.add(0x1e0) as *const _) };
            // SAFETY: `gp` came from ioremap above.
            unsafe { kernel::bindings::iounmap(gp as *mut _) };
            (v >> 4) & 0xf == 0xf
        };
        if !gfx_on() {
            dev_err!(pdev.as_ref(), "G15 rgx pre-ASC set: GFX not on; no RGX access\n");
            return;
        }
        let Some((old, _, _)) = crate::gpu::g15_rgx_access64(off, None) else {
            dev_err!(pdev.as_ref(), "G15 rgx pre-ASC set: ioremap failed\n");
            return;
        };
        if !gfx_on() {
            dev_err!(pdev.as_ref(), "G15 rgx pre-ASC set: {:#x} old={:#018x}, GFX went off; not written\n", off, old);
            return;
        }
        let new = (old & !mask) | (val & mask);
        // The write's own readback is guarded by the same check below; this
        // access reads and writes in one mapping.
        let wrote = crate::gpu::g15_rgx_access64(off, Some((mask, val)));
        let back = if gfx_on() { crate::gpu::g15_rgx_access64(off, None).map(|(v, _, _)| v) } else { None };
        let qualified = back == Some(new);
        dev_info!(
            pdev.as_ref(),
            "G15 rgx pre-ASC set: {:#x} old={:#018x} new={:#018x} write={:x?} back={:x?} qualified={}\n",
            off, old, new, wrote, back, qualified
        );
    }

    /// Start the ASC coprocessor CPU.
    pub(crate) fn start_cpu(pdev: &platform::Device<Core>) -> Result {
        let asc_req = pdev.io_request_by_name(c_str!("asc")).ok_or(EINVAL)?;
        let asc_iomem = asc_req.iomap_sized::<ASC_CTL_SIZE>()?;
        let res = &asc_iomem;

        let val = res.read32(CPU_CONTROL);
        res.write32(val | CPU_RUN, CPU_CONTROL);
        Ok(())
    }

    /// Stop the ASC coprocessor CPU.
    ///
    /// Used by the fail-closed T8122 UAT-handoff preflight so the preloaded
    /// firmware is explicitly stopped before platform genpd detaches/powers
    /// the GPU domain off. This is the exact inverse of `start_cpu()`.
    pub(crate) fn stop_cpu(pdev: &platform::Device<Core>) -> Result {
        let asc_req = pdev.io_request_by_name(c_str!("asc")).ok_or(EINVAL)?;
        let asc_iomem = asc_req.iomap_sized::<ASC_CTL_SIZE>()?;
        let res = &asc_iomem;

        let val = res.read32(CPU_CONTROL);
        res.write32(val & !CPU_RUN, CPU_CONTROL);
        Ok(())
    }

    /// Get the GPU identification info from registers.
    ///
    /// See [`hw::GpuIdConfig`] for the result.
    pub(crate) fn get_gpu_id(&self) -> Result<hw::GpuIdConfig> {
        let id_version = self.sgx_read32::<ID_VERSION>();
        let id_unk08 = self.sgx_read32::<ID_UNK08>();
        let id_counts_1 = self.sgx_read32::<ID_COUNTS_1>();
        let id_counts_2 = self.sgx_read32::<ID_COUNTS_2>();
        let id_unk18 = self.sgx_read32::<ID_UNK18>();
        let id_clusters = self.sgx_read32::<ID_CLUSTERS>();

        dev_info!(
            self.dev.as_ref(),
            "GPU ID registers: {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}\n",
            id_version,
            id_unk08,
            id_counts_1,
            id_counts_2,
            id_unk18,
            id_clusters
        );

        let gpu_gen = (id_version >> 24) & 0xff;

        let mut core_mask_regs = KVec::new();

        let num_clusters = match gpu_gen {
            4 | 5 => {
                // G13 | G14G
                core_mask_regs.push(self.sgx_read32::<CORE_MASK_0>(), GFP_KERNEL)?;
                core_mask_regs.push(self.sgx_read32::<CORE_MASK_1>(), GFP_KERNEL)?;
                (id_clusters >> 12) & 0xff
            }
            6 => {
                // G14X
                core_mask_regs.push(self.sgx_read32::<CORE_MASKS_G14X>(), GFP_KERNEL)?;
                core_mask_regs.push(self.sgx_read32::<{ CORE_MASKS_G14X + 4 }>(), GFP_KERNEL)?;
                core_mask_regs.push(self.sgx_read32::<{ CORE_MASKS_G14X + 8 }>(), GFP_KERNEL)?;
                // Clusters per die * num dies
                ((id_counts_1 >> 8) & 0xff) * ((id_counts_1 >> 16) & 0xf)
            }
            7 => {
                // G15: E007 static reconstruction + guarded E009 powered probe
                // prove the packed core mask begins at SGX +0xe01500 and the
                // exported topology count is the MGPU count from ID_COUNTS_1.
                core_mask_regs.push(self.sgx_read32::<CORE_MASKS_G14X>(), GFP_KERNEL)?;
                g15_mgpu_count_from_id_counts_1(id_counts_1)
            }
            a => {
                dev_err!(self.dev.as_ref(), "Unknown GPU generation {}\n", a);
                return Err(ENODEV);
            }
        };

        let mut core_masks_packed = KVec::new();
        core_masks_packed.extend_from_slice(&core_mask_regs, GFP_KERNEL)?;

        dev_info!(self.dev.as_ref(), "Core masks: {:#x?}\n", core_masks_packed);

        let num_cores = id_counts_1 & 0xff;

        if num_cores > 32 {
            dev_err!(
                self.dev.as_ref(),
                "Too many cores per cluster ({} > 32)\n",
                num_cores
            );
            return Err(ENODEV);
        }

        if num_cores * num_clusters > (core_mask_regs.len() * 32) as u32 {
            dev_err!(
                self.dev.as_ref(),
                "Too many total cores ({} x {} > {})\n",
                num_clusters,
                num_cores,
                core_mask_regs.len() * 32
            );
            return Err(ENODEV);
        }

        let mut core_masks = KVec::new();
        let mut total_active_cores: u32 = 0;

        let max_core_mask = ((1u64 << num_cores) - 1) as u32;
        for _ in 0..num_clusters {
            let mask = core_mask_regs[0] & max_core_mask;
            core_masks.push(mask, GFP_KERNEL)?;
            for i in 0..core_mask_regs.len() {
                core_mask_regs[i] >>= num_cores;
                if i < (core_mask_regs.len() - 1) {
                    core_mask_regs[i] |= core_mask_regs[i + 1] << (32 - num_cores);
                }
            }
            total_active_cores += mask.count_ones();
        }

        if core_mask_regs.iter().any(|a| *a != 0) {
            dev_err!(
                self.dev.as_ref(),
                "Leftover core mask: {:#x?}\n",
                core_mask_regs
            );
            return Err(EIO);
        }

        let (gpu_rev, gpu_rev_id) = match (id_version >> 8) & 0xff {
            0x00 => (hw::GpuRevision::A0, hw::GpuRevisionID::A0),
            0x01 => (hw::GpuRevision::A1, hw::GpuRevisionID::A1),
            0x10 => (hw::GpuRevision::B0, hw::GpuRevisionID::B0),
            0x11 => (hw::GpuRevision::B1, hw::GpuRevisionID::B1),
            0x20 => (hw::GpuRevision::C0, hw::GpuRevisionID::C0),
            0x21 => (hw::GpuRevision::C1, hw::GpuRevisionID::C1),
            a => {
                dev_err!(self.dev.as_ref(), "Unknown GPU revision {}\n", a);
                return Err(ENODEV);
            }
        };

        Ok(hw::GpuIdConfig {
            gpu_gen: match (id_version >> 24) & 0xff {
                4 => hw::GpuGen::G13,
                5 => hw::GpuGen::G14,
                6 => hw::GpuGen::G14, // G14X has a separate ID
                7 => hw::GpuGen::G15,
                a => {
                    dev_err!(self.dev.as_ref(), "Unknown GPU generation {}\n", a);
                    return Err(ENODEV);
                }
            },
            gpu_variant: match (id_version >> 16) & 0xff {
                1 => hw::GpuVariant::P, // Guess
                2 => hw::GpuVariant::G,
                3 => hw::GpuVariant::S,
                4 => {
                    if num_clusters > 4 {
                        hw::GpuVariant::D
                    } else {
                        hw::GpuVariant::C
                    }
                }
                a => {
                    dev_err!(self.dev.as_ref(), "Unknown GPU variant {}\n", a);
                    return Err(ENODEV);
                }
            },
            gpu_rev,
            gpu_rev_id,
            num_clusters,
            num_cores,
            num_frags: num_cores, // Used to be id_counts_1[15:8] but does not work for G14X
            num_gps: (id_counts_2 >> 16) & 0xff,
            total_active_cores,
            core_masks,
            core_masks_packed,
        })
    }

    /// Get the fault information from the MMU status register, if one occurred.
    pub(crate) fn get_fault_info(&self, cfg: &'static hw::HwConfig) -> Option<FaultInfo> {
        let g14x = cfg.gpu_core as u32 >= hw::GpuCore::G14S as u32;

        let fault_info = if g14x {
            self.sgx_read64::<FAULT_INFO_G14X>()
        } else {
            self.sgx_read64::<FAULT_INFO>()
        };

        if fault_info & 1 == 0 {
            return None;
        }

        let fault_addr = if g14x {
            self.sgx_read64::<FAULT_ADDR_G14X>()
        } else {
            fault_info >> 30
        };

        let unit_code = ((fault_info >> 9) & 0xff) as u8;
        let unit = match unit_code {
            0x00..=0x9f => match unit_code & 0xf {
                0x0 => FaultUnit::DCMP(unit_code >> 4),
                0x1 => FaultUnit::UL1C(unit_code >> 4),
                0x2 => FaultUnit::CMP(unit_code >> 4),
                0x3 => FaultUnit::GSL1(unit_code >> 4),
                0x4 => FaultUnit::IAP(unit_code >> 4),
                0x5 => FaultUnit::VCE(unit_code >> 4),
                0x6 => FaultUnit::TE(unit_code >> 4),
                0x7 => FaultUnit::RAS(unit_code >> 4),
                0x8 => FaultUnit::VDM(unit_code >> 4),
                0x9 => FaultUnit::PPP(unit_code >> 4),
                0xa => FaultUnit::IPF(unit_code >> 4),
                0xb => FaultUnit::IPF_CPF(unit_code >> 4),
                0xc => FaultUnit::VF(unit_code >> 4),
                0xd => FaultUnit::VF_CPF(unit_code >> 4),
                0xe => FaultUnit::ZLS(unit_code >> 4),
                _ => FaultUnit::Unknown(unit_code),
            },
            0xa1 => FaultUnit::dPM,
            0xa2 => FaultUnit::dCDM_KS(0),
            0xa3 => FaultUnit::dCDM_KS(1),
            0xa4 => FaultUnit::dCDM_KS(2),
            0xa5 => FaultUnit::dIPP,
            0xa6 => FaultUnit::dIPP_CS,
            0xa7 => FaultUnit::dVDM_CSD,
            0xa8 => FaultUnit::dVDM_SSD,
            0xa9 => FaultUnit::dVDM_ILF,
            0xaa => FaultUnit::dVDM_ILD,
            0xab => FaultUnit::dRDE(0),
            0xac => FaultUnit::dRDE(1),
            0xad => FaultUnit::FC,
            0xae => FaultUnit::GSL2,
            0xb0..=0xb7 => FaultUnit::GL2CC_META(unit_code & 0xf),
            0xb8 => FaultUnit::GL2CC_MB,
            0xd0..=0xdf if g14x => match unit_code & 0xf {
                0x0 => FaultUnit::gCDM_CS,
                0x1 => FaultUnit::gCDM_ID,
                0x2 => FaultUnit::gCDM_CSR,
                0x3 => FaultUnit::gCDM_CSW,
                0x4 => FaultUnit::gCDM_CTXR,
                0x5 => FaultUnit::gCDM_CTXW,
                0x6 => FaultUnit::gIPP,
                0x7 => FaultUnit::gIPP_CS,
                0x8 => FaultUnit::gKSM_RCE,
                _ => FaultUnit::Unknown(unit_code),
            },
            0xe0..=0xff if g14x => match unit_code & 0xf {
                0x0 => FaultUnit::gPM_SP((unit_code >> 4) & 1),
                0x1 => FaultUnit::gVDM_CSD_SP((unit_code >> 4) & 1),
                0x2 => FaultUnit::gVDM_SSD_SP((unit_code >> 4) & 1),
                0x3 => FaultUnit::gVDM_ILF_SP((unit_code >> 4) & 1),
                0x4 => FaultUnit::gVDM_TFP_SP((unit_code >> 4) & 1),
                0x5 => FaultUnit::gVDM_MMB_SP((unit_code >> 4) & 1),
                0x6 => FaultUnit::gRDE0_SP((unit_code >> 4) & 1),
                _ => FaultUnit::Unknown(unit_code),
            },
            0xe0..=0xff if !g14x => match unit_code & 0xf {
                0x0 => FaultUnit::gPM_SP((unit_code >> 4) & 1),
                0x1 => FaultUnit::gVDM_CSD_SP((unit_code >> 4) & 1),
                0x2 => FaultUnit::gVDM_SSD_SP((unit_code >> 4) & 1),
                0x3 => FaultUnit::gVDM_ILF_SP((unit_code >> 4) & 1),
                0x4 => FaultUnit::gVDM_TFP_SP((unit_code >> 4) & 1),
                0x5 => FaultUnit::gVDM_MMB_SP((unit_code >> 4) & 1),
                0x6 => FaultUnit::gCDM_CS_KS0_SP((unit_code >> 4) & 1),
                0x7 => FaultUnit::gCDM_CS_KS1_SP((unit_code >> 4) & 1),
                0x8 => FaultUnit::gCDM_CS_KS2_SP((unit_code >> 4) & 1),
                0x9 => FaultUnit::gCDM_KS0_SP((unit_code >> 4) & 1),
                0xa => FaultUnit::gCDM_KS1_SP((unit_code >> 4) & 1),
                0xb => FaultUnit::gCDM_KS2_SP((unit_code >> 4) & 1),
                0xc => FaultUnit::gIPP_SP((unit_code >> 4) & 1),
                0xd => FaultUnit::gIPP_CS_SP((unit_code >> 4) & 1),
                0xe => FaultUnit::gRDE0_SP((unit_code >> 4) & 1),
                0xf => FaultUnit::gRDE1_SP((unit_code >> 4) & 1),
                _ => FaultUnit::Unknown(unit_code),
            },
            _ => FaultUnit::Unknown(unit_code),
        };

        let reason = match (fault_info >> 1) & 0x7 {
            0 => FaultReason::Unmapped,
            1 => FaultReason::AfFault,
            2 => FaultReason::WriteOnly,
            3 => FaultReason::ReadOnly,
            4 => FaultReason::NoAccess,
            a => FaultReason::Unknown(a as u8),
        };

        Some(FaultInfo {
            address: fault_addr << 6,
            sideband: ((fault_info >> 23) & 0x7f) as u8,
            vm_slot: ((fault_info >> 17) & 0x3f) as u32,
            unit_code,
            unit,
            level: ((fault_info >> 7) & 3) as u8,
            unk_5: ((fault_info >> 5) & 3) as u8,
            read: (fault_info & (1 << 4)) != 0,
            reason,
        })
    }
}

impl Resources {
    /// G2 experiment (`g15_fabric_tunables`,
    /// research/g15-g2-fabric-tunables-plan.md): replay the native GPU
    /// fabric-port tunable sequence (pmgr[54], PA 0x2_9100_0000) that macOS
    /// issues immediately before every GFX ASC RUN: 24 read-modify-writes in
    /// native order, 11 of them setting bit 31. Every register must hold its
    /// native read value first; otherwise nothing is written.
    pub(crate) fn g15_fabric_tunables(pdev: &platform::Device<Core<'_>>, write: bool) -> Result {
        const BASE: u64 = 0x2_9100_0000;
        const SEQ: [(usize, u32, u32); 24] = [
            (0x034, 0x50014, 0x50014), (0x038, 0xa003c, 0xa003c), (0x000, 0x211, 0x211),
            (0x00c, 0x16800, 0x16800), (0x010, 0xb400, 0xb400), (0x108, 0x180031, 0x180031),
            (0x10c, 0x16800, 0x16800), (0x110, 0xb400, 0xb400), (0x200, 0x4c, 0x8000004c),
            (0x204, 0x1c000c, 0x801c000c), (0x208, 0x1c000c, 0x801c000c),
            (0x20c, 0x1c000c, 0x801c000c), (0x210, 0x1c000c, 0x801c000c),
            (0x240, 0x34, 0x80000034), (0x244, 0x280004, 0x80280004),
            (0x248, 0x280004, 0x80280004), (0x24c, 0x280004, 0x80280004),
            (0x250, 0x280004, 0x80280004), (0x254, 0x28, 0x80000028),
            (0x600, 0xc0310001, 0xc0310001), (0xc00, 0x1ffffff, 0x1ffffff),
            (0xd48, 0x140034, 0x140034), (0xe58, 0x14003c, 0x14003c), (0x1000, 0x101, 0x101),
        ];
        // SAFETY: maps two pages of device MMIO; unmapped on every path below.
        let virt = unsafe { kernel::bindings::ioremap_np(BASE as _, 0x2000) } as *mut u8;
        if virt.is_null() {
            dev_err!(pdev.as_ref(), "G15 fabric tunables: ioremap failed\n");
            return Err(ENOMEM);
        }
        // SAFETY: every offset is inside the two-page mapping.
        let reg = |off: usize| unsafe { virt.add(off) } as *mut u32;
        let mut ok = true;
        for (off, pre, _) in SEQ {
            // SAFETY: see `reg`.
            let v = unsafe { kernel::bindings::readl(reg(off) as *const _) };
            if v != pre {
                dev_err!(pdev.as_ref(), "G15 fabric tunable +{:#06x} = {:#010x}, expected {:#010x}; writing nothing\n", off, v, pre);
                ok = false;
            }
        }
        if ok && !write {
            dev_info!(pdev.as_ref(), "G15 fabric tunables: all 24 at native read values (read-only)\n");
        }
        if !write {
            // Read-only comparison with the native startup trace: the GFX
            // power-state register (native: 0xf002300 off -> 0x1f00200f before
            // the fabric sequence), the GFX perf and PLL perf window enables.
            for (name, pa) in [("gfx ps", 0x2_d070_01e0u64), ("gfx perf+0", 0x2_d072_0000), ("pll perf+0", 0x2_d006_d800)] {
                // SAFETY: maps one page of PMGR MMIO for one read; unmapped below.
                let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
                if v.is_null() {
                    dev_err!(pdev.as_ref(), "G15 startup state {}: ioremap failed\n", name);
                    continue;
                }
                // SAFETY: inside the mapped page.
                let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
                // SAFETY: `v` came from ioremap above.
                unsafe { kernel::bindings::iounmap(v as *mut _) };
                dev_info!(pdev.as_ref(), "G15 startup state {} ({:#x}) = {:#010x}\n", name, pa, x);
            }
            // PMP dashboard words macOS reads around its device-state update
            // (native: +0x1000 = 0x81c00 before it writes 0x81d00 through the
            // +0x10800 mirror). Read-only u64s; the write mirror is not read.
            // SAFETY: maps two pages of MCC MMIO for reads; unmapped below.
            let d = unsafe { kernel::bindings::ioremap_np(0x2_d03c_0000, 0x2000) } as *mut u8;
            if d.is_null() {
                dev_err!(pdev.as_ref(), "G15 PMP dashboard: ioremap failed\n");
            } else {
                for off in [0x1000usize, 0x1008, 0x10, 0x18, 0x1080, 0x1088] {
                    // SAFETY: inside the two-page mapping, 8-aligned.
                    let x = unsafe { kernel::bindings::readq(d.add(off) as *const _) };
                    dev_info!(pdev.as_ref(), "G15 PMP dashboard +{:#06x} = {:#018x}\n", off, x);
                }
                // SAFETY: `d` came from ioremap above.
                unsafe { kernel::bindings::iounmap(d as *mut _) };
            }
            // DCS dynamic power gate (read-only; native sets bit 12 at boot,
            // 0x70a0100 -> 0x70a1100 on all eight DCS, Codex MCC audit). The
            // DCS power states (ADT DCS0..7) must all read on first.
            let rd1 = |pa: u64| -> Option<u32> {
                // SAFETY: maps one page of device MMIO for one read; unmapped below.
                let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
                if v.is_null() {
                    return None;
                }
                // SAFETY: inside the mapped page.
                let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
                // SAFETY: `v` came from ioremap above.
                unsafe { kernel::bindings::iounmap(v as *mut _) };
                Some(x)
            };
            let mut dcs_on = true;
            for pa in [0x2_d070_0330u64, 0x2_d070_0338, 0x2_d070_0340, 0x2_d070_0348,
                       0x2_d070_0358, 0x2_d070_0360, 0x2_d070_0368, 0x2_d070_0370] {
                let ps = rd1(pa);
                dev_info!(pdev.as_ref(), "G15 DCS ps {:#x} = {:x?}\n", pa, ps);
                if !ps.is_some_and(|ps| (ps >> 4) & 0xf == 0xf) {
                    dcs_on = false;
                }
            }
            if dcs_on {
                for pa in [0x2_2040_0018u64, 0x2_2060_0018, 0x2_2080_0018, 0x2_20a0_0018,
                           0x2_2240_0018, 0x2_2260_0018, 0x2_2280_0018, 0x2_22a0_0018] {
                    match rd1(pa) {
                        Some(x) => dev_info!(pdev.as_ref(), "G15 DCS {:#x} = {:#010x}\n", pa, x),
                        None => dev_err!(pdev.as_ref(), "G15 DCS {:#x}: ioremap failed\n", pa),
                    }
                }
            } else {
                dev_info!(pdev.as_ref(), "G15 DCS: a DCS power state is not on; registers not read\n");
            }
            // PMP liveness (read-only): PMGR power states of PMP (0x2d0700450)
            // and PMS_SRAM (0x2d0700458) from the J613 ADT; the PMP ASC
            // CPU_CONTROL (0x2d0c00044) only if both domains are actually on,
            // since reading a power-gated block raises an SError.
            let rd32 = |pa: u64| -> Option<u32> {
                // SAFETY: maps one page of device MMIO for one read; unmapped below.
                let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
                if v.is_null() {
                    return None;
                }
                // SAFETY: inside the mapped page.
                let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
                // SAFETY: `v` came from ioremap above.
                unsafe { kernel::bindings::iounmap(v as *mut _) };
                Some(x)
            };
            let pmp_ps = rd32(0x2_d070_0450);
            let sram_ps = rd32(0x2_d070_0458);
            dev_info!(pdev.as_ref(), "G15 PMP liveness: pmp ps={:x?} pms_sram ps={:x?}\n", pmp_ps, sram_ps);
            let on = |ps: Option<u32>| ps.is_some_and(|ps| (ps >> 4) & 0xf == 0xf);
            if on(pmp_ps) && on(sram_ps) {
                dev_info!(pdev.as_ref(), "G15 PMP liveness: asc CPU_CONTROL={:x?}\n", rd32(0x2_d0c0_0044));
                // Bootargs qualification (read-only): PMP SRAM 0x2d0500000
                // (0x80000), offset at +0x22c and size at +0x230 as pmp.rs
                // reads them; the span must lie inside the SRAM; log each
                // 4CC record's key and size, and the first SRAM words.
                // SAFETY: maps the PMP SRAM for reads only; unmapped below.
                let sram = unsafe { kernel::bindings::ioremap_np(0x2_d050_0000, 0x80000) } as *mut u8;
                if !sram.is_null() {
                    // SAFETY: offsets inside the mapping.
                    let r = |o: usize| unsafe { kernel::bindings::readl(sram.add(o) as *const _) };
                    let (off, size) = (r(0x22c) as usize, r(0x230) as usize);
                    dev_info!(pdev.as_ref(), "G15 PMP sram head {:08x} {:08x} {:08x} {:08x}; bootargs off={:#x} size={:#x}\n",
                        r(0), r(4), r(8), r(12), off, size);
                    if off % 4 == 0 && size != 0 && size % 4 == 0 && size <= 0x1000
                        && off.checked_add(size).is_some_and(|e| e <= 0x80000)
                    {
                        let mut i = 0;
                        let mut complete = true;
                        let (mut bdid, mut dvid, mut dcap) = (false, false, false);
                        while i + 8 <= size {
                            let key = r(off + i);
                            let len = r(off + i + 4) as usize;
                            let k = key.to_le_bytes();
                            // Every read stays 4-aligned and inside the span.
                            if len % 4 != 0 || len > size - i - 8 {
                                dev_info!(pdev.as_ref(), "G15 PMP bootarg record at +{:#x} invalid (len={}); parse stopped\n", i, len);
                                complete = false;
                                break;
                            }
                            dev_info!(pdev.as_ref(), "G15 PMP bootarg {}{}{}{} size={}\n",
                                k[0] as char, k[1] as char, k[2] as char, k[3] as char, len);
                            match &k {
                                b"BDID" => bdid = true,
                                b"DVID" => dvid = true,
                                b"DCAP" => dcap = true,
                                _ => {}
                            }
                            i += 8 + len;
                        }
                        dev_info!(pdev.as_ref(), "G15 PMP bootargs complete={} BDID={} DVID={} DCAP={}\n",
                            (complete && i == size), bdid, dvid, dcap);
                    } else {
                        dev_info!(pdev.as_ref(), "G15 PMP bootargs span invalid; not parsed\n");
                    }
                    // SAFETY: `sram` came from ioremap above.
                    unsafe { kernel::bindings::iounmap(sram as *mut _) };
                }
            } else {
                dev_info!(pdev.as_ref(), "G15 PMP liveness: PMP or PMS_SRAM domain not on; CPU_CONTROL not read\n");
            }
        }
        if ok && write {
            // With `g15_pmp_report_diag_ms`, log and pause before each write
            // so a streamed kernel log localizes a reset.
            let pause = core::cmp::min(*crate::module_parameters::g15_pmp_report_diag_ms.value(), 1000);
            for (off, _, val) in SEQ {
                if pause != 0 {
                    dev_info!(pdev.as_ref(), "G15 fabric tunables: write +{:#06x} = {:#010x}\n", off, val);
                    // SAFETY: plain sleep.
                    unsafe { kernel::bindings::msleep(pause) };
                }
                // SAFETY: see `reg`.
                let _ = unsafe { kernel::bindings::readl(reg(off) as *const _) };
                // SAFETY: see `reg`.
                unsafe { kernel::bindings::writel(val, reg(off) as *mut _) };
            }
            dev_info!(pdev.as_ref(), "G15 fabric tunables: native 24-register sequence written\n");
        }
        // SAFETY: `virt` came from ioremap above.
        unsafe { kernel::bindings::iounmap(virt as *mut _) };
        if ok { Ok(()) } else { Err(EIO) }
    }

    /// G2 PMP qualification (`g15_pmp_sram_export`, read-only): a copy of
    /// the PMP SRAM (PA 0x2_d050_0000, 0x80000 bytes) taken with aligned
    /// 32-bit reads, only while the PMP and PMS_SRAM domains are on and the
    /// PMP ASC is not running. Served by debugfs `asahi/g15_pmp_sram` (0400)
    /// for offline firmware analysis on the host; never logged.
    pub(crate) fn g15_pmp_sram_snapshot(pdev: &platform::Device<Core<'_>>) -> Result<KVec<u8>> {
        let rd32 = |pa: u64| -> Result<u32> {
            // SAFETY: maps one page of device MMIO for one read; unmapped below.
            let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
            if v.is_null() {
                return Err(ENOMEM);
            }
            // SAFETY: inside the mapped page.
            let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
            // SAFETY: `v` came from ioremap above.
            unsafe { kernel::bindings::iounmap(v as *mut _) };
            Ok(x)
        };
        let on = |ps: u32| (ps >> 4) & 0xf == 0xf;
        if !on(rd32(0x2_d070_0450)?) || !on(rd32(0x2_d070_0458)?) {
            dev_err!(pdev.as_ref(), "G15 PMP SRAM export: PMP or PMS_SRAM not on; not read\n");
            return Err(EIO);
        }
        let ctl = rd32(0x2_d0c0_0044)?;
        if ctl != 0 {
            dev_err!(pdev.as_ref(), "G15 PMP SRAM export: PMP ASC CPU_CONTROL={:#x} (running); not read\n", ctl);
            return Err(EBUSY);
        }
        const SIZE: usize = 0x80000;
        let mut out = KVec::with_capacity(SIZE, GFP_KERNEL)?;
        // SAFETY: maps the PMP SRAM for reads only; unmapped below.
        let sram = unsafe { kernel::bindings::ioremap_np(0x2_d050_0000, SIZE) } as *mut u8;
        if sram.is_null() {
            return Err(ENOMEM);
        }
        for off in (0..SIZE).step_by(4) {
            // SAFETY: inside the mapping, 4-aligned.
            let w = unsafe { kernel::bindings::readl(sram.add(off) as *const _) };
            out.extend_from_slice(&w.to_le_bytes(), GFP_KERNEL)?;
        }
        // SAFETY: `sram` came from ioremap above.
        unsafe { kernel::bindings::iounmap(sram as *mut _) };
        dev_info!(pdev.as_ref(), "G15 PMP SRAM export: {} bytes ready in debugfs asahi/g15_pmp_sram\n", out.len());
        Ok(out)
    }

    /// G2 (`g15_pmp_sram_objects`, read-only): log the words of fixed PMP
    /// SRAM objects (Codex's AGX notification audit: callback objects,
    /// apertures, the row-8 instance and config) while the PMP runs, before
    /// any AGX vote. Requires PMP and PMS_SRAM actual F, the ASC CPU running
    /// and READY (dashboard +0x10 bit 0). Fixed offsets only; nothing read is
    /// dereferenced. With `gpu`, then read (never write) the GPU words the
    /// AGX callbacks write (0x2_90d14000 +0/+4, 0x2_90d14400 +0/+4/+0x20/
    /// +0x40/+0x60/+0x80), each after a logged marker and the
    /// `g15_pmp_report_diag_ms` pause, with the GFX power state actual F.
    pub(crate) fn g15_pmp_sram_objects(pdev: &platform::Device<Core<'_>>, gpu: bool) -> Result {
        const RANGES: [(usize, usize); 6] = [
            (0x70500, 0x70530),
            (0x6f9b0, 0x6f9f0),
            (0x73470, 0x73478),
            (0x73490, 0x734b0),
            (0x78550, 0x78558),
            (0x78620, 0x78628),
        ];
        let rd32 = |pa: u64| -> Result<u32> {
            // SAFETY: maps one page of device MMIO for one read; unmapped below.
            let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
            if v.is_null() {
                return Err(ENOMEM);
            }
            // SAFETY: inside the mapped page.
            let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
            // SAFETY: `v` came from ioremap above.
            unsafe { kernel::bindings::iounmap(v as *mut _) };
            Ok(x)
        };
        let on = |ps: u32| (ps >> 4) & 0xf == 0xf;
        let (pmp_ps, sram_ps) = (rd32(0x2_d070_0450)?, rd32(0x2_d070_0458)?);
        let ctl = rd32(0x2_d0c0_0044)?;
        // READY is a u64 at dashboard +0x10; read it 64-bit as g15_pmp does.
        // SAFETY: maps one dashboard page for one read; unmapped below.
        let dash = unsafe { kernel::bindings::ioremap_np(0x2_d03c_0000, 0x1000) } as *mut u8;
        if dash.is_null() {
            return Err(ENOMEM);
        }
        // SAFETY: +0x10 is inside the mapped page, 8-aligned.
        let ready = unsafe { kernel::bindings::readq(dash.add(0x10) as *const _) };
        // SAFETY: `dash` came from ioremap above.
        unsafe { kernel::bindings::iounmap(dash as *mut _) };
        dev_info!(pdev.as_ref(), "G15 PMP SRAM objects: pmp ps {:#x}, sram ps {:#x}, CPU_CONTROL {:#x}, READY {:#x}\n",
            pmp_ps, sram_ps, ctl, ready);
        if !on(pmp_ps) || !on(sram_ps) || ctl & (1 << 4) == 0 || ready & 1 == 0 {
            dev_err!(pdev.as_ref(), "G15 PMP SRAM objects: PMP not powered, running and READY; not read\n");
            return Err(EIO);
        }
        for (start, end) in RANGES {
            let mut off = start;
            while off < end {
                let n = core::cmp::min(4, (end - off) / 4);
                let mut w = [0u32; 4];
                for (i, x) in w.iter_mut().take(n).enumerate() {
                    *x = rd32(0x2_d050_0000 + (off + 4 * i) as u64)?;
                }
                match n {
                    4 => dev_info!(pdev.as_ref(), "G15 PMP SRAM +{:#07x}: {:08x} {:08x} {:08x} {:08x}\n", off, w[0], w[1], w[2], w[3]),
                    _ => dev_info!(pdev.as_ref(), "G15 PMP SRAM +{:#07x}: {:08x} {:08x}\n", off, w[0], w[1]),
                }
                off += 4 * n;
            }
        }
        if gpu {
            let pause = core::cmp::min(*crate::module_parameters::g15_pmp_report_diag_ms.value(), 1000);
            let gfx = rd32(0x2_d070_01e0)?;
            dev_info!(pdev.as_ref(), "G15 PMP AGX bank: gfx ps {:#x}\n", gfx);
            if !on(gfx) {
                dev_err!(pdev.as_ref(), "G15 PMP AGX bank: GFX not on; not read\n");
                return Err(EIO);
            }
            for pa in [0x2_90d1_4000u64, 0x2_90d1_4004, 0x2_90d1_4400, 0x2_90d1_4404,
                       0x2_90d1_4420, 0x2_90d1_4440, 0x2_90d1_4460, 0x2_90d1_4480] {
                dev_info!(pdev.as_ref(), "G15 PMP AGX bank: read {:#x}\n", pa);
                if pause != 0 {
                    // SAFETY: plain sleep.
                    unsafe { kernel::bindings::msleep(pause) };
                }
                let v = rd32(pa)?;
                dev_info!(pdev.as_ref(), "G15 PMP AGX bank: {:#x} = {:#010x}\n", pa, v);
            }
            dev_info!(pdev.as_ref(), "G15 PMP AGX bank: read complete\n");
        }
        Ok(())
    }

    /// G2 experiment (`g15_agx_report_slot0`, research/g15-g2-agx-report-plan.md):
    /// on an AGX vote the PMP's callback 88 programs eight slots of the GPU
    /// report bank at 0x2_90d14400 (selectors +0x60/+0x40, mode +0x20, enable
    /// +0x80) whose destination (+0/+4) the running PMP already set to its
    /// dashboard mirror 0x2_d03d0000. Do slot 0 only, with the PMP's values
    /// (+0x60 = 0xa, +0x40 = 0, +0x20 = 0), then enable it (+0x80 = 1), wait,
    /// read back and disable (+0x80 = 0). Preconditions: PMP running and
    /// READY, GFX actual F, bank destination as the PMP set it and slot 0 all
    /// zero. Every step is logged and paused (`g15_pmp_report_diag_ms`).
    pub(crate) fn g15_agx_report_slot0(pdev: &platform::Device<Core<'_>>) -> Result {
        const BANK: u64 = 0x2_90d1_4400;
        let dev = pdev.as_ref();
        let pause = || {
            let ms = core::cmp::min(*crate::module_parameters::g15_pmp_report_diag_ms.value(), 1000);
            if ms != 0 {
                // SAFETY: plain sleep.
                unsafe { kernel::bindings::msleep(ms) };
            }
        };
        let map = |pa: u64| -> Result<*mut u8> {
            // SAFETY: maps one page of device MMIO; unmapped by the caller.
            let v = unsafe { kernel::bindings::ioremap_np((pa & !0xfff) as _, 0x1000) } as *mut u8;
            if v.is_null() { Err(ENOMEM) } else { Ok(v) }
        };
        let rd = |pa: u64| -> Result<u32> {
            let v = map(pa)?;
            // SAFETY: inside the mapped page.
            let x = unsafe { kernel::bindings::readl(v.add((pa & 0xfff) as usize) as *const _) };
            // SAFETY: `v` came from ioremap.
            unsafe { kernel::bindings::iounmap(v as *mut _) };
            Ok(x)
        };
        let on = |ps: u32| (ps >> 4) & 0xf == 0xf;
        let (pmp_ps, ctl, gfx) = (rd(0x2_d070_0450)?, rd(0x2_d0c0_0044)?, rd(0x2_d070_01e0)?);
        let dash = map(0x2_d03c_0000)?;
        // SAFETY: +0x10 inside the mapped page, 8-aligned.
        let ready = unsafe { kernel::bindings::readq(dash.add(0x10) as *const _) };
        // SAFETY: `dash` came from ioremap.
        unsafe { kernel::bindings::iounmap(dash as *mut _) };
        let bank = map(BANK)?;
        let r = |off: usize| -> u32 {
            // SAFETY: `off` < 0x100, inside the mapped page.
            unsafe { kernel::bindings::readl(bank.add((BANK & 0xfff) as usize + off) as *const _) }
        };
        let w = |off: usize, val: u32| {
            dev_info!(dev, "G15 AGX report: write bank+{:#x} = {:#x}\n", off, val);
            pause();
            // SAFETY: `off` < 0x100, inside the mapped page.
            unsafe { kernel::bindings::writel(val, bank.add((BANK & 0xfff) as usize + off) as *mut _) };
            let back = r(off);
            dev_info!(dev, "G15 AGX report: bank+{:#x} now {:#x}\n", off, back);
            pause();
        };
        let before = [r(0x0), r(0x4), r(0x20), r(0x40), r(0x60), r(0x80)];
        dev_info!(dev, "G15 AGX report: pmp ps {:#x} CPU_CONTROL {:#x} READY {:#x} gfx ps {:#x}; bank +0 {:#x} +4 {:#x} +20 {:#x} +40 {:#x} +60 {:#x} +80 {:#x}\n",
            pmp_ps, ctl, ready, gfx, before[0], before[1], before[2], before[3], before[4], before[5]);
        pause();
        if !on(pmp_ps) || ctl & (1 << 4) == 0 || ready & 1 == 0 || !on(gfx)
            || before[0] != 0xd03d_0000 || before[1] != 0x2 || before[2..].iter().any(|&x| x != 0)
        {
            dev_err!(dev, "G15 AGX report: preconditions not met; no writes\n");
            // SAFETY: `bank` came from ioremap.
            unsafe { kernel::bindings::iounmap(bank as *mut _) };
            return Err(EIO);
        }
        w(0x60, 0xa);
        w(0x40, 0x0);
        w(0x20, 0x0);
        w(0x80, 0x1);
        dev_info!(dev, "G15 AGX report: slot 0 enabled; waiting 500 ms\n");
        // SAFETY: plain sleep.
        unsafe { kernel::bindings::msleep(500) };
        dev_info!(dev, "G15 AGX report: after wait bank +0 {:#x} +4 {:#x} +60 {:#x} +80 {:#x}\n", r(0x0), r(0x4), r(0x60), r(0x80));
        pause();
        w(0x80, 0x0);
        dev_info!(dev, "G15 AGX report: slot 0 disabled; done\n");
        // SAFETY: `bank` came from ioremap.
        unsafe { kernel::bindings::iounmap(bank as *mut _) };
        Ok(())
    }

    /// G2 step 3 (`g15_pmp_report_gfx`, research/g15-g2-pmp-bringup-plan.md):
    /// tell the running PMP the GPU is active, as macOS does right before the
    /// GFX ASC RUN: SOC-DEV-PS-REQ bit 8 (AGX). Requires the firmware-published
    /// READY (dashboard +0x10 bit 0). Read the request bitmap (+0x1000), write
    /// it back with bit 8 set through the update mirror (PA 0x2_d03d_0800),
    /// then wait (bounded) for the PMP's acknowledgement (+0x1080 bit 8).
    pub(crate) fn g15_pmp_report_gfx(pdev: &platform::Device<Core<'_>>, write: bool) -> Result {
        const AGX: u64 = 1 << 8;
        // SAFETY: maps two pages of the dashboard read side; unmapped below.
        let rd = unsafe { kernel::bindings::ioremap_np(0x2_d03c_0000, 0x2000) } as *mut u8;
        if rd.is_null() {
            return Err(ENOMEM);
        }
        // SAFETY: maps the update-mirror page; unmapped below.
        let wr = unsafe { kernel::bindings::ioremap_np(0x2_d03d_0000, 0x1000) } as *mut u8;
        if wr.is_null() {
            // SAFETY: `rd` came from ioremap above.
            unsafe { kernel::bindings::iounmap(rd as *mut _) };
            return Err(ENOMEM);
        }
        // SAFETY (all reads/writes below): offsets inside the mappings, 8-aligned.
        let readq = |o: usize| unsafe { kernel::bindings::readq(rd.add(o) as *const _) };
        // Diagnostic only (`g15_pmp_report_diag_ms`): after each marker, give
        // the line time to reach the host before the next step.
        let diag_ms = *crate::module_parameters::g15_pmp_report_diag_ms.value();
        let pause = || {
            if diag_ms != 0 {
                // SAFETY: plain sleep.
                unsafe { kernel::bindings::msleep(diag_ms.min(1000)) };
            }
        };
        dev_info!(pdev.as_ref(), "G15 PMP report: step ready-read\n");
        pause();
        // g15_pmp publishes READY ~250 ms after its own probe returns, which
        // can be after asahi probes: wait for it, at most 2 s.
        let mut ready = readq(0x10);
        for _ in 0..200 {
            if ready & 1 != 0 {
                break;
            }
            // SAFETY: plain sleep.
            unsafe { kernel::bindings::msleep(10) };
            ready = readq(0x10);
        }
        let result = if ready & 1 == 0 {
            dev_err!(pdev.as_ref(), "G15 PMP report: PMP not READY (+0x10 = {:#x}); not reported\n", ready);
            Err(EIO)
        } else {
            let req = readq(0x1000);
            let ack0 = readq(0x1080);
            dev_info!(pdev.as_ref(), "G15 PMP report: step pre-write req {:#x} ack {:#x}\n", req, ack0);
            pause();
            // Guard, immediately before the vote: the GFX domain must be
            // actually on (natively and in the clean control it is 0xF).
            // SAFETY: maps one PMGR page for one read; unmapped below.
            let gp = unsafe { kernel::bindings::ioremap_np(0x2_d070_0000, 0x1000) } as *mut u8;
            let gfx_ps = if gp.is_null() {
                None
            } else {
                // SAFETY: +0x1e0 inside the mapped page.
                let v = unsafe { kernel::bindings::readl(gp.add(0x1e0) as *const _) };
                // SAFETY: `gp` came from ioremap above.
                unsafe { kernel::bindings::iounmap(gp as *mut _) };
                Some(v)
            };
            if !gfx_ps.is_some_and(|ps| (ps >> 4) & 0xf == 0xf) {
                dev_err!(pdev.as_ref(), "G15 PMP report: GFX power state {:x?} not on; not written\n", gfx_ps);
                // SAFETY: both came from ioremap above.
                unsafe {
                    kernel::bindings::iounmap(wr as *mut _);
                    kernel::bindings::iounmap(rd as *mut _);
                }
                return Err(EIO);
            }
            if !write {
                // Read-only split (`g15_pmp_report_gfx=2`): every step but the vote.
                dev_info!(pdev.as_ref(), "G15 PMP report: dry run, gfx ps {:#x}, no write\n", gfx_ps.unwrap_or(0));
                pause();
                // SAFETY: both came from ioremap above.
                unsafe {
                    kernel::bindings::iounmap(wr as *mut _);
                    kernel::bindings::iounmap(rd as *mut _);
                }
                return Ok(());
            }
            dev_info!(pdev.as_ref(), "G15 PMP report: step write gfx ps {:#x} -> mirror {:#x}\n", gfx_ps.unwrap_or(0), req | AGX);
            // SAFETY: see above.
            unsafe { kernel::bindings::writeq(req | AGX, wr.add(0x800) as *mut _) };
            dev_info!(pdev.as_ref(), "G15 PMP report: step written, polling ack\n");
            pause();
            let mut ack = 0;
            for _ in 0..100 {
                ack = readq(0x1080);
                if ack & AGX != 0 {
                    break;
                }
                // SAFETY: plain sleep.
                unsafe { kernel::bindings::msleep(1) };
            }
            let state = if ack & AGX != 0 { "acknowledged" } else { "NOT acknowledged" };
            let now = readq(0x1000);
            dev_info!(pdev.as_ref(), "G15 PMP report: req {:#x} -> {:#x}, ack before {:#x} after {:#x} (AGX {})\n",
                req, now, ack0, ack, state);
            // Single writer here: the request must read back as req | AGX.
            if now != req | AGX {
                dev_err!(pdev.as_ref(), "G15 PMP report: request readback {:#x}, expected {:#x}\n", now, req | AGX);
                Err(EIO)
            } else if ack & AGX != 0 {
                Ok(())
            } else {
                Err(ETIMEDOUT)
            }
        };
        // SAFETY: both came from ioremap above.
        unsafe {
            kernel::bindings::iounmap(wr as *mut _);
            kernel::bindings::iounmap(rd as *mut _);
        }
        result
    }
}
