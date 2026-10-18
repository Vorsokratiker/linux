// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Launch inputs for the private J613 G15 experiment: the immutable DT launch
//! and per-submission user launches.

use kernel::{prelude::*, uapi};

pub(crate) const MAGIC: u32 = 0x4731_354c;
pub(crate) const HEADER_CELLS: usize = 12;
pub(crate) const MAX_CDM: usize = 0x100;
pub(crate) const MAX_ENTRY: usize = 0x100;
pub(crate) const MAX_BODY: usize = 0x200;
const MAX_RELOCS: usize = 7;
pub(crate) const MAX_CELLS: usize =
    HEADER_CELLS + (MAX_CDM + MAX_ENTRY + MAX_BODY) / 4 + MAX_RELOCS * 2;
const STOP: [u8; 4] = [0x0e, 0, 0, 0];

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum InvalidLaunch {
    Header,
    Length,
    Padding,
    Verdict,
    Relocation,
    Address,
    Buffer,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    kind: u32,
    offset: usize,
}

#[derive(Debug)]
pub(crate) struct LaunchInput {
    cdm: [u8; MAX_CDM],
    entry: [u8; MAX_ENTRY],
    body: [u8; MAX_BODY],
    end_offset: u64,
    shader_required: bool,
    expected_result: u32,
    relocs: [Fixup; MAX_RELOCS],
    reloc_count: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Addresses {
    pub(crate) result: u64,
    pub(crate) body: u64,
    pub(crate) entry: u64,
    pub(crate) args: u64,
    pub(crate) statics: u64,
    pub(crate) profile_helper: u64,
}

impl LaunchInput {
    pub(crate) fn parse(cells: &[u32]) -> Result<Self, InvalidLaunch> {
        use InvalidLaunch::*;
        if cells.len() < HEADER_CELLS || cells.len() > MAX_CELLS {
            return Err(Length);
        }
        if cells[0] != MAGIC
            || cells[1] != 1
            || cells[2] as usize != cells.len()
            || cells[10] != 0
            || cells[11] != 0
        {
            return Err(Header);
        }
        let (cdm_len, entry_len, body_len) =
            (cells[3] as usize, cells[4] as usize, cells[5] as usize);
        let reloc_count = cells[9] as usize;
        if !(4..=MAX_CDM).contains(&cdm_len)
            || cdm_len % 4 != 0
            || !(4..=MAX_ENTRY).contains(&entry_len)
            || entry_len % 2 != 0
            || !(4..=MAX_BODY).contains(&body_len)
            || body_len % 2 != 0
            || reloc_count > MAX_RELOCS
        {
            return Err(Length);
        }
        let expected_cells =
            HEADER_CELLS + cdm_len / 4 + (entry_len + 3) / 4 + (body_len + 3) / 4 + reloc_count * 2;
        if expected_cells != cells.len() {
            return Err(Length);
        }
        let end_offset = cells[6] as usize;
        if end_offset != if cdm_len == 4 { 4 } else { cdm_len - 4 } {
            return Err(Length);
        }
        let shader_required = match cells[7] {
            0 if cells[8] == u32::MAX => false,
            1 if cells[8] != u32::MAX => true,
            _ => return Err(Verdict),
        };
        let mut input = Self {
            cdm: [0; MAX_CDM],
            entry: [0; MAX_ENTRY],
            body: [0; MAX_BODY],
            end_offset: end_offset as u64,
            shader_required,
            expected_result: cells[8],
            relocs: [Fixup { kind: 0, offset: 0 }; MAX_RELOCS],
            reloc_count,
        };
        let mut pos = HEADER_CELLS;
        copy_words(cells, &mut pos, &mut input.cdm[..cdm_len])?;
        copy_words(cells, &mut pos, &mut input.entry[..entry_len])?;
        copy_words(cells, &mut pos, &mut input.body[..body_len])?;
        if input.cdm[cdm_len - 4..cdm_len] != 0x4000_0000u32.to_le_bytes() {
            return Err(Length);
        }
        if shader_required {
            if cdm_len == 4 || input.body[body_len - 4..body_len] != STOP {
                return Err(Verdict);
            }
        } else if input.body[..4] != STOP || input.body[4..body_len].iter().any(|&b| b != 0) {
            return Err(Verdict);
        }
        let mut seen = 0u32;
        for index in 0..reloc_count {
            let reloc = Fixup {
                kind: cells[pos],
                offset: cells[pos + 1] as usize,
            };
            pos += 2;
            let (section, width) = relocation_shape(reloc.kind).ok_or(Relocation)?;
            let bit = 1 << (reloc.kind - 1);
            if seen & bit != 0 {
                return Err(Relocation);
            }
            seen |= bit;
            let target = match section {
                0 => &input.body[..body_len],
                1 => &input.entry[..entry_len],
                _ => &input.cdm[..cdm_len],
            };
            let end = reloc.offset.checked_add(width).ok_or(Relocation)?;
            let bytes = target.get(reloc.offset..end).ok_or(Relocation)?;
            match reloc.kind {
                1 | 2 | 5 | 6 => {
                    let reg = if reloc.kind % 4 == 1 { 0 } else { 1 };
                    if bytes != imm_inst(reg, 0) {
                        return Err(Relocation);
                    }
                }
                7..=10 => {
                    let reg = match reloc.kind {
                        7 => 2,
                        8 => 3,
                        9 => 18,
                        _ => 19,
                    };
                    if reloc.offset % 2 != 0 || bytes != imm_inst(reg, 0) {
                        return Err(Relocation);
                    }
                }
                11 => {
                    if reloc.offset % 2 != 0 || bytes != call_inst(0) {
                        return Err(Relocation);
                    }
                }
                3 => {
                    if reloc.offset < 3
                        || target[reloc.offset - 3..reloc.offset] != [0x77, 1, 0x2a]
                        || bytes.iter().any(|&b| b != 0)
                    {
                        return Err(Relocation);
                    }
                }
                4 => {
                    if reloc.offset < 4
                        || reloc.offset % 4 != 0
                        || target[reloc.offset - 4..reloc.offset] != 0x0008_0000u32.to_le_bytes()
                        || bytes.iter().any(|&b| b != 0)
                    {
                        return Err(Relocation);
                    }
                }
                _ => return Err(Relocation),
            }
            for old in &input.relocs[..index] {
                let (old_section, old_width) = relocation_shape(old.kind).ok_or(Relocation)?;
                if old_section == section
                    && reloc.offset < old.offset + old_width
                    && old.offset < end
                {
                    return Err(Relocation);
                }
            }
            input.relocs[index] = reloc;
        }
        // Shaders use one complete address convention: body r0/r1, entry
        // r0/r1, or native args/statics loads plus the owned profile helper.
        let valid = if shader_required {
            seen == 0xf || seen == 0x3c || seen == 0x7cc
        } else if cdm_len == 4 {
            seen == 0x4
        } else {
            seen == 0xc
        };
        if !valid {
            return Err(Relocation);
        }
        Ok(input)
    }

    pub(crate) fn apply(
        &self,
        addresses: Addresses,
        cdm: &mut [u8],
        entry: &mut [u8],
        body: &mut [u8],
    ) -> Result<(), InvalidLaunch> {
        if cdm.len() != MAX_CDM || entry.len() != MAX_ENTRY || body.len() != MAX_BODY {
            return Err(InvalidLaunch::Buffer);
        }
        if [addresses.result, addresses.body, addresses.entry]
            .iter()
            .any(|&addr| addr == 0 || addr >= (1u64 << 42))
            || addresses.result & 3 != 0
            || addresses.body & 0x7f != 0
            || addresses.entry & 0x3f != 0
        {
            return Err(InvalidLaunch::Address);
        }
        let native = self.relocs[..self.reloc_count].iter().any(|reloc| reloc.kind == 11);
        if native
            && ([addresses.args, addresses.statics, addresses.profile_helper]
                .iter()
                .any(|&addr| addr == 0 || addr >= (1u64 << 42))
                || addresses.args & 7 != 0
                || addresses.statics & 7 != 0
                || addresses.profile_helper & 1 != 0)
        {
            return Err(InvalidLaunch::Address);
        }
        cdm.copy_from_slice(&self.cdm);
        entry.copy_from_slice(&self.entry);
        body.copy_from_slice(&self.body);
        for reloc in &self.relocs[..self.reloc_count] {
            let off = reloc.offset;
            match reloc.kind {
                1 => body[off..off + 8].copy_from_slice(&imm_inst(0, addresses.result as u32)),
                2 => body[off..off + 8]
                    .copy_from_slice(&imm_inst(1, (addresses.result >> 32) as u32)),
                5 => entry[off..off + 8].copy_from_slice(&imm_inst(0, addresses.result as u32)),
                6 => entry[off..off + 8]
                    .copy_from_slice(&imm_inst(1, (addresses.result >> 32) as u32)),
                7 => entry[off..off + 8].copy_from_slice(&imm_inst(2, addresses.args as u32)),
                8 => entry[off..off + 8]
                    .copy_from_slice(&imm_inst(3, (addresses.args >> 32) as u32)),
                9 => entry[off..off + 8].copy_from_slice(&imm_inst(18, addresses.statics as u32)),
                10 => entry[off..off + 8]
                    .copy_from_slice(&imm_inst(19, (addresses.statics >> 32) as u32)),
                11 => entry[off..off + 10].copy_from_slice(&call_inst(addresses.profile_helper)),
                3 => entry[off..off + 5].copy_from_slice(&(addresses.body >> 7).to_le_bytes()[..5]),
                4 => {
                    let packed =
                        ((addresses.entry & 0xffff_ffff) << 26) | ((addresses.entry >> 32) << 16);
                    cdm[off..off + 8].copy_from_slice(&packed.to_le_bytes());
                }
                _ => return Err(InvalidLaunch::Relocation),
            }
        }
        Ok(())
    }

    pub(crate) fn end_offset(&self) -> u64 {
        self.end_offset
    }
    pub(crate) fn shader_required(&self) -> bool {
        self.shader_required
    }
    pub(crate) fn expected_result(&self) -> u32 {
        self.expected_result
    }
}

fn relocation_shape(kind: u32) -> Option<(u8, usize)> {
    match kind {
        1 | 2 => Some((0, 8)),
        3 => Some((1, 5)),
        5..=10 => Some((1, 8)),
        11 => Some((1, 10)),
        4 => Some((2, 8)),
        _ => None,
    }
}

fn copy_words(cells: &[u32], pos: &mut usize, bytes: &mut [u8]) -> Result<(), InvalidLaunch> {
    for offset in (0..bytes.len()).step_by(4) {
        let word = cells[*pos].to_le_bytes();
        *pos += 1;
        let count = core::cmp::min(4, bytes.len() - offset);
        if word[count..].iter().any(|&byte| byte != 0) {
            return Err(InvalidLaunch::Padding);
        }
        bytes[offset..offset + count].copy_from_slice(&word[..count]);
    }
    Ok(())
}

fn imm_inst(reg: u8, value: u32) -> [u8; 8] {
    let v = value as u64;
    let swizzled = ((v & 0x7f) << 8)
        | (((v >> 7) & 0xf) << 33)
        | (((v >> 11) & 3) << 42)
        | (((v >> 13) & 0xfff) << 48)
        | (((v >> 25) & 0x7f) << 25);
    let destination = ((reg as u64 & 0xf) << 4)
        | (((reg as u64 >> 4) & 3) << 22)
        | (((reg as u64 >> 6) & 1) << 60);
    (0x0002_800cu64 | destination | swizzled).to_le_bytes()
}

fn call_inst(address: u64) -> [u8; 10] {
    let encoded = 0x0154_008fu128 | ((address as u128 >> 1) << 25);
    let mut bytes = [0; 10];
    bytes.copy_from_slice(&encoded.to_le_bytes()[..10]);
    bytes
}

/// A G15 compute launch supplied by userspace for one submission (R47).
///
/// Unlike the DT launch above, the program is relocated against any of the
/// per-job driver allocations plus a per-queue output buffer, the statics and
/// parameter bytes are copied into driver objects, and the binding table may
/// hold several buffer addresses.
pub(crate) struct UserLaunch {
    raw: KBox<uapi::drm_asahi_g15_launch>,
}

/// Driver addresses a user launch may refer to.
#[derive(Clone, Copy)]
pub(crate) struct UserAddresses {
    pub(crate) output: u64,
    pub(crate) params: u64,
    pub(crate) bindings: u64,
    pub(crate) statics: u64,
    pub(crate) body: u64,
    pub(crate) entry: u64,
    pub(crate) profile_helper: u64,
}

impl UserAddresses {
    fn base(&self, base: u8) -> Option<u64> {
        Some(match base as u32 {
            uapi::DRM_ASAHI_G15_BASE_OUTPUT => self.output,
            uapi::DRM_ASAHI_G15_BASE_PARAMS => self.params,
            uapi::DRM_ASAHI_G15_BASE_BINDINGS => self.bindings,
            uapi::DRM_ASAHI_G15_BASE_STATICS => self.statics,
            uapi::DRM_ASAHI_G15_BASE_BODY => self.body,
            uapi::DRM_ASAHI_G15_BASE_ENTRY => self.entry,
            uapi::DRM_ASAHI_G15_BASE_PROFILE_HELPER => self.profile_helper,
            _ => return None,
        })
    }
}

impl UserLaunch {
    /// Copy and validate a launch from userspace.
    pub(crate) fn read(pointer: u64) -> Result<Self> {
        use kernel::uaccess::{UserPtr, UserSlice};
        let size = core::mem::size_of::<uapi::drm_asahi_g15_launch>();
        let mut boxed = KBox::<uapi::drm_asahi_g15_launch>::new_uninit(GFP_KERNEL)?;
        // SAFETY: the box holds `size` writable bytes; every bit pattern is a
        // valid value of this plain-integer UAPI struct.
        let bytes =
            unsafe { core::slice::from_raw_parts_mut(boxed.as_mut_ptr() as *mut u8, size) };
        UserSlice::new(UserPtr::from_addr(pointer as _), size)
            .reader()
            .read_slice(bytes)?;
        // SAFETY: fully initialized by read_slice above.
        let launch = Self { raw: unsafe { boxed.assume_init() } };
        launch.validate()?;
        Ok(launch)
    }

    fn validate(&self) -> Result {
        let r = &*self.raw;
        let ok = r.version == uapi::DRM_ASAHI_G15_LAUNCH_VERSION
            && (8..=MAX_CDM as u32).contains(&r.cdm_len)
            && r.cdm_len % 4 == 0
            && (4..=uapi::DRM_ASAHI_G15_MAX_ENTRY).contains(&r.entry_len)
            && (4..=uapi::DRM_ASAHI_G15_MAX_BODY).contains(&r.body_len)
            && r.statics_len <= uapi::DRM_ASAHI_G15_MAX_STATICS
            && r.params_len <= uapi::DRM_ASAHI_G15_MAX_PARAMS
            && r.reloc_count <= uapi::DRM_ASAHI_G15_MAX_RELOCS
            && r.binding_count <= uapi::DRM_ASAHI_G15_MAX_BINDINGS
            && (4..=uapi::DRM_ASAHI_G15_MAX_OUTPUT).contains(&r.output_size)
            && r.output_size % 4 == 0
            && r.cdm[r.cdm_len as usize - 4..r.cdm_len as usize] == 0x4000_0000u32.to_le_bytes()
            && r.body[r.body_len as usize - 4..r.body_len as usize] == STOP;
        if !ok {
            return Err(EINVAL);
        }
        for reloc in &r.relocs[..r.reloc_count as usize] {
            let width = match reloc.kind as u32 {
                uapi::DRM_ASAHI_G15_RELOC_MOVIMM_LO | uapi::DRM_ASAHI_G15_RELOC_MOVIMM_HI => 8,
                uapi::DRM_ASAHI_G15_RELOC_SHADER => 5,
                uapi::DRM_ASAHI_G15_RELOC_CDM_ENTRY => 8,
                uapi::DRM_ASAHI_G15_RELOC_CALL => 10,
                uapi::DRM_ASAHI_G15_RELOC_PREAMBLE => 11,
                _ => return Err(EINVAL),
            };
            let len = match reloc.section as u32 {
                uapi::DRM_ASAHI_G15_SECTION_CDM => r.cdm_len,
                uapi::DRM_ASAHI_G15_SECTION_ENTRY => r.entry_len,
                uapi::DRM_ASAHI_G15_SECTION_BODY => r.body_len,
                _ => return Err(EINVAL),
            } as usize;
            if reloc.offset as usize + width > len || reloc.base > 6 || reloc.reg > 127 {
                return Err(EINVAL);
            }
        }
        if r.bindings[..r.binding_count as usize].iter().any(|&b| b > 6) {
            return Err(EINVAL);
        }
        Ok(())
    }

    pub(crate) fn cdm_len(&self) -> usize {
        self.raw.cdm_len as usize
    }
    pub(crate) fn output_size(&self) -> usize {
        self.raw.output_size as usize
    }
    pub(crate) fn canary(&self) -> u32 {
        self.raw.canary
    }

    /// Copy the program into the driver buffers and apply relocations and
    /// bindings. `cdm`, `entry` and `body` are the full driver allocations.
    pub(crate) fn apply(
        &self,
        a: &UserAddresses,
        cdm: &mut [u8],
        entry: &mut [u8],
        body: &mut [u8],
        statics: &mut [u8],
        params: &mut [u8],
        bindings: &mut [u8],
    ) -> Result {
        let r = &*self.raw;
        let (cl, el, bl) = (r.cdm_len as usize, r.entry_len as usize, r.body_len as usize);
        let (sl, pl, nb) = (r.statics_len as usize, r.params_len as usize, r.binding_count as usize);
        if cdm.len() < cl || entry.len() < el || body.len() < bl || statics.len() < sl
            || params.len() < pl || bindings.len() < nb * 8
        {
            return Err(EINVAL);
        }
        if a.body & 0x7f != 0 || a.entry & 0x3f != 0 || a.output & 3 != 0 {
            return Err(EINVAL);
        }
        cdm.fill(0);
        entry.fill(0);
        body.fill(0);
        cdm[..cl].copy_from_slice(&r.cdm[..cl]);
        entry[..el].copy_from_slice(&r.entry[..el]);
        body[..bl].copy_from_slice(&r.body[..bl]);
        statics[..sl].copy_from_slice(&r.statics[..sl]);
        params[..pl].copy_from_slice(&r.params[..pl]);
        for (i, &base) in r.bindings[..nb].iter().enumerate() {
            let value = a.base(base).ok_or(EINVAL)?;
            bindings[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        for reloc in &r.relocs[..r.reloc_count as usize] {
            let value = (a.base(reloc.base).ok_or(EINVAL)? as i64).wrapping_add(reloc.addend) as u64;
            let section: &mut [u8] = match reloc.section as u32 {
                uapi::DRM_ASAHI_G15_SECTION_CDM => &mut cdm[..cl],
                uapi::DRM_ASAHI_G15_SECTION_ENTRY => &mut entry[..el],
                _ => &mut body[..bl],
            };
            let off = reloc.offset as usize;
            match reloc.kind as u32 {
                uapi::DRM_ASAHI_G15_RELOC_MOVIMM_LO => {
                    section[off..off + 8].copy_from_slice(&imm_inst(reloc.reg, value as u32))
                }
                uapi::DRM_ASAHI_G15_RELOC_MOVIMM_HI => {
                    section[off..off + 8].copy_from_slice(&imm_inst(reloc.reg, (value >> 32) as u32))
                }
                uapi::DRM_ASAHI_G15_RELOC_SHADER => {
                    if value & 0x7f != 0 {
                        return Err(EINVAL);
                    }
                    section[off..off + 5].copy_from_slice(&(value >> 7).to_le_bytes()[..5])
                }
                uapi::DRM_ASAHI_G15_RELOC_CDM_ENTRY => {
                    let mut q = u64::from_le_bytes(section[off..off + 8].try_into().map_err(|_| EINVAL)?);
                    q = (q & 0xffff) | ((value & 0xffff_ffff) << 26) | ((value >> 32) << 16);
                    section[off..off + 8].copy_from_slice(&q.to_le_bytes())
                }
                uapi::DRM_ASAHI_G15_RELOC_CALL => {
                    section[off..off + 10].copy_from_slice(&call_inst(value))
                }
                uapi::DRM_ASAHI_G15_RELOC_PREAMBLE => {
                    if value & 0x3f != 0 || value >> 48 != 0 {
                        return Err(EINVAL);
                    }
                    let mut field = [0u8; 8];
                    field[..6].copy_from_slice(&section[off + 5..off + 11]);
                    let old = u64::from_le_bytes(field);
                    let new = (old & 0x3f) | value;
                    section[off + 5..off + 11].copy_from_slice(&new.to_le_bytes()[..6]);
                }
                _ => return Err(EINVAL),
            }
        }
        Ok(())
    }
}
