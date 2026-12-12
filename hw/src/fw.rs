//! Pure `#![no_std]`, `#![forbid(unsafe_code)]` GA102 (`570.144`) firmware,
//! VBIOS PROM, FWSEC V3, Booter HS, and RISC-V bootloader parsers/patchers.
//!
//! Every parser validates all offsets and lengths against the caller's slice
//! with checked arithmetic and fails closed on any out-of-bounds or malformed
//! header. Compiles directly into `vgpu_rs.ko` and runs identically in host
//! unit tests.

use crate::ga102::{
    FWSEC_APP_ID_DEBUG, FWSEC_APP_ID_PROD, FWSEC_DESC_V3, FWSEC_FRTS_MEDIA_FB, FWSEC_FRTS_SIZE_4K,
    PROM_MAX_BYTES, REG_PROM_BASE,
};
use crate::traits::{HwError, Mmio};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// NVIDIA `nvfw_bin_hdr` magic (`0x0000_10de`).
pub const HSFW_NVFW_MAGIC: u32 = 0x10de;

/// Sentinel indicating DMEM has no virtual-address tag (`HSFW_FLCN_DMEM_VA_INVALID`).
pub const HSFW_FLCN_DMEM_VA_INVALID: u32 = 0xffff_ffff;

/// GA10x Falcon BROM RSA3K PKC signature size in bytes (`384`).
pub const HSFW_RSA3K_SIG_SIZE: u32 = 384;

/// Minimum byte size of `FALCON_UCODE_DESC_V3` (`44`).
pub const HSFW_FWSEC_DESC_V3_SIZE: u32 = 44;

/// Expected `.fwsignature_ga10x` section size (`4096` bytes).
pub const GSP_SIGNATURE_SIZE: usize = 0x1000;

/// FWSEC LIC application ID (`0x05`) accepted alongside prod/debug app IDs.
const FWSEC_APP_ID_LIC: u32 = 0x05;

/// FWSEC DMEM-mapper interface ID (`4`).
pub(crate) const FWSEC_IFACE_ID_DMEMMAPPER: u32 = 4;

/// `readVbiosDesc` flags (`2`) for FWSEC FRTS and SB commands.
const FWSEC_READ_VBIOS_FLAGS: u32 = 2;

/// PCI ROM signatures.
const ROM_SIG_STD: u32 = 0xaa55;
const ROM_SIG_NV: u32 = 0x4e56;
const ROM_SIG_NV2: u32 = 0xbb77;

/// PCI Data Structure (`PCIR` / `NPDS` / `RGIS`) signatures.
const PCIR_SIG: u32 = 0x5249_4350;
const PCIR_SIG_NV: u32 = 0x5344_504e;
const PCIR_SIG_NV2: u32 = 0x5349_4752;
const PCIR_LAST_IMAGE: u32 = 1 << 7;
const ROM_BLOCK_SIZE: u32 = 512;

/// NVIDIA PCI Data Extension (`NPDE`).
const NPDE_SIG: u32 = 0x4544_504e;
const NPDE_REV_10: u32 = 0x0100;
const NPDE_REV_11: u32 = 0x0101;
const NPDE_CODE_TYPE_VBIOS_BASE: u32 = 0x00;
const NPDE_CODE_TYPE_VBIOS_EXT: u32 = 0xe0;

/// IFR (`NVGI`) and ROM directory (`RFRD`) constants.
const IFR_SIGNATURE: u32 = 0x4947_564e;
const ROM_DIR_IDENTIFIER: u32 = 0x4452_4652;
const ROM_DIR_SKIP: u32 = 4096;

/// BIOS Information Table (`BIT`) constants.
const BIT_ID: u32 = 0xb8ff;
const BIT_SIGNATURE: u32 = 0x0054_4942;
pub(crate) const BIT_TOKEN_FALCON_DATA: u32 = 0x70;

/// ELF64 RISC-V header constants.
const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LSB: u8 = 1;
const ELF_MACHINE_RISCV: u16 = 0xf3;

// ---------------------------------------------------------------------------
// Checked little-endian slice helpers
// ---------------------------------------------------------------------------

fn rd_u8(buf: &[u8], off: usize) -> Option<u8> {
    buf.get(off).copied()
}

fn rd_u16(buf: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let arr: [u8; 2] = buf.get(off..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn rd_u32(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = buf.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn rd_u64(buf: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let arr: [u8; 8] = buf.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn wr_u32(buf: &mut [u8], off: usize, val: u32) -> Result<(), HwError> {
    let end = off.checked_add(4).ok_or(HwError::BufferTooSmall)?;
    let dst = buf.get_mut(off..end).ok_or(HwError::BufferTooSmall)?;
    dst.copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn in_range_u64(len: usize, off: u64, size: u64) -> bool {
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    off <= len_u64 && size <= len_u64.saturating_sub(off)
}

fn in_range_u32(len: usize, off: u32, size: u32) -> bool {
    in_range_u64(len, u64::from(off), u64::from(size))
}

fn u32_to_usize(v: u32) -> Result<usize, HwError> {
    usize::try_from(v).map_err(|_| HwError::InvalidParam)
}

fn u64_to_usize(v: u64) -> Result<usize, HwError> {
    usize::try_from(v).map_err(|_| HwError::InvalidParam)
}

// ---------------------------------------------------------------------------
// Shared BROM load parameters (`KernelGspFlcnUcodeBootFromHs`)
// ---------------------------------------------------------------------------

/// Boot-from-HS Falcon BROM load parameters (`KernelGspFlcnUcodeBootFromHs`).
///
/// All offsets are relative to the start of the staged DMA buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BromParams {
    /// Byte offset of HS code inside the staged image.
    pub code_off: u32,
    /// Size in bytes of the secure IMEM transfer.
    pub imem_size: u32,
    /// Falcon physical IMEM destination offset.
    pub imem_pa: u32,
    /// Falcon virtual IMEM base (also written to `FALCON_BOOTVEC`).
    pub imem_va: u32,
    /// Byte offset of DMEM data inside the staged image.
    pub data_off: u32,
    /// Size in bytes of the non-secure DMEM transfer.
    pub dmem_size: u32,
    /// Falcon physical DMEM destination offset.
    pub dmem_pa: u32,
    /// Falcon virtual DMEM tag, or [`HSFW_FLCN_DMEM_VA_INVALID`] if unused.
    pub dmem_va: u32,
    /// DMEM offset of the RSA3K signature (`BROM_PARAADDR(0)`).
    pub sig_dmem_addr: u32,
    /// Ucode ID (`BROM_CURR_UCODE_ID`).
    pub ucode_id: u32,
    /// Engine ID mask (`BROM_ENGIDMASK`).
    pub engine_id_mask: u32,
}

// ---------------------------------------------------------------------------
// 1. GSP ELF64 section extractor (`.fwimage` and `.fwsignature_ga10x`)
// ---------------------------------------------------------------------------

/// Located `.fwimage` and `.fwsignature_ga10x` sections inside `gsp-570.144.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GspElfSections {
    /// Byte offset of `.fwimage` in the ELF file.
    pub fwimage_off: u64,
    /// Byte length of `.fwimage`.
    pub fwimage_size: u64,
    /// Byte offset of `.fwsignature_ga10x` in the ELF file.
    pub sig_off: u64,
    /// Byte length of `.fwsignature_ga10x` (`0x1000`).
    pub sig_size: u64,
}

/// Parses an ELF64 RISC-V `gsp-570.144.bin` image and locates `.fwimage` and
/// `.fwsignature_ga10x`.
pub fn parse_elf_gsp_sections(elf: &[u8]) -> Result<GspElfSections, HwError> {
    parse_elf_gsp_sections_for_sig(elf, b".fwsignature_ga10x")
}

/// Parses an ELF64 RISC-V `gsp-570.144.bin` image and locates `.fwimage` and
/// the architecture-specific signature section (`sig_section_name`, e.g.
/// `b".fwsignature_ga10x"` or `b".fwsignature_gb20x"`).
pub fn parse_elf_gsp_sections_for_sig(
    elf: &[u8],
    sig_section_name: &[u8],
) -> Result<GspElfSections, HwError> {
    if elf.len() < 64 {
        return Err(HwError::BadProtocol);
    }
    if elf.get(0..4) != Some(&ELF_MAGIC)
        || rd_u8(elf, 4) != Some(ELF_CLASS_64)
        || rd_u8(elf, 5) != Some(ELF_DATA_LSB)
        || rd_u16(elf, 18) != Some(ELF_MACHINE_RISCV)
    {
        return Err(HwError::BadProtocol);
    }

    let shoff = rd_u64(elf, 40).ok_or(HwError::BadProtocol)?;
    let shentsize = rd_u16(elf, 58).ok_or(HwError::BadProtocol)?;
    let shnum = rd_u16(elf, 60).ok_or(HwError::BadProtocol)?;
    let shstrndx = rd_u16(elf, 62).ok_or(HwError::BadProtocol)?;

    if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
        return Err(HwError::BadProtocol);
    }

    let sh_total = u64::from(shnum)
        .checked_mul(u64::from(shentsize))
        .ok_or(HwError::BadProtocol)?;
    if !in_range_u64(elf.len(), shoff, sh_total) {
        return Err(HwError::BadProtocol);
    }

    let strtab_hdr = shoff
        .checked_add(u64::from(shstrndx).checked_mul(u64::from(shentsize)).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let strtab_hdr_u = u64_to_usize(strtab_hdr)?;
    let strtab_off = rd_u64(elf, strtab_hdr_u.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let strtab_size = rd_u64(elf, strtab_hdr_u.checked_add(32).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    if !in_range_u64(elf.len(), strtab_off, strtab_size) {
        return Err(HwError::BadProtocol);
    }
    let strtab_start = u64_to_usize(strtab_off)?;
    let strtab_end = strtab_start
        .checked_add(u64_to_usize(strtab_size)?)
        .ok_or(HwError::BadProtocol)?;
    let strtab = elf.get(strtab_start..strtab_end).ok_or(HwError::BadProtocol)?;

    let mut fwimage: Option<(u64, u64)> = None;
    let mut sig: Option<(u64, u64)> = None;

    for i in 0..shnum {
        let hdr_off = shoff
            .checked_add(u64::from(i).checked_mul(u64::from(shentsize)).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        let h = u64_to_usize(hdr_off)?;
        let name_off = u32_to_usize(rd_u32(elf, h).ok_or(HwError::BadProtocol)?)?;
        let sec_off = rd_u64(elf, h.checked_add(24).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        let sec_size = rd_u64(elf, h.checked_add(32).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        if !in_range_u64(elf.len(), sec_off, sec_size) {
            continue;
        }
        let Some(name) = cstr_at(strtab, name_off) else {
            continue;
        };
        if name == b".fwimage" {
            fwimage = Some((sec_off, sec_size));
        } else if name == sig_section_name {
            sig = Some((sec_off, sec_size));
        }
    }

    let (fwimage_off, fwimage_size) = fwimage.ok_or(HwError::BadProtocol)?;
    let (sig_off, sig_size) = sig.ok_or(HwError::BadProtocol)?;
    if fwimage_size == 0 || sig_size != u64::try_from(GSP_SIGNATURE_SIZE).unwrap_or(0) {
        return Err(HwError::BadProtocol);
    }

    Ok(GspElfSections {
        fwimage_off,
        fwimage_size,
        sig_off,
        sig_size,
    })
}

fn cstr_at(table: &[u8], off: usize) -> Option<&[u8]> {
    let tail = table.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    tail.get(..nul)
}

// ---------------------------------------------------------------------------
// 2. `nvfw` HS container (`booter_load-570.144.bin` / `booter_unload-570.144.bin`)
// ---------------------------------------------------------------------------

/// Parsed `nvfw` heavy-secure Falcon container (`booter_load` / `booter_unload`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvfwBooter {
    /// Offset of the ucode image inside the firmware blob.
    pub data_off: u32,
    /// Size of the ucode image inside the firmware blob.
    pub data_size: u32,
    /// OS code offset within image.
    pub os_code_off: u32,
    /// OS code size.
    pub os_code_size: u32,
    /// OS data (DMEM) offset within image.
    pub os_data_off: u32,
    /// OS data (DMEM) size.
    pub os_data_size: u32,
    /// App 0 (HS code) offset within image.
    pub app_code_off: u32,
    /// App 0 (HS code) size.
    pub app_code_size: u32,
    /// Offset of production RSA3K signatures inside the firmware blob.
    pub sig_off: u32,
    /// Total bytes of the signature array.
    pub sig_total: u32,
    /// Number of signatures in the array.
    pub num_sigs: u32,
    /// Bytes per signature (`sig_total / num_sigs`, 384 on GA10x).
    pub sig_size: u32,
    /// Offset inside the image where the selected signature is patched.
    pub patch_loc: u32,
    /// Metadata fuse version.
    pub fuse_ver: u32,
    /// BROM engine ID mask.
    pub engine_id_mask: u32,
    /// BROM ucode ID.
    pub ucode_id: u32,
}

impl NvfwBooter {
    /// Returns the 256-byte-aligned staging buffer length needed for this image.
    #[must_use]
    pub const fn aligned_image_size(&self) -> Option<u32> {
        let Some(sum) = self.data_size.checked_add(255) else {
            return None;
        };
        Some(sum & !255u32)
    }

    /// Computes the GA10x BROM load parameters for this booter image.
    #[must_use]
    pub const fn brom_params(&self) -> BromParams {
        BromParams {
            code_off: self.app_code_off,
            imem_size: self.app_code_size,
            imem_pa: 0,
            imem_va: self.app_code_off,
            data_off: self.os_data_off,
            dmem_size: self.os_data_size,
            dmem_pa: 0,
            dmem_va: HSFW_FLCN_DMEM_VA_INVALID,
            sig_dmem_addr: self.patch_loc.wrapping_sub(self.os_data_off),
            ucode_id: self.ucode_id,
            engine_id_mask: self.engine_id_mask,
        }
    }
}

/// Parses an `nvfw` HS container (`booter_load` or `booter_unload`).
#[allow(clippy::too_many_lines)]
pub fn parse_nvfw_booter(blob: &[u8]) -> Result<NvfwBooter, HwError> {
    if blob.len() < 24 || rd_u32(blob, 0) != Some(HSFW_NVFW_MAGIC) {
        return Err(HwError::BadProtocol);
    }
    let hoff = rd_u32(blob, 12).ok_or(HwError::BadProtocol)?;
    let doff = rd_u32(blob, 16).ok_or(HwError::BadProtocol)?;
    let dsz = rd_u32(blob, 20).ok_or(HwError::BadProtocol)?;
    if dsz == 0 || !in_range_u32(blob.len(), doff, dsz) || !in_range_u32(blob.len(), hoff, 36) {
        return Err(HwError::BadProtocol);
    }

    let h = u32_to_usize(hoff)?;
    let sig_off = rd_u32(blob, h).ok_or(HwError::BadProtocol)?;
    let sig_total = rd_u32(blob, h.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let patch_loc_off = rd_u32(blob, h.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let patch_sig_off = rd_u32(blob, h.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let meta_off = rd_u32(blob, h.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let meta_size = rd_u32(blob, h.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let num_sig_off = rd_u32(blob, h.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let load_off = rd_u32(blob, h.checked_add(28).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let load_size = rd_u32(blob, h.checked_add(32).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    if sig_total == 0
        || !in_range_u32(blob.len(), sig_off, sig_total)
        || !in_range_u32(blob.len(), patch_loc_off, 4)
        || !in_range_u32(blob.len(), patch_sig_off, 4)
        || !in_range_u32(blob.len(), num_sig_off, 4)
        || meta_size < 12
        || !in_range_u32(blob.len(), meta_off, meta_size)
        || load_size < 28
        || !in_range_u32(blob.len(), load_off, load_size)
    {
        return Err(HwError::BadProtocol);
    }

    if rd_u32(blob, u32_to_usize(patch_sig_off)?) != Some(0) {
        return Err(HwError::BadProtocol);
    }

    let num_sigs = rd_u32(blob, u32_to_usize(num_sig_off)?).ok_or(HwError::BadProtocol)?;
    let patch_loc = rd_u32(blob, u32_to_usize(patch_loc_off)?).ok_or(HwError::BadProtocol)?;
    if num_sigs == 0 || sig_total.checked_rem(num_sigs) != Some(0) {
        return Err(HwError::BadProtocol);
    }
    let sig_size = sig_total.checked_div(num_sigs).ok_or(HwError::BadProtocol)?;

    let m = u32_to_usize(meta_off)?;
    let fuse_ver = rd_u32(blob, m).ok_or(HwError::BadProtocol)?;
    let engine_id_mask = rd_u32(blob, m.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let ucode_id = rd_u32(blob, m.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let l = u32_to_usize(load_off)?;
    let os_code_off = rd_u32(blob, l).ok_or(HwError::BadProtocol)?;
    let os_code_size = rd_u32(blob, l.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let os_data_off = rd_u32(blob, l.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let os_data_size = rd_u32(blob, l.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let num_apps = rd_u32(blob, l.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    if num_apps != 1 {
        return Err(HwError::BadProtocol);
    }
    let app_code_off = rd_u32(blob, l.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let app_code_size = rd_u32(blob, l.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let dsz_u = u32_to_usize(dsz)?;
    if !in_range_u32(dsz_u, os_code_off, os_code_size)
        || !in_range_u32(dsz_u, os_data_off, os_data_size)
        || !in_range_u32(dsz_u, app_code_off, app_code_size)
        || !in_range_u32(dsz_u, patch_loc, sig_size)
    {
        return Err(HwError::BadProtocol);
    }
    let sig_in_data = patch_loc.checked_sub(os_data_off).ok_or(HwError::BadProtocol)?;
    if sig_in_data.checked_add(sig_size).ok_or(HwError::BadProtocol)? > os_data_size {
        return Err(HwError::BadProtocol);
    }

    Ok(NvfwBooter {
        data_off: doff,
        data_size: dsz,
        os_code_off,
        os_code_size,
        os_data_off,
        os_data_size,
        app_code_off,
        app_code_size,
        sig_off,
        sig_total,
        num_sigs,
        sig_size,
        patch_loc,
        fuse_ver,
        engine_id_mask,
        ucode_id,
    })
}

/// Computes the booter signature index for a hardware `fuse_ver`
/// (`s_patchBooterUcodeSignature`: `0` when `num_sigs == 1`, else `num_sigs - 1 - fuse_ver`).
pub fn booter_sig_index(num_sigs: u32, fuse_ver: u32) -> Result<u32, HwError> {
    if num_sigs == 0 {
        return Err(HwError::InvalidParam);
    }
    if num_sigs == 1 {
        return Ok(0);
    }
    let max_idx = num_sigs.checked_sub(1).ok_or(HwError::InvalidParam)?;
    max_idx.checked_sub(fuse_ver).ok_or(HwError::UnsupportedHardware)
}

/// Copies the booter ucode image from `blob` into `dst` (zero-padded to
/// `dst.len()`) and patches in the RSA3K signature selected for `fuse_ver`.
///
/// Returns `(BromParams, sig_index)`.
pub fn build_nvfw_booter_image(
    blob: &[u8],
    booter: &NvfwBooter,
    fuse_ver: u32,
    dst: &mut [u8],
) -> Result<(BromParams, u32), HwError> {
    let data_off = u32_to_usize(booter.data_off)?;
    let data_size = u32_to_usize(booter.data_size)?;
    if dst.len() < data_size {
        return Err(HwError::BufferTooSmall);
    }
    let src_end = data_off.checked_add(data_size).ok_or(HwError::BadProtocol)?;
    let img_src = blob.get(data_off..src_end).ok_or(HwError::BadProtocol)?;

    let sig_index = booter_sig_index(booter.num_sigs, fuse_ver)?;
    let sig_delta = u64::from(sig_index)
        .checked_mul(u64::from(booter.sig_size))
        .ok_or(HwError::BadProtocol)?;
    let sig_start_u64 = u64::from(booter.sig_off)
        .checked_add(sig_delta)
        .ok_or(HwError::BadProtocol)?;
    let sig_start = u64_to_usize(sig_start_u64)?;
    let sig_size = u32_to_usize(booter.sig_size)?;
    let sig_end = sig_start.checked_add(sig_size).ok_or(HwError::BadProtocol)?;
    let sig_src = blob.get(sig_start..sig_end).ok_or(HwError::BadProtocol)?;

    let patch_start = u32_to_usize(booter.patch_loc)?;
    let patch_end = patch_start.checked_add(sig_size).ok_or(HwError::BadProtocol)?;

    dst.fill(0);
    dst.get_mut(..data_size)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(img_src);
    dst.get_mut(patch_start..patch_end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(sig_src);

    Ok((booter.brom_params(), sig_index))
}

// ---------------------------------------------------------------------------
// 3. GSP-RM RISC-V bootloader (`bootloader-570.144.bin`, `RM_RISCV_UCODE_DESC`)
// ---------------------------------------------------------------------------

/// Parsed `RM_RISCV_UCODE_DESC` from `bootloader-570.144.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiscvBootDesc {
    /// Descriptor version (`5` on GA102 `570.144`).
    pub version: u32,
    /// Bootloader code offset within image.
    pub bootloader_off: u32,
    /// Bootloader code size.
    pub bootloader_size: u32,
    /// Bootloader param offset within image.
    pub bootloader_param_off: u32,
    /// Bootloader param size.
    pub bootloader_param_size: u32,
    /// RISC-V ELF offset within image.
    pub riscv_elf_off: u32,
    /// RISC-V ELF size.
    pub riscv_elf_size: u32,
    /// Application version written to `GSP FALCON_OS`.
    pub app_version: u32,
    /// Manifest offset written into `GspFwWprMeta::bootloader_manifest_offset`.
    pub manifest_off: u32,
    /// Manifest size.
    pub manifest_size: u32,
    /// Monitor data offset written into `GspFwWprMeta::bootloader_data_offset`.
    pub monitor_data_off: u32,
    /// Monitor data size.
    pub monitor_data_size: u32,
    /// Monitor code offset written into `GspFwWprMeta::bootloader_code_offset`.
    pub monitor_code_off: u32,
    /// Monitor code size.
    pub monitor_code_size: u32,
    /// Non-zero when the RISC-V monitor is enabled.
    pub monitor_enabled: u32,
    /// Offset of the raw FMC image inside `bootloader-570.144.bin`.
    pub image_off: u32,
    /// Size in bytes of the raw FMC image (`0x6000` on GA102 `570.144`).
    pub image_size: u32,
}

/// Parses `bootloader-570.144.bin` (`nvfw_bin_hdr` + `RM_RISCV_UCODE_DESC`).
pub fn parse_riscv_bootloader(blob: &[u8]) -> Result<RiscvBootDesc, HwError> {
    if blob.len() < 24 || rd_u32(blob, 0) != Some(HSFW_NVFW_MAGIC) {
        return Err(HwError::BadProtocol);
    }
    let hoff = rd_u32(blob, 12).ok_or(HwError::BadProtocol)?;
    let doff = rd_u32(blob, 16).ok_or(HwError::BadProtocol)?;
    let dsz = rd_u32(blob, 20).ok_or(HwError::BadProtocol)?;
    if doff <= hoff || dsz == 0 {
        return Err(HwError::BadProtocol);
    }
    let hsz = doff.checked_sub(hoff).ok_or(HwError::BadProtocol)?;
    if hsz < 60 || !in_range_u32(blob.len(), hoff, hsz) || !in_range_u32(blob.len(), doff, dsz) {
        return Err(HwError::BadProtocol);
    }
    let h = u32_to_usize(hoff)?;
    let version = rd_u32(blob, h).ok_or(HwError::BadProtocol)?;
    let bootloader_off = rd_u32(blob, h.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let bootloader_size = rd_u32(blob, h.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let bootloader_param_off = rd_u32(blob, h.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let bootloader_param_size = rd_u32(blob, h.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let riscv_elf_off = rd_u32(blob, h.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let riscv_elf_size = rd_u32(blob, h.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let app_version = rd_u32(blob, h.checked_add(28).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let manifest_off = rd_u32(blob, h.checked_add(32).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let manifest_size = rd_u32(blob, h.checked_add(36).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let monitor_data_off = rd_u32(blob, h.checked_add(40).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let monitor_data_size = rd_u32(blob, h.checked_add(44).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let monitor_code_off = rd_u32(blob, h.checked_add(48).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let monitor_code_size = rd_u32(blob, h.checked_add(52).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let monitor_enabled = rd_u32(blob, h.checked_add(56).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    if version < 4 {
        return Err(HwError::BadProtocol);
    }
    let dsz_u = u32_to_usize(dsz)?;
    if !in_range_u32(dsz_u, bootloader_off, bootloader_size)
        || !in_range_u32(dsz_u, bootloader_param_off, bootloader_param_size)
        || !in_range_u32(dsz_u, manifest_off, manifest_size)
        || !in_range_u32(dsz_u, monitor_data_off, monitor_data_size)
        || !in_range_u32(dsz_u, monitor_code_off, monitor_code_size)
    {
        return Err(HwError::BadProtocol);
    }

    Ok(RiscvBootDesc {
        version,
        bootloader_off,
        bootloader_size,
        bootloader_param_off,
        bootloader_param_size,
        riscv_elf_off,
        riscv_elf_size,
        app_version,
        manifest_off,
        manifest_size,
        monitor_data_off,
        monitor_data_size,
        monitor_code_off,
        monitor_code_size,
        monitor_enabled,
        image_off: doff,
        image_size: dsz,
    })
}

// ---------------------------------------------------------------------------
// 4. VBIOS PROM reader & BIT / FWSEC V3 locator
// ---------------------------------------------------------------------------

/// Summary of the VBIOS image extracted from the BAR0 PROM window (`0x300000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VbiosSpan {
    /// PROM byte offset where the PCI ROM image started.
    pub pci_offset: u32,
    /// Total copied VBIOS image size in bytes.
    pub size: u32,
    /// Expansion ROM base offset used to resolve BIT falcon-ucode pointers.
    pub expansion_rom_offset: u32,
    /// IFR version (`0` if no IFR header).
    pub ifr_version: u32,
}

fn prom_read32<M: Mmio>(mmio: &M, offset: u32) -> Result<u32, HwError> {
    if offset > PROM_MAX_BYTES.saturating_sub(4) || (offset & 3) != 0 {
        return Err(HwError::InvalidParam);
    }
    let reg = REG_PROM_BASE.checked_add(offset).ok_or(HwError::InvalidParam)?;
    Ok(mmio.read32(reg))
}

fn prom_read<M: Mmio>(mmio: &M, offset: u32, size: u32) -> Result<u32, HwError> {
    if size == 0 || size > 4 || offset > PROM_MAX_BYTES.saturating_sub(size) {
        return Err(HwError::InvalidParam);
    }
    let byte_off = offset & 3;
    let aligned = offset & !3u32;
    let w0 = prom_read32(mmio, aligned)?.to_le_bytes();
    let w1 = if byte_off.checked_add(size).ok_or(HwError::InvalidParam)? > 4 {
        prom_read32(mmio, aligned.checked_add(4).ok_or(HwError::InvalidParam)?)?.to_le_bytes()
    } else {
        [0u8; 4]
    };
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&w0);
    buf[4..8].copy_from_slice(&w1);
    let start = u32_to_usize(byte_off)?;
    let len = u32_to_usize(size)?;
    let mut val = 0u32;
    let mut i = len;
    while i > 0 {
        i = i.saturating_sub(1);
        let idx = start.checked_add(i).ok_or(HwError::InvalidParam)?;
        let b = *buf.get(idx).ok_or(HwError::InvalidParam)?;
        val = val.wrapping_shl(8) | u32::from(b);
    }
    Ok(val)
}

fn is_rom_sig(sig: u32) -> bool {
    sig == ROM_SIG_STD || sig == ROM_SIG_NV || sig == ROM_SIG_NV2
}

fn is_pcir_sig(sig: u32) -> bool {
    sig == PCIR_SIG || sig == PCIR_SIG_NV || sig == PCIR_SIG_NV2
}

fn find_pci_rom_offset<M: Mmio>(mmio: &M) -> Result<(u32, u32), HwError> {
    let fixed0 = prom_read32(mmio, 0)?;
    let fixed1 = prom_read32(mmio, 4)?;
    let fixed2 = prom_read32(mmio, 8)?;
    if fixed0 != IFR_SIGNATURE {
        return Ok((0, 0));
    }
    let version = fixed1.wrapping_shr(8) & 0xff;
    let image_offset = match version {
        1 | 2 => {
            let data_size = fixed1.wrapping_shr(16) & 0x7fff;
            prom_read32(mmio, data_size.checked_add(4).ok_or(HwError::BadProtocol)?)?
        }
        3 => {
            let data_size = fixed2 & 0x000f_ffff;
            let flash_status = prom_read32(mmio, data_size)?;
            let dir_off = flash_status
                .checked_add(ROM_DIR_SKIP)
                .ok_or(HwError::BadProtocol)?;
            let dir_sig = prom_read32(mmio, dir_off)?;
            if dir_sig != ROM_DIR_IDENTIFIER {
                return Err(HwError::BadProtocol);
            }
            prom_read32(mmio, dir_off.checked_add(8).ok_or(HwError::BadProtocol)?)?
        }
        _ => return Err(HwError::UnsupportedHardware),
    };
    if (image_offset & 3) != 0 || image_offset > PROM_MAX_BYTES.saturating_sub(4) {
        return Err(HwError::BadProtocol);
    }
    Ok((image_offset, version))
}

fn locate_expansion_roms<M: Mmio>(mmio: &M, pci_offset: u32) -> Result<(u32, u32), HwError> {
    let mut curr_block = pci_offset;
    let mut ext_rom_offset: u32 = 0;
    let mut base_rom_size: u32 = 0;
    let max_iters = (PROM_MAX_BYTES / ROM_BLOCK_SIZE).saturating_add(8);

    for _ in 0..max_iters {
        let pcir_ptr = prom_read(mmio, curr_block.checked_add(0x18).ok_or(HwError::BadProtocol)?, 2)?;
        let base = curr_block.checked_add(pcir_ptr).ok_or(HwError::BadProtocol)?;
        let sig = prom_read(mmio, base, 4)?;
        if !is_pcir_sig(sig) {
            return Err(HwError::BadProtocol);
        }
        let mut last_image = (prom_read(mmio, base.checked_add(0x15).ok_or(HwError::BadProtocol)?, 1)?
            & PCIR_LAST_IMAGE)
            != 0;
        let img_len = prom_read(mmio, base.checked_add(0x10).ok_or(HwError::BadProtocol)?, 2)?;
        let mut sub_img_len = img_len;
        let struct_len = prom_read(mmio, base.checked_add(0x0a).ok_or(HwError::BadProtocol)?, 2)?;
        let ext_at = base
            .checked_add(struct_len)
            .and_then(|v| v.checked_add(0xf))
            .ok_or(HwError::BadProtocol)?
            & !0xfu32;

        if let Ok(ext_sig) = prom_read(mmio, ext_at, 4)
            && ext_sig == NPDE_SIG
            && let Ok(ext_rev) = prom_read(mmio, ext_at.checked_add(4).ok_or(HwError::BadProtocol)?, 2)
            && (ext_rev == NPDE_REV_10 || ext_rev == NPDE_REV_11)
        {
            let ext_len = prom_read(mmio, ext_at.checked_add(6).ok_or(HwError::BadProtocol)?, 2)?;
            sub_img_len = prom_read(mmio, ext_at.checked_add(8).ok_or(HwError::BadProtocol)?, 2)?;
            if ext_len >= 11 {
                let v = prom_read(mmio, ext_at.checked_add(0x0a).ok_or(HwError::BadProtocol)?, 1)?;
                last_image = (v & PCIR_LAST_IMAGE) != 0;
            } else if sub_img_len < img_len {
                last_image = false;
            }
        }

        let code_type = prom_read(mmio, base.checked_add(0x14).ok_or(HwError::BadProtocol)?, 1)?;
        let block_offset = curr_block.checked_sub(pci_offset).ok_or(HwError::BadProtocol)?;
        let block_size = sub_img_len
            .checked_mul(ROM_BLOCK_SIZE)
            .ok_or(HwError::BadProtocol)?;

        if ext_rom_offset == 0 && code_type == NPDE_CODE_TYPE_VBIOS_EXT {
            ext_rom_offset = block_offset;
        } else if base_rom_size == 0 && code_type == NPDE_CODE_TYPE_VBIOS_BASE {
            base_rom_size = block_size;
        }

        if last_image {
            let bios_size = block_offset.checked_add(block_size).ok_or(HwError::BadProtocol)?;
            let expansion_rom_offset = if ext_rom_offset > 0 && base_rom_size > 0 {
                ext_rom_offset.saturating_sub(base_rom_size)
            } else {
                0
            };
            return Ok((bios_size, expansion_rom_offset));
        }

        if sub_img_len == 0 {
            return Err(HwError::BadProtocol);
        }
        curr_block = curr_block.checked_add(block_size).ok_or(HwError::BadProtocol)?;
        if curr_block > PROM_MAX_BYTES {
            return Err(HwError::BadProtocol);
        }
    }

    Err(HwError::BadProtocol)
}

/// Reads the GPU VBIOS ROM from the BAR0 PROM window (`0x300000`) into `dst`,
/// walking IFR + PCI expansion ROM headers.
pub fn read_vbios_from_prom<M: Mmio>(mmio: &M, dst: &mut [u8]) -> Result<VbiosSpan, HwError> {
    let mut pci_offset = 0u32;
    let mut ifr_version = 0u32;
    let mut rom_sig = prom_read(mmio, 0, 2)?;
    if !is_rom_sig(rom_sig) {
        let (off, ver) = find_pci_rom_offset(mmio)?;
        pci_offset = off;
        ifr_version = ver;
        rom_sig = prom_read(mmio, pci_offset, 2)?;
    }
    if !is_rom_sig(rom_sig) {
        return Err(HwError::BadProtocol);
    }

    let (bios_size, expansion_rom_offset) = locate_expansion_roms(mmio, pci_offset)?;
    let rom_end = pci_offset.checked_add(bios_size).ok_or(HwError::BadProtocol)?;
    if bios_size == 0 || rom_end > PROM_MAX_BYTES {
        return Err(HwError::BadProtocol);
    }
    let total_len = u32_to_usize(bios_size)?;
    if dst.len() < total_len {
        return Err(HwError::BufferTooSmall);
    }

    let aligned = bios_size & !3u32;
    let mut off = 0u32;
    while off < aligned {
        let word = prom_read32(mmio, pci_offset.checked_add(off).ok_or(HwError::BadProtocol)?)?;
        let idx = u32_to_usize(off)?;
        wr_u32(dst, idx, word)?;
        off = off.checked_add(4).ok_or(HwError::BadProtocol)?;
    }
    while off < bios_size {
        let byte = prom_read(mmio, pci_offset.checked_add(off).ok_or(HwError::BadProtocol)?, 1)?;
        let idx = u32_to_usize(off)?;
        let slot = dst.get_mut(idx).ok_or(HwError::BufferTooSmall)?;
        *slot = byte.to_le_bytes()[0];
        off = off.checked_add(1).ok_or(HwError::BadProtocol)?;
    }

    Ok(VbiosSpan {
        pci_offset,
        size: bios_size,
        expansion_rom_offset,
        ifr_version,
    })
}

/// Parsed VBIOS `FALCON_UCODE_DESC_V3` for FWSEC (boot-from-HS on GA10x).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FwsecV3Desc {
    /// FWSEC application ID (`0x85` prod / `0x45` debug / `0x05` lic).
    pub app_id: u32,
    /// Target engine ID from BIT falcon table.
    pub target_id: u32,
    /// Offset of the V3 descriptor inside the VBIOS ROM copy.
    pub desc_offset: u32,
    /// Total descriptor + signatures size in bytes (`vdesc >> 16`).
    pub desc_size: u32,
    /// Stored image size in bytes before 256-byte alignment.
    pub stored_size: u32,
    /// 256-byte-aligned total image size (`imem + dmem`).
    pub image_size: u32,
    /// Offset of the RSA3K signature slot inside DMEM.
    pub pkc_data_off: u32,
    /// Offset of the DMEM-mapper application interface inside DMEM.
    pub interface_off: u32,
    /// Physical IMEM base.
    pub imem_phys_base: u32,
    /// IMEM load size (also the DMEM image offset inside the staged image).
    pub imem_load_size: u32,
    /// Virtual IMEM base (written to `FALCON_BOOTVEC`).
    pub imem_virt_base: u32,
    /// Physical DMEM base.
    pub dmem_phys_base: u32,
    /// DMEM load size.
    pub dmem_load_size: u32,
    /// BROM engine ID mask.
    pub engine_id_mask: u16,
    /// BROM ucode ID.
    pub ucode_id: u8,
    /// Number of RSA3K signatures present in the descriptor.
    pub sig_count: u8,
    /// Bitmask of fuse versions that have a signature in the descriptor.
    pub sig_versions: u16,
    /// Offset of the signature block inside the VBIOS ROM copy (`desc_offset + 44`).
    pub sig_offset: u32,
    /// Total bytes of the signature block (`desc_size - 44`).
    pub sig_total: u32,
}

impl FwsecV3Desc {
    /// Returns the GA10x BROM parameters for executing this FWSEC V3 image.
    #[must_use]
    pub const fn brom_params(&self) -> BromParams {
        BromParams {
            code_off: 0,
            imem_size: self.imem_load_size,
            imem_pa: self.imem_phys_base,
            imem_va: self.imem_virt_base,
            data_off: self.imem_load_size,
            dmem_size: self.dmem_load_size,
            dmem_pa: self.dmem_phys_base,
            dmem_va: HSFW_FLCN_DMEM_VA_INVALID,
            sig_dmem_addr: self.pkc_data_off,
            ucode_id: u32::from_le_bytes([self.ucode_id, 0, 0, 0]),
            engine_id_mask: u32::from_le_bytes([
                self.engine_id_mask.to_le_bytes()[0],
                self.engine_id_mask.to_le_bytes()[1],
                0,
                0,
            ]),
        }
    }
}

pub(crate) fn find_bit_header(rom: &[u8]) -> Result<usize, HwError> {
    if rom.len() < 12 {
        return Err(HwError::BadProtocol);
    }
    let limit = rom.len().saturating_sub(11);
    for addr in 0..limit {
        if rd_u16(rom, addr) != Some(u16::try_from(BIT_ID).unwrap_or(0)) {
            continue;
        }
        if rd_u32(rom, addr.checked_add(2).ok_or(HwError::BadProtocol)?) != Some(BIT_SIGNATURE) {
            continue;
        }
        let hdr_size = usize::from(rd_u8(rom, addr.checked_add(8).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?);
        let Some(end) = addr.checked_add(hdr_size) else {
            continue;
        };
        if hdr_size == 0 || end > rom.len() {
            continue;
        }
        let Some(hdr_bytes) = rom.get(addr..end) else {
            continue;
        };
        let mut sum: u8 = 0;
        for &b in hdr_bytes {
            sum = sum.wrapping_add(b);
        }
        if sum == 0 {
            return Ok(addr);
        }
    }
    Err(HwError::BadProtocol)
}

pub(crate) fn fwsec_appid_wanted(app_id: u32, use_debug: bool) -> bool {
    if app_id == FWSEC_APP_ID_LIC {
        return true;
    }
    if use_debug {
        app_id == FWSEC_APP_ID_DEBUG
    } else {
        app_id == FWSEC_APP_ID_PROD
    }
}

/// Parses a `FALCON_UCODE_DESC_V3` descriptor at `desc_offset` inside `rom`.
pub fn parse_fwsec_v3_desc(
    rom: &[u8],
    desc_offset: u32,
    app_id: u32,
    target_id: u32,
) -> Result<FwsecV3Desc, HwError> {
    let off = u32_to_usize(desc_offset)?;
    let vdesc = rd_u32(rom, off).ok_or(HwError::BadProtocol)?;
    if (vdesc & 1) == 0 {
        return Err(HwError::BadProtocol);
    }
    let version = vdesc.wrapping_shr(8) & 0xff;
    let desc_size = vdesc.wrapping_shr(16) & 0xffff;
    if version != FWSEC_DESC_V3 || desc_size < HSFW_FWSEC_DESC_V3_SIZE {
        return Err(HwError::UnsupportedHardware);
    }
    if !in_range_u32(rom.len(), desc_offset, desc_size) {
        return Err(HwError::BadProtocol);
    }

    let stored_size = rd_u32(rom, off.checked_add(4).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let pkc_data_off = rd_u32(rom, off.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let interface_off = rd_u32(rom, off.checked_add(12).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_phys_base = rd_u32(rom, off.checked_add(16).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_load_size = rd_u32(rom, off.checked_add(20).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let imem_virt_base = rd_u32(rom, off.checked_add(24).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let dmem_phys_base = rd_u32(rom, off.checked_add(28).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let dmem_load_size = rd_u32(rom, off.checked_add(32).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let engine_id_mask = rd_u16(rom, off.checked_add(36).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let ucode_id = rd_u8(rom, off.checked_add(38).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let sig_count = rd_u8(rom, off.checked_add(39).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let sig_versions = rd_u16(rom, off.checked_add(40).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;

    let sig_offset = desc_offset
        .checked_add(HSFW_FWSEC_DESC_V3_SIZE)
        .ok_or(HwError::BadProtocol)?;
    let sig_total = desc_size
        .checked_sub(HSFW_FWSEC_DESC_V3_SIZE)
        .ok_or(HwError::BadProtocol)?;
    let image_size_u64 = u64::from(stored_size)
        .checked_add(255)
        .ok_or(HwError::BadProtocol)?
        & !255u64;
    let image_size = u32::try_from(image_size_u64).map_err(|_| HwError::BadProtocol)?;
    let img_start = u64::from(desc_offset)
        .checked_add(u64::from(desc_size))
        .ok_or(HwError::BadProtocol)?;

    if image_size == 0 || !in_range_u64(rom.len(), img_start, u64::from(image_size)) {
        return Err(HwError::BadProtocol);
    }
    let imem_plus_dmem = u64::from(imem_load_size)
        .checked_add(u64::from(dmem_load_size))
        .ok_or(HwError::BadProtocol)?;
    if imem_plus_dmem > u64::from(image_size) {
        return Err(HwError::BadProtocol);
    }
    let pkc_end = u64::from(imem_load_size)
        .checked_add(u64::from(pkc_data_off))
        .and_then(|v| v.checked_add(u64::from(HSFW_RSA3K_SIG_SIZE)))
        .ok_or(HwError::BadProtocol)?;
    if pkc_end > u64::from(image_size) {
        return Err(HwError::BadProtocol);
    }
    if interface_off >= dmem_load_size {
        return Err(HwError::BadProtocol);
    }
    let min_sig_total = u32::from(sig_count)
        .checked_mul(HSFW_RSA3K_SIG_SIZE)
        .ok_or(HwError::BadProtocol)?;
    if sig_count == 0 || sig_total < min_sig_total {
        return Err(HwError::BadProtocol);
    }

    Ok(FwsecV3Desc {
        app_id,
        target_id,
        desc_offset,
        desc_size,
        stored_size,
        image_size,
        pkc_data_off,
        interface_off,
        imem_phys_base,
        imem_load_size,
        imem_virt_base,
        dmem_phys_base,
        dmem_load_size,
        engine_id_mask,
        ucode_id,
        sig_count,
        sig_versions,
        sig_offset,
        sig_total,
    })
}

/// Walks the BIT header and falcon-ucode table inside a VBIOS ROM copy to
/// locate the GA102 FWSEC V3 descriptor.
pub fn parse_vbios_fwsec_v3(
    rom: &[u8],
    expansion_rom_offset: u32,
    use_debug: bool,
) -> Result<FwsecV3Desc, HwError> {
    let bit_addr = find_bit_header(rom)?;
    let hdr_size = usize::from(rd_u8(rom, bit_addr.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?);
    let token_size = usize::from(rd_u8(rom, bit_addr.checked_add(9).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?);
    let token_entries = usize::from(
        rd_u8(rom, bit_addr.checked_add(10).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    );
    if token_size < 6 {
        return Err(HwError::BadProtocol);
    }

    for i in 0..token_entries {
        let Some(tok_off) = bit_addr
            .checked_add(hdr_size)
            .and_then(|b| b.checked_add(i.checked_mul(token_size)?))
        else {
            continue;
        };
        let Some(token_id) = rd_u8(rom, tok_off) else {
            continue;
        };
        let Some(data_ver) = rd_u8(rom, tok_off.wrapping_add(1)) else {
            continue;
        };
        let Some(data_size) = rd_u16(rom, tok_off.wrapping_add(2)) else {
            continue;
        };
        if u32::from(token_id) != BIT_TOKEN_FALCON_DATA || data_ver != 2 || data_size < 4 {
            continue;
        }
        let data_ptr = if token_size >= 8 {
            match rd_u32(rom, tok_off.wrapping_add(4)) {
                Some(v) => v,
                None => continue,
            }
        } else {
            match rd_u16(rom, tok_off.wrapping_add(4)) {
                Some(v) => u32::from(v),
                None => continue,
            }
        };
        let Some(table_ptr) = rd_u32(rom, u32_to_usize(data_ptr)?) else {
            continue;
        };
        let Some(table_off_u32) = expansion_rom_offset.checked_add(table_ptr) else {
            continue;
        };
        let table_off = u32_to_usize(table_off_u32)?;
        let Some(t_ver) = rd_u8(rom, table_off) else {
            continue;
        };
        let Some(t_hdr_sz) = rd_u8(rom, table_off.wrapping_add(1)) else {
            continue;
        };
        let Some(e_sz) = rd_u8(rom, table_off.wrapping_add(2)) else {
            continue;
        };
        let Some(e_cnt) = rd_u8(rom, table_off.wrapping_add(3)) else {
            continue;
        };
        if t_ver != 1 || t_hdr_sz < 6 || e_sz < 6 {
            continue;
        }
        for j in 0..usize::from(e_cnt) {
            let Some(ent_off) = table_off
                .checked_add(usize::from(t_hdr_sz))
                .and_then(|b| b.checked_add(j.checked_mul(usize::from(e_sz))?))
            else {
                continue;
            };
            let Some(app_id) = rd_u8(rom, ent_off).map(u32::from) else {
                continue;
            };
            let Some(target_id) = rd_u8(rom, ent_off.wrapping_add(1)).map(u32::from) else {
                continue;
            };
            let Some(desc_ptr) = rd_u32(rom, ent_off.wrapping_add(2)) else {
                continue;
            };
            if !fwsec_appid_wanted(app_id, use_debug) {
                continue;
            }
            let Some(abs_desc_off) = expansion_rom_offset.checked_add(desc_ptr) else {
                continue;
            };
            if let Ok(desc) = parse_fwsec_v3_desc(rom, abs_desc_off, app_id, target_id) {
                return Ok(desc);
            }
        }
    }

    Err(HwError::BadProtocol)
}

/// Computes the byte offset within the FWSEC V3 signature block for `fuse_ver`,
/// walking the `sig_versions` bitmask identically to `hsfw_fwsec_v3_sig_offset`.
pub fn fwsec_v3_sig_offset(
    sig_versions: u16,
    fuse_ver: u32,
    sig_size: u32,
    sig_total: u32,
) -> Result<u32, HwError> {
    if fuse_ver > 15 {
        return Err(HwError::UnsupportedHardware);
    }
    let mut want = 1u32.wrapping_shl(fuse_ver);
    let mut vers = u32::from(sig_versions);
    if (want & vers) == 0 {
        return Err(HwError::UnsupportedHardware);
    }
    let mut off = 0u32;
    while (want & vers & 1) == 0 {
        if (vers & 1) != 0 {
            off = off.checked_add(sig_size).ok_or(HwError::BadProtocol)?;
        }
        vers = vers.wrapping_shr(1);
        want = want.wrapping_shr(1);
    }
    if off >= sig_total || sig_size > sig_total.saturating_sub(off) {
        return Err(HwError::BadProtocol);
    }
    Ok(off)
}

/// Stages an FWSEC V3 image into `dst` (size >= `desc.image_size`) and patches
/// the RSA3K signature for `fuse_ver` into DMEM at `imem_load_size + pkc_data_off`.
///
/// Returns `(BromParams, sig_off_in_block)`.
pub fn stage_fwsec_v3_image(
    rom: &[u8],
    desc: &FwsecV3Desc,
    fuse_ver: u32,
    dst: &mut [u8],
) -> Result<(BromParams, u32), HwError> {
    let img_size = u32_to_usize(desc.image_size)?;
    if dst.len() < img_size {
        return Err(HwError::BufferTooSmall);
    }
    let img_src_off = u32_to_usize(
        desc.desc_offset
            .checked_add(desc.desc_size)
            .ok_or(HwError::BadProtocol)?,
    )?;
    let stored = u32_to_usize(desc.stored_size)?;
    let img_src_end = img_src_off.checked_add(stored).ok_or(HwError::BadProtocol)?;
    let img_src = rom.get(img_src_off..img_src_end).ok_or(HwError::BadProtocol)?;

    let sig_rel = fwsec_v3_sig_offset(
        desc.sig_versions,
        fuse_ver,
        HSFW_RSA3K_SIG_SIZE,
        desc.sig_total,
    )?;
    let sig_src_off = u32_to_usize(
        desc.sig_offset
            .checked_add(sig_rel)
            .ok_or(HwError::BadProtocol)?,
    )?;
    let sig_len = u32_to_usize(HSFW_RSA3K_SIG_SIZE)?;
    let sig_src_end = sig_src_off.checked_add(sig_len).ok_or(HwError::BadProtocol)?;
    let sig_src = rom.get(sig_src_off..sig_src_end).ok_or(HwError::BadProtocol)?;

    let patch_off = u32_to_usize(
        desc.imem_load_size
            .checked_add(desc.pkc_data_off)
            .ok_or(HwError::BadProtocol)?,
    )?;
    let patch_end = patch_off.checked_add(sig_len).ok_or(HwError::BadProtocol)?;

    dst.fill(0);
    dst.get_mut(..stored)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(img_src);
    dst.get_mut(patch_off..patch_end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(sig_src);

    Ok((desc.brom_params(), sig_rel))
}

/// Patches the FWSEC DMEM-mapper interface inside a raw DMEM slice for
/// `cmd_id` (`0x15` FRTS or `0x19` SB) and copies `cmd_payload` into its input
/// buffer.
///
/// Returns the DMEM offset of `cmd_in_buffer_offset`.
pub fn patch_fwsec_dmem_slice(
    dmem: &mut [u8],
    interface_off: u32,
    cmd_id: u32,
    cmd_payload: &[u8],
) -> Result<u32, HwError> {
    let intf_off = u32_to_usize(interface_off)?;
    let entry_count = usize::from(
        rd_u8(dmem, intf_off.checked_add(3).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    );
    if entry_count < 2 {
        return Err(HwError::BadProtocol);
    }

    let mut mapper_off: Option<usize> = None;
    let mut cur = intf_off.checked_add(4).ok_or(HwError::BadProtocol)?;
    for _ in 0..entry_count {
        let id = rd_u32(dmem, cur).ok_or(HwError::BadProtocol)?;
        let doff = rd_u32(dmem, cur.checked_add(4).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        if id == FWSEC_IFACE_ID_DMEMMAPPER {
            mapper_off = Some(u32_to_usize(doff)?);
            break;
        }
        cur = cur.checked_add(8).ok_or(HwError::BadProtocol)?;
    }

    let m = mapper_off.ok_or(HwError::BadProtocol)?;
    if m.checked_add(64).ok_or(HwError::BadProtocol)? > dmem.len() {
        return Err(HwError::BadProtocol);
    }
    let cmd_in_off_u32 = rd_u32(dmem, m.checked_add(8).ok_or(HwError::BadProtocol)?)
        .ok_or(HwError::BadProtocol)?;
    let cmd_in_size = u32_to_usize(
        rd_u32(dmem, m.checked_add(12).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?,
    )?;
    if cmd_payload.len() > cmd_in_size {
        return Err(HwError::BufferTooSmall);
    }
    let cmd_in_off = u32_to_usize(cmd_in_off_u32)?;
    let cmd_in_end = cmd_in_off
        .checked_add(cmd_payload.len())
        .ok_or(HwError::BufferTooSmall)?;

    wr_u32(dmem, m.checked_add(44).ok_or(HwError::BadProtocol)?, cmd_id)?;
    dmem.get_mut(cmd_in_off..cmd_in_end)
        .ok_or(HwError::BufferTooSmall)?
        .copy_from_slice(cmd_payload);

    Ok(cmd_in_off_u32)
}

/// Patches the FWSEC DMEM-mapper interface inside a staged FWSEC V3 image for
/// `cmd_id` (`0x15` FRTS or `0x19` SB) and copies `cmd_payload` into its input
/// buffer.
///
/// Returns the DMEM offset of `cmd_in_buffer_offset`.
pub fn patch_fwsec_dmem_cmd(
    staged_image: &mut [u8],
    desc: &FwsecV3Desc,
    cmd_id: u32,
    cmd_payload: &[u8],
) -> Result<u32, HwError> {
    let dmem_start = u32_to_usize(desc.imem_load_size)?;
    let dmem_len = u32_to_usize(desc.dmem_load_size)?;
    let dmem_end = dmem_start.checked_add(dmem_len).ok_or(HwError::BadProtocol)?;
    let dmem = staged_image
        .get_mut(dmem_start..dmem_end)
        .ok_or(HwError::BufferTooSmall)?;
    patch_fwsec_dmem_slice(dmem, desc.interface_off, cmd_id, cmd_payload)
}

/// Encodes the 48-byte FWSEC-FRTS (`0x15`) command (`READ_VBIOS_DESC` +
/// `FRTS_REGION_DESC` + 4-byte alignment tail).
#[must_use]
pub fn encode_frts_cmd(frts_offset: u64) -> [u8; 48] {
    let mut out = [0u8; 48];
    let sb = encode_sb_cmd();
    out[0..24].copy_from_slice(&sb);
    let frts_4k = u32::try_from(frts_offset.wrapping_shr(12)).unwrap_or(0);
    let _ = wr_u32(&mut out, 24, 1);
    let _ = wr_u32(&mut out, 28, 20);
    let _ = wr_u32(&mut out, 32, frts_4k);
    let _ = wr_u32(&mut out, 36, FWSEC_FRTS_SIZE_4K);
    let _ = wr_u32(&mut out, 40, FWSEC_FRTS_MEDIA_FB);
    out
}

/// Encodes the 24-byte FWSEC-SB (`0x19`) `READ_VBIOS_DESC` command.
#[must_use]
pub fn encode_sb_cmd() -> [u8; 24] {
    let mut out = [0u8; 24];
    let _ = wr_u32(&mut out, 0, 1);
    let _ = wr_u32(&mut out, 4, 24);
    let _ = wr_u32(&mut out, 20, FWSEC_READ_VBIOS_FLAGS);
    out
}
