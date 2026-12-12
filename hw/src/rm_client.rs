//! Pure `#![no_std]`, `#![forbid(unsafe_code)]` GA102 (`570.144`) RM RPC
//! encoders/decoders for M4 host discovery & slice management:
//!
//! - `SET_GUEST_SYSTEM_INFO` (`fn 1`, 792 B)
//! - `GET_GSP_STATIC_INFO` (`fn 65`, >= 1656 B)
//! - `GSP_RM_ALLOC` (`fn 103`: `NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`)
//! - `GSP_RM_CONTROL` (`fn 76`: `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO` `0x2080_1320`)
//! - `FREE` (`fn 10`: `NVOS00_PARAMETERS`, 12 B)

use crate::rpc_codec::{ALLOC_HDR_SIZE, CTRL_HDR_SIZE, read_le_u32, write_le_u32};
use crate::traits::HwError;

// ---------------------------------------------------------------------------
// Constants (pinned to 570.144)
// ---------------------------------------------------------------------------

/// `SET_GUEST_SYSTEM_INFO` (`fn 1`) payload size (`792` bytes).
pub const SET_GUEST_SYS_INFO_SIZE: usize = 792;

/// Minimum `GET_GSP_STATIC_INFO` (`fn 65`) payload/budget size for R570 (`1656` bytes).
pub const GSP_STATIC_INFO_MIN_SIZE: usize = 1656;

/// Minimum `GET_GSP_STATIC_INFO` (`fn 65`) payload/budget size for R580 (`1792` bytes, GB20B `580.178.04`).
pub const GSP_STATIC_INFO_R580_SIZE: usize = 1792;

/// `NV01_ROOT` class ID (`0x0000_0000`).
pub const CLASS_NV01_ROOT: u32 = 0x0000_0000;

/// `NV01_DEVICE_0` class ID (`0x0000_0080`).
pub const CLASS_NV01_DEVICE_0: u32 = 0x0000_0080;

/// `NV20_SUBDEVICE_0` class ID (`0x0000_2080`).
pub const CLASS_NV20_SUBDEVICE_0: u32 = 0x0000_2080;

/// `FERMI_VASPACE_A` class ID (`0x0000_90f1`).
pub const CLASS_FERMI_VASPACE_A: u32 = 0x0000_90f1;

/// `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO` (`0x2080_1320`).
pub const CTRL_FB_GET_FB_REGION_INFO: u32 = 0x2080_1320;

/// Exact byte size of `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS` (`8 + 16 * 56 = 904`).
pub const FB_REGION_INFO_PARAMS_SIZE: usize = 904;

/// Maximum FB regions in `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS`.
pub const FB_REGION_MAX_ENTRIES: usize = 16;

/// Byte stride of each `NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO` entry (`56`).
const FB_REGION_ENTRY_SIZE: usize = 56;

/// `NV0000_ALLOC_PARAMETERS` size (`120` bytes).
pub const NV0000_ALLOC_PARAMS_SIZE: usize = 120;

/// `NV0080_ALLOC_PARAMETERS` size (`56` bytes).
pub const NV0080_ALLOC_PARAMS_SIZE: usize = 56;

/// `NV2080_ALLOC_PARAMETERS` size (`4` bytes).
pub const NV2080_ALLOC_PARAMS_SIZE: usize = 4;

// ---------------------------------------------------------------------------
// Checked little-endian helpers
// ---------------------------------------------------------------------------

fn rd_u64(buf: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let arr: [u8; 8] = buf.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn copy_cstr(dst: &mut [u8], off: usize, cap: usize, s: &[u8]) -> Result<(), HwError> {
    let end = off.checked_add(cap).ok_or(HwError::BufferTooSmall)?;
    let slot = dst.get_mut(off..end).ok_or(HwError::BufferTooSmall)?;
    slot.fill(0);
    let take = s.len().min(cap.saturating_sub(1));
    if let (Some(src), Some(out)) = (s.get(..take), slot.get_mut(..take)) {
        out.copy_from_slice(src);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. `SET_GUEST_SYSTEM_INFO` (`fn 1`)
// ---------------------------------------------------------------------------

/// Encodes `rpc_set_guest_system_info_v03_00` (`792` bytes) for `570.144`.
pub fn encode_set_guest_system_info(out: &mut [u8]) -> Result<usize, HwError> {
    if out.len() < SET_GUEST_SYS_INFO_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out
        .get_mut(..SET_GUEST_SYS_INFO_SIZE)
        .ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);

    write_le_u32(dst, 0, 0x29)?; // vgx_version_major_num
    write_le_u32(dst, 4, 0x0c)?; // vgx_version_minor_num
    write_le_u32(dst, 8, 256)?; // guest_driver_version_buffer_length
    write_le_u32(dst, 12, 256)?; // guest_version_buffer_length
    write_le_u32(dst, 16, 256)?; // guest_title_buffer_length
    write_le_u32(dst, 20, 35_817_632)?; // guest_cl_num
    copy_cstr(dst, 24, 256, b"570.144")?;
    copy_cstr(dst, 280, 256, b"rel/gpu_drv/r570/r570_00-407")?;
    copy_cstr(
        dst,
        536,
        256,
        b"Official r570_00 rel/gpu_drv/r570/r570_00-407 unknown",
    )?;
    Ok(SET_GUEST_SYS_INFO_SIZE)
}

// ---------------------------------------------------------------------------
// 2. `GET_GSP_STATIC_INFO` (`fn 65`) decoder
// ---------------------------------------------------------------------------

/// Decoded key fields from a `570.144` `GspStaticConfigInfo` reply (`fn 65`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GspStaticInfoSummary {
    /// Total framebuffer length in bytes (offset `1224`).
    pub fb_length: u64,
    /// FB bus width in bits (offset `1240`).
    pub fb_bus_width: u32,
    /// FB RAM type enum (offset `1244`).
    pub fb_ram_type: u32,
    /// L2 cache size in bytes (offset `1256`).
    pub l2_cache_size: u32,
    /// BAR1 page directory base physical address (offset `1536`).
    pub bar1_pde_base: u64,
    /// BAR2 page directory base physical address (offset `1544`).
    pub bar2_pde_base: u64,
    /// GSP internal RM client handle (offset `1600`).
    pub h_internal_client: u32,
    /// GSP internal RM device handle (offset `1604`).
    pub h_internal_device: u32,
    /// GSP internal RM subdevice handle (offset `1608`).
    pub h_internal_subdevice: u32,
    /// Bottom of GSP non-WPR / WPR reserved FB region (offset `1640`).
    pub fw_wpr_nonwpr_start: u64,
    /// FRTS offset reported by GSP-RM (offset `1648`).
    pub fw_wpr_frts_offset: u64,
    /// NUL-terminated GPU marketing name (offset `1260`, 64 B).
    pub gpu_name: [u8; 64],
}

/// Decodes key fields of a `GspStaticConfigInfo` reply payload (`>= 1656` bytes).
pub fn decode_gsp_static_info(payload: &[u8]) -> Result<GspStaticInfoSummary, HwError> {
    if payload.len() < GSP_STATIC_INFO_MIN_SIZE {
        return Err(HwError::BadProtocol);
    }
    let mut gpu_name = [0u8; 64];
    if let Some(src) = payload.get(1260..1324) {
        gpu_name.copy_from_slice(src);
        gpu_name[63] = 0;
    }
    Ok(GspStaticInfoSummary {
        fb_length: rd_u64(payload, 1224).ok_or(HwError::BadProtocol)?,
        fb_bus_width: read_le_u32(payload, 1240).ok_or(HwError::BadProtocol)?,
        fb_ram_type: read_le_u32(payload, 1244).ok_or(HwError::BadProtocol)?,
        l2_cache_size: read_le_u32(payload, 1256).ok_or(HwError::BadProtocol)?,
        bar1_pde_base: rd_u64(payload, 1536).ok_or(HwError::BadProtocol)?,
        bar2_pde_base: rd_u64(payload, 1544).ok_or(HwError::BadProtocol)?,
        h_internal_client: read_le_u32(payload, 1600).ok_or(HwError::BadProtocol)?,
        h_internal_device: read_le_u32(payload, 1604).ok_or(HwError::BadProtocol)?,
        h_internal_subdevice: read_le_u32(payload, 1608).ok_or(HwError::BadProtocol)?,
        fw_wpr_nonwpr_start: rd_u64(payload, 1640).ok_or(HwError::BadProtocol)?,
        fw_wpr_frts_offset: rd_u64(payload, 1648).ok_or(HwError::BadProtocol)?,
        gpu_name,
    })
}

/// Decodes key fields of an R580 (`580.178.04`, GB20B) `GspStaticConfigInfo`
/// reply payload (`>= 1792` bytes, +128-byte shift after `fbRegionInfoParams`).
pub fn decode_gsp_static_info_r580(payload: &[u8]) -> Result<GspStaticInfoSummary, HwError> {
    if payload.len() < GSP_STATIC_INFO_R580_SIZE {
        return Err(HwError::BadProtocol);
    }
    let mut gpu_name = [0u8; 64];
    if let Some(src) = payload.get(1388..1452) {
        gpu_name.copy_from_slice(src);
        gpu_name[63] = 0;
    }
    Ok(GspStaticInfoSummary {
        fb_length: rd_u64(payload, 1352).ok_or(HwError::BadProtocol)?,
        fb_bus_width: read_le_u32(payload, 1368).ok_or(HwError::BadProtocol)?,
        fb_ram_type: read_le_u32(payload, 1372).ok_or(HwError::BadProtocol)?,
        l2_cache_size: read_le_u32(payload, 1384).ok_or(HwError::BadProtocol)?,
        bar1_pde_base: rd_u64(payload, 1664).ok_or(HwError::BadProtocol)?,
        bar2_pde_base: rd_u64(payload, 1672).ok_or(HwError::BadProtocol)?,
        h_internal_client: read_le_u32(payload, 1728).ok_or(HwError::BadProtocol)?,
        h_internal_device: read_le_u32(payload, 1732).ok_or(HwError::BadProtocol)?,
        h_internal_subdevice: read_le_u32(payload, 1736).ok_or(HwError::BadProtocol)?,
        fw_wpr_nonwpr_start: rd_u64(payload, 1768).ok_or(HwError::BadProtocol)?,
        fw_wpr_frts_offset: rd_u64(payload, 1776).ok_or(HwError::BadProtocol)?,
        gpu_name,
    })
}

// ---------------------------------------------------------------------------
// 3. `GSP_RM_ALLOC` (`fn 103`), `GSP_RM_CONTROL` (`fn 76`), `FREE` (`fn 10`)
// ---------------------------------------------------------------------------

/// Encodes a `GSP_RM_ALLOC` (`fn 103`, `rpc_gsp_rm_alloc_v03_00`) payload into
/// `out`: 32-byte header followed by `params`.
pub fn encode_rm_alloc(
    h_client: u32,
    h_parent: u32,
    h_object: u32,
    h_class: u32,
    params: &[u8],
    out: &mut [u8],
) -> Result<usize, HwError> {
    let total = ALLOC_HDR_SIZE
        .checked_add(params.len())
        .ok_or(HwError::BufferTooSmall)?;
    if out.len() < total {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out.get_mut(..total).ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);
    let params_u32 = u32::try_from(params.len()).map_err(|_| HwError::BufferTooSmall)?;
    write_le_u32(dst, 0, h_client)?;
    write_le_u32(dst, 4, h_parent)?;
    write_le_u32(dst, 8, h_object)?;
    write_le_u32(dst, 12, h_class)?;
    write_le_u32(dst, 16, 0)?; // status
    write_le_u32(dst, 20, params_u32)?;
    write_le_u32(dst, 24, 0)?; // flags
    write_le_u32(dst, 28, 0)?;
    if !params.is_empty() {
        dst.get_mut(ALLOC_HDR_SIZE..total)
            .ok_or(HwError::BufferTooSmall)?
            .copy_from_slice(params);
    }
    Ok(total)
}

/// Encodes `NV01_ROOT` (`0x0`) allocation payload (`32 + 120 = 152` bytes).
pub fn encode_alloc_root(h_client: u32, out: &mut [u8]) -> Result<usize, HwError> {
    let mut params = [0u8; NV0000_ALLOC_PARAMS_SIZE];
    write_le_u32(&mut params, 0, h_client)?;
    write_le_u32(&mut params, 4, 0xffff_ffff)?; // processID = ~0
    encode_rm_alloc(h_client, h_client, h_client, CLASS_NV01_ROOT, &params, out)
}

/// Encodes `NV01_DEVICE_0` (`0x80`) allocation payload (`32 + 56 = 88` bytes).
pub fn encode_alloc_device(
    h_client: u32,
    h_device: u32,
    out: &mut [u8],
) -> Result<usize, HwError> {
    let mut params = [0u8; NV0080_ALLOC_PARAMS_SIZE];
    write_le_u32(&mut params, 0, 0)?; // deviceId = 0
    write_le_u32(&mut params, 4, h_client)?; // hClientShare
    encode_rm_alloc(h_client, h_client, h_device, CLASS_NV01_DEVICE_0, &params, out)
}

/// Encodes `NV20_SUBDEVICE_0` (`0x2080`) allocation payload (`32 + 4 = 36` bytes).
pub fn encode_alloc_subdevice(
    h_client: u32,
    h_device: u32,
    h_subdevice: u32,
    out: &mut [u8],
) -> Result<usize, HwError> {
    let params = [0u8; NV2080_ALLOC_PARAMS_SIZE]; // subDeviceId = 0
    encode_rm_alloc(
        h_client,
        h_device,
        h_subdevice,
        CLASS_NV20_SUBDEVICE_0,
        &params,
        out,
    )
}

/// Encodes a `GSP_RM_CONTROL` (`fn 76`, `rpc_gsp_rm_control_v03_00`) payload:
/// 24-byte header followed by `params`.
pub fn encode_rm_control(
    h_client: u32,
    h_object: u32,
    cmd: u32,
    params: &[u8],
    out: &mut [u8],
) -> Result<usize, HwError> {
    let total = CTRL_HDR_SIZE
        .checked_add(params.len())
        .ok_or(HwError::BufferTooSmall)?;
    if out.len() < total {
        return Err(HwError::BufferTooSmall);
    }
    let dst = out.get_mut(..total).ok_or(HwError::BufferTooSmall)?;
    dst.fill(0);
    let params_u32 = u32::try_from(params.len()).map_err(|_| HwError::BufferTooSmall)?;
    write_le_u32(dst, 0, h_client)?;
    write_le_u32(dst, 4, h_object)?;
    write_le_u32(dst, 8, cmd)?;
    write_le_u32(dst, 12, 0)?; // status
    write_le_u32(dst, 16, params_u32)?;
    write_le_u32(dst, 20, 0)?; // flags
    if !params.is_empty() {
        dst.get_mut(CTRL_HDR_SIZE..total)
            .ok_or(HwError::BufferTooSmall)?
            .copy_from_slice(params);
    }
    Ok(total)
}

/// Exact byte size of `rpc_free_v03_00` (`NVOS00_PARAMETERS`: `hRoot`,
/// `hObjectParent`, `hObjectOld`, `status`).
pub const FREE_REQ_SIZE: usize = 16;

/// Encodes `FREE` (`fn 10`, `rpc_free_v03_00`, 16 bytes).
pub fn encode_rm_free(
    h_root: u32,
    h_parent: u32,
    h_object: u32,
    out: &mut [u8],
) -> Result<usize, HwError> {
    if out.len() < FREE_REQ_SIZE {
        return Err(HwError::BufferTooSmall);
    }
    write_le_u32(out, 0, h_root)?;
    write_le_u32(out, 4, h_parent)?;
    write_le_u32(out, 8, h_object)?;
    write_le_u32(out, 12, 0)?; // status
    Ok(FREE_REQ_SIZE)
}

// ---------------------------------------------------------------------------
// 4. `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO` (`0x2080_1320`) decoder
// ---------------------------------------------------------------------------

/// One FB region entry decoded from `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FbRegionEntry {
    /// Physical FB start address (inclusive).
    pub base: u64,
    /// Physical FB end address (inclusive, per NVIDIA RM convention).
    pub limit: u64,
    /// Reserved bytes within this region.
    pub reserved: u64,
    /// Relative performance score.
    pub performance: u32,
    /// Non-zero if compressed kinds are supported.
    pub support_compressed: u8,
    /// Non-zero if ISO display is supported.
    pub support_iso: u8,
    /// Non-zero if this region is hardware-protected (e.g. WPR/FRTS/VPR).
    pub is_protected: u8,
}

/// Decoded `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS` response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FbRegionInfo {
    /// Number of valid regions in `regions[..num_regions]`.
    pub num_regions: u32,
    /// Fixed-capacity array of decoded FB regions.
    pub regions: [FbRegionEntry; FB_REGION_MAX_ENTRIES],
}

/// Decodes `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS` from the control
/// parameter bytes (i.e. `rpc_payload[24..]`, length `>= 904`).
pub fn decode_fb_region_info(params: &[u8]) -> Result<FbRegionInfo, HwError> {
    if params.len() < FB_REGION_INFO_PARAMS_SIZE {
        return Err(HwError::BadProtocol);
    }
    let num_regions = read_le_u32(params, 0).ok_or(HwError::BadProtocol)?;
    let count = usize::try_from(num_regions)
        .map_err(|_| HwError::BadProtocol)?
        .min(FB_REGION_MAX_ENTRIES);

    let mut regions = [FbRegionEntry {
        base: 0,
        limit: 0,
        reserved: 0,
        performance: 0,
        support_compressed: 0,
        support_iso: 0,
        is_protected: 0,
    }; FB_REGION_MAX_ENTRIES];

    for (i, dst) in regions.iter_mut().enumerate().take(count) {
        let off = 8usize
            .checked_add(i.checked_mul(FB_REGION_ENTRY_SIZE).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.base = rd_u64(params, off).ok_or(HwError::BadProtocol)?;
        dst.limit = rd_u64(params, off.checked_add(8).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.reserved = rd_u64(params, off.checked_add(16).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.performance = read_le_u32(params, off.checked_add(24).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.support_compressed = *params
            .get(off.checked_add(28).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.support_iso = *params
            .get(off.checked_add(29).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
        dst.is_protected = *params
            .get(off.checked_add(30).ok_or(HwError::BadProtocol)?)
            .ok_or(HwError::BadProtocol)?;
    }

    Ok(FbRegionInfo {
        num_regions: u32::try_from(count).unwrap_or(0),
        regions,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn decode_r580_static_info_extracts_gb20b_offsets() {
        let short = [0u8; GSP_STATIC_INFO_MIN_SIZE];
        assert!(decode_gsp_static_info_r580(&short).is_err());

        let mut buf = [0u8; GSP_STATIC_INFO_R580_SIZE];
        buf[1388..1399].copy_from_slice(b"NVIDIA GB10");
        buf[1672..1680].copy_from_slice(&0xc121_c000u64.to_le_bytes());
        buf[1728..1732].copy_from_slice(&0xc200_0005u32.to_le_bytes());
        buf[1732..1736].copy_from_slice(&0xabcd_0080u32.to_le_bytes());
        buf[1736..1740].copy_from_slice(&0xabcd_2080u32.to_le_bytes());

        let info = decode_gsp_static_info_r580(&buf).unwrap();
        assert_eq!(info.fb_length, 0);
        assert_eq!(info.bar2_pde_base, 0xc121_c000);
        assert_eq!(info.h_internal_client, 0xc200_0005);
        assert_eq!(info.h_internal_device, 0xabcd_0080);
        assert_eq!(info.h_internal_subdevice, 0xabcd_2080);
        assert!(info.gpu_name.starts_with(b"NVIDIA GB10\0"));
    }
}
