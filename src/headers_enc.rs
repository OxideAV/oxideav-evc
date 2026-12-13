//! EVC parameter-set / slice-header **writers** (ISO/IEC 23094-1 §7.3)
//! for the Baseline-profile intra encoder — the field-for-field duals of
//! the [`crate::sps`] / [`crate::pps`] / [`crate::slice_header`] parsers.
//!
//! Scope (round 429 encoder bootstrap): the Baseline all-intra toolset —
//! every SPS tool flag zero (`sps_btt_flag == 0` infers the §7.4.3.1
//! defaults `CtbLog2SizeY = 6`, `MinCbLog2SizeY = 2`), 4:2:0, one tile,
//! IDR slices only. Every writer is pinned by a parse-back fixture
//! against the crate's own parser, which is the same code path the
//! registered decoder runs.

use oxideav_core::{Error, Result};

use crate::bitwriter::BitWriter;
use crate::nal::NalUnitType;

/// The encoder-side sequence configuration. Mirrors the subset of
/// [`crate::sps::Sps`] fields the Baseline intra encoder emits.
#[derive(Clone, Copy, Debug)]
pub struct EncSequenceConfig {
    pub width: u32,
    pub height: u32,
    /// `level_idc` to declare (30 = level 3.0 covers the CIF-class
    /// fixture sizes; callers with bigger frames should raise it).
    pub level_idc: u8,
    /// `BitDepthY == BitDepthC` (§7.4.3.1) — 8..=16; the writer emits
    /// `bit_depth_luma_minus8` / `bit_depth_chroma_minus8` from it.
    pub bit_depth: u32,
    /// `sps_cm_init_flag` (§7.4.3.1) — the §9.3.2.2 context-model
    /// initialization the round-431 encoder drives for its rate win.
    /// Annex A.3.2 requires `sps_cm_init_flag == 0` in the Baseline
    /// profile, so setting this switches the SPS to `profile_idc = 1`
    /// (Main) with `toolset_idc_h` carrying exactly the Table A.6
    /// binIdx-14 cm_init bit (`0x4000`; every other tool stays barred
    /// by the zero upper bound, and `toolset_idc_l = 0` keeps the
    /// lower bound permissive).
    pub cm_init: bool,
    /// `max_num_tid0_ref_pics` (§7.4.3.1, `sps_rpl_flag == 0`): how many
    /// past pictures the §8.3.3.2 marking keeps "used for reference"
    /// ahead of every picture — the reference-list depth a P/B slice can
    /// address. 1 is the round-431 single-reference stream; the value is
    /// bounded by 5.
    pub max_num_tid0_ref_pics: u32,
    /// §7.4.3.1 conformance-cropping right/bottom offsets in **luma
    /// samples** (round 452). `pic_width/height_in_luma_samples` must
    /// be integer multiples of `Max( MinCbSizeY, 8 ) = 8`, so a source
    /// of any other even geometry is coded padded and these offsets
    /// carve the true picture back out at output; the writer emits
    /// them divided by SubWidthC/SubHeightC (= 2 in 4:2:0), which is
    /// why odd offsets are unrepresentable. `(0, 0)` keeps
    /// `picture_cropping_flag = 0` — the historical SPS byte for byte.
    pub crop_right: u32,
    pub crop_bottom: u32,
    /// `sps_eipd_flag` (§7.4.3.1) — the 33-mode EIPD intra prediction
    /// with the §8.4.2 MPM / PIMS / rem-mode luma syntax and the §8.4.3
    /// `intra_chroma_pred_mode` (round 455). Main-profile only
    /// (Table A.6 binIdx 8, `0x100`): setting it forces `profile_idc =
    /// 1` even with `cm_init` off.
    pub eipd: bool,
    /// `sps_btt_flag` (§7.4.3.1) — the binary / ternary coding tree
    /// (round 458). The SPS then carries the explicit geometry
    /// `log2_ctu_size_minus5 = 1`, `log2_min_cb_size_minus2 = 0` and
    /// the three `log2_diff_*` fields at 0 (the [`crate::tree_enc`]
    /// constants: the same 64×64 CTU / 4×4 minimum CB the
    /// `sps_btt_flag == 0` defaults give, ternary splits from 16 to 64).
    /// Main-profile only (Table A.6 binIdx 0, `0x1`).
    pub btt: bool,
    /// `sps_iqt_flag` (§7.4.3.1) — the improved quantization /
    /// transform chain (round 458; Table A.6 binIdx 11, `0x800`).
    pub iqt: bool,
    /// `sps_ats_flag` (§7.4.3.1) — adaptive transform selection (round
    /// 458; Table A.6 binIdx 15, `0x8000`). §7.3.2.1 reads it only
    /// under `sps_iqt_flag == 1`, so `ats` requires `iqt`.
    pub ats: bool,
    /// `sps_adcc_flag` (§7.4.3.1) — advanced residual coding (round
    /// 458; Table A.6 binIdx 9, `0x200`). §7.3.2.1 reads it only under
    /// `sps_cm_init_flag == 1`, so `adcc` requires `cm_init`.
    pub adcc: bool,
    /// `sps_alf_flag` (§7.4.3.1) — the adaptive loop filter (round
    /// 458; Table A.6 binIdx 6, `0x40`). The slice headers then carry
    /// the §7.3.4 ALF block and access units may carry ALF APS NALs.
    pub alf: bool,
    /// `log2_sub_gop_length` (§7.4.3.1, round 458): 0 is the low-delay
    /// shape (`log2_ref_pic_gap_length = 0` follows); `n > 0` declares
    /// hierarchical sub-GOPs of `2^n` pictures — the §8.3.1 `DocOffset`
    /// POC derivation and the §8.3.3.2 eq. 169 marking then apply.
    pub log2_sub_gop_length: u32,
}

/// The §7.3.4 slice-header ALF block (present when `sps_alf_flag`).
/// `None` codes `slice_alf_enabled_flag = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceAlfFields {
    /// `slice_alf_map_flag`.
    pub map_flag: bool,
    /// `slice_alf_chroma_idc` (0..=3).
    pub chroma_idc: u32,
}

impl SliceAlfFields {
    /// The fields of a designed slice ([`crate::alf_enc::AlfSliceParams`]).
    pub fn of(p: &crate::alf_enc::AlfSliceParams) -> Option<Self> {
        p.luma_enabled.then_some(Self {
            map_flag: p.map_flag,
            chroma_idc: p.chroma_idc,
        })
    }
}

/// Write the §7.3.4 ALF block: `slice_alf_enabled_flag`, then under it
/// `slice_alf_luma_aps_id = 0`, `slice_alf_map_flag`,
/// `slice_alf_chroma_idc` and — for 4:2:0 with chroma on —
/// `slice_alf_chroma_aps_id = 0`.
fn write_slice_alf_block(w: &mut BitWriter, fields: Option<SliceAlfFields>) -> Result<()> {
    match fields {
        None => w.u1(false),
        Some(f) => {
            if f.chroma_idc > 3 {
                return Err(Error::invalid(
                    "evc enc slice header: slice_alf_chroma_idc > 3",
                ));
            }
            w.u1(true); // slice_alf_enabled_flag
            w.u(5, 0); // slice_alf_luma_aps_id
            w.u1(f.map_flag); // slice_alf_map_flag
            w.u(2, f.chroma_idc); // slice_alf_chroma_idc
            if f.chroma_idc > 0 {
                w.u(5, 0); // slice_alf_chroma_aps_id (ChromaArrayType 1)
            }
        }
    }
    Ok(())
}

/// Write the §7.3.2.1 SPS RBSP for the intra encoder configuration:
/// with `cm_init == false`, `profile_idc = 0` (Baseline) and every tool
/// flag 0; with `cm_init == true`, `profile_idc = 1` (Main, per the
/// Annex A.3.2 `sps_cm_init_flag == 0 only` Baseline constraint) with
/// `sps_cm_init_flag = 1` as the single enabled tool (Table A.6
/// `toolset_idc_h = 0x4000`) and the §7.3.2.1 conditional
/// `sps_adcc_flag` written 0 (the crate's §7.3.8.7 RLE residual layer).
///
/// With `sps_btt_flag == 0` the parser applies the §7.4.3.1 defaults
/// `log2_ctu_size_minus5 = 1` (64×64 CTU) and `log2_min_cb_size_minus2
/// = 0` (4×4 minimum CB) — exactly the geometry `slice_enc` walks.
pub fn write_sps_rbsp(cfg: &EncSequenceConfig) -> Result<Vec<u8>> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err(Error::invalid("evc enc sps: zero dimensions"));
    }
    if !cfg.width.is_multiple_of(8) || !cfg.height.is_multiple_of(8) {
        return Err(Error::invalid(format!(
            "evc enc sps: coded dimensions {}x{} must be multiples of Max( MinCbSizeY, 8 ) = 8              (§7.4.3.1) — pad and crop",
            cfg.width, cfg.height
        )));
    }
    if !cfg.crop_right.is_multiple_of(2) || !cfg.crop_bottom.is_multiple_of(2) {
        return Err(Error::invalid(
            "evc enc sps: crop offsets are signalled in SubWidthC/SubHeightC units (4:2:0: 2              luma samples) — odd luma offsets are unrepresentable",
        ));
    }
    if cfg.crop_right >= cfg.width || cfg.crop_bottom >= cfg.height {
        return Err(Error::invalid(
            "evc enc sps: crop exceeds the coded picture",
        ));
    }
    if cfg.width > crate::sps::MAX_DIMENSION || cfg.height > crate::sps::MAX_DIMENSION {
        return Err(Error::invalid("evc enc sps: dimensions exceed bound"));
    }
    if !(8..=16).contains(&cfg.bit_depth) {
        return Err(Error::invalid(format!(
            "evc enc sps: bit depth {} outside 8..=16",
            cfg.bit_depth
        )));
    }
    if cfg.log2_sub_gop_length > 5 {
        return Err(Error::invalid(format!(
            "evc enc sps: log2_sub_gop_length {} outside 0..=5 (§7.4.3.1)",
            cfg.log2_sub_gop_length
        )));
    }
    if cfg.max_num_tid0_ref_pics > 5 {
        return Err(Error::invalid(format!(
            "evc enc sps: max_num_tid0_ref_pics {} outside 0..=5 (§7.4.3.1)",
            cfg.max_num_tid0_ref_pics
        )));
    }
    let mut w = BitWriter::new();
    if cfg.ats && !cfg.iqt {
        return Err(Error::invalid(
            "evc enc sps: sps_ats_flag is only coded under sps_iqt_flag == 1 (§7.3.2.1)",
        ));
    }
    if cfg.adcc && !cfg.cm_init {
        return Err(Error::invalid(
            "evc enc sps: sps_adcc_flag is only coded under sps_cm_init_flag == 1 (§7.3.2.1)",
        ));
    }
    let main = cfg.cm_init || cfg.eipd || cfg.btt || cfg.iqt || cfg.ats || cfg.alf;
    // Table A.6: binIdx 14 = sps_cm_init_flag (0x4000), binIdx 8 =
    // sps_eipd_flag (0x100), binIdx 0 = sps_btt_flag (0x1), binIdx 11 =
    // sps_iqt_flag (0x800), binIdx 15 = sps_ats_flag (0x8000); Baseline
    // (A.3.2) requires toolset_idc_h = 0.
    let toolset_h = (if cfg.cm_init { 0x4000 } else { 0 })
        | (if cfg.eipd { 0x100 } else { 0 })
        | (if cfg.btt { 0x1 } else { 0 })
        | (if cfg.iqt { 0x800 } else { 0 })
        | (if cfg.ats { 0x8000 } else { 0 })
        | (if cfg.adcc { 0x200 } else { 0 })
        | (if cfg.alf { 0x40 } else { 0 });
    w.ue(0); // sps_seq_parameter_set_id
    w.u(8, u32::from(main)); // profile_idc: 0 Baseline / 1 Main (A.3.2/A.3.3)
    w.u(8, cfg.level_idc as u32); // level_idc
    w.u(32, toolset_h); // toolset_idc_h
    w.u(32, 0); // toolset_idc_l
    w.ue(1); // chroma_format_idc = 1 (4:2:0)
    w.ue(cfg.width); // pic_width_in_luma_samples
    w.ue(cfg.height); // pic_height_in_luma_samples
    w.ue(cfg.bit_depth - 8); // bit_depth_luma_minus8
    w.ue(cfg.bit_depth - 8); // bit_depth_chroma_minus8 (decoder requires ==)
    w.u1(cfg.btt); // sps_btt_flag (0 → CtbLog2SizeY=6, MinCbLog2SizeY=2 defaults)
    if cfg.btt {
        // §7.3.2.1: the explicit tree geometry (the tree_enc limits).
        w.ue(crate::tree_enc::BTT_LOG2_CTU_SIZE_MINUS5); // log2_ctu_size_minus5
        w.ue(crate::tree_enc::BTT_LOG2_MIN_CB_SIZE_MINUS2); // log2_min_cb_size_minus2
        w.ue(crate::tree_enc::BTT_LOG2_DIFF_CTU_MAX_14_CB_SIZE); // log2_diff_ctu_max_14_cb_size
        w.ue(crate::tree_enc::BTT_LOG2_DIFF_CTU_MAX_TT_CB_SIZE); // log2_diff_ctu_max_tt_cb_size
        w.ue(crate::tree_enc::BTT_LOG2_DIFF_MIN_CB_MIN_TT_CB_SIZE_MINUS2); // log2_diff_min_cb_min_tt_cb_size_minus2
    }
    w.u1(false); // sps_suco_flag
    w.u1(false); // sps_admvp_flag
    w.u1(cfg.eipd); // sps_eipd_flag
    if cfg.eipd {
        w.u1(false); // sps_ibc_flag (§7.3.2.1: present when sps_eipd_flag)
    }
    w.u1(cfg.cm_init); // sps_cm_init_flag
    if cfg.cm_init {
        w.u1(cfg.adcc); // sps_adcc_flag (§7.3.2.1: present when cm_init)
    }
    w.u1(cfg.iqt); // sps_iqt_flag
    if cfg.iqt {
        w.u1(cfg.ats); // sps_ats_flag (§7.3.2.1: present when sps_iqt_flag)
    }
    w.u1(false); // sps_addb_flag
    w.u1(cfg.alf); // sps_alf_flag
    w.u1(false); // sps_htdf_flag
    w.u1(false); // sps_rpl_flag
    w.u1(false); // sps_pocs_flag
    w.u1(false); // sps_dquant_flag
    w.u1(false); // sps_dra_flag
    // !sps_pocs_flag || !sps_rpl_flag → log2_sub_gop_length; == 0 →
    // log2_ref_pic_gap_length (all-intra stream: sub-GOP length 1).
    w.ue(cfg.log2_sub_gop_length); // log2_sub_gop_length
    if cfg.log2_sub_gop_length == 0 {
        w.ue(0); // log2_ref_pic_gap_length
    }
    // !sps_rpl_flag → max_num_tid0_ref_pics: the §8.3.3.2
    // marking depth (eq. 170 with RefPicGapLength 1 keeps the
    // most recent max_num_tid0_ref_pics pictures).
    w.ue(cfg.max_num_tid0_ref_pics);
    let cropping = cfg.crop_right != 0 || cfg.crop_bottom != 0;
    w.u1(cropping); // picture_cropping_flag
    if cropping {
        // §7.4.3.1: offsets in SubWidthC / SubHeightC units.
        w.ue(0); // picture_crop_left_offset
        w.ue(cfg.crop_right / 2); // picture_crop_right_offset
        w.ue(0); // picture_crop_top_offset
        w.ue(cfg.crop_bottom / 2); // picture_crop_bottom_offset
    }
    w.u1(false); // chroma_qp_table_present_flag (chroma_format_idc != 0)
    w.u1(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    Ok(w.into_bytes())
}

/// Write the §7.3.2.2 PPS RBSP: single tile, no DRA, no per-CU QP delta.
pub fn write_pps_rbsp() -> Result<Vec<u8>> {
    write_pps_rbsp_dqp(false)
}

/// [`write_pps_rbsp`] with `cu_qp_delta_enabled_flag` (round 483, the
/// adaptive-quantisation `cu_qp_delta` of [`crate::aq`]); when set, the
/// §7.3.2.2 `log2_cu_qp_delta_area_minus6` follows as `ue(0)` — only
/// consulted under `sps_dquant_flag == 1`, which the encoder's SPS
/// leaves 0.
pub fn write_pps_rbsp_dqp(cu_qp_delta_enabled: bool) -> Result<Vec<u8>> {
    let mut w = BitWriter::new();
    w.ue(0); // pps_pic_parameter_set_id
    w.ue(0); // pps_seq_parameter_set_id
    w.ue(0); // num_ref_idx_default_active_minus1[0]
    w.ue(0); // num_ref_idx_default_active_minus1[1]
    w.ue(0); // additional_lt_poc_lsb_len
    w.u1(false); // rpl1_idx_present_flag
    w.u1(true); // single_tile_in_pic_flag
    w.ue(0); // tile_id_len_minus1
    w.u1(false); // explicit_tile_id_flag
    w.u1(false); // pic_dra_enabled_flag
    w.u1(false); // arbitrary_slice_present_flag
    w.u1(false); // constrained_intra_pred_flag
    w.u1(cu_qp_delta_enabled); // cu_qp_delta_enabled_flag
    if cu_qp_delta_enabled {
        w.ue(0); // log2_cu_qp_delta_area_minus6
    }
    w.rbsp_trailing_bits();
    Ok(w.into_bytes())
}

/// The `slice_cb_qp_offset` / `slice_cr_qp_offset` the encoder signals
/// under `sps_iqt_flag` (round 458). The §8.7.1 ChromaQpTable of the
/// improved chain (Table 6) runs `QpC = qPi − 3` above 43 where the
/// Baseline Table 5 flattens toward 41, i.e. at the same slice QP the
/// improved chain quantizes chroma several steps coarser. The offset is
/// the smallest-magnitude value in `[−12, 0]` whose Table-6 `QpC` does
/// not exceed the Table-5 `QpC` of the plain slice QP — the same
/// luma/chroma balance the Baseline chain codes at, so the tool gains
/// measure as such and the chroma planes keep their quality. `0` under
/// `sps_iqt_flag == 0` (the historical headers byte for byte).
pub fn iqt_chroma_qp_offset(slice_qp: i32, sps_iqt_flag: bool) -> i32 {
    if !sps_iqt_flag {
        return 0;
    }
    let target = crate::dra::table5_qp_c(slice_qp.clamp(0, 57));
    (-12..=0)
        .rev()
        .find(|&off| crate::dra::table6_qp_c((slice_qp + off).clamp(0, 57)) <= target)
        .unwrap_or(-12)
}

/// Write the §7.3.4 slice header for a Baseline IDR slice (single tile,
/// no ALF/ADDB/RPL fields under the all-zero SPS toolset), then pad to
/// the byte boundary — `slice_data()` starts byte-aligned (§7.4.5).
/// Returns the header bytes; the caller appends the CABAC payload.
/// `deblock` sets `slice_deblocking_filter_flag` (with the Baseline
/// `sps_addb_flag == 0` no alpha/beta offsets follow).
pub fn write_idr_slice_header(slice_qp: u32, deblock: bool) -> Result<Vec<u8>> {
    write_idr_slice_header_with(slice_qp, deblock, 0, 0)
}

/// [`write_idr_slice_header`] with explicit `slice_cb_qp_offset` /
/// `slice_cr_qp_offset` (§7.4.5: −12..=12; round 458).
pub fn write_idr_slice_header_with(
    slice_qp: u32,
    deblock: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
) -> Result<Vec<u8>> {
    write_idr_slice_header_alf(slice_qp, deblock, cb_qp_offset, cr_qp_offset, false, None)
}

/// [`write_idr_slice_header_with`] under an `sps_alf_flag` SPS: with
/// `sps_alf` the §7.3.4 ALF block is written from `alf` (round 458).
pub fn write_idr_slice_header_alf(
    slice_qp: u32,
    deblock: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    sps_alf: bool,
    alf: Option<SliceAlfFields>,
) -> Result<Vec<u8>> {
    if !(-12..=12).contains(&cb_qp_offset) || !(-12..=12).contains(&cr_qp_offset) {
        return Err(Error::invalid(
            "evc enc slice header: chroma QP offsets outside −12..=12 (§7.4.5)",
        ));
    }
    if slice_qp > 51 {
        return Err(Error::invalid(format!(
            "evc enc slice header: slice_qp {slice_qp} > 51"
        )));
    }
    let mut w = BitWriter::new();
    w.ue(0); // slice_pic_parameter_set_id
    w.ue(2); // slice_type = I (§7.4.5: IDR must be 2)
    w.u1(false); // no_output_of_prior_pics_flag
    if sps_alf {
        write_slice_alf_block(&mut w, alf)?;
    }
    w.u1(deblock); // slice_deblocking_filter_flag
    w.u(6, slice_qp); // slice_qp
    w.se(cb_qp_offset); // slice_cb_qp_offset
    w.se(cr_qp_offset); // slice_cr_qp_offset
    w.align_to_byte_zero(); // byte_alignment() before slice_data()
    Ok(w.into_bytes())
}

/// Write the §7.3.4 slice header for a Baseline **P** slice under the
/// encoder's SPS/PPS shape (single tile, `sps_pocs_flag == 0`,
/// `sps_rpl_flag == 0`, `sps_admvp_flag == 0`, `sps_alf_flag == 0`):
/// after `slice_type = 1` (P) no POC and no RPL fields follow — the
/// decoder derives POC as coding order and builds L0 implicitly from
/// the highest-POC DPB picture — then
/// `num_ref_idx_active_override_flag = 0` (the PPS default
/// `num_ref_idx_default_active_minus1[0] = 0` → one active reference),
/// the deblocking flag, `slice_qp` and the chroma QP offsets, padded to
/// the byte boundary (§7.4.5: `slice_data()` starts byte-aligned).
pub fn write_p_slice_header(slice_qp: u32, deblock: bool) -> Result<Vec<u8>> {
    write_inter_slice_header(false, [1, 0], slice_qp, deblock)
}

/// Write the §7.3.4 slice header for a Baseline **P or B** slice with
/// `num_active[ i ]` pictures in `RefPicList[ i ]` (round 452). The
/// PPS defaults are `num_ref_idx_default_active_minus1[ i ] = 0`, so
/// a single-picture list rides `num_ref_idx_active_override_flag = 0`
/// (the byte-identical round-431 P header) and a deeper list sets the
/// override with `num_ref_idx_active_minus1[ i ] = num_active[ i ] − 1`
/// (both lists for B, list 0 only for P). Under `sps_admvp_flag == 0`
/// no `temporal_mvp_assigned_flag` group follows: `col_pic_list_idx`
/// is inferred 0 (P) / 1 (B) and `col_pic_ref_idx` 0 (§7.4.5), i.e.
/// `ColPic = RefPicList1[ 0 ]` on a B slice.
pub fn write_inter_slice_header(
    slice_is_b: bool,
    num_active: [u32; 2],
    slice_qp: u32,
    deblock: bool,
) -> Result<Vec<u8>> {
    write_inter_slice_header_with(slice_is_b, num_active, slice_qp, deblock, 0, 0)
}

/// [`write_inter_slice_header`] with explicit chroma QP offsets (round
/// 458).
pub fn write_inter_slice_header_with(
    slice_is_b: bool,
    num_active: [u32; 2],
    slice_qp: u32,
    deblock: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
) -> Result<Vec<u8>> {
    write_inter_slice_header_alf(
        slice_is_b,
        num_active,
        slice_qp,
        deblock,
        cb_qp_offset,
        cr_qp_offset,
        false,
        None,
    )
}

/// [`write_inter_slice_header_with`] under an `sps_alf_flag` SPS (round
/// 458): the §7.3.4 ALF block follows `slice_type`, before the
/// reference-list override.
#[allow(clippy::too_many_arguments)]
pub fn write_inter_slice_header_alf(
    slice_is_b: bool,
    num_active: [u32; 2],
    slice_qp: u32,
    deblock: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    sps_alf: bool,
    alf: Option<SliceAlfFields>,
) -> Result<Vec<u8>> {
    if !(-12..=12).contains(&cb_qp_offset) || !(-12..=12).contains(&cr_qp_offset) {
        return Err(Error::invalid(
            "evc enc slice header: chroma QP offsets outside −12..=12 (§7.4.5)",
        ));
    }
    if slice_qp > 51 {
        return Err(Error::invalid(format!(
            "evc enc slice header: slice_qp {slice_qp} > 51"
        )));
    }
    let lists = if slice_is_b { 2 } else { 1 };
    for &n in num_active.iter().take(lists) {
        if !(1..=15).contains(&n) {
            return Err(Error::invalid(format!(
                "evc enc slice header: NumRefIdxActive {n} outside 1..=15 (§7.4.5)"
            )));
        }
    }
    let mut w = BitWriter::new();
    w.ue(0); // slice_pic_parameter_set_id
    w.ue(if slice_is_b { 0 } else { 1 }); // slice_type: B = 0, P = 1 (Table 8)
    if sps_alf {
        write_slice_alf_block(&mut w, alf)?;
    }
    let override_flag = num_active.iter().take(lists).any(|&n| n > 1);
    w.u1(override_flag); // num_ref_idx_active_override_flag
    if override_flag {
        for &n in num_active.iter().take(lists) {
            w.ue(n - 1); // num_ref_idx_active_minus1[ i ]
        }
    }
    w.u1(deblock); // slice_deblocking_filter_flag
    w.u(6, slice_qp); // slice_qp
    w.se(cb_qp_offset); // slice_cb_qp_offset
    w.se(cr_qp_offset); // slice_cr_qp_offset
    w.align_to_byte_zero(); // byte_alignment() before slice_data()
    Ok(w.into_bytes())
}

/// Wrap an RBSP in the 2-byte §7.3.1.2 NAL header plus the Annex B
/// 4-byte big-endian `nal_unit_length` prefix, appending to `out`
/// (`nuh_temporal_id = 0`).
pub fn append_length_prefixed_nal(out: &mut Vec<u8>, nut: NalUnitType, rbsp: &[u8]) {
    append_length_prefixed_nal_tid(out, nut, 0, rbsp)
}

/// [`append_length_prefixed_nal`] with an explicit `nuh_temporal_id`
/// (round 458 hierarchical sub-GOPs).
pub fn append_length_prefixed_nal_tid(
    out: &mut Vec<u8>,
    nut: NalUnitType,
    temporal_id: u8,
    rbsp: &[u8],
) {
    let nut_plus1 = (nut.as_u8() as u16) + 1;
    // forbidden_zero_bit(1) | nal_unit_type_plus1(6) | nuh_temporal_id(3)
    // | nuh_reserved_zero_5bits(5) | nuh_extension_flag(1), MSB-first.
    let hdr_word: u16 = ((nut_plus1 & 0x3F) << 9) | ((u16::from(temporal_id) & 0x7) << 6);
    let hdr = [(hdr_word >> 8) as u8, (hdr_word & 0xFF) as u8];
    let len = (2 + rbsp.len()) as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(rbsp);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nal;

    /// SPS writer → SPS parser: every consumed field lands where the
    /// encoder put it, and the §7.4.3.1 sps_btt_flag == 0 defaults give
    /// the 64×64 CTU / 4×4 min-CB geometry.
    #[test]
    fn sps_parse_back() {
        let cfg = EncSequenceConfig {
            width: 176,
            height: 144,
            level_idc: 30,
            bit_depth: 8,
            cm_init: false,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: false,
            btt: false,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let rbsp = write_sps_rbsp(&cfg).unwrap();
        let sps = crate::sps::parse(&rbsp).expect("own SPS must parse");
        assert_eq!(sps.sps_seq_parameter_set_id, 0);
        assert_eq!(sps.profile_idc, 0, "Baseline profile_idc");
        assert_eq!(sps.level_idc, 30);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.pic_width_in_luma_samples, 176);
        assert_eq!(sps.pic_height_in_luma_samples, 144);
        assert_eq!(sps.bit_depth_y(), 8);
        assert_eq!(sps.bit_depth_c(), 8);
        assert!(!sps.sps_btt_flag);
        assert_eq!(sps.log2_ctu_size_minus5, 1, "§7.4.3.1 default CTU 64");
        assert_eq!(sps.log2_min_cb_size_minus2, 0, "§7.4.3.1 default min CB 4");
        for (name, flag) in [
            ("suco", sps.sps_suco_flag),
            ("admvp", sps.sps_admvp_flag),
            ("eipd", sps.sps_eipd_flag),
            ("cm_init", sps.sps_cm_init_flag),
            ("iqt", sps.sps_iqt_flag),
            ("ats", sps.sps_ats_flag),
            ("addb", sps.sps_addb_flag),
            ("alf", sps.sps_alf_flag),
            ("htdf", sps.sps_htdf_flag),
            ("rpl", sps.sps_rpl_flag),
            ("pocs", sps.sps_pocs_flag),
            ("dquant", sps.sps_dquant_flag),
            ("dra", sps.sps_dra_flag),
            ("ibc", sps.sps_ibc_flag),
        ] {
            assert!(!flag, "sps_{name}_flag must be 0 in the Baseline SPS");
        }
        assert!(!sps.picture_cropping_flag);
        assert!(!sps.vui_parameters_present_flag);
    }

    /// 10-bit SPS parse-back: the bit-depth fields land where the
    /// encoder put them; out-of-range depths are refused.
    /// Round 455: the EIPD SPS shape — Main profile with the Table A.6
    /// binIdx-8 toolset bit, `sps_eipd_flag = 1`, the conditional
    /// `sps_ibc_flag = 0`, parsed back by the crate's SPS reader.
    #[test]
    fn sps_parse_back_eipd() {
        for &cm_init in &[false, true] {
            let cfg = EncSequenceConfig {
                width: 64,
                height: 48,
                level_idc: 30,
                bit_depth: 8,
                cm_init,
                max_num_tid0_ref_pics: 1,
                crop_right: 0,
                crop_bottom: 0,
                eipd: true,
                btt: false,
                iqt: false,
                ats: false,
                adcc: false,
                alf: false,
                log2_sub_gop_length: 0,
            };
            let rbsp = write_sps_rbsp(&cfg).unwrap();
            let sps = crate::sps::parse(&rbsp).unwrap();
            assert_eq!(sps.profile_idc, 1, "EIPD is Main-profile only");
            assert!(sps.sps_eipd_flag);
            assert!(!sps.sps_ibc_flag);
            assert_eq!(sps.sps_cm_init_flag, cm_init);
            assert_eq!(
                sps.toolset_idc_h,
                0x100 | if cm_init { 0x4000 } else { 0 },
                "Table A.6 bits"
            );
        }
    }

    /// Round 458: the BTT SPS shape — Main profile with the Table A.6
    /// binIdx-0 bit, `sps_btt_flag = 1` and the explicit tree geometry,
    /// parsed back into the same `CodingTreeGates` the encoder's tree
    /// search assumed.
    #[test]
    fn sps_parse_back_btt() {
        let cfg = EncSequenceConfig {
            width: 64,
            height: 48,
            level_idc: 30,
            bit_depth: 8,
            cm_init: true,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: true,
            btt: true,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&cfg).unwrap()).unwrap();
        assert_eq!(sps.profile_idc, 1);
        assert!(sps.sps_btt_flag);
        assert_eq!(sps.toolset_idc_h, 0x4101);
        // Round 458: IQT + ATS ride the same shape (binIdx 11 / 15).
        let with_ats = EncSequenceConfig {
            iqt: true,
            ats: true,
            ..cfg
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&with_ats).unwrap()).unwrap();
        assert!(sps.sps_iqt_flag && sps.sps_ats_flag);
        assert_eq!(sps.toolset_idc_h, 0x4101 | 0x800 | 0x8000);
        let with_adcc = EncSequenceConfig { adcc: true, ..cfg };
        let sps = crate::sps::parse(&write_sps_rbsp(&with_adcc).unwrap()).unwrap();
        assert!(sps.sps_adcc_flag);
        assert_eq!(sps.toolset_idc_h, 0x4101 | 0x200);
        assert!(
            write_sps_rbsp(&EncSequenceConfig {
                cm_init: false,
                adcc: true,
                ..cfg
            })
            .is_err()
        );
        assert!(
            write_sps_rbsp(&EncSequenceConfig {
                iqt: false,
                ats: true,
                ..cfg
            })
            .is_err()
        );
        assert_eq!(sps.log2_ctu_size_minus5, 1);
        assert_eq!(sps.log2_min_cb_size_minus2, 0);
        let gates = crate::slice_data::CodingTreeGates::from_sps(&sps);
        let geom = crate::tree_enc::TreeGeometry::encoder(64, 48, true);
        assert_eq!(gates.btt_limits, geom.btt.unwrap());
        assert!(!gates.sps_suco_flag && !gates.sps_admvp_flag);
        // The Baseline-shape writer is byte-identical to before.
        let off = EncSequenceConfig {
            btt: false,
            cm_init: false,
            eipd: false,
            ..cfg
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&off).unwrap()).unwrap();
        assert_eq!(sps.profile_idc, 0);
        assert!(!sps.sps_btt_flag);
    }

    #[test]
    fn sps_parse_back_10bit() {
        let cfg = EncSequenceConfig {
            width: 64,
            height: 64,
            level_idc: 30,
            bit_depth: 10,
            cm_init: false,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: false,
            btt: false,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&cfg).unwrap()).unwrap();
        assert_eq!(sps.bit_depth_y(), 10);
        assert_eq!(sps.bit_depth_c(), 10);
        let bad = EncSequenceConfig {
            bit_depth: 17,
            ..cfg
        };
        assert!(write_sps_rbsp(&bad).is_err());
    }

    /// PPS writer → PPS parser.
    #[test]
    fn pps_parse_back() {
        let rbsp = write_pps_rbsp().unwrap();
        let pps = crate::pps::parse(&rbsp).expect("own PPS must parse");
        assert_eq!(pps.pps_pic_parameter_set_id, 0);
        assert_eq!(pps.pps_seq_parameter_set_id, 0);
        assert!(pps.single_tile_in_pic_flag);
        assert!(!pps.cu_qp_delta_enabled_flag);
        assert!(!pps.pic_dra_enabled_flag);
        assert!(!pps.arbitrary_slice_present_flag);
        assert!(!pps.constrained_intra_pred_flag);
        assert!(!pps.rpl1_idx_present_flag);
    }

    /// Slice-header writer → the full §7.3.4 parser (the registered
    /// decoder's path), driven with the exact SPS/PPS context the other
    /// two writers produce. The header must land byte-aligned.
    #[test]
    fn idr_slice_header_parse_back() {
        let cfg = EncSequenceConfig {
            width: 64,
            height: 64,
            level_idc: 30,
            bit_depth: 8,
            cm_init: false,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: false,
            btt: false,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&cfg).unwrap()).unwrap();
        let pps = crate::pps::parse(&write_pps_rbsp().unwrap()).unwrap();
        let ctx = crate::slice_header::SliceParseContext {
            single_tile_in_pic_flag: pps.single_tile_in_pic_flag,
            arbitrary_slice_present_flag: pps.arbitrary_slice_present_flag,
            tile_id_len_minus1: pps.tile_id_len_minus1,
            num_tile_columns_minus1: pps.num_tile_columns_minus1,
            num_tile_rows_minus1: pps.num_tile_rows_minus1,
            sps_pocs_flag: sps.sps_pocs_flag,
            sps_rpl_flag: sps.sps_rpl_flag,
            sps_alf_flag: sps.sps_alf_flag,
            sps_mmvd_flag: sps.sps_mmvd_flag,
            sps_admvp_flag: sps.sps_admvp_flag,
            sps_addb_flag: sps.sps_addb_flag,
            log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
            chroma_array_type: sps.chroma_array_type(),
            num_ref_pic_lists_in_sps_l0: sps.num_ref_pic_lists_in_sps_l0,
            num_ref_pic_lists_in_sps_l1: sps.num_ref_pic_lists_in_sps_l1,
            rpl1_idx_present_flag: pps.rpl1_idx_present_flag,
            long_term_ref_pics_flag: sps.long_term_ref_pics_flag,
            additional_lt_poc_lsb_len: pps.additional_lt_poc_lsb_len,
        };
        let hdr_bytes = write_idr_slice_header(27, false).unwrap();
        let mut br = crate::bitreader::BitReader::new(&hdr_bytes);
        let hdr = crate::slice_header::parse_consume(&mut br, nal::NalUnitType::Idr, &ctx).unwrap();
        assert_eq!(hdr.slice_pic_parameter_set_id, 0);
        assert_eq!(hdr.slice_qp, 27);
        assert_eq!(hdr.slice_cb_qp_offset, 0);
        assert_eq!(hdr.slice_cr_qp_offset, 0);
        assert!(!hdr.slice_deblocking_filter_flag);
        br.align_to_byte();
        assert_eq!(
            br.bit_position() as usize,
            hdr_bytes.len() * 8,
            "header must occupy the whole padded byte span"
        );
    }

    /// Round 458: the IQT chroma offset keeps Table 6 at or under the
    /// Table-5 chroma QP of the plain slice QP, is 0 without IQT, and
    /// round-trips through the header parser.
    #[test]
    fn iqt_chroma_offset_matches_baseline_balance() {
        for qp in 0..=51 {
            assert_eq!(iqt_chroma_qp_offset(qp, false), 0);
            let off = iqt_chroma_qp_offset(qp, true);
            assert!((-12..=0).contains(&off), "qp {qp}: {off}");
            let t5 = crate::dra::table5_qp_c(qp);
            let t6 = crate::dra::table6_qp_c(qp + off);
            assert!(
                t6 <= t5,
                "qp {qp}: Table 6 {t6} at offset {off} > Table 5 {t5}"
            );
            if off < 0 && qp + off < 57 {
                assert!(
                    crate::dra::table6_qp_c(qp + off + 1) > t5,
                    "qp {qp}: offset {off} is not the smallest"
                );
            }
        }
        // Table 5 gives QpC(32) = 30 and QpC(50) = 39. Table 6 reaches 30 at
        // qPi 31 and 39 at qPi 41.
        assert_eq!(iqt_chroma_qp_offset(32, true), -1);
        assert_eq!(iqt_chroma_qp_offset(50, true), -9);
        let hdr = write_idr_slice_header_with(30, false, -3, -5).unwrap();
        let cfg = EncSequenceConfig {
            width: 64,
            height: 64,
            level_idc: 30,
            bit_depth: 8,
            cm_init: false,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: false,
            btt: false,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let sps = crate::sps::parse(&write_sps_rbsp(&cfg).unwrap()).unwrap();
        let pps = crate::pps::parse(&write_pps_rbsp().unwrap()).unwrap();
        let ctx = crate::slice_header::SliceParseContext {
            single_tile_in_pic_flag: pps.single_tile_in_pic_flag,
            arbitrary_slice_present_flag: pps.arbitrary_slice_present_flag,
            tile_id_len_minus1: pps.tile_id_len_minus1,
            num_tile_columns_minus1: pps.num_tile_columns_minus1,
            num_tile_rows_minus1: pps.num_tile_rows_minus1,
            sps_pocs_flag: sps.sps_pocs_flag,
            sps_rpl_flag: sps.sps_rpl_flag,
            sps_alf_flag: sps.sps_alf_flag,
            sps_mmvd_flag: sps.sps_mmvd_flag,
            sps_admvp_flag: sps.sps_admvp_flag,
            sps_addb_flag: sps.sps_addb_flag,
            log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
            chroma_array_type: sps.chroma_array_type(),
            num_ref_pic_lists_in_sps_l0: sps.num_ref_pic_lists_in_sps_l0,
            num_ref_pic_lists_in_sps_l1: sps.num_ref_pic_lists_in_sps_l1,
            rpl1_idx_present_flag: pps.rpl1_idx_present_flag,
            long_term_ref_pics_flag: sps.long_term_ref_pics_flag,
            additional_lt_poc_lsb_len: pps.additional_lt_poc_lsb_len,
        };
        let mut br = crate::bitreader::BitReader::new(&hdr);
        let parsed =
            crate::slice_header::parse_consume(&mut br, nal::NalUnitType::Idr, &ctx).unwrap();
        assert_eq!(parsed.slice_cb_qp_offset, -3);
        assert_eq!(parsed.slice_cr_qp_offset, -5);
        assert!(write_idr_slice_header_with(30, false, -13, 0).is_err());
    }

    /// Out-of-range slice QP is refused.
    #[test]
    fn slice_header_rejects_bad_qp() {
        assert!(write_idr_slice_header(52, false).is_err());
        // The deblock flag round-trips (its parse is covered by the
        // registered-decoder e2e; here just shape-check the bit).
        let with = write_idr_slice_header(20, true).unwrap();
        let without = write_idr_slice_header(20, false).unwrap();
        assert_ne!(with, without);
    }

    /// NAL wrapping matches the crate's own length-prefixed iterator and
    /// `probe` recovers the SPS summary.
    #[test]
    fn nal_wrap_and_probe() {
        let cfg = EncSequenceConfig {
            width: 320,
            height: 240,
            level_idc: 30,
            bit_depth: 8,
            cm_init: false,
            max_num_tid0_ref_pics: 1,
            crop_right: 0,
            crop_bottom: 0,
            eipd: false,
            btt: false,
            iqt: false,
            ats: false,
            adcc: false,
            alf: false,
            log2_sub_gop_length: 0,
        };
        let mut bs = Vec::new();
        append_length_prefixed_nal(
            &mut bs,
            nal::NalUnitType::Sps,
            &write_sps_rbsp(&cfg).unwrap(),
        );
        append_length_prefixed_nal(&mut bs, nal::NalUnitType::Pps, &write_pps_rbsp().unwrap());
        let nals = nal::iter_length_prefixed(&bs).unwrap();
        assert_eq!(nals.len(), 2);
        assert_eq!(nals[0].header.nal_unit_type, nal::NalUnitType::Sps);
        assert_eq!(nals[1].header.nal_unit_type, nal::NalUnitType::Pps);
        assert_eq!(nals[0].header.nuh_temporal_id, 0);
        let info = crate::probe(&bs).expect("probe must find the SPS");
        assert_eq!(info.width, 320);
        assert_eq!(info.height, 240);
        assert_eq!(info.profile_idc, 0);
        assert_eq!(info.chroma_format_idc, 1);
    }
}
