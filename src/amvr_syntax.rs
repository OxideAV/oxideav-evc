//! §7.3.8.4 AMVR + inter-mode-gating CABAC syntax.
//!
//! This module reads the §7.3.8.4 non-skip inter-CU mode-gating group
//! (spec lines 2878-2884) that precedes the MMVD / affine / explicit-MVD
//! paths:
//!
//! ```text
//!   if( sps_amvr_flag )
//!       amvr_idx[ x0 ][ y0 ]                          ae(v)
//!   if( slice_type == B && sps_admvp_flag == 0 )
//!       direct_mode_flag[ x0 ][ y0 ]                  ae(v)
//!   else if( sps_admvp_flag == 1 ) {
//!       if( amvr_idx[ x0 ][ y0 ] == 0 )
//!           merge_mode_flag[ x0 ][ y0 ]               ae(v)
//!       …
//!   }
//! ```
//!
//! * `amvr_idx` — TR cMax=4, per-bin ctxInc 0,1,2,3 (Table 67); selects
//!   the adaptive motion-vector resolution. Its derivation (eq. 145 MVD
//!   shift + eqs. 645/646 MVP round) lives in [`crate::inter`]; this
//!   module is the syntax read.
//! * `merge_mode_flag` — FL cMax=1, ctxInc 0 (Table 70); present only on
//!   the `sps_admvp_flag == 1` path when `amvr_idx == 0`. An absent flag
//!   defaults to 0 (§7.4.9.4).
//! * `direct_mode_flag` — FL cMax=1, ctxInc 0 (Table 68); the
//!   `sps_admvp_flag == 0` B-slice direct-mode gate.
//!
//! Both initialization modes use the same per-bin increments.
//!
//! All clause / equation / table numbers cite ISO/IEC 23094-1:2020(E).

use oxideav_core::Result;

use crate::cabac::CabacEngine;
use crate::cabac_init::MainCtxTable;
use crate::eipd_syntax::EipdCtx;
use crate::inter::{
    AMVR_IDX_MAX, BI_PRED_IDX_MAX, amvr_idx_ctx_inc, bi_pred_idx_ctx_inc, inter_pred_idc_c_max,
    inter_pred_idc_ctx_inc, merge_idx_c_max, merge_idx_ctx_inc,
};

/// Per-element read counters for the §7.3.8.4 inter-mode-gating group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterModeGateStats {
    pub amvr_idx_bins: u32,
    pub merge_mode_flag_bins: u32,
    pub direct_mode_flag_bins: u32,
    pub merge_idx_bins: u32,
    pub inter_pred_idc_bins: u32,
    pub bi_pred_idx_bins: u32,
}

/// `(ctxTable, ctxIdx)` for a single-context element (identical
/// Table-95 ctxInc rule under both entropy shapes).
fn ctx1(ctx: EipdCtx, table: MainCtxTable, ctx_inc: usize) -> (usize, usize) {
    ctx.resolve_same(table, ctx_inc)
}

/// §7.3.8.4 + Table 67 — read `amvr_idx` (TR cMax=4, per-bin ctxInc
/// 0,1,2,3 via [`crate::inter::amvr_idx_ctx_inc`]).
///
/// The caller must have established `sps_amvr_flag == 1`. Returns the
/// resolved index in `0..=4` (`0` = 1/4-pel … `4` = 4-pel) which feeds the
/// §8.5 eq.-145 MVD shift + eqs.-645/646 MVP round in [`crate::inter`].
pub fn read_amvr_idx(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut InterModeGateStats,
) -> Result<u32> {
    // Table 95: per-bin ctxInc rule is the same under both entropy shapes.
    let table = ctx.table(MainCtxTable::AmvrIdx);
    let off = ctx.offset(MainCtxTable::AmvrIdx);
    let mut bins = 0u32;
    let v = eng.decode_tr_regular(AMVR_IDX_MAX, 0, table, |bin_idx| {
        bins += 1;
        off + amvr_idx_ctx_inc(bin_idx).unwrap_or(0)
    })?;
    stats.amvr_idx_bins += bins;
    Ok(v)
}

/// §7.3.8.4 + Table 70 — read `merge_mode_flag` (FL cMax=1, ctxInc 0).
///
/// Call this only when `sps_admvp_flag == 1` and `amvr_idx == 0`.
/// Otherwise infer 0 without consuming a bin (§7.4.9.4).
pub fn read_merge_mode_flag(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut InterModeGateStats,
) -> Result<bool> {
    let (t, i) = ctx1(ctx, MainCtxTable::MergeModeFlag, 0);
    let v = eng.decode_decision(t, i)? != 0;
    stats.merge_mode_flag_bins += 1;
    Ok(v)
}

/// §7.3.8.4 + Table 68 — read `direct_mode_flag` (FL cMax=1, ctxInc 0).
///
/// The `sps_admvp_flag == 0` B-slice direct-mode gate; the caller applies
/// the `slice_type == B && sps_admvp_flag == 0` presence condition.
pub fn read_direct_mode_flag(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut InterModeGateStats,
) -> Result<bool> {
    let (t, i) = ctx1(ctx, MainCtxTable::DirectModeFlag, 0);
    let v = eng.decode_decision(t, i)? != 0;
    stats.direct_mode_flag_bins += 1;
    Ok(v)
}

/// Read the regular merge index for a skip or merge CU (§7.3.8.4).
///
/// The block area limits the available candidates to four or six
/// (§8.5.2.3.1). Both editions of AFF_D use the same five-bin truncated
/// unary code for both sizes. In particular, index 3 on a 4×8 block
/// consumes `1110`, including the final zero. Applying the smaller
/// Table 91 limit to the bin string would leave that zero for the next CU.
pub fn read_merge_idx(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    n_cb_w: u32,
    n_cb_h: u32,
    stats: &mut InterModeGateStats,
) -> Result<u32> {
    let table = ctx.table(MainCtxTable::MergeIdx);
    let off = ctx.offset(MainCtxTable::MergeIdx);
    let max_index = merge_idx_c_max(n_cb_w, n_cb_h);
    let mut bins = 0u32;
    let v = eng.decode_tr_regular(crate::inter::MERGE_IDX_MAX, 0, table, |bin_idx| {
        bins += 1;
        off + merge_idx_ctx_inc(bin_idx).unwrap_or(0)
    })?;
    stats.merge_idx_bins += bins;
    if v > max_index {
        return Err(oxideav_core::Error::invalid(
            "evc: merge index exceeds the candidate list for this block",
        ));
    }
    Ok(v)
}

/// Read the Table 12 prediction direction for a B slice.
///
/// Table 69 has a context for the bi-prediction decision and one for
/// list selection. Small ADMVP blocks (width + height ≤ 12 luma samples)
/// skip the first decision and retain the list context, as in AFF_D.
pub fn read_inter_pred_idc(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    sps_admvp_flag: bool,
    n_cb_w: u32,
    n_cb_h: u32,
    stats: &mut InterModeGateStats,
) -> Result<u32> {
    let table = ctx.table(MainCtxTable::InterPredIdc);
    let off = ctx.offset(MainCtxTable::InterPredIdc);
    let c_max = inter_pred_idc_c_max(sps_admvp_flag, n_cb_w, n_cb_h);
    let first_ctx = u32::from(c_max == 1);
    let mut bins = 0u32;
    let v = eng.decode_tr_regular(c_max, 0, table, |bin_idx| {
        bins += 1;
        off + inter_pred_idc_ctx_inc(first_ctx + bin_idx).unwrap_or(0)
    })?;
    stats.inter_pred_idc_bins += bins;
    Ok(crate::inter::inter_pred_direction(v, c_max))
}

/// Read `bi_pred_idx` with the two Table 71 contexts.
///
/// Table 91 specifies truncated Rice coding with cMax 2. ISO/IEC 23094-4
/// ADMVP_B, ADMVP_D and MMVD_C use the complemented prefix for this
/// element. The codes for 0, 1 and 2 are `1`, `01` and `00`, respectively.
/// A one-run prefix would consume the first MVD bin for index zero.
///
/// Present only on the `sps_admvp_flag == 1` explicit-AMVP path when
/// `inter_pred_idc == PRED_BI` (spec line 2988); the caller applies that
/// gate. Under §7.4.9.4 a value of 0 signals both MVDs, 1 omits the
/// list-0 MVD and 2 omits the list-1 MVD. Either nonzero value also
/// omits both reference indices. An absent `bi_pred_idx` defaults to 0.
pub fn read_bi_pred_idx(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut InterModeGateStats,
) -> Result<u32> {
    let table = ctx.table(MainCtxTable::BiPredIdx);
    let off = ctx.offset(MainCtxTable::BiPredIdx);
    for idx in 0..BI_PRED_IDX_MAX {
        let inc = bi_pred_idx_ctx_inc(idx)?;
        stats.bi_pred_idx_bins += 1;
        if eng.decode_decision(table, off + inc)? != 0 {
            return Ok(idx);
        }
    }
    Ok(BI_PRED_IDX_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::CabacEncoder;

    /// Encode a single syntax element with the per-bin Table 95 indices.
    fn regular_bins_ctx(bins: &[(usize, u8)]) -> Vec<u8> {
        let mut enc = CabacEncoder::new();
        for &(idx, b) in bins {
            enc.encode_decision(0, idx, b);
        }
        enc.encode_terminate(true);
        enc.finish()
    }

    /// Encode a TR-cMax-4 value as the bin string the
    /// cm_init=false decoder reads (per-bin ctxIdx = binIdx), padded with
    /// trailing 0s so the range coder has enough renormalisation headroom
    /// for the final prefix bin.
    fn amvr_bins(value: u32) -> Vec<u8> {
        let mut bins: Vec<(usize, u8)> = (0..value as usize).map(|b| (b, 1u8)).collect();
        if value < AMVR_IDX_MAX {
            bins.push((value as usize, 0u8));
        }
        // Renormalisation padding.
        bins.extend_from_slice(&[(0, 0), (0, 0), (0, 0), (0, 0)]);
        regular_bins_ctx(&bins)
    }

    /// amvr_idx TR cMax=4, value 0 (1/4-pel): a single leading-0 bin.
    #[test]
    fn amvr_idx_zero_single_bin() {
        let bs = amvr_bins(0);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let v = read_amvr_idx(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(v, 0);
        assert_eq!(stats.amvr_idx_bins, 1);
    }

    /// amvr_idx TR value 2 (integer-pel): "1 1 0" → three bins.
    #[test]
    fn amvr_idx_two() {
        let bs = amvr_bins(2);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let v = read_amvr_idx(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(v, 2);
        assert_eq!(stats.amvr_idx_bins, 3);
    }

    /// amvr_idx TR value 3 (2-pel): "1 1 1 0" → four bins.
    #[test]
    fn amvr_idx_three() {
        let bs = amvr_bins(3);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let v = read_amvr_idx(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(v, 3);
        assert_eq!(stats.amvr_idx_bins, 4);
    }

    /// The resolved amvr_idx feeds the §8.5 eq.-145 MVD shift: idx 2 → MVD
    /// component << 2.
    #[test]
    fn amvr_idx_drives_mvd_shift() {
        let bs = amvr_bins(2);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let idx = read_amvr_idx(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(idx, 2);
        let shifted = crate::inter::amvr_apply_to_mvd(3, idx).unwrap();
        assert_eq!(shifted, 3 << 2);
    }

    /// merge_mode_flag / direct_mode_flag: single FL bin each.
    #[test]
    fn mode_flags_single_bin() {
        let bs = regular_bins_ctx(&[(0, 1)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let m = read_merge_mode_flag(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert!(m);
        assert_eq!(stats.merge_mode_flag_bins, 1);

        let bs2 = regular_bins_ctx(&[(0, 0)]);
        let mut eng2 = CabacEngine::new(&bs2).unwrap();
        let mut stats2 = InterModeGateStats::default();
        let d = read_direct_mode_flag(&mut eng2, EipdCtx::new(false), &mut stats2).unwrap();
        assert!(!d);
        assert_eq!(stats2.direct_mode_flag_bins, 1);
    }

    /// Encode a TR value as the bin string the cm_init=false
    /// decoder reads (per-bin ctxIdx capped at `idx_cap`), padded with
    /// trailing 0s for renormalisation headroom.
    fn tr_bins_capped(value: u32, c_max: u32, idx_cap: usize) -> Vec<u8> {
        let mut bins: Vec<(usize, u8)> =
            (0..value as usize).map(|b| (b.min(idx_cap), 1u8)).collect();
        if value < c_max {
            bins.push(((value as usize).min(idx_cap), 0u8));
        }
        bins.extend_from_slice(&[(0, 0), (0, 0), (0, 0), (0, 0)]);
        regular_bins_ctx(&bins)
    }

    /// merge_idx cMax depends on the coding-block area (§9.3.3): 32-sample
    /// area → cMax 3; larger → cMax 5.
    #[test]
    fn merge_idx_c_max_area_split() {
        // 4×8 = 32 → cMax 3.
        assert_eq!(crate::inter::merge_idx_c_max(4, 8), 3);
        // 8×8 = 64 → cMax 5.
        assert_eq!(crate::inter::merge_idx_c_max(8, 8), 5);
        // 4×4 = 16 → cMax 3.
        assert_eq!(crate::inter::merge_idx_c_max(4, 4), 3);
    }

    /// merge_idx value 0 on a large block: single leading-0 bin.
    #[test]
    fn merge_idx_zero_large_block() {
        let bs = tr_bins_capped(0, 5, 4);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let v = read_merge_idx(&mut eng, EipdCtx::new(false), 16, 16, &mut stats).unwrap();
        assert_eq!(v, 0);
        assert_eq!(stats.merge_idx_bins, 1);
    }

    /// merge_idx value 4 (cMax 5 branch): "1 1 1 1 0" → five bins.
    #[test]
    fn merge_idx_four_large_block() {
        let bs = tr_bins_capped(4, 5, 4);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = InterModeGateStats::default();
        let v = read_merge_idx(&mut eng, EipdCtx::new(false), 16, 16, &mut stats).unwrap();
        assert_eq!(v, 4);
        assert_eq!(stats.merge_idx_bins, 5);
    }

    #[test]
    fn small_block_merge_index_three_consumes_terminating_zero() {
        for (w, h) in [(4, 8), (8, 4)] {
            let mut enc = CabacEncoder::new();
            for (idx, bin) in [1, 1, 1, 0].into_iter().enumerate() {
                enc.encode_decision(49, idx, bin);
            }
            enc.encode_decision(47, 0, 1); // next cu_skip_flag
            enc.encode_terminate(true);
            let bs = enc.finish();
            let mut eng = CabacEngine::new(&bs).unwrap();
            let mut stats = InterModeGateStats::default();
            let v = read_merge_idx(&mut eng, EipdCtx::new(false), w, h, &mut stats).unwrap();
            assert_eq!(v, 3);
            assert_eq!(stats.merge_idx_bins, 4);
            assert_eq!(eng.decode_decision(47, 0).unwrap(), 1);
            assert!(eng.decode_terminate().unwrap());
        }
    }

    #[test]
    fn small_block_rejects_regular_merge_indices_above_three() {
        for index in [4, 5] {
            let bs = tr_bins_capped(index, 5, 4);
            let mut eng = CabacEngine::new(&bs).unwrap();
            let mut stats = InterModeGateStats::default();
            assert!(read_merge_idx(&mut eng, EipdCtx::new(false), 4, 8, &mut stats).is_err());
        }
    }

    #[test]
    fn inter_pred_idc_uses_the_table_12_alphabet() {
        use crate::inter::{PRED_BI, PRED_L0, PRED_L1};
        for (admvp, width, c_max, directions) in [
            (false, 4, 2, &[PRED_BI, PRED_L0, PRED_L1][..]),
            (true, 4, 1, &[PRED_L0, PRED_L1][..]),
            (true, 8, 2, &[PRED_BI, PRED_L0, PRED_L1][..]),
        ] {
            for (index, &expected) in directions.iter().enumerate() {
                let bs = tr_bins_capped(index as u32, c_max, 1);
                let mut eng = CabacEngine::new(&bs).unwrap();
                let mut stats = InterModeGateStats::default();
                let direction =
                    read_inter_pred_idc(&mut eng, EipdCtx::new(false), admvp, width, 8, &mut stats)
                        .unwrap();
                assert_eq!(direction, expected);
                assert_eq!(stats.inter_pred_idc_bins, (index as u32 + 1).min(c_max));
            }
        }
    }

    #[test]
    fn small_admvp_blocks_only_update_the_list_context() {
        use crate::cabac::{InitType, next_state};
        use crate::inter::{PRED_L0, PRED_L1};

        for cm_init in [false, true] {
            let mut enc = CabacEncoder::new();
            let ctx = EipdCtx::for_slice(cm_init, InitType::Pb);
            if cm_init {
                enc.init_main_profile(InitType::Pb, 33);
            }
            enc.encode_decision(69, 3, 0);
            enc.encode_decision(69, 3, 1);
            enc.encode_terminate(true);
            let bs = enc.finish();
            let mut eng = CabacEngine::new(&bs).unwrap();
            if cm_init {
                crate::cabac_init::init_main_profile_contexts(&mut eng, InitType::Pb, 33).unwrap();
            }
            let state = |c: crate::cabac::ContextVar| (c.val_state, c.val_mps);
            let bi_ctx = eng.context(69, 2);
            let mut stats = InterModeGateStats::default();
            for (w, h, bit, expected) in [(4, 8, 0, PRED_L0), (8, 4, 1, PRED_L1)] {
                let list_ctx = eng.context(69, 3);
                let idc = read_inter_pred_idc(&mut eng, ctx, true, w, h, &mut stats).unwrap();
                assert_eq!(idc, expected);
                assert_eq!(state(eng.context(69, 2)), state(bi_ctx));
                assert_eq!(state(eng.context(69, 3)), state(next_state(list_ctx, bit)));
            }
            assert_eq!(stats.inter_pred_idc_bins, 2);
            assert!(eng.decode_terminate().unwrap());
        }
    }

    fn check_bi_pred_idx_bins(cm_init: bool) {
        use crate::cabac::InitType;

        let ctx = EipdCtx::for_slice(cm_init, InitType::Pb);
        let mut enc = CabacEncoder::new();
        if cm_init {
            enc.init_main_profile(InitType::Pb, 33);
        }
        // The actual P/B contexts are 2 and 3 in both Table 39 columns.
        // Repeat values so subsequent bins depend on the adapted states.
        let codes: [(u32, &[u8]); 5] = [
            (0, &[1]),
            (1, &[0, 1]),
            (2, &[0, 0]),
            (0, &[1]),
            (2, &[0, 0]),
        ];
        for (_, bins) in codes {
            for (i, &bin) in bins.iter().enumerate() {
                enc.encode_decision(71, 2 + i, bin);
            }
        }
        enc.encode_terminate(true);
        let bs = enc.finish();
        let mut eng = CabacEngine::new(&bs).unwrap();
        if cm_init {
            crate::cabac_init::init_main_profile_contexts(&mut eng, InitType::Pb, 33).unwrap();
        }
        for (index, bins) in codes {
            let mut stats = InterModeGateStats::default();
            assert_eq!(read_bi_pred_idx(&mut eng, ctx, &mut stats).unwrap(), index);
            assert_eq!(stats.bi_pred_idx_bins, bins.len() as u32);
        }
        assert!(eng.decode_terminate().unwrap());
    }

    #[test]
    fn bi_pred_idx_codes_with_default_contexts() {
        check_bi_pred_idx_bins(false);
    }

    #[test]
    fn bi_pred_idx_codes_with_trained_contexts() {
        check_bi_pred_idx_bins(true);
    }

    /// Merge mode uses its own table in both context modes.
    #[test]
    fn ctx_routing() {
        assert_eq!(
            ctx1(EipdCtx::new(true), MainCtxTable::MergeModeFlag, 0),
            (MainCtxTable::MergeModeFlag.as_usize(), 0)
        );
        assert_eq!(
            ctx1(EipdCtx::new(false), MainCtxTable::MergeModeFlag, 0),
            (MainCtxTable::MergeModeFlag.as_usize(), 0)
        );
    }
}
