//! EVC Main-profile **EIPD intra-mode CABAC syntax** (ISO/IEC
//! 23094-1:2020 §7.3.8.4 `coding_unit()`, `sps_eipd_flag == 1` path).
//!
//! When `sps_eipd_flag == 1` the per-CU intra prediction syntax is the
//! six-element group (spec lines 2852-2866):
//!
//! ```text
//!   intra_luma_pred_mpm_flag[ x0 ][ y0 ]                 ae(v)
//!   if( intra_luma_pred_mpm_flag )
//!       intra_luma_pred_mpm_idx[ x0 ][ y0 ]              ae(v)
//!   else {
//!       intra_luma_pred_pims_flag[ x0 ][ y0 ]            ae(v)
//!       if( intra_luma_pred_pims_flag )
//!           intra_luma_pred_pims_idx[ x0 ][ y0 ]         ae(v)
//!       else
//!           intra_luma_pred_rem_mode[ x0 ][ y0 ]         ae(v)
//!   }
//!   …
//!   intra_chroma_pred_mode[ x0 ][ y0 ]                   ae(v)   (chroma tree)
//! ```
//!
//! This module reads those bins from a [`CabacEngine`] and resolves them
//! into a [`ModeSelector`] (luma) and a raw `intra_chroma_pred_mode`
//! value (chroma), which the [`crate::eipd_mode`] derivation then turns
//! into `IntraPredModeY` / `IntraPredModeC`. The mode-derivation
//! neighbourhood (`candIntraPredModeA/B/C`) is the caller's
//! responsibility; this module only owns the bitstream reads.
//!
//! ## Binarisation + contexts (Tables 91/93/95)
//!
//! | element                        | binarisation     | bin contexts (Table 95)            |
//! |--------------------------------|------------------|-------------------------------------|
//! | `intra_luma_pred_mpm_flag`     | FL, cMax = 1     | bin0 ctxInc 0 (Table 63)            |
//! | `intra_luma_pred_mpm_idx`      | FL, cMax = 1     | bin0 ctxInc 0 (Table 64)            |
//! | `intra_luma_pred_pims_flag`    | FL, cMax = 1     | bin0 **bypass**                     |
//! | `intra_luma_pred_pims_idx`     | FL, cMax = 7     | bins 0-2 **bypass**                 |
//! | `intra_luma_pred_rem_mode`     | TB, cMax = 22    | all bins **bypass**                 |
//! | `intra_chroma_pred_mode`       | Table 93         | bin0 ctxInc 0 (Table 65), rest bypass |
//!
//! The EIPD elements use Tables 63–65 with ctxInc 0 in both modes.
//!
//! All clause / equation / table numbers cite ISO/IEC 23094-1:2020(E).

use oxideav_core::Result;

use crate::cabac::CabacEngine;
use crate::cabac_init::MainCtxTable;
use crate::eipd_mode::{ModeSelector, NeighbourMode, derive_chroma_mode, derive_mode_lists};

/// Resolves the `(ctxTable, ctxIdx)` pair for a single-context EIPD
/// syntax element, honouring `sps_cm_init_flag`.
///
/// Each element uses ctxInc 0 (Table 95).
#[derive(Clone, Copy, Debug)]
pub struct EipdCtx {
    cm_init: bool,
    init_type: crate::cabac::InitType,
}

impl EipdCtx {
    /// Build the context selector for the slice's `sps_cm_init_flag`
    /// with the I-slice init type (`initType = 0`).
    pub fn new(sps_cm_init_flag: bool) -> Self {
        Self {
            cm_init: sps_cm_init_flag,
            init_type: crate::cabac::InitType::I,
        }
    }

    /// Build the selector for an arbitrary §9.3.2.2 `initType` (P/B
    /// slices use [`crate::cabac::InitType::Pb`], selecting the second
    /// half of every Table 39 ctxIdx range as the §9.3.4.2.1
    /// `ctxIdxOffset`).
    pub fn for_slice(sps_cm_init_flag: bool, init_type: crate::cabac::InitType) -> Self {
        Self {
            cm_init: sps_cm_init_flag,
            init_type,
        }
    }

    /// Whether the slice uses QP-dependent context initialization.
    #[inline]
    pub fn is_cm_init(self) -> bool {
        self.cm_init
    }

    /// The element's context table, independent of initialization.
    #[inline]
    pub fn table(self, table: MainCtxTable) -> usize {
        table.as_usize()
    }

    /// §9.3.4.2.1 `ctxIdxOffset` for the named table under this slice's
    /// init type — the lowest ctxIdx of the Table 39 column that
    /// matches the slice's `sps_cm_init_flag` and initType.
    #[inline]
    pub fn offset(self, table: MainCtxTable) -> usize {
        if self.cm_init {
            table.ctx_idx_offset(self.init_type)
        } else {
            table.cm0_ctx_idx_offset(self.init_type)
        }
    }

    /// `(ctxTable, ctxIdx)` for a syntax element whose Table-95 ctxInc
    /// rule differs by entropy shape: `cm1_inc` is the
    /// `sps_cm_init_flag == 1` derivation, `cm0_inc` the `== 0` row.
    #[inline]
    pub fn resolve(self, table: MainCtxTable, cm1_inc: usize, cm0_inc: usize) -> (usize, usize) {
        (
            self.table(table),
            self.offset(table) + if self.cm_init { cm1_inc } else { cm0_inc },
        )
    }

    /// `(ctxTable, ctxIdx)` for a syntax element whose Table-95 ctxInc
    /// rule is the same under both entropy shapes.
    #[inline]
    pub fn resolve_same(self, table: MainCtxTable, ctx_inc: usize) -> (usize, usize) {
        self.resolve(table, ctx_inc, ctx_inc)
    }

    /// `(ctxTable, ctxIdx)` for the named context table at `ctxInc = 0`.
    #[inline]
    fn ctx(self, table: MainCtxTable) -> (usize, usize) {
        self.resolve_same(table, 0)
    }
}

/// Read counters for the EIPD intra-mode syntax (mirrors the slice-data
/// `stats` style — one counter per element so tests can assert exact bin
/// budgets per CU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EipdSyntaxStats {
    pub mpm_flag_bins: u32,
    pub mpm_idx_bins: u32,
    pub pims_flag_bins: u32,
    pub pims_idx_bins: u32,
    pub rem_mode_bins: u32,
    pub chroma_pred_mode_bins: u32,
}

/// §7.3.8.4 — read the luma intra-mode selector group
/// (`intra_luma_pred_mpm_flag` → …) and resolve it to a
/// [`ModeSelector`] that indexes the [`crate::eipd_mode::EipdModeLists`].
///
/// * `mpm_flag == 1` → `Mpm(mpm_idx)`   (`mpm_idx` ∈ {0, 1}),
/// * else `pims_flag == 1` → `Pims(pims_idx)` (`pims_idx` ∈ 0..7),
/// * else → `Rem(rem_mode)` (`rem_mode` ∈ 0..22, mapping to
///   `remModeList[ rem_mode + 10 ]`).
pub fn read_luma_mode_selector(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut EipdSyntaxStats,
) -> Result<ModeSelector> {
    // intra_luma_pred_mpm_flag — FL cMax=1, ctxInc 0 (Table 63).
    let (t, i) = ctx.ctx(MainCtxTable::IntraLumaPredMpmFlag);
    let mpm_flag = eng.decode_decision(t, i)?;
    stats.mpm_flag_bins += 1;
    if mpm_flag != 0 {
        // intra_luma_pred_mpm_idx — FL cMax=1, ctxInc 0 (Table 64).
        let (t, i) = ctx.ctx(MainCtxTable::IntraLumaPredMpmIdx);
        let mpm_idx = eng.decode_decision(t, i)? as usize;
        stats.mpm_idx_bins += 1;
        return Ok(ModeSelector::Mpm(mpm_idx));
    }
    // intra_luma_pred_pims_flag — FL cMax=1, **bypass** (Table 95).
    let pims_flag = eng.decode_bypass()?;
    stats.pims_flag_bins += 1;
    if pims_flag != 0 {
        // intra_luma_pred_pims_idx — FL cMax=7, 3 **bypass** bins.
        let pims_idx = eng.decode_fl_bypass(7)? as usize;
        stats.pims_idx_bins += 1;
        Ok(ModeSelector::Pims(pims_idx))
    } else {
        // intra_luma_pred_rem_mode — TB cMax=22, all **bypass**.
        let rem = eng.decode_tb_bypass(22)? as usize;
        stats.rem_mode_bins += 1;
        Ok(ModeSelector::Rem(rem))
    }
}

/// §7.3.8.4 + §9.3.3.7 (Table 93) — read `intra_chroma_pred_mode`.
///
/// The first bin selects DM (Table 65). Explicit modes use a unary
/// bypass suffix. Table 93 omits the final zero for mode 4. The ISO
/// EIPD_B, EIPD_F and IBC_B streams all require that terminator to keep
/// the following residual and split bins aligned.
pub fn read_intra_chroma_pred_mode(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut EipdSyntaxStats,
) -> Result<i32> {
    stats.chroma_pred_mode_bins += 1;
    // bin0 — context-coded (Table 65).
    let (t, i) = ctx.ctx(MainCtxTable::IntraChromaPredMode);
    if eng.decode_decision(t, i)? != 0 {
        // "1" → value 0 (DM mode).
        return Ok(0);
    }
    for mode in 1..=4 {
        if eng.decode_bypass()? == 0 {
            return Ok(mode);
        }
    }
    Err(oxideav_core::Error::invalid(
        "evc: unterminated intra_chroma_pred_mode",
    ))
}

/// §7.3.8.4 + §8.4.2 — read the luma intra-mode syntax group from the
/// bitstream and resolve it to the concrete `IntraPredModeY` for the
/// block.
///
/// Composes [`read_luma_mode_selector`] (the CABAC reads) with
/// [`crate::eipd_mode::derive_mode_lists`] (the three ranked candidate
/// lists built from the §6.4.1 neighbour modes A/B/C) and the §8.4.2
/// step-6 selection. The caller supplies the three already-derived
/// neighbour candidates; this is the single entry point a `coding_unit()`
/// walker calls to turn the EIPD luma syntax into the mode that
/// [`crate::eipd::predict_eipd`] consumes.
pub fn resolve_eipd_luma_mode(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut EipdSyntaxStats,
    a: NeighbourMode,
    b: NeighbourMode,
    c: NeighbourMode,
) -> Result<i32> {
    let selector = read_luma_mode_selector(eng, ctx, stats)?;
    let lists = derive_mode_lists(a, b, c);
    Ok(lists.select(selector))
}

/// §7.3.8.4 + §8.4.3 — read `intra_chroma_pred_mode` and resolve it to
/// the concrete `IntraPredModeC`, given the co-located luma mode
/// `IntraPredModeY` (already resolved via [`resolve_eipd_luma_mode`] for
/// the matching luma cell, or forced to `INTRA_DC` for `MODE_IBC` blocks
/// per §8.4.3).
pub fn resolve_eipd_chroma_mode(
    eng: &mut CabacEngine,
    ctx: EipdCtx,
    stats: &mut EipdSyntaxStats,
    intra_pred_mode_y: i32,
) -> Result<i32> {
    let raw = read_intra_chroma_pred_mode(eng, ctx, stats)?;
    Ok(derive_chroma_mode(raw, intra_pred_mode_y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::regular_bins;

    #[test]
    fn default_ctx_routes_to_element() {
        let ctx = EipdCtx::new(false);
        assert_eq!(ctx.ctx(MainCtxTable::IntraLumaPredMpmFlag), (63, 0));
        assert_eq!(ctx.ctx(MainCtxTable::IntraChromaPredMode), (65, 0));
    }

    /// Main-profile ctx selector routes each element to its own table at
    /// ctxIdx 0.
    #[test]
    fn main_ctx_routes_to_table() {
        let ctx = EipdCtx::new(true);
        assert_eq!(
            ctx.ctx(MainCtxTable::IntraLumaPredMpmFlag),
            (MainCtxTable::IntraLumaPredMpmFlag.as_usize(), 0)
        );
        assert_eq!(
            ctx.ctx(MainCtxTable::IntraLumaPredMpmIdx),
            (MainCtxTable::IntraLumaPredMpmIdx.as_usize(), 0)
        );
        assert_eq!(
            ctx.ctx(MainCtxTable::IntraChromaPredMode),
            (MainCtxTable::IntraChromaPredMode.as_usize(), 0)
        );
    }

    /// `mpm_flag == 1` then `mpm_idx == 1` → `Mpm(1)`; exactly two
    /// context-coded bins consumed, nothing else.
    #[test]
    fn luma_mpm_path() {
        // bins: mpm_flag=1, mpm_idx=1.
        let bs = regular_bins(&[(63, 0, 1), (64, 0, 1)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let sel = read_luma_mode_selector(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(sel, ModeSelector::Mpm(1));
        assert_eq!(stats.mpm_flag_bins, 1);
        assert_eq!(stats.mpm_idx_bins, 1);
        assert_eq!(stats.pims_flag_bins, 0);
        assert_eq!(stats.rem_mode_bins, 0);
    }

    /// `mpm_flag == 1`, `mpm_idx == 0` → `Mpm(0)`.
    #[test]
    fn luma_mpm_idx_zero() {
        let bs = regular_bins(&[(63, 0, 1), (64, 0, 0)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let sel = read_luma_mode_selector(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(sel, ModeSelector::Mpm(0));
    }

    /// `intra_chroma_pred_mode` Table 93 bin0 == 1 → value 0 (DM), one
    /// context bin only.
    #[test]
    fn chroma_dm_single_bin() {
        let bs = regular_bins(&[(65, 0, 1)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let v = read_intra_chroma_pred_mode(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
        assert_eq!(v, 0);
        assert_eq!(stats.chroma_pred_mode_bins, 1);
    }

    #[test]
    fn chroma_mode_explicit_unary_suffix() {
        use crate::cabac::CabacEncoder;
        use crate::cabac_init::CtxSel;
        let mut expected = CabacEncoder::new();
        let mut writer = CabacEncoder::new();
        let cases: &[&[u8]] = &[&[1], &[0, 0], &[0, 1, 0], &[0, 1, 1, 0], &[0, 1, 1, 1, 0]];
        for (raw, bins) in cases.iter().enumerate() {
            expected.encode_decision(65, 0, bins[0]);
            for &b in &bins[1..] {
                expected.encode_bypass(b);
            }
            crate::intra_enc::emit_chroma_pred_mode(&mut writer, CtxSel::baseline(), raw as i32);
        }
        expected.encode_terminate(true);
        writer.encode_terminate(true);
        let rbsp = expected.finish();
        assert_eq!(writer.finish(), rbsp);
        let mut eng = CabacEngine::new(&rbsp).unwrap();
        let mut stats = EipdSyntaxStats::default();
        for raw in 0..=4 {
            let v = read_intra_chroma_pred_mode(&mut eng, EipdCtx::new(false), &mut stats).unwrap();
            assert_eq!(v, raw);
        }
        assert!(eng.decode_terminate().unwrap());
    }

    #[test]
    fn chroma_mode_rejects_unterminated_suffix() {
        let mut enc = crate::cabac::CabacEncoder::new();
        enc.encode_decision(65, 0, 0);
        for _ in 0..4 {
            enc.encode_bypass(1);
        }
        enc.encode_terminate(true);
        let rbsp = enc.finish();
        let mut eng = CabacEngine::new(&rbsp).unwrap();
        let mut stats = EipdSyntaxStats::default();
        assert!(read_intra_chroma_pred_mode(&mut eng, EipdCtx::new(false), &mut stats).is_err());
    }

    /// End-to-end luma: `mpm_flag=1, mpm_idx=0` against three valid
    /// neighbour modes resolves to `candModeList[0]` — i.e. the smaller of
    /// the (deduplicated) A/B modes (§8.4.2 eqs. 172-175).
    #[test]
    fn resolve_luma_mpm_picks_cand_list() {
        use crate::eipd_mode::derive_mode_lists;
        // bins: mpm_flag=1, mpm_idx=0.
        let bs = regular_bins(&[(63, 0, 1), (64, 0, 0)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let a = NeighbourMode::valid(18);
        let b = NeighbourMode::valid(12);
        let c = NeighbourMode::invalid();
        let mode =
            resolve_eipd_luma_mode(&mut eng, EipdCtx::new(false), &mut stats, a, b, c).unwrap();
        let expected = derive_mode_lists(a, b, c).cand_mode_list[0];
        assert_eq!(mode, expected);
        assert_eq!(mode, 12, "candModeList[0] = min(18, 12)");
    }

    /// End-to-end chroma DM: `intra_chroma_pred_mode == 0` reuses the
    /// resolved luma mode regardless of value (§8.4.3).
    #[test]
    fn resolve_chroma_dm_reuses_luma() {
        let bs = regular_bins(&[(65, 0, 1)]); // chroma bin0=1 → value 0
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let mode = resolve_eipd_chroma_mode(&mut eng, EipdCtx::new(false), &mut stats, 18).unwrap();
        assert_eq!(mode, 18);
    }

    /// Full pipeline: resolve the luma mode from the bitstream, then run
    /// the §8.4.4 prediction kernel for that mode over a flat reference
    /// neighbourhood. A flat DC neighbourhood predicts the constant value,
    /// proving the syntax → derivation → kernel chain executes coherently.
    #[test]
    fn resolve_then_predict_runs_kernel() {
        use crate::eipd::{AvailLr, EipdRefSamples, INTRA_DC, predict_eipd};
        // Neighbours all DC → candModeList collapses to {DC, BI}; mpm_idx=0
        // selects DC.
        let bs = regular_bins(&[(63, 0, 1), (64, 0, 0)]);
        let mut eng = CabacEngine::new(&bs).unwrap();
        let mut stats = EipdSyntaxStats::default();
        let n = NeighbourMode::valid(INTRA_DC);
        let mode =
            resolve_eipd_luma_mode(&mut eng, EipdCtx::new(false), &mut stats, n, n, n).unwrap();
        assert_eq!(mode, INTRA_DC);

        // Build a flat reference neighbourhood at value 128 and predict.
        let (w, h) = (4usize, 4usize);
        let mut refs = EipdRefSamples::unavailable(w, h, 8);
        for x in 0..w as i32 {
            refs.set_top(x, 128);
        }
        for y in 0..h as i32 {
            refs.set_left(y, 128);
        }
        let mut dst = vec![0i32; w * h];
        predict_eipd(mode, &refs, w, h, 8, AvailLr::Lr11, &mut dst);
        // DC over a flat 128 neighbourhood → all 128.
        assert!(dst.iter().all(|&p| p == 128), "DC of flat 128 must be 128");
    }
}
