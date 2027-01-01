//! Decode length-prefixed EVC packets with [`make_decoder`].
//!
//! Send the sequence and picture parameter sets before the first IDR.
//! They can share a packet with that picture. After each packet, call
//! `receive_frame` until it returns `Error::NeedMore`. At end of input,
//! call `flush` and drain again to receive delayed pictures in display
//! order. A change in size, chroma format or bit depth produces a
//! `Frame::StreamParams` event before the first frame of the new format.
//!
//! # Interoperability
//!
//! For streams known to use the original ISO/IEC 23094-4:2021
//! convention, opt in to the legacy Hadamard filter explicitly.
//! The registry and [`make_decoder`] use per-sample availability, as
//! in Amendment 1. The length prefix does not identify the edition.
//!
//! ```
//! use oxideav_evc::decoder::EvcDecoder;
//! let decoder = EvcDecoder::new_with_legacy_htdf();
//! ```
//!
//! Some reference-list and collocated-picture indices in ISO/IEC 23094-4
//! streams use different binarizations from those described in ISO/IEC
//! 23094-1:2020 §7.3.4. The decoder tries the reference-stream layout
//! first, checking indices, tile entry points and alignment padding.
//! If those checks fail it retries the published layout. No flag
//! distinguishes the two, so a header valid under both interpretations
//! can select the wrong reference or shift the start of slice data.
//!
//! Some implicit lists in the same corpus use the SPS reference budget
//! despite a PPS default of one. The decoder tries the PPS count first,
//! then retries with the available references if the slice failed and
//! no override was signalled. An ambiguous slice keeps the PPS count.

use std::collections::VecDeque;

use oxideav_core::Decoder;
use oxideav_core::frame::{VideoFrame, VideoPlane};
use oxideav_core::{CodecId, CodecParameters, Error, Frame, Packet, PixelFormat, Result};

use crate::CODEC_ID_STR;
use crate::alf::{self, AlfData};
use crate::dra::{self, DraData, DraDerived, DraSyntax};
use crate::inter::RefPictureView;
use crate::nal::{NalUnitType, iter_length_prefixed};
use crate::picture::YuvPicture;
use crate::pps::{self, Pps};
use crate::slice_data::{InterDecodeInputs, SliceDecodeInputs, SliceWalkInputs};
use crate::sps::{self, Sps};

/// §7.4.3.1 conformance cropping window, held in **luma samples** (the
/// SPS `picture_crop_*_offset` fields already multiplied by
/// SubWidthC / SubHeightC). The decoding process reconstructs the full
/// `pic_width/height_in_luma_samples` grid — references stay uncropped —
/// and only the samples inside this window are output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CropWindow {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
}

impl CropWindow {
    /// Derive the output cropping window from the active SPS. The luma
    /// window spans `SubWidthC * picture_crop_left_offset ..=
    /// pic_width_in_luma_samples − (SubWidthC * picture_crop_right_offset
    /// + 1)` horizontally (§7.4.3.1), and the vertical analogue.
    fn from_sps(sps: &Sps) -> Self {
        if !sps.picture_cropping_flag {
            return Self::default();
        }
        let (sub_w, sub_h) = sub_wh(sps.chroma_format_idc);
        Self {
            left: sps.picture_crop_left_offset * sub_w,
            right: sps.picture_crop_right_offset * sub_w,
            top: sps.picture_crop_top_offset * sub_h,
            bottom: sps.picture_crop_bottom_offset * sub_h,
        }
    }
}

/// `(SubWidthC, SubHeightC)` per the §6.2 chroma-format table.
fn sub_wh(chroma_format_idc: u32) -> (u32, u32) {
    match chroma_format_idc {
        1 => (2, 2), // 4:2:0
        2 => (2, 1), // 4:2:2
        _ => (1, 1), // monochrome / 4:4:4
    }
}

/// Decoded-picture buffer entry (round-9 / round-10). Each slot keeps
/// the reconstructed picture, its POC and the original presentation
/// timestamp so frames can be re-ordered by POC before emission.
#[derive(Clone, Debug)]
struct DpbEntry {
    pic: YuvPicture,
    poc: i32,
    pts: Option<i64>,
    /// `true` while the picture is marked "used for reference". Under
    /// `sps_rpl_flag == 0` the §8.3.3.2 marking (run before every
    /// `TemporalId == 0` picture's list construction) clears it and the
    /// entry leaves the buffer; under `sps_rpl_flag == 1` every entry
    /// stays marked until the next IDR flush (explicit-RPL unmarking is
    /// still a follow-up).
    used_for_reference: bool,
    /// `TemporalId` of the picture — the §8.3.1 / §8.3.2.2 / §8.3.3.2
    /// derivations gate on it.
    temporal_id: u8,
    /// Round-10: whether this DPB entry has already been pushed to the
    /// `out` output queue. Stops `flush()` from re-emitting frames the
    /// caller has already received.
    output_emitted: bool,
    /// Round 384: the picture's per-4×4 motion field, retained so a later
    /// slice can select this picture as its §8.3.4 collocated picture
    /// (`ColPic`) and read the §8.5.2.3.4 `mvLXCol` arrays from it.
    /// `None` for IDR pictures (all-intra ⇒ no usable collocated motion).
    side_info: Option<crate::deblock::SideInfoGrid>,
    /// Round 384: the POCs of this picture's own reference lists at its
    /// decode time — the eq.-502 `refPicOfColPic[ X ]` resolution tables.
    ref_pocs_l0: Vec<i32>,
    ref_pocs_l1: Vec<i32>,
    /// §7.4.3.1 conformance cropping window active when this picture was
    /// decoded, applied at output time only (the stored `pic` keeps the
    /// full reconstructed grid for reference use).
    crop: CropWindow,
}

impl DpbEntry {
    fn collocated_inputs(
        &self,
        sps: &Sps,
        source: crate::tmvp::TmvpSource,
    ) -> Option<crate::slice_data::ColPicInputs<'_>> {
        // With implicit lists and no assigned predictor, the ADMVP_B,
        // ADMVP_G and AMVR_B conformance streams use the collocated L0
        // POC order for both temporal scale factors. Each motion field
        // still supplies its own vector and reference index. At POC 4,
        // for example, the collocated picture at 8 has L0 = [0, 16]
        // and L1 = [16, 0]. Using L1's order reverses the scale sign.
        let shared_order = !sps.sps_rpl_flag && matches!(source, crate::tmvp::TmvpSource::PerList);
        Some(crate::slice_data::ColPicInputs {
            grid: self.side_info.as_ref()?,
            col_poc: self.poc,
            ref_pocs_l0: &self.ref_pocs_l0,
            ref_pocs_l1: if shared_order {
                &self.ref_pocs_l0
            } else {
                &self.ref_pocs_l1
            },
        })
    }
}

/// Result of decoding one non-IDR (P/B) slice. Round 113 threads the
/// §7.3.8.2 per-CTU ALF applicability map (plus the slice-level chroma ALF
/// enables) out of the decode so the §8.9 post-filter pass can mask the
/// luma ALF apply per coding tree block.
struct NonIdrDecodeResult {
    pic: YuvPicture,
    poc: i32,
    alf_ctb_map: alf::AlfCtbMap,
    luma_alf_enabled: bool,
    chroma_cb_enabled: bool,
    chroma_cr_enabled: bool,
    /// Round 126: the `slice_alf_luma_aps_id` / `slice_alf_chroma_aps_id`
    /// / `slice_alf_chroma2_aps_id` carried by the slice header so the
    /// §8.9 apply can route to the right APS cache slot. `None` when the
    /// slice did not signal an APS id (e.g. ALF disabled at the slice).
    alf_luma_aps_id: Option<u8>,
    alf_chroma_aps_id: Option<u8>,
    alf_chroma2_aps_id: Option<u8>,
    /// Round 384: the slice's per-4×4 motion field + its reference-list
    /// POCs, retained in the DPB so this picture can serve as a later
    /// slice's §8.3.4 collocated picture.
    side_info: crate::deblock::SideInfoGrid,
    ref_pocs_l0: Vec<i32>,
    ref_pocs_l1: Vec<i32>,
    /// Round 416: the resolved picture tile layout — feeds the
    /// §8.8.4.5/.6 post-filter availability.
    tile_layout: crate::tiles::PicTileLayout,
}

/// Create an experimental EVC decoder with an empty picture buffer.
/// The active stream parameters come from the in-band parameter sets.
pub fn make_decoder(_params: &CodecParameters) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(EvcDecoder::new()))
}

// Open GOPs can carry intra pictures without refreshing the DPB.
enum NonIdrSurface {
    Intra(Box<crate::slice_data::IdrSurface>),
    Inter(Box<crate::slice_data::InterSurface>),
}

/// §8.3.1 and §8.3.3 apply once per picture. Later slices keep the
/// first slice's POC, reference lists and partially reconstructed planes.
struct PendingNonIdr {
    slices: crate::PictureSlices,
    surface: NonIdrSurface,
    order: (i32, i32, i32),
    references: [Vec<i32>; 2],
}

/// Public-but-internal type that callers normally see via the `Decoder`
/// trait. Wraps the per-stream parameter-set cache, the round-9 DPB and
/// the POC-ordered output queue.
// Internal: reach it through [`make_decoder`] / the registry instead.
#[doc(hidden)]
pub struct EvcDecoder {
    htdf_padding: crate::htdf::HtdfPadding,
    codec_id: CodecId,
    sps: Option<Sps>,
    pps: Option<Pps>,
    pending_idr: Option<Box<crate::PendingIdr>>,
    pending_non_idr: Option<PendingNonIdr>,
    /// Frames waiting to be emitted, sorted by ascending POC.
    out: VecDeque<VideoFrame>,
    /// The output shape of each queued frame (parallel to `out`).
    out_shapes: VecDeque<OutShape>,
    /// The shape `output_params()` reports once a frame has been
    /// returned: that of the frame most recently returned.
    shown_shape: Option<OutShape>,
    /// Bumped once per mid-stream shape change, together with the
    /// `Frame::StreamParams` event (core 0.1.43 contract).
    generation: u64,
    /// Parallel POC tracker for `out` so insertion stays sorted even
    /// when the bitstream coding order differs from display order.
    out_pocs: VecDeque<i32>,
    /// Coded-video-sequence counter (bumped at every IDR) — the output
    /// queue orders by `(cvs, poc)` so a new IDR's POC 0 never overtakes
    /// the previous sequence's pictures (round 458).
    out_cvs: VecDeque<u32>,
    cvs: u32,
    /// Short-term references indexed by POC, capped at [`MAX_DPB_ENTRIES`].
    dpb: Vec<DpbEntry>,
    /// `PicOrderCntMsb` for the currently-decoded sequence (§8.3.1).
    /// Reset to 0 at every IDR; advanced when a non-IDR's
    /// `slice_pic_order_cnt_lsb` wraps around relative to the previous
    /// picture's POC LSB.
    poc_msb: i32,
    /// `prevPicOrderCntLsb` from §8.3.1: the POC LSB of the most
    /// recently decoded reference picture in coding order.
    prev_poc_lsb: i32,
    /// §8.3.1 implicit POC state. The previous temporal-layer-zero POC
    /// may be inferred for a short sub-GOP (eq. 160).
    poc_anchor: i32,
    prev_doc_offset: i32,
    /// Round-126: ALF APS cache keyed by `adaptation_parameter_set_id`
    /// (5-bit, 0..=31). A slot is `Some(data)` only when an APS NAL with
    /// `aps_params_type == 0` and that id has been parsed; replacing an
    /// existing id overwrites the slot, matching the spec's update-by-id
    /// semantics. The §8.9 apply consults the slot named by the slice's
    /// `slice_alf_luma_aps_id` / `slice_alf_chroma_aps_id` /
    /// `slice_alf_chroma2_aps_id`. Round-11 / round-120 single-APS
    /// streams continue to work because every APS payload now lands at
    /// its declared id and the slice's `Some(id)` resolves to the same
    /// slot (with a back-compat fallback to the most-recently-cached APS
    /// when the slice doesn't surface an id — i.e. the minimal-header
    /// IDR test fixtures that never decode a slice header).
    alf_aps: [Option<AlfData>; ALF_APS_SLOTS],
    /// Most-recently-stored ALF APS id, for the back-compat fallback
    /// path described on [`Self::alf_aps`].
    last_alf_aps_id: Option<u8>,
    /// Round-126: DRA APS cache, indexed identically to [`Self::alf_aps`].
    /// The PPS `pic_dra_aps_id` selects which slot the §8.10 apply uses.
    dra_aps: [Option<DraData>; ALF_APS_SLOTS],
    /// Most-recently-stored DRA APS id (back-compat fallback for
    /// fixtures that don't drive a PPS through the cache).
    last_dra_aps_id: Option<u8>,
    /// Round-151: §7.3.6-faithful DRA APS cache, populated in parallel
    /// with [`Self::dra_aps`] from the new `parse_dra_syntax` (the
    /// legacy `parse_dra_data` is preserved for round-148 `apply_dra`
    /// chroma-offset compatibility). A follow-up round will route
    /// §8.9.3 luma mapping + §8.9.6 chroma scale derivation through
    /// this cache and retire the legacy one.
    dra_syntax_aps: [Option<(DraSyntax, DraDerived)>; ALF_APS_SLOTS],
}

const MAX_DPB_ENTRIES: usize = 16;

/// Number of `adaptation_parameter_set_id` slots a §7.4.2.3 APS NAL can
/// address. The id is `u(5)`, so the cache has 32 slots indexed 0..=31.
const ALF_APS_SLOTS: usize = 32;

/// Inputs to [`EvcDecoder::apply_post_filters`]. Bundled into a struct so
/// the §8.9 (ALF) + §8.10 (DRA) call site stays inside the
/// `clippy::too_many_arguments` lint threshold while still threading
/// every per-slice / per-PPS APS id the §7.3.4 slice header + PPS
/// describe.
struct PostFilterInputs<'a> {
    alf_ctb_map: &'a alf::AlfCtbMap,
    luma_alf_enabled: bool,
    chroma_cb_enabled: bool,
    chroma_cr_enabled: bool,
    /// Slice-referenced ALF APS ids (round 126). `None` falls back to
    /// the most-recently-stored APS for back-compat with the minimal-
    /// header IDR fixture path.
    alf_luma_aps_id: Option<u8>,
    alf_chroma_aps_id: Option<u8>,
    alf_chroma2_aps_id: Option<u8>,
    /// PPS-resident DRA APS id (round 126). `None` when
    /// `pic_dra_enabled_flag == 0`.
    dra_aps_id: Option<u8>,
    /// Round 416: the §8.8.4.5/.6 per-CTB edge-availability context —
    /// selects §6.4.1 (across-tiles filtering off) vs §6.4.4
    /// (intra/IBC neighbours over the decoded motion grid).
    alf_avail: alf::AlfInputAvailability<'a>,
}

impl EvcDecoder {
    /// Decode using the original ISO/IEC 23094-4:2021 (ETM 7.3)
    /// convention for the Hadamard filter's lower corners.
    ///
    /// These streams require the end of each extended reference column
    /// to be available before using its lower corner. Use [`Self::new`]
    /// for Amendment 1 and current streams. The NAL length byte order
    /// alone does not identify the filter convention.
    pub fn new_with_legacy_htdf() -> Self {
        Self {
            htdf_padding: crate::htdf::HtdfPadding::ExtendedColumn,
            ..Self::new()
        }
    }

    /// Decode using per-sample HTDF border availability (§8.7.6.2).
    pub fn new() -> Self {
        Self {
            htdf_padding: crate::htdf::HtdfPadding::PerSample,
            codec_id: CodecId::new(CODEC_ID_STR),
            sps: None,
            pps: None,
            pending_idr: None,
            pending_non_idr: None,
            out: VecDeque::new(),
            out_shapes: VecDeque::new(),
            shown_shape: None,
            generation: 0,
            out_pocs: VecDeque::new(),
            out_cvs: VecDeque::new(),
            cvs: 0,
            dpb: Vec::new(),
            poc_msb: 0,
            prev_poc_lsb: 0,
            poc_anchor: 0,
            prev_doc_offset: -1,
            alf_aps: std::array::from_fn(|_| None),
            last_alf_aps_id: None,
            dra_aps: std::array::from_fn(|_| None),
            last_dra_aps_id: None,
            dra_syntax_aps: std::array::from_fn(|_| None),
        }
    }

    /// Resolve the ALF APS cache slot a slice's `aps_id` references. When
    /// the slice didn't surface an explicit id (the minimal-header IDR
    /// fixture path), fall back to whichever id was stored last — matches
    /// pre-round-126 behaviour where there was only one slot.
    fn alf_aps_for_slice(&self, slice_aps_id: Option<u8>) -> Option<&AlfData> {
        if let Some(id) = slice_aps_id {
            return self.alf_aps.get(id as usize).and_then(|s| s.as_ref());
        }
        self.last_alf_aps_id
            .and_then(|id| self.alf_aps.get(id as usize).and_then(|s| s.as_ref()))
    }

    /// Resolve the DRA APS cache slot for the active PPS's
    /// `pic_dra_aps_id`. Same fallback rule as [`Self::alf_aps_for_slice`].
    fn dra_aps_for_pps(&self, pps_dra_aps_id: Option<u8>) -> Option<&DraData> {
        if let Some(id) = pps_dra_aps_id {
            return self.dra_aps.get(id as usize).and_then(|s| s.as_ref());
        }
        self.last_dra_aps_id
            .and_then(|id| self.dra_aps.get(id as usize).and_then(|s| s.as_ref()))
    }

    /// Resolve the round-151 spec-faithful DRA APS cache slot. Returns the
    /// `(DraSyntax, DraDerived)` pair populated by `parse_dra_syntax` +
    /// `derive_dra_state` whenever the §7.3.6 `dra_data()` syntax was
    /// parsed (i.e. modern path); `None` when the slot is empty or the
    /// PPS surfaced no `pic_dra_aps_id`.
    fn dra_syntax_aps_for_pps(
        &self,
        pps_dra_aps_id: Option<u8>,
    ) -> Option<&(DraSyntax, DraDerived)> {
        let id = pps_dra_aps_id?;
        self.dra_syntax_aps
            .get(id as usize)
            .and_then(|s| s.as_ref())
    }

    /// Round-181 — apply §8.9.3 (Inverse mapping process for a luma
    /// sample) to the picture's luma plane using the round-151 spec-faithful
    /// DRA state, returning `true` if the mapping was applied and `false`
    /// if the cache slot for `pps_dra_aps_id` was empty (no-op).
    ///
    /// The pipeline is:
    ///
    /// 1. Look up `(DraSyntax, DraDerived)` for `pps_dra_aps_id` in
    ///    `dra_syntax_aps`. Skip the apply if absent.
    /// 2. Clone the derived state and run the §7.4.7 off-by-one
    ///    reconciliation via [`dra::fill_inv_luma_scales_range_zero`] so
    ///    range 0 carries a non-degenerate `InvLumaScales[0]` /
    ///    `DraOffsets[0]`. This is the interpretation flagged in the
    ///    r174 docs gap; the original cache entry is unchanged.
    /// 3. Apply [`dra::apply_luma_inverse_mapping_u8`] over the picture's
    ///    `y` plane in-place, which iterates §8.9.5 → eq. 1374-1376 per
    ///    sample.
    ///
    /// 8-bit code space — the §8.9.3 LUT is 256-entry, so >8-bit
    /// pictures clamp their index defensively (10-bit DRA is a
    /// documented follow-up).
    ///
    /// **This method is independent of the legacy round-148
    /// [`dra::apply_dra`] path used by [`Self::apply_post_filters`].**
    /// Callers who want the spec-faithful §8.9.3 must invoke this method
    /// explicitly; the post-filter wiring stays on the round-148 path so
    /// existing fixtures don't shift.
    pub fn apply_luma_inverse_mapping_spec_faithful(
        &self,
        pic: &mut YuvPicture,
        pps_dra_aps_id: Option<u8>,
    ) -> Result<bool> {
        let pair = match self.dra_syntax_aps_for_pps(pps_dra_aps_id) {
            Some(p) => p,
            None => return Ok(false),
        };
        let (syntax, derived) = pair;
        let mut local = derived.clone();
        dra::fill_inv_luma_scales_range_zero(&mut local, syntax)?;
        dra::apply_luma_inverse_mapping_u8(&mut pic.y, &local);
        Ok(true)
    }

    /// Find the DPB entry with the given POC, returning a borrow. None
    /// when no entry matches (caller may signal a malformed bitstream).
    fn dpb_find(&self, poc: i32) -> Option<&DpbEntry> {
        self.dpb.iter().find(|e| e.poc == poc)
    }

    /// Preserve the lower temporal layers that feed implicit reference
    /// lists (§8.3.2.2). A 16-picture sub-GOP plus its preceding anchor
    /// exceeds the DPB capacity, but the next temporal-layer-zero picture
    /// can still reference that anchor. Discard the oldest picture within
    /// the highest layer first. Explicit lists free space before decoding
    /// the current picture through §8.3.3.1 reference marking.
    fn dpb_insert(&mut self, entry: DpbEntry) {
        if self.dpb.len() >= MAX_DPB_ENTRIES {
            let implicit = self.sps.as_ref().is_some_and(|sps| !sps.sps_rpl_flag);
            let (index, _) = self
                .dpb
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| {
                    let layer = if implicit { e.temporal_id } else { 0 };
                    (std::cmp::Reverse(layer), e.poc)
                })
                .expect("full DPB is nonempty");
            self.dpb.remove(index);
        }
        self.dpb.push(entry);
    }

    /// Flush all reference pictures (IDR boundary). Output queue is
    /// untouched — already-emitted POCs stay where they are.
    fn dpb_flush(&mut self) {
        self.dpb.clear();
        self.poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.poc_anchor = 0;
        self.prev_doc_offset = -1;
    }

    /// Compute a full POC from a slice's `slice_pic_order_cnt_lsb` per
    /// §8.3.1 (simplified for the Baseline single-layer case): if the
    /// LSB has wrapped relative to `prev_poc_lsb`, advance MSB by
    /// `MaxPicOrderCntLsb`. The formal pred is symmetric (also handles
    /// regress) which we mirror here.
    fn derive_poc(&self, slice_lsb: i32, max_poc_lsb: i32) -> i32 {
        let half = max_poc_lsb >> 1;
        let prev_lsb = self.prev_poc_lsb;
        let mut poc_msb = self.poc_msb;
        if slice_lsb < prev_lsb && (prev_lsb - slice_lsb) >= half {
            poc_msb = poc_msb.wrapping_add(max_poc_lsb);
        } else if slice_lsb > prev_lsb && (slice_lsb - prev_lsb) > half {
            poc_msb = poc_msb.wrapping_sub(max_poc_lsb);
        }
        poc_msb + slice_lsb
    }
}

impl Default for EvcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for EvcDecoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let nals = iter_length_prefixed(&packet.data)
            .map_err(|e| Error::invalid(format!("evc decoder: NAL framing: {e}")))?;
        for nal in nals {
            let kind = nal.header.nal_unit_type;
            if (self.pending_idr.is_some() || self.pending_non_idr.is_some())
                && kind.is_parameter_set()
            {
                self.pending_idr = None;
                self.pending_non_idr = None;
                return Err(Error::unsupported(
                    "evc decoder: parameter sets between slices",
                ));
            }
            if (kind == NalUnitType::NonIdr && self.pending_idr.is_some())
                || (kind == NalUnitType::Idr && self.pending_non_idr.is_some())
            {
                self.pending_idr = None;
                self.pending_non_idr = None;
                return Err(Error::invalid("evc decoder: interrupted picture"));
            }
            match nal.header.nal_unit_type {
                NalUnitType::Sps => {
                    let sps = sps::parse(nal.rbsp())
                        .map_err(|e| Error::invalid(format!("evc decoder: SPS parse: {e}")))?;
                    self.sps = Some(sps);
                }
                NalUnitType::Pps => {
                    let pps = pps::parse(nal.rbsp())
                        .map_err(|e| Error::invalid(format!("evc decoder: PPS parse: {e}")))?;
                    self.pps = Some(pps);
                }
                NalUnitType::Idr => {
                    let sps = self
                        .sps
                        .as_ref()
                        .ok_or_else(|| Error::invalid("evc decoder: IDR slice before SPS"))?
                        .clone();
                    let pps = self
                        .pps
                        .as_ref()
                        .ok_or_else(|| Error::invalid("evc decoder: IDR slice before PPS"))?
                        .clone();
                    // Round 416: the IDR path runs the full §7.3.4 header
                    // parse — tile fields + entry points (multi-tile
                    // pictures decode through the §7.3.8.1 tiled walker),
                    // the ALF slice block (per-CTU map + APS ids now
                    // route on IDR pictures too) and the deblocking
                    // controls (`slice_deblocking_filter_flag` honoured).
                    let Some((picture, pts)) = crate::decode_idr_slice_part(
                        &sps,
                        &pps,
                        nal.rbsp(),
                        &mut self.pending_idr,
                        nal.header.nuh_temporal_id,
                        packet.pts,
                        self.htdf_padding,
                    )?
                    else {
                        continue;
                    };
                    let crate::IdrDecodeResult {
                        mut pic,
                        stats,
                        luma_alf_enabled,
                        chroma_cb_enabled,
                        chroma_cr_enabled,
                        alf_luma_aps_id,
                        alf_chroma_aps_id,
                        alf_chroma2_aps_id,
                        layout,
                    } = picture;
                    // §8.3.1: IDR resets POC to 0, flushes the DPB.
                    self.dpb_flush();
                    self.cvs += 1;
                    let dra_aps_id = if pps.pic_dra_enabled_flag {
                        Some(pps.pic_dra_aps_id)
                    } else {
                        None
                    };
                    self.apply_post_filters(
                        &mut pic,
                        &sps,
                        PostFilterInputs {
                            alf_ctb_map: &stats.alf_ctb_map,
                            luma_alf_enabled,
                            chroma_cb_enabled,
                            chroma_cr_enabled,
                            alf_luma_aps_id,
                            alf_chroma_aps_id,
                            alf_chroma2_aps_id,
                            dra_aps_id,
                            // The inferred PPS across-tiles flag applies only
                            // when the picture actually contains multiple tiles.
                            alf_avail: alf::AlfInputAvailability {
                                pic_width: sps.pic_width_in_luma_samples,
                                pic_height: sps.pic_height_in_luma_samples,
                                loop_filter_across_tiles_enabled: layout.is_multi_tile()
                                    && pps.loop_filter_across_tiles_enabled_flag,
                                layout: Some(&layout),
                                grid: None,
                            },
                        },
                    );
                    let entry = DpbEntry {
                        pic,
                        poc: 0,
                        pts,
                        used_for_reference: true,
                        temporal_id: nal.header.nuh_temporal_id,
                        output_emitted: false,
                        side_info: None,
                        ref_pocs_l0: Vec::new(),
                        ref_pocs_l1: Vec::new(),
                        crop: CropWindow::from_sps(&sps),
                    };
                    self.prev_poc_lsb = 0;
                    self.poc_msb = 0;
                    self.dpb_insert(entry);
                    self.enqueue_for_output(0);
                }
                NalUnitType::NonIdr => {
                    let sps = self
                        .sps
                        .as_ref()
                        .ok_or_else(|| Error::invalid("evc decoder: NonIDR slice before SPS"))?
                        .clone();
                    let pps = self
                        .pps
                        .as_ref()
                        .ok_or_else(|| Error::invalid("evc decoder: NonIDR slice before PPS"))?
                        .clone();
                    let Some((picture, pts)) = self.decode_non_idr(
                        &sps,
                        &pps,
                        nal.rbsp(),
                        nal.header.nuh_temporal_id,
                        packet.pts,
                    )?
                    else {
                        continue;
                    };
                    let NonIdrDecodeResult {
                        mut pic,
                        poc,
                        alf_ctb_map,
                        luma_alf_enabled,
                        chroma_cb_enabled,
                        chroma_cr_enabled,
                        alf_luma_aps_id,
                        alf_chroma_aps_id,
                        alf_chroma2_aps_id,
                        side_info,
                        ref_pocs_l0,
                        ref_pocs_l1,
                        tile_layout,
                    } = picture;
                    // Round-11: ALF + DRA post-filter pass. Round 113: the
                    // §7.3.8.2 per-CTU ALF map masks the §8.9 luma apply.
                    // Round 126: route ALF + DRA APS lookups through the
                    // slice / PPS-referenced ids instead of the most-recent
                    // cached APS.
                    let dra_aps_id = if pps.pic_dra_enabled_flag {
                        Some(pps.pic_dra_aps_id)
                    } else {
                        None
                    };
                    self.apply_post_filters(
                        &mut pic,
                        &sps,
                        PostFilterInputs {
                            alf_ctb_map: &alf_ctb_map,
                            luma_alf_enabled,
                            chroma_cb_enabled,
                            chroma_cr_enabled,
                            alf_luma_aps_id,
                            alf_chroma_aps_id,
                            alf_chroma2_aps_id,
                            dra_aps_id,
                            // The inferred PPS across-tiles flag applies only
                            // when the picture actually contains multiple tiles.
                            alf_avail: alf::AlfInputAvailability {
                                pic_width: sps.pic_width_in_luma_samples,
                                pic_height: sps.pic_height_in_luma_samples,
                                loop_filter_across_tiles_enabled: tile_layout.is_multi_tile()
                                    && pps.loop_filter_across_tiles_enabled_flag,
                                layout: Some(&tile_layout),
                                grid: Some(&side_info),
                            },
                        },
                    );
                    let entry = DpbEntry {
                        pic,
                        poc,
                        pts,
                        used_for_reference: true,
                        temporal_id: nal.header.nuh_temporal_id,
                        output_emitted: false,
                        side_info: Some(side_info),
                        ref_pocs_l0,
                        ref_pocs_l1,
                        crop: CropWindow::from_sps(&sps),
                    };
                    self.dpb_insert(entry);
                    self.enqueue_for_output(poc);
                }
                NalUnitType::Aps => {
                    // Round-11 parses the APS and caches ALF / DRA data.
                    // Round-126: cache per `adaptation_parameter_set_id`
                    // (5-bit, 0..=31) so a slice's `slice_alf_*_aps_id`
                    // / a PPS's `pic_dra_aps_id` can route to the correct
                    // slot. Errors in APS parsing remain non-fatal — the
                    // filter simply won't fire for that id.
                    let rbsp = nal.rbsp();
                    if let Ok(aps) = crate::aps::parse(rbsp) {
                        let id = aps.adaptation_parameter_set_id as usize;
                        if id < ALF_APS_SLOTS {
                            if aps.is_alf() && !aps.payload_raw.is_empty() {
                                if let Ok(alf_data) = alf::parse_alf_data(&aps.payload_raw) {
                                    self.alf_aps[id] = Some(alf_data);
                                    self.last_alf_aps_id = Some(id as u8);
                                }
                            } else if aps.is_dra() && !aps.payload_raw.is_empty() {
                                if let Ok(dra_data) = dra::parse_dra_data(&aps.payload_raw) {
                                    self.dra_aps[id] = Some(dra_data);
                                    self.last_dra_aps_id = Some(id as u8);
                                }
                                // Round 151: also run the §7.3.6-faithful
                                // parser into the parallel cache. Needs
                                // BitDepthY from the active SPS — skip
                                // gracefully when none has been parsed
                                // yet (the legacy fixture path never
                                // exercises the spec-faithful parser).
                                if let Some(sps) = self.sps.as_ref() {
                                    let bd_y = sps.bit_depth_y();
                                    if let Ok(pair) = dra::parse_dra_syntax(&aps.payload_raw, bd_y)
                                    {
                                        self.dra_syntax_aps[id] = Some(pair);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {
                    // SEI / FD / etc. — skipped.
                }
            }
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        let Some(&next) = self.out_shapes.front() else {
            return Err(Error::NeedMore);
        };
        // A new SPS can change the picture size, the chroma format or
        // the bit depth at an IDR: announce the new shape once, right
        // before its first frame (never for the first shape).
        if let Some(shown) = self.shown_shape
            && shown != next
        {
            self.shown_shape = Some(next);
            self.generation = self.generation.wrapping_add(1);
            return Ok(Frame::StreamParams(Box::new(next.params(&self.codec_id))));
        }
        self.shown_shape = Some(next);
        self.out_shapes.pop_front();
        self.out_pocs.pop_front();
        self.out_cvs.pop_front();
        let v = self.out.pop_front().expect("parallel output queues");
        Ok(Frame::Video(v))
    }

    fn output_params(&self) -> Option<CodecParameters> {
        // After the first frame: the shape of the frame last returned.
        // Before it: the first queued frame's, else the active SPS's.
        let shape = self
            .shown_shape
            .or_else(|| self.out_shapes.front().copied())
            .or_else(|| self.sps.as_ref().map(OutShape::of_sps))?;
        Some(shape.params(&self.codec_id))
    }

    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.output_params().and_then(|p| p.pixel_format)
    }

    fn output_params_generation(&self) -> u64 {
        self.generation
    }

    fn flush(&mut self) -> Result<()> {
        if self.pending_idr.take().is_some() || self.pending_non_idr.take().is_some() {
            return Err(Error::invalid("evc decoder: incomplete picture on flush"));
        }
        // Round-10 drain: every DPB entry that hasn't yet been pushed
        // to the output queue is emitted now, in ascending POC order.
        // Pictures already in `out` (the typical case for low-delay GOPs
        // where decode order == display order) stay in place and are
        // not duplicated. After flush(), the next `receive_frame` calls
        // will pull every reconstructed picture in display order.
        self.drain_dpb_to_output();
        Ok(())
    }
}

impl EvcDecoder {
    /// Push the freshly-decoded picture at `poc` to the output queue
    /// in POC order. Round-9 keeps a parallel `out_pocs` buffer so the
    /// queue stays sorted by POC even when bitstream coding-order
    /// differs from display-order (e.g. B-pyramid GOPs). The frame is
    /// inserted at the unique position where every earlier frame has a
    /// smaller POC and every later frame has a greater POC. Round-10
    /// marks the corresponding DPB entry as `output_emitted = true` so
    /// `flush()` doesn't re-push it.
    fn enqueue_for_output(&mut self, poc: i32) {
        let (frame, shape) = match self.dpb_find(poc) {
            Some(e) => (
                picture_to_video_frame_cropped(&e.pic, e.pts, e.crop),
                OutShape::of_picture(&e.pic, e.crop),
            ),
            None => return,
        };
        let cvs = self.cvs;
        let pos = self
            .out_pocs
            .iter()
            .zip(self.out_cvs.iter())
            .position(|(&p, &c)| (c, p) > (cvs, poc));
        match pos {
            Some(i) => {
                self.out.insert(i, frame);
                self.out_shapes.insert(i, shape);
                self.out_pocs.insert(i, poc);
                self.out_cvs.insert(i, cvs);
            }
            None => {
                self.out.push_back(frame);
                self.out_shapes.push_back(shape);
                self.out_pocs.push_back(poc);
                self.out_cvs.push_back(cvs);
            }
        }
        if let Some(entry) = self.dpb.iter_mut().find(|e| e.poc == poc) {
            entry.output_emitted = true;
        }
    }

    /// Round-10 `flush()` drain: emit every DPB entry that hasn't yet
    /// been queued for output, in ascending POC order. Pictures already
    /// in `out` (the typical case for low-delay GOPs) are skipped so
    /// the caller never sees the same frame twice.
    ///
    /// Used by [`Decoder::flush`] but also exposed as a helper for
    /// tests that want to verify the drain path independently.
    fn drain_dpb_to_output(&mut self) {
        // Sort indices by POC so we emit in display order.
        let mut idxs: Vec<usize> = (0..self.dpb.len())
            .filter(|&i| !self.dpb[i].output_emitted)
            .collect();
        idxs.sort_by_key(|&i| self.dpb[i].poc);
        for i in idxs {
            let poc = self.dpb[i].poc;
            self.enqueue_for_output(poc);
        }
    }

    /// Decode a non-IDR slice. Return a picture only when its last tile
    /// has been decoded and the whole-picture filters can run.
    fn decode_non_idr(
        &mut self,
        sps: &Sps,
        pps: &Pps,
        slice_nal_rbsp: &[u8],
        temporal_id: u8,
        pts: Option<i64>,
    ) -> Result<Option<(NonIdrDecodeResult, Option<i64>)>> {
        let previous = self.pending_non_idr.take();
        // Round 384: sps_admvp_flag is lifted from the unsupported gate —
        // P/B slices route each coding unit through the §7.3.8.4
        // Main-profile syntax drivers (merge/MMVD/affine/explicit-AMVP)
        // via the InterToolGates threaded below.
        // Round 391: sps_btt_flag / sps_suco_flag are lifted — the P/B
        // walker decodes the §7.3.8.3 BTT split group, the SUCO order
        // flag and the §7.4.9.3 pred_mode_constraint machinery via the
        // threaded CodingTreeGates.
        // Round 397: sps_cm_init_flag is lifted — the P/B walker
        // initialises the §9.3.2.2 Main-profile contexts (initType 1)
        // and routes every regular bin through the §9.3.4.2.1
        // ctxIdxOffset + ctxInc selection.
        // Round 397: sps_dquant_flag lifted (cuQpDeltaCode marks + the
        // eq. 1042 QpY chain in the P/B walker); sps_eipd_flag lifted
        // (the §7.3.8.4 EIPD intra group + §8.4.4 kernels on the P/B
        // intra-CU path).
        // Round 397: sps_adcc_flag lifted (§7.3.8.8 advanced residual
        // coding through the shared residual_coding() dispatch);
        // sps_addb_flag lifted (§8.8.3 advanced deblocking).
        // Round 404: sps_ats_flag is lifted on the P/B path — intra CUs
        // read the §7.3.8.5 `ats_cu_intra_flag` group
        // (`decode_inter_intra_cu`) and inter CUs read the ATS-inter
        // (sub-block transform) group in the residual reconstruct, both
        // driving the §8.7.4.2 kernel selection. `CodingTreeGates::from_sps`
        // carries `sps_ats_flag` to the walker.
        // Round 95: sps_ibc_flag is no longer part of the unsupported gate.
        // The §7.3.8.4 IBC branch is surfaced inside the per-CU inter
        // walker (`decode_inter_coding_unit`) so non-IDR (P/B) slices with
        // IBC-enabled SPS now decode the `ibc_flag` syntax element + the
        // §8.6.1 IBC pipeline symmetrically to the IDR path lifted in
        // round 90.
        // sps_alf_flag and sps_dra_flag are handled by the round-11 post-filter
        // pipeline — they no longer gate the Unsupported path.
        // Round 416: single_tile_in_pic_flag is lifted — multi-tile P/B
        // pictures decode through the §7.3.8.1 tiled walker below.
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
        let (header, plumbing, consumed_bytes) = crate::slice_header::parse_non_idr(
            slice_nal_rbsp,
            &ctx,
            pps.num_ref_idx_default_active_minus1,
            |header, br| crate::resolve_slice_tiles(sps, pps, header, br),
        )?;
        let (prior_slices, surface, prior_order, prior_lists) = if let Some(prev) = previous {
            (
                Some(prev.slices),
                Some(prev.surface),
                Some(prev.order),
                Some(prev.references),
            )
        } else {
            (None, None, None, None)
        };
        let slices = crate::PictureSlices::collect(
            prior_slices,
            header,
            temporal_id,
            pts,
            pps.num_tiles_in_pic(),
            &plumbing.order,
        )?;
        let header = &slices.header;
        let slice_is_b = header.slice_type == crate::slice_header::SliceType::B;
        let slice_is_i = header.slice_type == crate::slice_header::SliceType::I;
        let (num_ref_idx_active_minus1_l0, num_ref_idx_active_minus1_l1) =
            if header.num_ref_idx_active_override_flag {
                (
                    header.num_ref_idx_active_minus1[0],
                    header.num_ref_idx_active_minus1[1],
                )
            } else {
                (
                    pps.num_ref_idx_default_active_minus1[0],
                    pps.num_ref_idx_default_active_minus1[1],
                )
            };
        let slice_deblocking_filter_flag = header.slice_deblocking_filter_flag;
        let slice_qp = header.slice_qp;
        let slice_cb_qp_offset = header.slice_cb_qp_offset;
        let slice_cr_qp_offset = header.slice_cr_qp_offset;

        // Round-9 POC derivation (§8.3.1).
        let max_poc_lsb = if sps.sps_pocs_flag {
            1i32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4)
        } else {
            1
        };
        let slice_poc_lsb = header.slice_pic_order_cnt_lsb as i32;
        let sub_gop_length = 1i32 << sps.log2_sub_gop_length.min(5);
        let (poc, doc_offset, next_anchor) = if let Some(order) = prior_order {
            order
        } else if sps.sps_pocs_flag {
            let poc = self.derive_poc(slice_poc_lsb, max_poc_lsb);
            (
                poc,
                0,
                if temporal_id == 0 {
                    poc
                } else {
                    self.poc_anchor
                },
            )
        } else {
            // §8.3.1 eqs. 157-163: coding-order POC over the sub-GOP
            // shape (`SubGopLength`, `TemporalId`, `DocOffset`).
            crate::ref_lists::derive_poc_with_anchor(
                self.poc_anchor,
                self.prev_doc_offset,
                temporal_id,
                sub_gop_length,
            )
        };
        // §8.3.3.2: under `sps_rpl_flag == 0` a `TemporalId == 0`
        // picture re-marks the DPB before its lists are built — the
        // pictures the eq. 169/170 walk marks "unused for reference"
        // leave the buffer (their output already went out at insert).
        if prior_order.is_none() && !sps.sps_rpl_flag && temporal_id == 0 {
            let infos: Vec<crate::ref_lists::RefPicInfo> = self
                .dpb
                .iter()
                .map(|e| crate::ref_lists::RefPicInfo {
                    poc: e.poc,
                    temporal_id: e.temporal_id,
                })
                .collect();
            let keep = crate::ref_lists::mark_references_rpl_flag0(
                &infos,
                poc,
                sps.log2_sub_gop_length,
                1i32 << sps.log2_ref_pic_gap_length.min(5),
                sps.max_num_tid0_ref_pics,
            );
            for (e, k) in self.dpb.iter_mut().zip(keep.iter()) {
                e.used_for_reference = *k;
            }
            self.dpb.retain(|e| e.used_for_reference);
        }

        // Non-IDR I slices can mark prior references in the RPL, but
        // need no active prediction lists to reconstruct their samples.
        let n_active_l0 = if slice_is_i {
            0
        } else {
            (num_ref_idx_active_minus1_l0 + 1) as usize
        };
        let n_active_l1 = if slice_is_b {
            (num_ref_idx_active_minus1_l1 + 1) as usize
        } else {
            0
        };
        // In the ISO BP_SET streams the PPS defaults to one active
        // reference but unoverridden, implicit lists use the SPS budget.
        // Build the longer lists once, then try the §7.4.5 defaults first.
        let implicit_budget = if !sps.sps_rpl_flag
            && !header.num_ref_idx_active_override_flag
            && pps.num_ref_idx_default_active_minus1 == [0, 0]
        {
            sps.max_num_tid0_ref_pics as usize
        } else {
            0
        };
        let (mut pocs_l0, mut pocs_l1) = if let Some([l0, l1]) = prior_lists {
            (l0, l1)
        } else if sps.sps_rpl_flag {
            // Both lists participate in marking, including L1 on a P slice.
            let rpl_l0 = self.resolve_slice_rpl(header, sps, 0)?;
            let rpl_l1 = self.resolve_slice_rpl(header, sps, 1)?;
            let [l0, l1] = self.explicit_ref_pocs(
                [&rpl_l0, &rpl_l1],
                poc,
                [n_active_l0, n_active_l1],
                max_poc_lsb,
            )?;
            (l0, l1)
        } else {
            // §8.3.2.2: lists built from the marked DPB pictures by
            // POC distance and TemporalId (eqs. 167/168); a list that
            // cannot be filled shrinks NumRefIdxActive (step 3).
            let [l0, l1] = self.implicit_ref_pocs(
                poc,
                temporal_id,
                n_active_l0.max(implicit_budget),
                if slice_is_b {
                    n_active_l1.max(implicit_budget)
                } else {
                    0
                },
                slice_is_b,
            )?;
            (l0, l1)
        };

        if consumed_bytes >= slice_nal_rbsp.len() {
            return Err(Error::invalid(
                "evc decoder: no slice_data bytes after NonIDR header",
            ));
        }
        let slice_data_bytes = &slice_nal_rbsp[consumed_bytes..];
        let subset_ranges = plumbing.subset_ranges(slice_data_bytes.len())?;
        let ctb_log2_size_y = sps.log2_ctu_size_minus5 + 5;
        let min_cb_log2_size_y = sps.log2_min_cb_size_minus2 + 2;
        // eq. 51: MaxTbLog2SizeY is the constant 6 — NOT derived from the
        // CTU size. A 64×64 CB is a single TB; only a 128-CTU stream's
        // larger CBs tile into multiple TBs (§7.3.8.4 / §8.4.5 / §8.5.6).
        let max_tb_log2_size_y = 6;
        let log2_max_ibc_cand_size = sps.log2_max_ibc_cand_size().unwrap_or(0);
        let walk = SliceWalkInputs {
            pic_width: sps.pic_width_in_luma_samples,
            pic_height: sps.pic_height_in_luma_samples,
            ctb_log2_size_y,
            min_cb_log2_size_y,
            max_tb_log2_size_y,
            chroma_format_idc: sps.chroma_format_idc,
            cu_qp_delta_enabled: pps.cu_qp_delta_enabled_flag,
            sps_adcc_flag: sps.sps_adcc_flag,
            sps_eipd_flag: sps.sps_eipd_flag,
            sps_dquant_flag: sps.sps_dquant_flag,
            cu_qp_delta_area: pps.log2_cu_qp_delta_area_minus6 + 6,
            sps_ibc_flag: sps.sps_ibc_flag,
            log2_max_ibc_cand_size,
            // §7.3.8.2: thread the slice-header ALF map controls so the
            // CTU walker decodes the per-CTU `alf_ctb_*` applicability
            // map when the slice signals it.
            slice_alf_enabled_flag: header.slice_alf_enabled_flag,
            slice_alf_map_flag: header.slice_alf_map_flag,
            slice_chroma_alf_enabled_flag: header.slice_chroma_alf_enabled_flag,
            slice_alf_chroma_map_flag: header.slice_alf_chroma_map_flag,
            slice_chroma2_alf_enabled_flag: header.slice_chroma2_alf_enabled_flag,
            slice_alf_chroma2_map_flag: header.slice_alf_chroma2_map_flag,
            // Round 391: thread the real §7.3.8.3 BTT/SUCO gates.
            tree_gates: crate::slice_data::CodingTreeGates::from_sps(sps),
        };
        let decode = SliceDecodeInputs {
            slice_qp: slice_qp as i32,
            sps_iqt_flag: sps.sps_iqt_flag,
            chroma_qp_table: sps.chroma_qp_table.as_ref(),
            bit_depth_luma: sps.bit_depth_y(),
            bit_depth_chroma: sps.bit_depth_c(),
            enable_deblock: slice_deblocking_filter_flag,
            // Round 397: §8.8.3 advanced deblocking + the eq. 86/87
            // slice offsets.
            sps_addb_flag: sps.sps_addb_flag,
            filter_offset_a: header.slice_alpha_offset,
            filter_offset_b: header.slice_beta_offset,
            slice_cb_qp_offset,
            slice_cr_qp_offset,
            sps_ibc_flag: sps.sps_ibc_flag,
            log2_max_ibc_cand_size,
            sps_htdf_flag: sps.sps_htdf_flag,
        };
        // Resolve POCs to DPB views. This consumes immutable borrows
        // of `self.dpb`, so we collect into an owned Vec<RefPictureView>
        // first.
        let ref_list_l0 = self.dpb_views_for_pocs(&pocs_l0)?;
        let ref_list_l1 = if slice_is_b {
            self.dpb_views_for_pocs(&pocs_l1)?
        } else {
            Vec::new()
        };
        // §8.3.4 — ColPic = RefPicList[ col_pic_list_idx ][ col_pic_ref_idx ]
        // (col_pic_list_idx inferred 0 for P / 1 for B when unsignalled).
        // The motion field is only retained for previously decoded P/B
        // pictures; an IDR ColPic (all-intra) yields no collocated motion
        // and the temporal merge slot stays empty.
        let col_pocs_list = if slice_is_b && header.col_pic_list_idx == 1 {
            &pocs_l1
        } else {
            &pocs_l0
        };
        let tmvp_source = crate::tmvp::TmvpSource::from_header(header);
        let col_pic = col_pocs_list
            .get(header.col_pic_ref_idx as usize)
            .and_then(|&poc| self.dpb_find(poc))
            .and_then(|entry| entry.collocated_inputs(sps, tmvp_source));
        // §8.3.2.2 reduces NumRefIdxActive when fewer references are
        // available. Use the same counts for CABAC and motion prediction.
        let temporal = [&pocs_l0, &pocs_l1].map(|list| {
            let entry = self.dpb_find(*list.first()?)?;
            entry.side_info.as_ref()
        });
        let options = crate::slice_data::ReconstructionOptions {
            constrained_intra: pps.constrained_intra_pred_flag,
            htdf_padding: self.htdf_padding,
        };
        let decode_with = |n0: usize, n1: usize, previous| {
            let inputs = InterDecodeInputs {
                walk,
                decode,
                slice_is_b,
                num_ref_idx_active_minus1_l0: n0.saturating_sub(1) as u32,
                num_ref_idx_active_minus1_l1: n1.saturating_sub(1) as u32,
                ref_list_l0: &ref_list_l0[..n0],
                ref_list_l1: &ref_list_l1[..n1],
                // §7.3.8.4 tool gates from the SPS + the slice header's
                // mmvd_group_enable_flag. All-false when sps_admvp_flag == 0
                // (the historical Baseline path, byte-identical).
                inter_tool_gates: crate::inter_cu_syntax::InterToolGates {
                    sps_admvp_flag: sps.sps_admvp_flag,
                    sps_amvr_flag: sps.sps_amvr_flag,
                    sps_mmvd_flag: sps.sps_mmvd_flag,
                    sps_affine_flag: sps.sps_affine_flag,
                    mmvd_group_enable_flag: header.mmvd_group_enable_flag,
                    sps_dmvr_flag: sps.sps_dmvr_flag,
                },
                // §8.5.2.3.3 / §8.5.2.3.9 POC context: the derived slice POC
                // plus the resolved reference-list POCs (parallel to the
                // RefPictureView lists above).
                pocs: crate::slice_data::InterPocs {
                    curr_poc: poc,
                    ref_pocs_l0: &pocs_l0[..n0],
                    ref_pocs_l1: &pocs_l1[..n1],
                },
                col_pic,
            };
            crate::slice_data::decode_inter_tiles(
                slice_data_bytes,
                inputs,
                &plumbing.order,
                &subset_ranges,
                &plumbing.layout,
                crate::slice_data::InterReferences {
                    temporal,
                    options,
                    hmvp_enabled: sps.sps_hmvp_flag,
                    tmvp_source,
                },
                previous,
            )
        };
        let n0 = n_active_l0.min(pocs_l0.len());
        let n1 = n_active_l1.min(pocs_l1.len());
        let pending = |slices, surface, references| PendingNonIdr {
            slices,
            surface,
            order: (poc, doc_offset, next_anchor),
            references,
        };
        let (pic, side_info, alf_ctb_map) = if slice_is_i {
            let previous = match surface {
                Some(NonIdrSurface::Intra(prev)) => Some(*prev),
                None => None,
                _ => {
                    return Err(Error::invalid(
                        "evc decoder: inter slice before intra slice",
                    ));
                }
            };
            let surface = crate::slice_data::decode_idr_tiles(
                slice_data_bytes,
                walk,
                decode,
                &plumbing.order,
                &subset_ranges,
                &plumbing.layout,
                options,
                previous,
            )?;
            if !slices.complete() {
                self.pending_non_idr = Some(pending(
                    slices,
                    NonIdrSurface::Intra(Box::new(surface)),
                    [pocs_l0, pocs_l1],
                ));
                return Ok(None);
            }
            let (pic, stats, grid) = crate::slice_data::finish_intra(surface, walk, decode)?;
            (pic, grid, stats.alf_ctb_map)
        } else {
            let surface = match surface {
                Some(NonIdrSurface::Inter(prev)) => {
                    // Reuse the working list sizes from the first slice.
                    decode_with(pocs_l0.len(), pocs_l1.len(), Some(*prev))?
                }
                Some(NonIdrSurface::Intra(_)) => {
                    return Err(Error::invalid(
                        "evc decoder: intra slice before inter slice",
                    ));
                }
                None => match decode_with(n0, n1, None) {
                    Ok(decoded) => {
                        pocs_l0.truncate(n0);
                        pocs_l1.truncate(n1);
                        decoded
                    }
                    // Each attempt owns its CABAC state, reconstructed picture
                    // and side information. Never retry an explicit list or an
                    // override, and preserve the first error if both fail.
                    Err(first)
                        if implicit_budget > 1 && (pocs_l0.len() > n0 || pocs_l1.len() > n1) =>
                    {
                        decode_with(pocs_l0.len(), pocs_l1.len(), None).map_err(|_| first)?
                    }
                    Err(err) => return Err(err),
                },
            };
            if !slices.complete() {
                self.pending_non_idr = Some(pending(
                    slices,
                    NonIdrSurface::Inter(Box::new(surface)),
                    [pocs_l0, pocs_l1],
                ));
                return Ok(None);
            }
            let (pic, stats) = crate::slice_data::finish_inter(surface, walk, decode)?;
            (pic, stats.side_info, stats.alf_ctb_map)
        };

        // Update §8.3.1 prev-LSB tracker for the next non-IDR picture.
        if sps.sps_pocs_flag {
            // Walk poc back into msb / lsb decomposition.
            let lsb = ((poc % max_poc_lsb) + max_poc_lsb) % max_poc_lsb;
            self.poc_msb = poc - lsb;
            self.prev_poc_lsb = lsb;
        }
        self.poc_anchor = next_anchor;
        self.prev_doc_offset = doc_offset;

        Ok(Some((
            NonIdrDecodeResult {
                pic,
                poc,
                side_info,
                ref_pocs_l0: pocs_l0,
                ref_pocs_l1: pocs_l1,
                alf_ctb_map,
                // §8.9 chroma path (ChromaArrayType 1..2): the plane is filtered
                // when the slice-level chroma ALF enable is set (the per-CTB
                // chroma map flags are inferred 0 in the Baseline 4:2:0 case).
                luma_alf_enabled: header.slice_alf_enabled_flag,
                chroma_cb_enabled: header.slice_chroma_alf_enabled_flag,
                chroma_cr_enabled: header.slice_chroma2_alf_enabled_flag,
                // Round 126: surface the slice-referenced APS ids so
                // `apply_post_filters` can pull from the right cache slot.
                alf_luma_aps_id: header.slice_alf_luma_aps_id,
                alf_chroma_aps_id: header.slice_alf_chroma_aps_id,
                alf_chroma2_aps_id: header.slice_alf_chroma2_aps_id,
                tile_layout: plumbing.layout,
            },
            slices.pts,
        )))
    }

    /// Resolve the slice's RPL for list `list_x` (0 or 1) into a concrete
    /// `RefPicListStruct`. Either inline (`slice_rpl[list_x] = Some`) or
    /// indirected through the SPS via `ref_pic_list_idx[list_x]`.
    fn resolve_slice_rpl(
        &self,
        header: &crate::slice_header::SliceHeader,
        sps: &Sps,
        list_x: usize,
    ) -> Result<crate::rpl::RefPicListStruct> {
        if let Some(ref rpl) = header.slice_rpl[list_x] {
            return Ok(rpl.clone());
        }
        // SPS-resident RPL: `ref_pic_list_idx[list_x]` selects an entry.
        let idx = header.ref_pic_list_idx[list_x] as usize;
        let sps_rpls = if list_x == 0 {
            &sps.ref_pic_list_structs_l0
        } else {
            &sps.ref_pic_list_structs_l1
        };
        sps_rpls.get(idx).cloned().ok_or_else(|| {
            Error::invalid(format!(
                "evc decoder: ref_pic_list_idx[{list_x}] = {idx} but SPS has {} RPLs",
                sps_rpls.len()
            ))
        })
    }

    /// §8.3.2.2 reference picture list construction for
    /// `sps_rpl_flag == 0` streams over the DPB pictures marked "used
    /// for reference" (the shared [`crate::ref_lists`] derivation the
    /// encoder's mirror DPB runs too).
    fn implicit_ref_pocs(
        &self,
        curr_poc: i32,
        temporal_id: u8,
        n_active_l0: usize,
        n_active_l1: usize,
        slice_is_b: bool,
    ) -> Result<[Vec<i32>; 2]> {
        let refs: Vec<crate::ref_lists::RefPicInfo> = self
            .dpb
            .iter()
            .filter(|e| e.used_for_reference)
            .map(|e| crate::ref_lists::RefPicInfo {
                poc: e.poc,
                temporal_id: e.temporal_id,
            })
            .collect();
        if refs.is_empty() {
            return Err(Error::invalid("evc decoder: P/B slice with empty DPB"));
        }
        let lists = crate::ref_lists::construct_ref_pic_lists_rpl_flag0(
            &refs,
            curr_poc,
            temporal_id,
            [n_active_l0, n_active_l1],
            slice_is_b,
        );
        if lists[0].is_empty() || (slice_is_b && lists[1].is_empty()) {
            return Err(Error::invalid(
                "evc decoder: §8.3.2.2 reference picture list construction found no usable picture",
            ));
        }
        Ok(lists)
    }

    /// Convert a list of resolved POCs into borrowed [`RefPictureView`]s
    /// from the DPB. Bails with `Error::Invalid` if any POC isn't in
    /// the buffer.
    fn dpb_views_for_pocs(&self, pocs: &[i32]) -> Result<Vec<RefPictureView<'_>>> {
        let mut out = Vec::with_capacity(pocs.len());
        for &poc in pocs {
            let entry = self.dpb_find(poc).ok_or_else(|| {
                Error::invalid(format!(
                    "evc decoder: reference picture POC {poc} not in DPB"
                ))
            })?;
            let pic = &entry.pic;
            out.push(RefPictureView {
                y: &pic.y,
                cb: &pic.cb,
                cr: &pic.cr,
                width: pic.width,
                height: pic.height,
                y_stride: pic.y_stride(),
                c_stride: pic.c_stride(),
                chroma_format_idc: pic.chroma_format_idc,
            });
        }
        Ok(out)
    }

    /// Round-11 post-filter pass: apply ALF (§8.9) then DRA (§8.10) to
    /// a decoded picture if the corresponding APS has been cached and the
    /// SPS flags indicate they are active. This is called after deblocking
    /// for every IDR and non-IDR slice.
    ///
    /// Round 113: when the slice decoded a per-CTU `alf_ctb_*` applicability
    /// map (§7.3.8.2) that turns at least one luma CTB on, the §8.9 luma
    /// apply is masked per coding tree block via [`alf::apply_alf_with_map`].
    /// An all-off map (the minimal-header IDR path that doesn't thread the
    /// slice ALF enables) falls back to the whole-plane [`alf::apply_alf`],
    /// preserving the round-11 behaviour.
    ///
    /// Round 126: the slice's `slice_alf_luma_aps_id` /
    /// `slice_alf_chroma_aps_id` / `slice_alf_chroma2_aps_id` (when
    /// present) drive APS selection from the 32-slot cache. When the
    /// slice didn't surface an id (the minimal-header IDR fixture path),
    /// the fallback to the most-recently-stored APS preserves the
    /// pre-round-126 behaviour for existing tests. The DRA path consults
    /// the PPS's `pic_dra_aps_id` via [`Self::dra_aps_for_pps`].
    fn apply_post_filters(&self, pic: &mut YuvPicture, sps: &Sps, in_: PostFilterInputs<'_>) {
        let bd_y = sps.bit_depth_y();
        let bd_c = sps.bit_depth_c();
        let alf_map = in_.alf_ctb_map;
        let chroma_cb_enabled = in_.chroma_cb_enabled;
        let chroma_cr_enabled = in_.chroma_cr_enabled;
        // Spec line 16424: the ALF process runs only when
        // `slice_alf_enabled_flag == 1` or `slice_alf_chroma_idc > 0`
        // (round 458: a slice that codes ALF off keeps its picture).
        let alf_invoked = in_.luma_alf_enabled || chroma_cb_enabled || chroma_cr_enabled;
        if sps.sps_alf_flag && alf_invoked {
            // §7.4.5: when the slice references separate Cb and Cr APS ids
            // (ChromaArrayType == 3 path), the chroma planes may pull from
            // DIFFERENT APS slots than the luma plane. We resolve each
            // referenced id independently and fall back to the luma APS
            // for any chroma slot the slice didn't separately signal —
            // matching the spec's inference of "use the same APS" when
            // only one chroma idc is set.
            let luma_alf = self.alf_aps_for_slice(in_.alf_luma_aps_id);
            let cb_alf = if in_.alf_chroma_aps_id.is_some() {
                self.alf_aps_for_slice(in_.alf_chroma_aps_id)
            } else {
                luma_alf
            };
            let cr_alf = if in_.alf_chroma2_aps_id.is_some() {
                self.alf_aps_for_slice(in_.alf_chroma2_aps_id)
            } else {
                // ChromaArrayType ∈ {1, 2}: a single chroma APS id covers
                // both planes when `slice_alf_chroma_idc == 3`; the Cb
                // resolution applies to Cr too.
                cb_alf
            };
            if let Some(alf_data) = luma_alf {
                if alf_map.any_luma_on() {
                    // Round-120: classified per-sample luma apply (§8.8.4.2
                    // + §8.8.4.3 + §8.9.4) drives the filter selection from
                    // the per-CTB classification rather than always using
                    // filter set 0. Round 416: over the §8.8.4.5 per-CTB
                    // padded inputs with the edge-availability derivation.
                    alf::apply_alf_luma_availability(pic, alf_data, alf_map, &in_.alf_avail, bd_y);
                    apply_chroma_alf_masked_or_whole_plane(
                        pic,
                        alf_map,
                        cb_alf,
                        cr_alf,
                        chroma_cb_enabled,
                        chroma_cr_enabled,
                        &in_.alf_avail,
                        bd_c,
                    );
                } else if chroma_cb_enabled || chroma_cr_enabled {
                    // No luma CTUs flagged but chroma is enabled: only chroma
                    // apply (matches §8.9 lines 18099-18116 / round-113 wiring).
                    // Round 126: split the per-plane apply so each pulls from
                    // its own APS slot rather than forcing both through the
                    // luma APS via `apply_alf_with_map`.
                    apply_chroma_alf_masked_or_whole_plane(
                        pic,
                        alf_map,
                        cb_alf,
                        cr_alf,
                        chroma_cb_enabled,
                        chroma_cr_enabled,
                        &in_.alf_avail,
                        bd_c,
                    );
                } else {
                    // Minimal-header IDR path (no per-CTU map threaded):
                    // preserve round-11 behaviour and apply the whole-plane
                    // filter (now spec-scaled per §8.8.4.2 eq. 1287).
                    alf::apply_alf(pic, alf_data, bd_y, bd_c);
                }
            }
        }
        if sps.sps_dra_flag {
            // Round 416: the DRA apply is full-code-space (one LUT entry
            // per sample value at the picture's bit depth, boundaries
            // scaled from the §7.3.6 10-bit domain), so high-bit-depth
            // pictures map instead of skipping.
            if let Some(dra_data) = self.dra_aps_for_pps(in_.dra_aps_id) {
                dra::apply_dra(pic, dra_data, bd_y, bd_c);
            }
        }
    }
}

impl EvcDecoder {
    /// §8.3.3.1 marks references using the union of the complete lists.
    /// Inactive entries can be needed by a later picture, but must never
    /// become motion candidates in the current slice. Output frames are
    /// already queued independently of the DPB.
    fn explicit_ref_pocs(
        &mut self,
        rpls: [&crate::rpl::RefPicListStruct; 2],
        cur_poc: i32,
        active: [usize; 2],
        max_poc_lsb: i32,
    ) -> Result<[Vec<i32>; 2]> {
        let mut l0 = self.build_ref_pocs(rpls[0], cur_poc, active[0], max_poc_lsb)?;
        let mut l1 = self.build_ref_pocs(rpls[1], cur_poc, active[1], max_poc_lsb)?;
        let referenced = |entry: &DpbEntry| l0.contains(&entry.poc) || l1.contains(&entry.poc);
        if self.dpb.iter().filter(|entry| referenced(entry)).count() >= MAX_DPB_ENTRIES {
            return Err(Error::invalid(
                "evc decoder: no DPB slot for current picture",
            ));
        }
        self.dpb.retain(referenced);
        l0.truncate(active[0]);
        l1.truncate(active[1]);
        Ok([l0, l1])
    }

    /// §8.3.2.1 constructs the full explicit list. Missing active entries
    /// are errors. Missing inactive entries are ignored for marking, but
    /// their STRP deltas still advance the running POC.
    fn build_ref_pocs(
        &self,
        rpl: &crate::rpl::RefPicListStruct,
        cur_poc: i32,
        n_active: usize,
        max_poc_lsb: i32,
    ) -> Result<Vec<i32>> {
        if rpl.entries.len() < n_active {
            return Err(Error::invalid(format!(
                "evc decoder: RPL has {} entries but n_active = {n_active}",
                rpl.entries.len()
            )));
        }
        let mut out = Vec::with_capacity(rpl.entries.len());
        let mut running = cur_poc;
        for (i, entry) in rpl.entries.iter().enumerate() {
            match *entry {
                crate::rpl::RefPicListEntry::Strp { delta_poc_st, sign } => {
                    let delta = i32::try_from(delta_poc_st)
                        .map_err(|_| Error::invalid("evc decoder: STRP delta outside i32"))?;
                    running = running
                        .checked_add(if sign { delta } else { -delta })
                        .ok_or_else(|| Error::invalid("evc decoder: STRP POC overflow"))?;
                    if self.dpb_find(running).is_some() {
                        out.push(running);
                    } else if i < n_active {
                        return Err(Error::invalid(format!(
                            "evc decoder: reference picture POC {running} not in DPB"
                        )));
                    }
                }
                crate::rpl::RefPicListEntry::Ltrp { poc_lsb_lt } => {
                    // LTRPs are absolute and do not advance the STRP chain.
                    let mask = max_poc_lsb - 1;
                    let lsb = (poc_lsb_lt as i32) & mask;
                    if let Some(entry) = self.dpb.iter().find(|e| (e.poc & mask) == lsb) {
                        out.push(entry.poc);
                    } else if i < n_active {
                        return Err(Error::invalid(format!(
                            "evc decoder: LTRP poc_lsb_lt {lsb} not in DPB"
                        )));
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Run the §8.8.4.4 chroma type filtering process per coding tree block.
///
/// Round 145 closes round-113's chroma half: when the slice decoded a
/// per-CTU `alf_ctb_chroma_flag` / `alf_ctb_chroma2_flag` (the
/// `ChromaArrayType == 3` path), the chroma apply now walks the per-CTB
/// map via [`alf::apply_alf_chroma_masked`] instead of the
/// round-126 whole-plane fallback. When the chroma map is all-off but
/// the slice-level chroma enable is set (the `ChromaArrayType ∈ {1, 2}`
/// path, where the per-CTB flags are inferred 0 and never override the
/// slice enable), the whole-plane [`alf::apply_alf_chroma`] is invoked —
/// matching §8.9 lines 18099-18116.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_chroma_alf_masked_or_whole_plane(
    pic: &mut crate::picture::YuvPicture,
    alf_map: &alf::AlfCtbMap,
    cb_alf: Option<&alf::AlfData>,
    cr_alf: Option<&alf::AlfData>,
    chroma_cb_enabled: bool,
    chroma_cr_enabled: bool,
    avail: &alf::AlfInputAvailability<'_>,
    bd_c: u32,
) {
    if pic.chroma_format_idc == 0 {
        return;
    }
    let cb_map_on = alf_map.chroma_cb.iter().any(|&b| b);
    let cr_map_on = alf_map.chroma_cr.iter().any(|&b| b);
    if chroma_cb_enabled && let Some(cb_data) = cb_alf {
        if cb_map_on {
            // §8.8.4.4 per-CTB Cb apply, gated by alf_ctb_chroma_flag,
            // over the §8.8.4.6 padded inputs (round 416).
            alf::apply_alf_chroma_availability(
                pic,
                &cb_data.chroma_filters[0],
                alf_map,
                avail,
                1,
                bd_c,
            );
        } else {
            alf::apply_alf_chroma(pic, &cb_data.chroma_filters[0], 1, bd_c);
        }
    }
    if chroma_cr_enabled && let Some(cr_data) = cr_alf {
        if cr_map_on {
            // §8.8.4.4 per-CTB Cr apply, gated by alf_ctb_chroma2_flag,
            // over the §8.8.4.6 padded inputs (round 416).
            alf::apply_alf_chroma_availability(
                pic,
                &cr_data.chroma_filters[0],
                alf_map,
                avail,
                2,
                bd_c,
            );
        } else {
            alf::apply_alf_chroma(pic, &cr_data.chroma_filters[0], 2, bd_c);
        }
    }
}

/// Extract the `w × h` window at `(x0, y0)` from a `stride`-wide plane.
/// The stream-level shape of an output picture: the cropped display
/// size, the chroma format and the bit depth (frames carry none of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutShape {
    width: u32,
    height: u32,
    chroma_format_idc: u32,
    bit_depth: u32,
}

impl OutShape {
    fn of_picture(pic: &YuvPicture, crop: CropWindow) -> Self {
        Self {
            width: pic.width - crop.left - crop.right,
            height: pic.height - crop.top - crop.bottom,
            chroma_format_idc: pic.chroma_format_idc,
            bit_depth: pic.bit_depth,
        }
    }

    fn of_sps(sps: &Sps) -> Self {
        let crop = CropWindow::from_sps(sps);
        Self {
            width: sps.pic_width_in_luma_samples - crop.left - crop.right,
            height: sps.pic_height_in_luma_samples - crop.top - crop.bottom,
            chroma_format_idc: sps.chroma_format_idc,
            bit_depth: sps.bit_depth_y(),
        }
    }

    /// The packed layout [`picture_to_video_frame`] emits: one byte per
    /// sample at 8 bits, two little-endian bytes above. Depths without
    /// a named format leave `pixel_format` unset.
    fn pixel_format(&self) -> Option<PixelFormat> {
        Some(match (self.chroma_format_idc, self.bit_depth) {
            (0, 8) => PixelFormat::Gray8,
            (0, 10) => PixelFormat::Gray10Le,
            (0, 12) => PixelFormat::Gray12Le,
            (0, 16) => PixelFormat::Gray16Le,
            (1, 8) => PixelFormat::Yuv420P,
            (1, 10) => PixelFormat::Yuv420P10Le,
            (1, 12) => PixelFormat::Yuv420P12Le,
            (2, 8) => PixelFormat::Yuv422P,
            (2, 10) => PixelFormat::Yuv422P10Le,
            (2, 12) => PixelFormat::Yuv422P12Le,
            (3, 8) => PixelFormat::Yuv444P,
            (3, 10) => PixelFormat::Yuv444P10Le,
            (3, 12) => PixelFormat::Yuv444P12Le,
            _ => return None,
        })
    }

    fn params(&self, codec_id: &CodecId) -> CodecParameters {
        let mut p = CodecParameters::video(codec_id.clone());
        p.width = Some(self.width);
        p.height = Some(self.height);
        p.pixel_format = self.pixel_format();
        p
    }
}

/// Pack the display window directly into byte-strided output planes.
/// Reference pictures retain the entire coded grid.
fn picture_to_video_frame_cropped(
    pic: &YuvPicture,
    pts: Option<i64>,
    crop: CropWindow,
) -> VideoFrame {
    let width = pic.width - crop.left - crop.right;
    let height = pic.height - crop.top - crop.bottom;
    let bytes = if pic.bit_depth <= 8 { 1 } else { 2 };
    let pack = |src: &[u16], pitch: usize, sub_w: u32, sub_h: u32| {
        let w = width.div_ceil(sub_w) as usize;
        let h = height.div_ceil(sub_h) as usize;
        let stride = w * bytes;
        let mut data = vec![0; stride * h];
        let origin = (crop.top / sub_h) as usize * pitch + (crop.left / sub_w) as usize;
        for y in 0..h {
            let start = origin + y * pitch;
            let row = &src[start..start + w];
            let dest = &mut data[y * stride..(y + 1) * stride];
            if bytes == 1 {
                for (out, &v) in dest.iter_mut().zip(row) {
                    *out = v as u8;
                }
            } else {
                for (out, &v) in dest.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                    *out = v.to_le_bytes();
                }
            }
        }
        VideoPlane { stride, data }
    };
    let mut planes = Vec::with_capacity(if pic.chroma_format_idc == 0 { 1 } else { 3 });
    planes.push(pack(&pic.y, pic.y_stride(), 1, 1));
    if pic.chroma_format_idc != 0 {
        let (sx, sy) = sub_wh(pic.chroma_format_idc);
        planes.push(pack(&pic.cb, pic.c_stride(), sx, sy));
        planes.push(pack(&pic.cr, pic.c_stride(), sx, sy));
    }
    VideoFrame { pts, planes }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `derive_poc` mirrors §8.3.1 wrap detection: when the new LSB is
    /// less than the previous LSB by more than half of `MaxPicOrderCntLsb`,
    /// the MSB advances by `MaxPicOrderCntLsb`.
    #[test]
    fn derive_poc_wraps_on_lsb_rollover() {
        let mut dec = EvcDecoder::new();
        // 8-bit POC LSB → MaxPicOrderCntLsb = 256.
        let max = 256;
        // Start at POC 100.
        dec.poc_msb = 0;
        dec.prev_poc_lsb = 100;
        // Next slice LSB = 110 → no wrap. POC = 110.
        assert_eq!(dec.derive_poc(110, max), 110);
        // Next slice LSB = 5 (after prev=200) → wrap. POC = 256 + 5 = 261.
        dec.prev_poc_lsb = 200;
        assert_eq!(dec.derive_poc(5, max), 261);
        // Next slice LSB = 200 (after prev=5) → reverse wrap. POC = -56.
        dec.prev_poc_lsb = 5;
        assert_eq!(dec.derive_poc(200, max), -56);
    }

    fn test_reference(poc: i32, temporal_id: u8) -> DpbEntry {
        let mut pic = YuvPicture::new(64, 64, 1, 8).unwrap();
        pic.y.fill(20 + poc as u16);
        DpbEntry {
            pic,
            poc,
            pts: None,
            used_for_reference: true,
            temporal_id,
            output_emitted: true,
            side_info: None,
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            crop: CropWindow::default(),
        }
    }

    #[test]
    fn implicit_temporal_scaling_uses_one_collocated_poc_order() {
        use crate::tmvp::TmvpSource;
        let mut sps = implicit_sps();
        let mut entry = test_reference(8, 1);
        entry.ref_pocs_l0 = vec![0, 16];
        entry.ref_pocs_l1 = vec![16, 0];
        entry.side_info = Some(crate::deblock::SideInfoGrid::new(64, 64));

        let col = entry.collocated_inputs(&sps, TmvpSource::PerList).unwrap();
        assert_eq!(col.ref_pocs_l0, &[0, 16]);
        assert_eq!(col.ref_pocs_l1, &[0, 16]);

        let assigned = TmvpSource::Assigned { source_list: 1 };
        let col = entry.collocated_inputs(&sps, assigned).unwrap();
        assert_eq!(col.ref_pocs_l1, &[16, 0]);

        sps.sps_rpl_flag = true;
        let col = entry.collocated_inputs(&sps, TmvpSource::PerList).unwrap();
        assert_eq!(col.ref_pocs_l1, &[16, 0]);
    }

    fn implicit_sps() -> Sps {
        let cfg = crate::headers_enc::EncSequenceConfig {
            width: 64,
            height: 64,
            level_idc: 51,
            bit_depth: 8,
            cm_init: false,
            max_num_tid0_ref_pics: 2,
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
        crate::sps::parse(&crate::headers_enc::write_sps_rbsp(&cfg).unwrap()).unwrap()
    }

    #[test]
    fn implicit_lists_keep_the_previous_anchor_across_a_full_sub_gop() {
        let mut dec = EvcDecoder::new();
        let mut sps = implicit_sps();
        sps.log2_sub_gop_length = 4;
        dec.sps = Some(sps);
        for poc in 0..=16i32 {
            let tid = 4 - poc.trailing_zeros().min(4) as u8;
            dec.dpb_insert(test_reference(poc, tid));
        }
        assert_eq!(dec.dpb.len(), MAX_DPB_ENTRIES);
        assert!(dec.dpb_find(1).is_none());
        let [l0, l1] = dec.implicit_ref_pocs(32, 0, 2, 2, true).unwrap();
        assert_eq!(l0, [16, 0]);
        assert_eq!(l1, [16, 0]);
    }

    #[test]
    fn implicit_p_slice_accepts_pps_and_sps_reference_counts() {
        let sps = implicit_sps();
        let pps = crate::pps::parse(&crate::headers_enc::write_pps_rbsp().unwrap()).unwrap();
        for second_reference in [false, true] {
            let mut dec = EvcDecoder::new();
            dec.poc_anchor = 1;
            dec.dpb_insert(test_reference(0, 0));
            dec.dpb_insert(test_reference(1, 0));
            let mut rbsp = crate::headers_enc::write_p_slice_header(29, false).unwrap();
            let mut enc = crate::cabac::CabacEncoder::new();
            enc.encode_decision(41, 1, 0); // unsplit CTU
            enc.encode_decision(47, 1, 0); // non-skip
            enc.encode_decision(61, 1, 0); // inter
            if second_reference {
                enc.encode_decision(72, 2, 1); // ref_idx_l0 = 1
            }
            for i in 3..6 {
                enc.encode_decision(48, i, 1);
            } // mvp_idx_l0 = 3
            enc.encode_decision(73, 1, 1); // zero motion differences
            enc.encode_decision(73, 1, 1);
            enc.encode_decision(74, 1, 0); // no residual
            enc.encode_terminate(true);
            rbsp.extend(enc.finish());
            let (result, _) = dec
                .decode_non_idr(&sps, &pps, &rbsp, 0, None)
                .unwrap()
                .expect("complete picture");
            let (refs, expected) = if second_reference {
                (vec![1, 0], 20)
            } else {
                (vec![1], 21)
            };
            assert_eq!(result.ref_pocs_l0, refs);
            assert!(result.pic.y.iter().all(|&y| y == expected));
        }
    }

    /// DPB inserts up to MAX_DPB_ENTRIES; eviction picks the lowest POC.
    #[test]
    fn dpb_evicts_lowest_poc_at_capacity() {
        use crate::picture::YuvPicture;
        let mut dec = EvcDecoder::new();
        for i in 0..MAX_DPB_ENTRIES + 1 {
            let pic = YuvPicture::new(4, 4, 1, 8).unwrap();
            dec.dpb_insert(DpbEntry {
                pic,
                poc: i as i32,
                pts: None,
                used_for_reference: true,
                temporal_id: 0,
                output_emitted: false,
                side_info: None,
                ref_pocs_l0: Vec::new(),
                ref_pocs_l1: Vec::new(),
                crop: CropWindow::default(),
            });
        }
        assert_eq!(dec.dpb.len(), MAX_DPB_ENTRIES);
        // POC 0 was evicted; POC 1..MAX_DPB_ENTRIES still present.
        assert!(dec.dpb_find(0).is_none());
        assert!(dec.dpb_find(1).is_some());
        assert!(dec.dpb_find(MAX_DPB_ENTRIES as i32).is_some());
    }

    /// `dpb_flush` clears every entry + resets POC tracker.
    #[test]
    fn dpb_flush_clears_all() {
        use crate::picture::YuvPicture;
        let mut dec = EvcDecoder::new();
        let pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        dec.dpb_insert(DpbEntry {
            pic,
            poc: 5,
            pts: None,
            used_for_reference: true,
            temporal_id: 0,
            output_emitted: false,
            side_info: None,
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            crop: CropWindow::default(),
        });
        dec.poc_msb = 256;
        dec.prev_poc_lsb = 100;
        dec.dpb_flush();
        assert!(dec.dpb.is_empty());
        assert_eq!(dec.poc_msb, 0);
        assert_eq!(dec.prev_poc_lsb, 0);
    }

    /// **Round-10 flush() drain.** A DPB entry that was never pushed
    /// to the output queue (synthesised here by direct insertion) is
    /// emitted by `flush()` in POC order without duplicating entries
    /// that were already enqueued.
    #[test]
    fn round10_flush_drains_unemitted_dpb_entries_in_poc_order() {
        use crate::picture::YuvPicture;
        let mut dec = EvcDecoder::new();
        // Insert three DPB entries directly. POC 1 is marked emitted
        // (simulating "already in out queue from a prior receive_frame").
        // POCs 0 and 2 are NOT yet in `out`. After flush(), the out
        // queue holds POCs {0, 2} in ascending POC order.
        let pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        dec.dpb_insert(DpbEntry {
            pic: pic.clone(),
            poc: 1,
            pts: None,
            used_for_reference: true,
            temporal_id: 0,
            output_emitted: true,
            side_info: None,
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            crop: CropWindow::default(),
        });
        dec.dpb_insert(DpbEntry {
            pic: pic.clone(),
            poc: 0,
            pts: None,
            used_for_reference: true,
            temporal_id: 0,
            output_emitted: false,
            side_info: None,
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            crop: CropWindow::default(),
        });
        dec.dpb_insert(DpbEntry {
            pic,
            poc: 2,
            pts: None,
            used_for_reference: true,
            temporal_id: 0,
            output_emitted: false,
            side_info: None,
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            crop: CropWindow::default(),
        });
        assert!(dec.out.is_empty());
        dec.drain_dpb_to_output();
        // Expect POCs 0 and 2 in the out queue, sorted ascending.
        let pocs: Vec<i32> = dec.out_pocs.iter().copied().collect();
        assert_eq!(pocs, vec![0, 2]);
        // Calling flush again is idempotent: no duplicate emission.
        dec.drain_dpb_to_output();
        let pocs: Vec<i32> = dec.out_pocs.iter().copied().collect();
        assert_eq!(pocs, vec![0, 2]);
    }

    fn short_term_list(deltas: &[i32]) -> crate::rpl::RefPicListStruct {
        crate::rpl::RefPicListStruct {
            num_strp_entries: deltas.len() as u32,
            num_ltrp_entries: 0,
            entries: deltas
                .iter()
                .map(|&delta| crate::rpl::RefPicListEntry::Strp {
                    delta_poc_st: delta.unsigned_abs(),
                    sign: delta >= 0,
                })
                .collect(),
        }
    }

    #[test]
    fn explicit_lists_keep_an_inactive_anchor_across_a_full_sub_gop() {
        let mut dec = EvcDecoder::new();
        for poc in (0..=16i32).filter(|&p| p != 15) {
            dec.dpb_insert(test_reference(poc, 4 - poc.trailing_zeros().min(4) as u8));
        }
        assert_eq!(dec.dpb.len(), MAX_DPB_ENTRIES);
        // The last leaf names POC 0 only in its inactive L0 tail.
        let l0 = short_term_list(&[-1, -2, -4, -8]);
        let l1 = short_term_list(&[1, -2]);
        let active = dec.explicit_ref_pocs([&l0, &l1], 15, [2, 2], 256).unwrap();
        assert_eq!(active, [vec![14, 12], vec![16, 14]]);
        assert_eq!(dec.dpb.len(), 5);
        assert!(dec.dpb_find(0).is_some());
        assert!(dec.dpb_find(13).is_none());
        dec.dpb_insert(test_reference(15, 4));

        // The next anchor uses both POC 16 and POC 0 for prediction.
        let l0 = short_term_list(&[-16, -16, 8]);
        let l1 = short_term_list(&[-16, -16]);
        let active = dec.explicit_ref_pocs([&l0, &l1], 32, [2, 2], 256).unwrap();
        assert_eq!(active, [vec![16, 0], vec![16, 0]]);
        assert_eq!(dec.dpb.len(), 3);
        assert!(dec.dpb_find(8).is_some());
        assert!(dec.dpb_find(15).is_none());
    }

    #[test]
    fn explicit_lists_ignore_missing_inactive_entries_and_mark_both_lists_on_p() {
        use crate::rpl::{RefPicListEntry, RefPicListStruct};
        let mut dec = EvcDecoder::new();
        for poc in [0, 4, 6, 7] {
            dec.dpb_insert(test_reference(poc, 0));
        }
        // The missing POC 5 still seeds the next delta (5 + 1 = 6).
        let l0 = short_term_list(&[-1, -2, 1]);
        let l1 = RefPicListStruct {
            num_strp_entries: 0,
            num_ltrp_entries: 2,
            entries: vec![
                RefPicListEntry::Ltrp { poc_lsb_lt: 2 },
                RefPicListEntry::Ltrp { poc_lsb_lt: 4 },
            ],
        };
        for active in [[2, 0], [1, 1], [4, 0]] {
            assert!(dec.explicit_ref_pocs([&l0, &l1], 8, active, 256).is_err());
            assert_eq!(dec.dpb.len(), 4);
        }
        let active = dec.explicit_ref_pocs([&l0, &l1], 8, [1, 0], 256).unwrap();
        assert_eq!(active, [vec![7], vec![]]);
        assert!(dec.dpb_find(6).is_some());
        assert!(dec.dpb_find(4).is_some());
        assert!(dec.dpb_find(0).is_none());
    }

    #[test]
    fn explicit_lists_require_space_for_the_current_picture() {
        let mut dec = EvcDecoder::new();
        for poc in 0..MAX_DPB_ENTRIES as i32 {
            dec.dpb_insert(test_reference(poc, 0));
        }
        let full = short_term_list(&[-1; MAX_DPB_ENTRIES]);
        let result = dec.explicit_ref_pocs([&full, &full], MAX_DPB_ENTRIES as i32, [1, 1], 256);
        assert!(result.is_err());
        assert_eq!(dec.dpb.len(), MAX_DPB_ENTRIES);
    }

    /// **Round-10 LTRP RPL resolution.** An LTRP entry's `poc_lsb_lt`
    /// resolves to the matching DPB entry's POC (matched against
    /// `poc & (max_poc_lsb − 1)`).
    #[test]
    fn round10_ltrp_rpl_resolves_against_dpb() {
        use crate::picture::YuvPicture;
        use crate::rpl::{RefPicListEntry, RefPicListStruct};
        let mut dec = EvcDecoder::new();
        // 8-bit POC LSB → max_poc_lsb = 256. Insert DPB entries at
        // POCs 0, 1, 5. We'll request an LTRP with poc_lsb_lt = 5
        // (matches POC 5 directly because 5 & 0xFF = 5).
        let pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        for &p in &[0, 1, 5] {
            dec.dpb_insert(DpbEntry {
                pic: pic.clone(),
                poc: p,
                pts: None,
                used_for_reference: true,
                temporal_id: 0,
                output_emitted: true,
                side_info: None,
                ref_pocs_l0: Vec::new(),
                ref_pocs_l1: Vec::new(),
                crop: CropWindow::default(),
            });
        }
        let rpl = RefPicListStruct {
            num_strp_entries: 0,
            num_ltrp_entries: 1,
            entries: vec![RefPicListEntry::Ltrp { poc_lsb_lt: 5 }],
        };
        let pocs = dec.build_ref_pocs(&rpl, /* cur_poc */ 6, 1, 256).unwrap();
        assert_eq!(pocs, vec![5]);
    }

    /// LTRP entry with no DPB match is rejected as invalid bitstream.
    #[test]
    fn round10_ltrp_missing_dpb_entry_is_invalid() {
        use crate::rpl::{RefPicListEntry, RefPicListStruct};
        let dec = EvcDecoder::new(); // empty DPB
        let rpl = RefPicListStruct {
            num_strp_entries: 0,
            num_ltrp_entries: 1,
            entries: vec![RefPicListEntry::Ltrp { poc_lsb_lt: 7 }],
        };
        let err = dec.build_ref_pocs(&rpl, 10, 1, 256).unwrap_err();
        assert!(format!("{err}").contains("LTRP"));
    }

    /// Mixed STRP + LTRP RPL: STRP delta chain advances normally
    /// while LTRP slot pulls the absolute POC out of the DPB.
    #[test]
    fn round10_mixed_strp_and_ltrp_resolve() {
        use crate::picture::YuvPicture;
        use crate::rpl::{RefPicListEntry, RefPicListStruct};
        let mut dec = EvcDecoder::new();
        let pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        // DPB: POCs 0, 4, 7. cur_poc = 8. RPL = [STRP delta=-1, LTRP poc_lsb_lt=4].
        for &p in &[0, 4, 7] {
            dec.dpb_insert(DpbEntry {
                pic: pic.clone(),
                poc: p,
                pts: None,
                used_for_reference: true,
                temporal_id: 0,
                output_emitted: true,
                side_info: None,
                ref_pocs_l0: Vec::new(),
                ref_pocs_l1: Vec::new(),
                crop: CropWindow::default(),
            });
        }
        let rpl = RefPicListStruct {
            num_strp_entries: 1,
            num_ltrp_entries: 1,
            entries: vec![
                RefPicListEntry::Strp {
                    delta_poc_st: 1,
                    sign: false,
                }, // delta = -1 → 8 + (-1) = 7
                RefPicListEntry::Ltrp { poc_lsb_lt: 4 }, // → POC 4
            ],
        };
        let pocs = dec.build_ref_pocs(&rpl, 8, 2, 256).unwrap();
        assert_eq!(pocs, vec![7, 4]);
    }

    // =================================================================
    // Round 126 — APS cache routed by `adaptation_parameter_set_id`.
    // =================================================================

    /// Distinct ALF APS payloads stored at distinct ids land in distinct
    /// cache slots and don't overwrite each other. The slice's
    /// `slice_alf_luma_aps_id` resolves the correct slot via
    /// [`EvcDecoder::alf_aps_for_slice`]. Round-11 / round-120 single-APS
    /// streams are unaffected because the same lookup path also serves the
    /// "slice references id == cache slot" case.
    #[test]
    fn round126_alf_aps_cache_distinct_slots_resolve_independently() {
        let mut dec = EvcDecoder::new();
        // Build two AlfData instances with different DC offsets so we can
        // tell them apart by the resolved-filter's centre tap.
        let mut luma_a = [alf::AlfLumaFilter::default(); alf::ALF_MAX_LUMA_FILTERS];
        luma_a[0].coef[12] = 100;
        let a = alf::AlfData {
            luma_filter_signal: true,
            luma_filters: luma_a,
            ..alf::AlfData::default()
        };
        let mut luma_b = [alf::AlfLumaFilter::default(); alf::ALF_MAX_LUMA_FILTERS];
        luma_b[0].coef[12] = 7;
        let b = alf::AlfData {
            luma_filter_signal: true,
            luma_filters: luma_b,
            ..alf::AlfData::default()
        };
        dec.alf_aps[3] = Some(a);
        dec.alf_aps[19] = Some(b);
        dec.last_alf_aps_id = Some(19); // simulates round-11 single-APS
        // Slice references id 3 → cache slot 3 (the `a` payload).
        let resolved = dec.alf_aps_for_slice(Some(3)).expect("slot 3 populated");
        assert_eq!(resolved.luma_filters[0].coef[12], 100);
        // Slice references id 19 → cache slot 19 (the `b` payload).
        let resolved = dec.alf_aps_for_slice(Some(19)).expect("slot 19 populated");
        assert_eq!(resolved.luma_filters[0].coef[12], 7);
        // Slice references id 5 (empty slot) → None — the spec-correct
        // outcome for a slice that mis-references an APS that wasn't
        // signalled in this CVS.
        assert!(dec.alf_aps_for_slice(Some(5)).is_none());
        // Slice did NOT surface an id (minimal-header IDR fixture path) →
        // back-compat fallback to the most-recently-stored APS (id 19,
        // the `b` payload).
        let resolved = dec
            .alf_aps_for_slice(None)
            .expect("fallback to last-stored APS");
        assert_eq!(resolved.luma_filters[0].coef[12], 7);
    }

    /// DRA APS routing follows the same shape — keyed by the PPS's
    /// `pic_dra_aps_id` (when `pic_dra_enabled_flag == 1`), with the
    /// most-recently-stored id as fallback.
    #[test]
    fn round126_dra_aps_cache_routes_via_pps_id() {
        let mut dec = EvcDecoder::new();
        // Two DraData with different `scale[0]` so we can tell them apart
        // by inspecting the cached struct directly.
        let mut scale_a = [8i16; dra::DRA_MAX_RANGES];
        scale_a[0] = 5;
        let a = dra::DraData {
            descriptor_present: true,
            scale: scale_a,
            ..dra::DraData::default()
        };
        let mut scale_b = [8i16; dra::DRA_MAX_RANGES];
        scale_b[0] = 17;
        let b = dra::DraData {
            descriptor_present: true,
            scale: scale_b,
            ..dra::DraData::default()
        };
        dec.dra_aps[2] = Some(a);
        dec.dra_aps[10] = Some(b);
        dec.last_dra_aps_id = Some(10);
        assert_eq!(
            dec.dra_aps_for_pps(Some(2)).unwrap().scale[0],
            5,
            "PPS id 2 selects scale = 5"
        );
        assert_eq!(
            dec.dra_aps_for_pps(Some(10)).unwrap().scale[0],
            17,
            "PPS id 10 selects scale = 17"
        );
        assert!(dec.dra_aps_for_pps(Some(7)).is_none());
        assert_eq!(
            dec.dra_aps_for_pps(None).unwrap().scale[0],
            17,
            "fallback to most-recently-stored DRA APS"
        );
    }

    /// An ALF NAL with id `N` populates slot `N` of the cache (and only
    /// that slot). Sending a second ALF NAL at id `N` overwrites slot `N`
    /// per the spec's update-by-id semantics. A NAL at a different id
    /// `M` leaves slot `N` intact.
    #[test]
    fn round126_aps_nal_writes_indexed_cache_slot() {
        use crate::aps::APS_PARAMS_TYPE_ALF;
        use crate::sps::tests::BitEmitter;
        let mut dec = EvcDecoder::new();
        // Build a minimal valid ALF APS RBSP at id `id` whose payload is
        // a single `alf_luma_filter_signal_flag = 0` /
        // `alf_chroma_filter_signal_flag = 0` (i.e. NumAlfCoefs neither
        // luma nor chroma) followed by `aps_extension_flag = 0` +
        // rbsp_trailing_bits. `parse_alf_data` produces a Default::default()
        // when both signal flags are 0, so the round-trip just verifies the
        // cache slot is populated by a parse-success.
        fn emit_alf_aps_rbsp(id: u32) -> Vec<u8> {
            let mut e = BitEmitter::new();
            e.u(5, id);
            e.u(3, APS_PARAMS_TYPE_ALF as u32);
            // alf_data() body: luma_signal = 0, chroma_signal = 0.
            e.u(1, 0);
            e.u(1, 0);
            // aps_extension_flag = 0.
            e.u(1, 0);
            e.finish_with_trailing_bits();
            e.into_bytes()
        }
        // Send APS at id = 4 — populates slot 4.
        let aps4 = crate::aps::parse(&emit_alf_aps_rbsp(4)).expect("parse id=4");
        assert_eq!(aps4.adaptation_parameter_set_id, 4);
        let alf4 = alf::parse_alf_data(&aps4.payload_raw).expect("alf body");
        dec.alf_aps[4] = Some(alf4);
        dec.last_alf_aps_id = Some(4);
        assert!(dec.alf_aps[4].is_some());
        assert!(dec.alf_aps[7].is_none());
        // Send APS at id = 7 — populates slot 7, leaves slot 4 intact.
        let aps7 = crate::aps::parse(&emit_alf_aps_rbsp(7)).expect("parse id=7");
        assert_eq!(aps7.adaptation_parameter_set_id, 7);
        let alf7 = alf::parse_alf_data(&aps7.payload_raw).expect("alf body");
        dec.alf_aps[7] = Some(alf7);
        dec.last_alf_aps_id = Some(7);
        assert!(dec.alf_aps[4].is_some(), "id=4 slot must persist");
        assert!(dec.alf_aps[7].is_some());
        // last-stored fallback now points at id 7.
        assert_eq!(dec.last_alf_aps_id, Some(7));
    }

    /// Round 151: the new spec-faithful DRA APS cache slot stores a
    /// `(DraSyntax, DraDerived)` pair indexed by APS id, parallel to
    /// the legacy `dra_aps[id]: Option<DraData>` slot, so a follow-up
    /// round wiring §8.9.3 luma mapping + §8.9.6 chroma scale
    /// derivation can read directly from the spec-faithful state.
    /// Verified here by hand-storing a derived pair and round-tripping
    /// its `dra_descriptor1` / `num_bits_dra_scale` / `joined_scale_flag`
    /// fields out of the cache.
    #[test]
    fn round151_dra_syntax_aps_cache_holds_spec_faithful_pair() {
        use crate::dra::{DRA_MAX_RANGES_V2, DraSyntax, derive_dra_state};
        let mut dec = EvcDecoder::new();
        let syn = DraSyntax {
            dra_descriptor1: 4,
            dra_descriptor2: 9,
            dra_number_ranges_minus1: 0,
            dra_equal_ranges_flag: true,
            dra_global_offset: 1,
            dra_delta_range: {
                let mut a = [0u16; DRA_MAX_RANGES_V2];
                a[0] = 1;
                a
            },
            dra_scale_value: {
                let mut a = [0u16; DRA_MAX_RANGES_V2];
                a[0] = 512;
                a
            },
            dra_cb_scale_value: 512,
            dra_cr_scale_value: 512,
            dra_table_idx: 58,
        };
        let der = derive_dra_state(&syn, 10).unwrap();
        dec.dra_syntax_aps[5] = Some((syn, der));
        let (got_syn, got_der) = dec.dra_syntax_aps[5].as_ref().expect("slot 5 populated");
        assert_eq!(got_syn.dra_descriptor1, 4);
        assert_eq!(got_syn.dra_descriptor2, 9);
        assert_eq!(got_der.num_bits_dra_scale, 13);
        // dra_table_idx == 58 ⇒ DraJoinedScaleFlag = 0.
        assert!(!got_der.joined_scale_flag);
        // Slot 6 (untouched) must remain unpopulated.
        assert!(dec.dra_syntax_aps[6].is_none());
    }

    // ------------------------------------------------------------------
    // Round 181 — spec-faithful §8.9.3 luma inverse mapping wiring tests.
    //
    // [`EvcDecoder::apply_luma_inverse_mapping_spec_faithful`] is the
    // public entry point that closes the round-151 → round-174 → r181
    // chain: parser cache → derived state with eq. 118/120/121 →
    // off-by-one reconciliation → §8.9.3 per-sample apply.
    //
    // Tests below pin the four observable behaviours:
    //   * empty cache slot ⇒ Ok(false), picture untouched.
    //   * identity scale (dra_scale_value = 512 at all ranges) +
    //     `dra_descriptor2 = 9` (Q9) ⇒ §8.9.3 LUT is exactly the
    //     identity on `[0, 255]`.
    //   * doubled scale (dra_scale_value = 1024) ⇒ mapped values are
    //     halved against the pre-scale (single-range case).
    //   * `dra_scale_value[0] == 0` ⇒ Err propagated from
    //     `fill_inv_luma_scales_range_zero`.
    // ------------------------------------------------------------------

    /// Build a `DraSyntax` with a single range covering the whole 8-bit
    /// luma domain and `dra_scale_value[0] = scale`. The §7.4.7 derivation
    /// runs in Q9 (`dra_descriptor2 = 9`).
    #[cfg(test)]
    fn round181_make_syntax(scale: u16) -> dra::DraSyntax {
        use crate::dra::DRA_MAX_RANGES_V2;
        let mut dra_scale_value = [0u16; DRA_MAX_RANGES_V2];
        dra_scale_value[0] = scale;
        let mut dra_delta_range = [0u16; DRA_MAX_RANGES_V2];
        // Single range covering the whole 8-bit luma codespace [0, 256).
        // §7.4.7 (eq. 117) reads `dra_delta_range[0]` as the range width
        // in input-space units; 256 places the range edge at the top of
        // an 8-bit picture so every sample falls into range 0.
        dra_delta_range[0] = 256;
        dra::DraSyntax {
            dra_descriptor1: 4,
            dra_descriptor2: 9,
            dra_number_ranges_minus1: 0,
            dra_equal_ranges_flag: true,
            dra_global_offset: 0,
            dra_delta_range,
            dra_scale_value,
            dra_cb_scale_value: 512,
            dra_cr_scale_value: 512,
            // dra_table_idx = 58 ⇒ joined_scale_flag = false (single
            // scale per range, no joined-scale path).
            dra_table_idx: 58,
        }
    }

    /// Empty cache slot — the public entry point returns `Ok(false)` and
    /// leaves the picture's luma plane untouched. Exercises the early-out
    /// in `dra_syntax_aps_for_pps`.
    #[test]
    fn round181_apply_luma_inv_map_empty_slot_is_noop() {
        let dec = EvcDecoder::new();
        let mut pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        // Seed luma with a known pattern so we can detect any mutation.
        for (i, v) in pic.y.iter_mut().enumerate() {
            *v = (i as u16).wrapping_mul(17);
        }
        let before = pic.y.clone();
        let applied = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, Some(3))
            .expect("empty slot is a clean no-op, not an error");
        assert!(!applied, "empty cache slot returns Ok(false)");
        assert_eq!(pic.y, before, "luma plane must be untouched");
    }

    /// `pps_dra_aps_id = None` ⇒ no fallback to `last_dra_aps_id`; spec-
    /// faithful mode is strict (the legacy path's last-slot fallback is
    /// deliberately not mirrored here, because §8.9.3 is invoked with an
    /// explicit `pic_dra_aps_id` per §8.9 ordering).
    #[test]
    fn round181_apply_luma_inv_map_none_aps_id_is_noop() {
        let dec = EvcDecoder::new();
        let mut pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        pic.y.fill(123);
        let applied = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, None)
            .expect("None aps id is a clean no-op");
        assert!(!applied);
        assert!(pic.y.iter().all(|&v| v == 123));
    }

    /// `dra_scale_value[0] = 512` at `dra_descriptor2 = 9` is the Q9
    /// representation of 1.0. The eq. 118 inverse `(1 << 18) / 512 = 512`
    /// yields `InvLumaScales[0] = 512`, which §8.9.3 eq. 1374-1375
    /// reduces to `(0 + 512 * s + 256) >> 9 = s` for every input sample
    /// `s ∈ [0, 255]` once `DraOffsets[0]` is the matched zero from the
    /// off-by-one reconciliation. The §8.9.3 LUT is therefore the
    /// identity on the 8-bit codespace, modulo clipping at the upper
    /// edge.
    #[test]
    fn round181_apply_luma_inv_map_identity_scale_is_identity_on_8bit_codespace() {
        use crate::dra::derive_dra_state;
        let mut dec = EvcDecoder::new();
        let syn = round181_make_syntax(512);
        let der = derive_dra_state(&syn, 10).unwrap();
        dec.dra_syntax_aps[7] = Some((syn, der));

        // Walk every 8-bit sample value and check the post-§8.9.3 LUT
        // returns the input unchanged. We populate a 256-px linear ramp
        // so `pic.y[i] = i`.
        let mut pic = YuvPicture::new(16, 16, 1, 8).unwrap();
        for (i, v) in pic.y.iter_mut().enumerate() {
            *v = i as u16;
        }
        let applied = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, Some(7))
            .expect("identity scale must not error");
        assert!(applied, "populated slot ⇒ Ok(true)");
        for (i, &v) in pic.y.iter().enumerate() {
            assert_eq!(v, i as u16, "identity LUT failed at i = {i}: got {v}");
        }
    }

    /// Doubled scale (`dra_scale_value[0] = 1024`) maps a 0.5× inverse
    /// onto the luma plane. eq. 118 gives `InvLumaScales[0] = (1 << 18) /
    /// 1024 = 256`; eq. 1375 then maps sample `s` to `(off + 256 * s +
    /// 256) >> 9`. With the off-by-one-reconciled `DraOffsets[0]` the
    /// midpoint sample 128 maps to ~64 (halved), and 0 stays 0.
    #[test]
    fn round181_apply_luma_inv_map_doubled_scale_halves_midpoint() {
        use crate::dra::derive_dra_state;
        let mut dec = EvcDecoder::new();
        let syn = round181_make_syntax(1024);
        let der = derive_dra_state(&syn, 10).unwrap();
        dec.dra_syntax_aps[2] = Some((syn, der));

        let mut pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        // 16 samples covering the input domain in 16-wide steps.
        for (i, v) in pic.y.iter_mut().enumerate() {
            *v = (i as u16).saturating_mul(16);
        }
        let applied = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, Some(2))
            .unwrap();
        assert!(applied);
        // 0 ⇒ 0 (incrValue = 0, offset = 0 in the identity-offset
        // single-range case, mappedSample = (0 + 0 + 256) >> 9 = 0).
        assert_eq!(pic.y[0], 0);
        // Strict monotonicity check across the full mapped sequence
        // (eq. 1374-1375 is linear in `s` with positive slope).
        for w in pic.y.windows(2) {
            assert!(
                w[0] <= w[1],
                "§8.9.3 mapping must be monotone non-decreasing in s; saw {} -> {}",
                w[0],
                w[1]
            );
        }
        // Final input s = 240 with InvLumaScales[0] = 256 ⇒
        // (0 + 256*240 + 256) >> 9 = (61440 + 256) >> 9 = 120 (halved
        // against the pre-scale, as expected for a 2× scale on the
        // forward path / 0.5× inverse).
        assert_eq!(pic.y[15], 120);
    }

    /// `dra_scale_value[0] == 0` is explicitly forbidden by §7.4.7 (the
    /// inverse `(1 << 18) / dsv0` would divide by zero).
    /// `fill_inv_luma_scales_range_zero` returns an `Error::invalid` for
    /// this case, and the public entry point must propagate it without
    /// touching the picture.
    #[test]
    fn round181_apply_luma_inv_map_zero_scale_value_propagates_error() {
        use crate::dra::derive_dra_state;
        let mut dec = EvcDecoder::new();
        // Build a derived state on a valid scale, then *poison* the
        // syntax's `dra_scale_value[0]` to zero so the reconciliation
        // step trips the divide-by-zero guard. `derive_dra_state` skips
        // index 0 in its loop so we can't trip eq. 118 there directly;
        // the round-174 reconciliation helper is where the check lives.
        let valid_syn = round181_make_syntax(512);
        let der = derive_dra_state(&valid_syn, 10).unwrap();
        let mut poisoned = valid_syn.clone();
        poisoned.dra_scale_value[0] = 0;
        dec.dra_syntax_aps[1] = Some((poisoned, der));

        let mut pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        pic.y.fill(200);
        let before = pic.y.clone();
        let err = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, Some(1))
            .expect_err("dra_scale_value[0] == 0 must error");
        let msg = format!("{err}");
        assert!(
            msg.contains("dra_scale_value[0] == 0"),
            "error message should carry the §7.4.7 violation phrase; got: {msg}"
        );
        // Picture state must be untouched on the error path (the apply
        // happens after the reconciliation, so a clone+fail sequence
        // means `pic.y` was never written).
        assert_eq!(pic.y, before, "picture must be untouched on error");
    }

    /// The new public API must NOT collide with the legacy round-148
    /// [`dra::apply_dra`] path. We verify by populating BOTH cache slots
    /// for the same `pps_dra_aps_id` and checking that
    /// `apply_luma_inverse_mapping_spec_faithful` only consumes
    /// `dra_syntax_aps`; the legacy `DraData` slot remains a valid input
    /// for the post-filter pipeline.
    #[test]
    fn round181_spec_faithful_path_is_orthogonal_to_legacy_apply_dra() {
        use crate::dra::derive_dra_state;
        let mut dec = EvcDecoder::new();
        let syn = round181_make_syntax(512);
        let der = derive_dra_state(&syn, 10).unwrap();
        dec.dra_syntax_aps[4] = Some((syn, der));
        // Populate the legacy slot with a hand-built `DraData` so we can
        // confirm the spec-faithful entry point doesn't read it. A
        // minimum-viable `DraData` with `descriptor_present = false` is
        // the round-11 no-op case — the legacy slot is "there" but the
        // legacy `apply_dra` would early-return; the spec-faithful entry
        // point ignores this slot entirely.
        let legacy = DraData::default();
        dec.dra_aps[4] = Some(legacy);

        let mut pic = YuvPicture::new(4, 4, 1, 8).unwrap();
        for (i, v) in pic.y.iter_mut().enumerate() {
            *v = (i as u16) * 16;
        }
        let before = pic.y.clone();
        let applied = dec
            .apply_luma_inverse_mapping_spec_faithful(&mut pic, Some(4))
            .unwrap();
        assert!(applied, "spec-faithful path reads dra_syntax_aps[4]");
        // Identity scale ⇒ luma plane unchanged.
        assert_eq!(pic.y, before);
    }

    /// §7.4.3.1: the output conversion emits only the conformance
    /// cropping window; the chroma window scales by SubWidthC /
    /// SubHeightC. An 8×8 4:2:0 picture cropped by (right=4, bottom=2)
    /// in luma samples emits a 4×6 luma / 2×3 chroma frame whose samples
    /// come from the window's rows.
    #[test]
    fn output_crop_window_applies() {
        use crate::picture::YuvPicture;
        let mut pic = YuvPicture::new(8, 8, 1, 8).unwrap();
        for (i, v) in pic.y.iter_mut().enumerate() {
            *v = i as u16;
        }
        for (i, v) in pic.cb.iter_mut().enumerate() {
            *v = 100 + i as u16;
        }
        for (i, v) in pic.cr.iter_mut().enumerate() {
            *v = 200 + i as u16;
        }
        let crop = CropWindow {
            left: 0,
            right: 4,
            top: 0,
            bottom: 2,
        };
        let f = picture_to_video_frame_cropped(&pic, None, crop);
        assert_eq!(f.planes[0].stride, 4);
        assert_eq!(f.planes[0].data.len(), 4 * 6);
        // Row y of the cropped luma is the first 4 samples of row y.
        for y in 0..6usize {
            for x in 0..4usize {
                assert_eq!(f.planes[0].data[y * 4 + x], (y * 8 + x) as u8);
            }
        }
        assert_eq!(f.planes[1].stride, 2);
        assert_eq!(f.planes[1].data.len(), 2 * 3);
        for y in 0..3usize {
            for x in 0..2usize {
                assert_eq!(f.planes[1].data[y * 2 + x], (100 + y * 4 + x) as u8);
                assert_eq!(f.planes[2].data[y * 2 + x], (200 + y * 4 + x) as u8);
            }
        }
        // A no-op window is the historical full-picture pack.
        let f_full = picture_to_video_frame_cropped(&pic, None, CropWindow::default());
        assert_eq!(f_full.planes[0].data.len(), 64);
    }

    #[test]
    fn crop_all_sides_keeps_odd_chroma_edges_and_byte_strides() {
        for format in 0..=3 {
            for depth in [8, 10, 12, 16] {
                let mut pic = YuvPicture::new(13, 11, format, depth).unwrap();
                let mask = ((1u32 << depth) - 1) as u16;
                for (i, v) in pic
                    .y
                    .iter_mut()
                    .chain(&mut pic.cb)
                    .chain(&mut pic.cr)
                    .enumerate()
                {
                    *v = (i * 109) as u16 & mask;
                }
                let frame = picture_to_video_frame_cropped(
                    &pic,
                    Some(45),
                    CropWindow {
                        left: 2,
                        right: 4,
                        top: 2,
                        bottom: 2,
                    },
                );
                assert_eq!(frame.pts, Some(45));
                assert_eq!(frame.planes.len(), if format == 0 { 1 } else { 3 });
                for (idx, plane) in frame.planes.iter().enumerate() {
                    let (src, pitch, sx, sy) = if idx == 0 {
                        (&pic.y, 13, 1, 1)
                    } else {
                        let (sx, sy) = sub_wh(format);
                        (
                            if idx == 1 { &pic.cb } else { &pic.cr },
                            pic.c_stride(),
                            sx as usize,
                            sy as usize,
                        )
                    };
                    let side = 7usize.div_ceil(sx);
                    assert_eq!(plane.stride, side * (if depth == 8 { 1 } else { 2 }));
                    let mut expected = Vec::new();
                    for y in 0..7usize.div_ceil(sy) {
                        for x in 0..side {
                            let sample = src[(2 / sy + y) * pitch + 2 / sx + x];
                            if depth == 8 {
                                expected.push(sample as u8)
                            } else {
                                expected.extend_from_slice(&sample.to_le_bytes())
                            }
                        }
                    }
                    assert_eq!(plane.data, expected);
                }
            }
        }
    }

    /// Output packs 8-bit pictures one
    /// byte per sample and >8-bit pictures as two little-endian bytes
    /// per sample (the Yuv420P10Le-family layout) with byte strides.
    #[test]
    fn round391_video_frame_packing_8_and_10_bit() {
        let mut pic8 = crate::picture::YuvPicture::new(4, 4, 1, 8).unwrap();
        pic8.y[0] = 200;
        let f8 = picture_to_video_frame_cropped(&pic8, Some(7), CropWindow::default());
        assert_eq!(f8.planes[0].stride, 4);
        assert_eq!(f8.planes[0].data.len(), 16);
        assert_eq!(f8.planes[0].data[0], 200);
        assert_eq!(f8.planes[1].data.len(), 4);

        let mut pic10 = crate::picture::YuvPicture::new(4, 4, 1, 10).unwrap();
        pic10.y[0] = 700; // 0x02BC — exceeds the 8-bit range
        let f10 = picture_to_video_frame_cropped(&pic10, Some(7), CropWindow::default());
        assert_eq!(f10.planes[0].stride, 8, "byte stride = 2 × width");
        assert_eq!(f10.planes[0].data.len(), 32);
        assert_eq!(
            &f10.planes[0].data[0..2],
            &700u16.to_le_bytes(),
            "little-endian 10-bit sample"
        );
        // Mid-level fill 512 = 0x0200 for the untouched samples.
        assert_eq!(&f10.planes[0].data[2..4], &512u16.to_le_bytes());
        assert_eq!(&f10.planes[1].data[0..2], &512u16.to_le_bytes());
    }
}
