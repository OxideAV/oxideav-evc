//! ISO/IEC 23094-4 conformance-bitstream gate.
//!
//! Drives the registered decoder over the official EVC conformance
//! streams (the electronic attachments to ISO/IEC 23094-4, staged in the
//! private docs repo) and checks every decoded picture, per plane,
//! against the published `.opl` MD5 lists.
//!
//! Run with `cargo test --test conformance -- --ignored`. Both sets require
//! the separate reference checkout. An absent or incomplete corpus fails
//! an explicit run. Point `EVC_CONFORMANCE_DIR` at a staging root to
//! override the default `../../docs/video/evc/conformance`.
//!
//! `EVC_CONF_FILTER=<substring>[,<substring>…]` restricts the run to
//! matching stream names — the local triage loop.
//!
//! Reference-hash conventions honoured (from the corpus' own `.txt`
//! sheets): the `.opl` rows are in output (display) order; hashes are
//! over each plane's tightly-packed samples at either the stream's
//! native bit depth (1 byte/sample at 8-bit, 2-byte little-endian
//! otherwise) or — some submitters ran their decode at
//! `--output_bit_depth 10` — over the 8-bit samples up-shifted by 2 into
//! 2-byte little-endian. Both encodings are accepted; a plane fails only
//! when neither matches.

mod md5;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use oxideav_core::{Decoder, Error, Frame, Packet, TimeBase};
use oxideav_evc::decoder::EvcDecoder;
use oxideav_evc::nal::{NalUnitType, iter_length_prefixed};

/// One `.opl` row: output-order picture dimensions + per-plane hashes.
struct OplRow {
    poc: i64,
    width: usize,
    height: usize,
    md5: [String; 3],
}

fn parse_opl(path: &Path) -> Result<Vec<OplRow>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path:?}: {e}"))?;
    let mut rows = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f.len() < 6 {
            return Err(format!(
                "{path:?}:{}: short row ({} fields)",
                ln + 1,
                f.len()
            ));
        }
        rows.push(OplRow {
            poc: f[0]
                .parse::<i64>()
                .map_err(|e| format!("{path:?}:{}: poc: {e}", ln + 1))?,
            width: f[1]
                .parse::<usize>()
                .map_err(|e| format!("{path:?}:{}: w: {e}", ln + 1))?,
            height: f[2]
                .parse::<usize>()
                .map_err(|e| format!("{path:?}:{}: h: {e}", ln + 1))?,
            md5: [
                f[3].to_lowercase(),
                f[4].to_lowercase(),
                f[5].to_lowercase(),
            ],
        });
    }
    if rows.is_empty() {
        return Err(format!("{path:?}: no reference pictures"));
    }
    Ok(rows)
}

/// A decoded output picture, flattened to per-plane byte vectors exactly
/// as emitted by the decoder (1 byte/sample for 8-bit, 2-byte LE
/// otherwise).
struct OutPic {
    planes: Vec<Vec<u8>>,
    strides: Vec<usize>,
}

/// Decode a whole length-prefixed elementary stream, returning the
/// output pictures in emission order. Feed one NAL per packet. Drain
/// completed pictures before each IDR slice, but only flush at end of
/// stream because consecutive IDR NALs can belong to the same picture.
fn decode_stream(bytes: &[u8], out: &mut Vec<OutPic>, mut dec: EvcDecoder) -> Result<(), String> {
    let nals = iter_length_prefixed(bytes).map_err(|e| format!("framing: {e}"))?;
    let tb = TimeBase::new(1, 90_000);
    let mut any_vcl = false;
    for nal in &nals {
        if nal.header.nal_unit_type == NalUnitType::Idr && any_vcl {
            drain(&mut dec, out)?;
        }
        if nal.header.nal_unit_type.is_vcl() {
            any_vcl = true;
        }
        let mut data = Vec::with_capacity(4 + nal.raw.len());
        data.extend_from_slice(&(nal.raw.len() as u32).to_be_bytes());
        data.extend_from_slice(nal.raw);
        let pkt = Packet::new(0, tb, data);
        if let Err(e) = dec.send_packet(&pkt) {
            // Preserve the original error and check any complete earlier
            // pictures in display order. An error always fails the stream.
            let mut error = format!("send_packet ({:?}): {e}", nal.header.nal_unit_type);
            if let Err(e) = dec
                .flush()
                .map_err(|e| e.to_string())
                .and_then(|_| drain(&mut dec, out))
            {
                let _ = write!(error, " (draining previous pictures: {e})");
            }
            return Err(error);
        }
    }
    dec.flush().map_err(|e| format!("flush: {e}"))?;
    drain(&mut dec, out)
}

fn drain(dec: &mut EvcDecoder, out: &mut Vec<OutPic>) -> Result<(), String> {
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(v)) => out.push(OutPic {
                strides: v.planes.iter().map(|p| p.stride).collect(),
                planes: v.planes.into_iter().map(|p| p.data).collect(),
            }),
            Ok(Frame::StreamParams(_)) => continue,
            Ok(_) => return Err("unexpected non-video output".into()),
            Err(Error::NeedMore) => return Ok(()),
            Err(e) => return Err(format!("receive_frame: {e}")),
        }
    }
}

/// The two hash encodings accepted per plane (native, and 8-bit
/// up-shifted to 10-bit 2-byte LE).
fn plane_hashes(data: &[u8], stride: usize, width: usize) -> Vec<String> {
    let mut hashes = Vec::new();
    // Native bytes: 8-bit when stride == width in samples, 16-bit LE
    // when stride is 2x the sample count per row.
    hashes.push(md5::hex(data));
    if stride == width {
        // 8-bit native; also offer the `--output_bit_depth 10` shape.
        let mut wide = Vec::with_capacity(data.len() * 2);
        for &b in data {
            wide.extend_from_slice(&((b as u16) << 2).to_le_bytes());
        }
        hashes.push(md5::hex(&wide));
    }
    hashes
}

struct StreamResult {
    name: String,
    matched: usize,
    detail: Option<String>,
}

fn check_stream(dir: &Path, name: &str, decoder: EvcDecoder) -> StreamResult {
    let bit = dir.join(format!("{name}.bit"));
    let opl = dir.join(format!("{name}.opl"));
    let rows = match parse_opl(&opl) {
        Ok(r) => r,
        Err(e) => {
            return StreamResult {
                name: name.into(),
                matched: 0,
                detail: Some(format!("opl parse: {e}")),
            };
        }
    };
    let bytes = match std::fs::read(&bit) {
        Ok(b) => b,
        Err(e) => {
            return StreamResult {
                name: name.into(),
                matched: 0,
                detail: Some(format!("read .bit: {e}")),
            };
        }
    };
    let mut pics = Vec::new();
    let error = decode_stream(&bytes, &mut pics, decoder).err();
    check_output(name, &pics, &rows, error)
}

fn check_output(
    name: &str,
    pics: &[OutPic],
    rows: &[OplRow],
    error: Option<String>,
) -> StreamResult {
    let mut divergences = String::new();
    if let Some(error) = error {
        let _ = writeln!(divergences, "decode: {error}");
    }
    if pics.len() != rows.len() {
        let _ = writeln!(
            divergences,
            "picture count: decoded {} vs opl {}",
            pics.len(),
            rows.len()
        );
    }
    let mut matched = 0;
    let mut bad = 0usize;
    for (i, (pic, row)) in pics.iter().zip(rows.iter()).enumerate() {
        if pic.planes.len() != 3 || pic.strides.len() != 3 {
            bad += 1;
            let _ = writeln!(
                divergences,
                "  pic {i} (poc {}): expected three planes",
                row.poc
            );
            continue;
        }
        let dims = [
            (row.width, row.height),
            (row.width / 2, row.height / 2),
            (row.width / 2, row.height / 2),
        ];
        for (c, name_c) in ["Y", "Cb", "Cr"].iter().enumerate() {
            let (w, h) = dims[c];
            let plane = &pic.planes[c];
            let stride = pic.strides[c];
            let sample_bytes = if stride == w { 1 } else { 2 };
            if stride != w * sample_bytes || plane.len() != w * h * sample_bytes {
                bad += 1;
                if bad <= 4 {
                    let _ = writeln!(
                        divergences,
                        "  pic {i} (poc {}) {name_c}: geometry {}x{} stride {} len {} vs opl {w}x{h}",
                        row.poc,
                        w,
                        h,
                        stride,
                        plane.len()
                    );
                }
                continue;
            }
            let cands = plane_hashes(plane, stride, w);
            if !cands.iter().any(|hh| *hh == row.md5[c]) {
                bad += 1;
                if bad <= 4 {
                    let _ = writeln!(
                        divergences,
                        "  pic {i} (poc {}) {name_c}: got {} want {}",
                        row.poc, cands[0], row.md5[c]
                    );
                }
            }
        }
        if bad == 0 {
            matched += 1;
        }
    }
    if bad > 0 {
        let _ = writeln!(divergences, "  ({bad} diverging planes total)");
    }
    StreamResult {
        name: name.into(),
        matched,
        detail: (!divergences.is_empty()).then_some(divergences),
    }
}

#[test]
fn matching_prefix_cannot_mask_a_stream_failure() {
    let row = || OplRow {
        poc: 0,
        width: 2,
        height: 2,
        md5: [md5::hex(&[1; 4]), md5::hex(&[2]), md5::hex(&[3])],
    };
    let picture = |cr| OutPic {
        planes: vec![vec![1; 4], vec![2], vec![cr]],
        strides: vec![2, 1, 1],
    };
    let error = check_output("test", &[picture(3)], &[row()], Some("late error".into()));
    assert_eq!(error.matched, 1);
    assert!(error.detail.unwrap().contains("late error"));
    let short = check_output("test", &[picture(3)], &[row(), row()], None);
    assert_eq!(short.matched, 1);
    assert!(short.detail.unwrap().contains("picture count"));
    let mismatch = check_output(
        "test",
        &[picture(3), picture(0), picture(3)],
        &[row(), row(), row()],
        None,
    );
    assert_eq!(mismatch.matched, 1);
    assert!(mismatch.detail.unwrap().contains("Cr"));
    let pass = check_output("test", &[picture(3)], &[row()], None);
    assert_eq!(pass.matched, 1);
    assert!(pass.detail.is_none());
}

fn run_set(subdir: &str, minimum_streams: usize, decoder: fn() -> EvcDecoder) {
    let root = std::env::var_os("EVC_CONFORMANCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/video/evc/conformance")
        });
    let dir = root.join(subdir);
    let filter: Vec<String> = std::env::var("EVC_CONF_FILTER")
        .map(|f| f.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot open {dir:?}: {e}"))
        .filter_map(|e| {
            let p = e.expect("read conformance directory entry").path();
            (p.extension()? == "bit").then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    names.sort();
    if filter.is_empty() {
        assert!(
            names.len() >= minimum_streams,
            "{dir:?}: expected at least {minimum_streams} streams, found {}",
            names.len()
        );
    } else {
        names.retain(|n| filter.iter().any(|f| n.contains(f.as_str())));
    }
    assert!(!names.is_empty(), "{dir:?}: no streams matched {filter:?}");
    let mut failed = Vec::new();
    let mut matching_first = 0;
    for name in &names {
        let r = check_stream(&dir, name, decoder());
        matching_first += usize::from(r.matched > 0);
        match &r.detail {
            None => eprintln!("conformance {subdir}/{name}: PASS ({} pics)", r.matched),
            Some(d) => {
                eprintln!(
                    "conformance {subdir}/{name}: FAIL ({} matching initial pics)\n{d}",
                    r.matched
                );
                failed.push(r.name);
            }
        }
    }
    eprintln!(
        "conformance {subdir}: {}/{} streams pass, {matching_first} matching first pictures",
        names.len() - failed.len(),
        names.len()
    );
    assert!(
        failed.is_empty(),
        "conformance {subdir}: {} of {} streams diverge: {failed:?}",
        failed.len(),
        names.len()
    );
}

/// ISO/IEC 23094-4 1st-edition set (ETM 7.3-generated).
#[test]
#[ignore = "requires the separate docs/video/evc/conformance checkout"]
fn conformance_ed1() {
    // Select the edition once for the entire set, before inspecting
    // any bitstream or expected output.
    run_set("streams", 99, EvcDecoder::new_with_legacy_htdf);
}

/// ISO/IEC 23094-4 Amd 1 set (ETM 8.0-generated).
#[test]
#[ignore = "requires the separate docs/video/evc/conformance checkout"]
fn conformance_amd1() {
    run_set("streams-amd1", 124, EvcDecoder::new);
}
