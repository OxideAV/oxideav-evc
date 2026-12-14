# oxideav-evc

[![CI](https://github.com/OxideAV/oxideav-evc/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-evc/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-evc.svg)](https://crates.io/crates/oxideav-evc) [![docs.rs](https://docs.rs/oxideav-evc/badge.svg)](https://docs.rs/oxideav-evc) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust encoder and decoder for MPEG-5 Essential Video Coding (EVC,
ISO/IEC 23094-1). The crate can run standalone or register with
[OxideAV](https://github.com/OxideAV/oxideav-workspace).

**Interoperability is partial.** The decoder passes 72 of the 223
external conformance cases tested, including 35 with multiple pictures.
Expect some inputs to fail during entropy decoding or produce incorrect
samples. An independent decoder matched our Baseline encoder fixture
but produced different samples for two fixtures using Main tools.

## Usage

```rust
use oxideav_evc::probe;

let bytes: &[u8] = b""; // an EVC (NAL length-prefixed) bitstream
if let Some(info) = probe(bytes) {
    println!("{}x{}", info.width, info.height);
}
```

Both the decoder and the encoder register with the framework via
`oxideav_evc::register(&mut codecs)`; `decoder::make_decoder` and
`encoder::make_encoder` remain directly callable.

## Decoder

The decoder handles length-prefixed NAL units, parameter sets, IDR, P and
B slices, multiple references, output reordering and tiled pictures.
Picture reconstruction uses 16-bit sample storage. Most testing covers
4:2:0 video, including 10-bit input.

Intra pictures can start a new sequence (IDR) or preserve the existing
picture order and reference buffer. I, P and B pictures can each span
multiple packets. The decoder emits one picture after all tiles arrive and uses
the timestamp of the first slice. Slices must share a type, reference
list signalling and loop filter settings. Parameter set changes between
slices are unsupported.

The implementation includes Baseline intra prediction and motion
compensation, binary and ternary splits, advanced motion prediction,
extended intra prediction, intra block copy, adaptive transforms,
deblocking and loop filters. These tools still have interoperability
gaps. Many Main streams produce incorrect samples in the first picture.
Another 75 cases match the first picture but diverge later.

For implementation details, start with `src/decoder.rs` for the picture
queue, `src/slice_data.rs` for coding units, and `src/cabac_init.rs` for
context selection. Both entropy modes adapt contexts independently by
syntax element, including when default initialization is selected.

### ISO/IEC 23094-4 conformance

| Corpus | All pictures matched | First picture matched |
| --- | ---: | ---: |
| First edition | 23 / 99 | 36 / 99 |
| Amendment 1 | 49 / 124 | 111 / 124 |

Each edition counts separately, including cases present in both. A case
passes when decoding finishes with the expected picture count and all
Y, Cb and Cr hashes match in output order. The first-picture column
includes complete passes. Of those passes, 14 in the first edition and
21 in Amendment 1 contain multiple pictures.

The external corpus is distributed separately. Set `EVC_CONFORMANCE_DIR`
to the directory containing `streams` and `streams-amd1`, or use the
workspace checkout under `docs/video/evc/conformance`. Each stream needs
its `.bit` file and the corresponding `.opl` reference.

```sh
# Both sets. This currently exits with failures.
cargo test --release --test conformance -- --ignored --nocapture

# One named case in the first edition
EVC_CONF_FILTER=IQT_F_Huawei_1 cargo test --release --test conformance -- --ignored conformance_ed1
```

## Encoder

The encoder accepts 8-, 10- or 12-bit 4:2:0 input with positive even
dimensions. It pads to multiples of eight and signals the display crop.
Each GOP starts with SPS, PPS and an IDR picture. Subsequent P or B
pictures use the encoder's reconstructed reference pictures.

| Option | Default | Meaning |
| --- | --- | --- |
| `qp` | 30 | Quantization parameter from 0 to 51. Lower values preserve more detail. |
| `gop` | 1 | Frames per GOP. The default encodes every frame as an IDR. |
| `refs` | 1 | Number of references from 1 to 5. |
| `b`, `sub_gop` | 0 | Enable B pictures with `b=1`. Hierarchical B pictures use `sub_gop=1` through `3`. |
| `cm_init`, `eipd`, `btt`, `alf` | 1 | Context initialization, extended intra modes, binary and ternary splits, adaptive loop filter. |
| `ats`, `iqt` | 1 | Adaptive transforms require improved quantization. By default `iqt` follows `ats`. |
| `adcc`, `deblock` | 0 | Advanced coefficient coding requires `cm_init=1`. Deblocking is independent. |
| `aq` | 0 | Adaptive quantization strength from 0 to 4. |
| `bitrate`, `fps` | unset, 30 | One-pass target in bits per second and frame rate. |
| `pass`, `stats`, `vbv` | unset | Write statistics with `pass=1 stats=<path>`. Reuse the file with `pass=2` and `bitrate`. An optional `vbv` sets buffer size in bits. |

Annex A.3.3 restricts Main profile to 10-bit video. The encoder can also
signal Main tools on 8- and 12-bit input. Those streams fall outside
that profile. Select 10-bit input when testing Main tools.

The corrected transform scaling changes the rate and quality at a given
QP compared with earlier releases. To measure rate, PSNR and luma SSIM
on synthetic video, run the example below. Ordinary release-mode tests
also check generated stream hashes and decoded samples.

```sh
cargo run --release --example rd_curve -- qps=22,27,32,37 frames=8 sizes=96x64
cargo test --release
```

### Independent encoder checks

We compared the three generated streams in `tests/encoder_streams.rs`
with the prebuilt `xevd_app` 0.8.0 decoder. We also repeated each case
with the input samples scaled to 10 bits. We compared sample values
using the decoder's 16-bit output storage for both input depths.

All five frames of the Baseline B-picture stream with deblocking
matched at both depths. In the multiple-reference P and low-delay B
streams using Main tools, the initial picture matched at both depths.
The following inter pictures differed.

## Clean-room provenance

The implementation draws on ISO/IEC 23094-1:2020, specification
clarifications and comparisons against the ISO/IEC 23094-4 reference
hashes. No external codec implementation source was used.

## License

MIT — see [LICENSE](LICENSE).
