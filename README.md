# oxideav-evc

[![CI](https://github.com/OxideAV/oxideav-evc/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-evc/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-evc.svg)](https://crates.io/crates/oxideav-evc) [![docs.rs](https://docs.rs/oxideav-evc/badge.svg)](https://docs.rs/oxideav-evc) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust encoder and decoder for MPEG-5 Essential Video Coding (EVC,
ISO/IEC 23094-1). The crate can run standalone or register with
[OxideAV](https://github.com/OxideAV/oxideav-workspace).

**Interoperability is partial.** The decoder passes 10 of the 223
external conformance streams tested. All ten contain a single picture.
Expect some inputs to fail during entropy decoding or produce incorrect
samples. The encoder passes internal round-trip tests. We have not
verified its output with an independent EVC decoder.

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

The implementation includes Baseline intra prediction and motion
compensation, binary and ternary splits, advanced motion prediction,
extended intra prediction, intra block copy, adaptive transforms,
deblocking and loop filters. These tools still have interoperability
gaps. In particular, many Main streams fail on the first picture, and
most streams with a matching IDR fail on subsequent pictures.

For implementation details, start with `src/decoder.rs` for the picture
queue, `src/slice_data.rs` for coding units, and `src/cabac_init.rs` for
context selection. Both entropy modes adapt contexts independently by
syntax element, including when default initialization is selected.

### ISO/IEC 23094-4 conformance

| Corpus | All pictures matched | First picture matched |
| --- | ---: | ---: |
| First edition | 5 / 99 | 28 / 99 |
| Amendment 1 | 5 / 124 | 35 / 124 |

The same five single-picture cases pass in both sets. They are
`BP_SET_B_Samsung_1`, `BTT_G_Samsung_1`, `IQT_F_Huawei_1`,
`MP_MIN_B_Samsung_1` and `SUCO_F_Samsung_1`. The first-picture
counts include these passes. A matching prefix helps locate a later
failure. A stream passes only if decoding finishes, the picture count
matches and every output picture matches the reference hashes for
Y, Cb and Cr in output order.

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

## Clean-room provenance

The implementation draws on ISO/IEC 23094-1:2020, specification
clarifications and comparisons against the ISO/IEC 23094-4 reference
hashes. No external codec implementation source was used.

## License

MIT — see [LICENSE](LICENSE).
