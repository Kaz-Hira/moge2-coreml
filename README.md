# moge2-coreml

Convert [MoGe-2](https://github.com/microsoft/MoGe) monocular geometry models to Core ML (`.mlpackage`) for macOS and iOS, with weight compression, ANE-friendly operator rewrites, and a Swift post-processing package (`MoGePostprocess`).

> **Note:** Model weights are not distributed in this repository. You must convert them yourself from the official Hugging Face checkpoints (e.g. `Ruicheng/moge-2-vits-normal`, `Ruicheng/moge-2-vitl`). Please check the official MoGe-2 repository and Hugging Face model cards for license terms.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## CLI Usage

```bash
# Export ViT-S (fp16)
uv run moge2-coreml export --model Ruicheng/moge-2-vits-normal --height 434 --width 322 --tokens 713 --precisions fp16 --out runs/export

# Compress a model preset (e.g., C1: 6-bit palettization, C3: per-channel int8)
uv run moge2-coreml compress --model M3 --methods C1 C3 --out runs/models

# Benchmark compressed models on ARKitScenes (requires local dataset)
uv run moge2-coreml bench --model M3 --data data/arkitscenes
```

`compress` and `bench` accept presets `--model M1|M2|M3` (defined in `moge2_coreml/quant_common.py`):

| Preset | Hugging Face Model | Input (H×W) | Tokens | Description |
|---|---|---:|---:|---|
| `M1` | `Ruicheng/moge-2-vitl` | 518×392 | 1200 | ViT-L 392×518 |
| `M2` | `Ruicheng/moge-2-vitl` | 322×238 | 400 | ViT-L 400 tokens (long side 322 px) |
| `M3` | `Ruicheng/moge-2-vits-normal` | 434×322 | 713 | ViT-S 434×322 |

## Supported Variants & Precisions

- **Variants:** `Ruicheng/moge-2-vits-normal` (ViT-S), `Ruicheng/moge-2-vitb-normal` (ViT-B), `Ruicheng/moge-2-vitl` (ViT-L)
- **Tested Input Sizes (H×W):** `434x322` (713 tokens), `322x238` (400 tokens), `518x392` (1200 tokens)
- **Precisions:** `fp32`, `fp16`, `int8` (per-channel linear weight quantization), `6bit` / `4bit` (k-means LUT palettization)

## Core ML Operator Replacements

To trace and compile MoGe-2 into Core ML ML Program (iOS 17+ / iOS 18+ for compression) without unsupported ops:

1. **Separable Bicubic / Bilinear Interpolation (`moge2_coreml/moge_ops.py`):** `coremltools` lacks `upsample_bicubic2d` support in some PyTorch versions. `bicubic_matrices` / `bilinear_matrices` replace dynamic upsampling with fixed separable 1D matrix multiplications.
2. **Static UV Coordinates (`--static-uv`):** Replaces dynamic `meshgrid` UV generation with precomputed constant buffers.
3. **NumPy 2.x Cast Shim (`moge2_coreml/coreml_compat.py`):** Patches `coremltools`'s `_cast` op to handle `(1,)` constant arrays via `.item()`.
4. **ANE Encoder Rewrite (`moge2_coreml/ane_encoder.py`):** Optionally rewrites DINOv2 `nn.Linear` layers into `(B, C, 1, S)` + 1×1 `Conv2d` blocks.

## Benchmark Results

Measured on **Apple M4 (24 GB)** with `coremltools 9.0` (`CPU_AND_NE` compute units, median latency in ms). **Mac latency is not a substitute for iPhone on-device latency.**
`ARKitScenes AbsRel` is scale-aligned against Faro ground truth over 50 portrait frames from ARKitScenes validation.

| Model | Input (H×W) | Precision | Size (MB) | Mac M4 (ms) | ARKitScenes AbsRel |
|---|---|---|---:|---:|---:|
| ViT-S | 434×322 | FP16 | 64.7 | 27.7 | 0.0323 |
| ViT-S | 434×322 | int8 (per-channel) | 32.7 | 27.4 | 0.0325 |
| ViT-S | 434×322 | 6-bit palettized | 24.5 | 25.7 | 0.0428 |
| ViT-L | 322×238 | FP16 | 651.3 | 63.7 | 0.0207 |
| ViT-L | 322×238 | int8 (per-channel) | 326.8 | 47.8 | 0.0208 |
| ViT-L | 322×238 | 6-bit palettized | 245.0 | 46.7 | 0.0400 |
| ViT-L | 518×392 | FP16 | 654.1 | 377.8 | 0.0170 |
| ViT-L | 518×392 | int8 (per-channel) | 328.2 | 338.1 | 0.0171 |
| ViT-L | 518×392 | 6-bit palettized | 246.1 | 340.2 | 0.0382 |

**iPhone 15 Pro (`cpuAndNeuralEngine`, Release build):**
- `ViT-B` (392×518, FP16, single-frame benchmark): median **198 ms** (p90 **368 ms**), initial load **10.1 s**.
- `ViT-L` (392×518, FP16, single-frame benchmark): median **850 ms** (p90 **850 ms**), initial load **64.2 s**.
- `ViT-L` (392×518, 6-bit palettized, single-frame benchmark): median **771 ms** (p90 **773 ms**), initial load **36.6 s**.
- `ViT-S` (434×322, FP16, 5-minute sustained synthetic frames at 100 ms interval): median **57.3–58.2 ms** per minute (p90 **64.3–65.5 ms**).

## Swift Post-Processing (`MoGePostprocess`)

Add `swift/` as a local Swift Package (`swift-tools-version: 5.9`, iOS 17+ / macOS 14+):

```swift
import CoreML
import MoGePostprocess

let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine
let model = try MLModel(contentsOf: compiledModelURL, configuration: config)

// Run prediction with input "image" [1, 3, H, W] -> outputs: points, mask, metric_scale
let out = try model.prediction(from: inputFeatures)
let points = out.featureValue(for: "points")!.multiArrayValue!
let mask = out.featureValue(for: "mask")!.multiArrayValue!
let metricScale = out.featureValue(for: "metric_scale")!.multiArrayValue![0].floatValue

let result = try MoGePostprocess.process(
    points: pointsArray,
    width: width,
    height: height,
    metricScale: metricScale,
    mask: maskArray,
    fovX: fovXDegrees  // horizontal field of view in degrees
)
// result.depth: [Float] (H * W), result.shift: Float
```

## Limitations

- **Orientation sensitivity:** Fixed-size Core ML models must match the input image orientation (portrait vs. landscape); feeding a portrait image into a landscape model degrades AbsRel significantly.
- **Palettization accuracy:** 6-bit and 4-bit palettization noticeably degrade AbsRel compared to `int8` per-channel linear quantization.
- **Device performance:** Mac M4 timings do not reflect iPhone thermal throttling or memory limits. Sustained runs on iPhone 15 Pro show higher p90 latency due to thermal throttling.
- **Evaluation datasets:** ARKitScenes evaluation helpers are optional and require you to provide your own local dataset.

## Tests

```bash
# Python unit tests (skips slow download tests by default)
uv run pytest -q

# Swift package tests (macOS)
cd swift && swift test
```

## License

MIT License. Copyright (c) 2026 Kaz-Hira.

Third-party notices: see [NOTICE](NOTICE).

---

## 日本語要約

MoGe-2（Microsoft、MIT）を Core ML（`.mlpackage`）へ変換し、macOS / iOS（ANE）で動かすための変換・圧縮・後処理（Swift `MoGePostprocess`）ツール集です。モデルの重み自体は同梱していないため、公式の Hugging Face 重みから各自で変換してください。`int8` チャンネルごと量子化は FP16 とほぼ同等の精度（AbsRel 差 +0.0001〜+0.0003）でサイズを半減でき、6bit パレット化はさらに軽量ですが精度劣化が大きくなります。
