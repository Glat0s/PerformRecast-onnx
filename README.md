<div align="center">

# PerformRecast: Expression and Head Pose Disentanglement for Portrait Video Editing

**CVPR 2026**

[Jiadong Liang](https://github.com/dongdongdong666)<sup>\*</sup> &nbsp;·&nbsp;
[Bojun Xiong](https://ymxbj.github.io/)<sup>\*</sup> &nbsp;·&nbsp;
[Jie Tian](https://github.com/takiee) &nbsp;·&nbsp;
[Hua Li](https://github.com/grovessss) &nbsp;·&nbsp;
[Xiao Long](https://github.com/LongXiao2001) &nbsp;·&nbsp;
[Yong Zheng](https://openreview.net/profile?id=~Yong_Zheng3) &nbsp;·&nbsp;
[Huan Fu](https://huan-fu.github.io/)<sup>†</sup>

HUJING Digital Media &amp; Entertainment Group

<sub><sup>\*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author</sub>

[Project page](https://youku-aigc.github.io/PerformRecast/) ·
[arXiv](https://arxiv.org/abs/2603.19731)

</div>

---

## Abstract

We propose PerformRecast, a versatile **expression-only video editing** method which is dedicated to recast the performance in existing film and animation. The key insight of our method comes from the characteristics of 3D Morphable Face Model (3DMM), which models the face identity, facial expression and head pose of 3D face mesh with separate parameters. Therefore, we improve the keypoints transformation formula in previous methods to make it more consistent with 3DMM model, which achieves a better disentanglement and provides users with much more fine-grained control. Furthermore, to avoid the misalignment around the boundary of face in generated results, we decouple the facial and non-facial regions of input portrait images and pre-train a teacher model to provide separate supervision for them. Extensive experiments show that our method produces high-quality results which are more faithful to the driving video, outperforming existing methods in both controllability and efficiency.

This repository contains the official code to reproduce the results in the paper.

> **Note.** PerformRecast builds on top of [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) — the appearance feature extractor (F), motion extractor (M), warping module (W) and SPADE generator (G) are re-trained for the expression-only performance editing task proposed in our paper.

<table>
<tr>
  <th>Source</th>
  <th>Edited result</th>
</tr>
<tr>
  <td><img src="./assets/demo/source.gif" width="360" alt="Source video"></td>
  <td><img src="./assets/demo/result.gif" width="360" alt="Edited result"></td>
</tr>
</table>

Side-by-side comparison &nbsp;·&nbsp; `[reference | driving | source-crop | edited-crop]`:

![Side-by-side comparison](./assets/demo/comparison.gif)

## Code Overview

PerformRecast adopts a four-stage inference pipeline:

1. **Crop & align** the source and driving videos with InsightFace + a
   203-points landmark detector.
2. **Encode appearance** of every source frame with a DINOv2-augmented 3D
   feature extractor *F*.
3. **Extract motion** (canonical keypoints, head pose, scale, translation,
   expression delta) from each source / driving / reference frame with a
   ConvNeXt V2 motion extractor *M*.
4. **Recompose** the driving expression onto the *source* head pose and
   identity, then warp / decode with the warping module *W* and SPADE
   generator *G*.

Two inference modes control how the driving expression edits the source video:

| `--inference-mode` | Behaviour                                                                |
| :----------------: | :----------------------------------------------------------------------- |
|        `1`         | **Replacement.** Replace the source expression with the driving expression. |
|        `2`         | **Enhancement.** Add the driving expression *delta* on top of the source.   |

`--inference-mode 1` is the recommended default for editing scenarios.

## Repository layout

```
PerformRecast/
├── inference.py                # CLI entry point
├── src/
│   ├── pipeline.py             # PerformRecastPipeline (end-to-end)
│   ├── wrapper.py              # PerformRecastWrapper (loads F / M / W / G)
│   ├── config/
│   │   ├── argument_config.py  # CLI arguments
│   │   ├── inference_config.py # checkpoint paths & runtime flags
│   │   ├── crop_config.py      # face-crop parameters
│   │   └── performrecast_models.yaml
│   ├── modules/                # Network definitions (F / M / W / G + utils)
│   └── utils/                  # I/O, cropping, smoothing, helpers
├── scripts/
│   └── download_weights.sh     # One-shot Google Drive checkpoint downloader
├── assets/                     # Sample source / driving clips + demo gifs
├── pretrained_weights/         # Place downloaded checkpoints here
├── animations/                 # Inference outputs are written here
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

The code has been tested on Python 3.12, CUDA 12.8, PyTorch 2.11 with NVIDIA V100 GPUs.

```bash
git clone https://github.com/youku-aigc/PerformRecast.git
cd PerformRecast

conda create -n performrecast python=3.12 -y
conda activate performrecast

# Install PyTorch matching your CUDA version, e.g.:
pip3 install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

pip3 install -r requirements.txt
```

`ffmpeg` (with both `ffmpeg` and `ffprobe`) must be available on your `PATH`.
On Ubuntu: `sudo apt install ffmpeg`. Alternatively drop a static `ffmpeg`
build into a `./ffmpeg/` folder at the repository root and it will be picked
up automatically.

## Pretrained weights

The fastest way to grab everything is the bundled script — it downloads
all seven artefacts into `pretrained_weights/`, unzips `buffalo_l.zip`
for you, and is safe to re-run after a partial download:

```bash
bash scripts/download_weights.sh
# Or, to use a different destination:
PERFORMRECAST_PRETRAINED=/path/to/weights bash scripts/download_weights.sh
```

On Windows (or anywhere without bash) use the equivalent Python script:

```powershell
python scripts/download_weights.py
# Or, to use a different destination:
python scripts/download_weights.py --dest D:/path/to/weights
```

After the script finishes, the layout looks like:

```
pretrained_weights/
├── performrecast/
│   ├── appearance_feature_extractor.pth   # F
│   ├── motion_extractor.pth               # M
│   ├── spade_generator.pth                # G
│   └── warping_module.pth                 # W
├── vit_base_patch16_224.dino/
│   └── pytorch_model.bin                   # DINO ViT-B/16 backbone (used inside F)
├── insightface/
│   └── models/buffalo_l/...                # face detector + 106-points landmark
└── landmark.onnx                           # 203-points landmark refiner
```

If you prefer to download manually, all checkpoints are hosted on Google Drive:

| File                                   | Download                                                                                              |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `appearance_feature_extractor.pth` (F) | [Google Drive](https://drive.google.com/file/d/1YnmRePhPjtKY3Us8C0Mg-VInGVSVepB5/view?usp=sharing) |
| `motion_extractor.pth`             (M) | [Google Drive](https://drive.google.com/file/d/1VhcFZrTCpJvSpSuGVSPo3bH4XsGVw5oj/view?usp=sharing) |
| `spade_generator.pth`              (G) | [Google Drive](https://drive.google.com/file/d/1G6NKloq29ULCQeJAw-4qvH0nA-5oj6-T/view?usp=sharing) |
| `warping_module.pth`               (W) | [Google Drive](https://drive.google.com/file/d/1Pvh8foijP1jHwQxnP-676UZH86krdyOK/view?usp=sharing) |
| `vit_base_patch16_224.dino/pytorch_model.bin` | [Google Drive](https://drive.google.com/file/d/1L3HuaJNhd4fZ2E5SO2ZNxmwXpYmtXav0/view?usp=sharing) |
| `buffalo_l.zip` (InsightFace)          | [Google Drive](https://drive.google.com/file/d/1U6Tgh4Rshhr-vbedvkEr2i4J_yN-C7u9/view?usp=sharing) |
| `landmark.onnx`                        | [Google Drive](https://drive.google.com/file/d/1CjnT5pT1dKIE2SYuizBlhRge2fTohA4w/view?usp=sharing) |


## ONNX export & inference

The four trainable sub-networks can be exported to ONNX for portable,
PyTorch-free deployment. Make sure the weights are downloaded first, then:

```bash
# fp32 export of all four models into onnx-models/
python scripts/export_onnx.py

# also emit fp16 variants where supported (see note below)
python scripts/export_onnx.py --fp16
```

Each export is validated on the spot: the graph is checked with `onnx.checker`
and run through onnxruntime, and the result is compared against the PyTorch
reference within tolerance. The script exits non-zero if any fp32 model fails
to round-trip. The already-ONNX auxiliary models (`landmark.onnx`, InsightFace
`buffalo_l`) are copied into `onnx-models/` for a self-contained bundle.

| ONNX file                              | Source | Inputs → Outputs | fp16 |
| -------------------------------------- | ------ | ---------------- | ---- |
| `appearance_feature_extractor.onnx` (F) | DINOv2 | `source_image` (1×3×512×512) → `feature_3d` (1×32×16×64×64) | ✅ (mixed-precision) |
| `motion_extractor.onnx`             (M) | ConvNeXtV2 (NCHW 1×1 convs) | `image` (1×3×256×256) → `pitch,yaw,roll,t,exp,scale,kp` | ✅ (GRN/LN in fp32; fp32 recommended) |
| `warping_module.onnx`               (W) | DenseMotion + 3D Warp (≤5D) | `feature_3d`, `kp_driving`, `kp_source` → `occlusion_map`, `deformation`, `out` | ✅ (`GridSample`/Gaussian in fp32) |
| `spade_generator.onnx`              (G) | SPADE (spectral-norm folded) | `feature` (1×256×64×64) → `out` (1×3×512×512) | ✅ (`InstanceNorm`/`Resize` in fp32) |

**Static shapes & TensorRT / TensorRT-RTX readiness.** All four models export
with **static `batch=1` shapes** and inferred intermediate shapes by default
(pass `--dynamic-batch` for legacy dynamic batch axes), and apply exact
export-time graph cleanups validated against the unmodified PyTorch modules:
- **G (`spade_generator.onnx`)**: folds PyTorch `spectral_norm` hooks into static
  convolution weights (saving ~116 MB and eliminating 54 runtime spectral-norm
  ops), eliminates 12 no-op `64×64 → 64×64` `Resize` ops, shares `128×128` and
  `256×256` `seg` upsamples across SPADE blocks (18 → 4 `Resize` ops), and emits
  a clean static `[1, 3, 512, 512]` output shape.
- **M (`motion_extractor.onnx`)**: converts ConvNeXtV2 `pwconv1`/`pwconv2` to
  native NCHW `1×1 Conv2d` with channels-first LayerNorm & GRN, eliminating all
  36 NCHW↔NHWC `Transpose` ops and avoiding TensorRT-RTX's `pwconv` MatMul
  fusion bug natively.
- **W (`warping_module.onnx`)**: precomputes the `(1, 16, 64, 64, 3)` coordinate
  grid as a single constant buffer (eliminating 3× runtime `Range`/`Tile`
  rebuilds), uses native broadcast subtraction in `kp2gaussian` (eliminating
  two 73.5 MB `.repeat(49)` copies), keeps all tensors strictly ≤5D under static
  `batch=1`, and supports `--drop-unused-w-outputs` when only `out` is needed.
- **F (`appearance_feature_extractor.onnx`)**: replaces `Einsum('blc->bcl')`
  with `Transpose` and folds constant shape/SDPA scale chains alongside the
  baked DINO ViT positional embedding.

**fp16 coverage.** `--fp16` emits mixed-precision `*_fp16.onnx` variants for all
four models while keeping float32 graph I/O (`keep_io_types=True`) and keeping
numerically sensitive or FP32-only ops (`GridSample`, `Softmax`, `Exp`/`Pow` in
W; `InstanceNormalization`/`Resize` in G; `ReduceL2`/LayerNorm reductions in M)
in FP32. fp16 is validated on the CUDA EP when available; pass `--fp16-on-cpu`
to validate on CPU.

Re-validate the exported models at any time (skips models that are absent):

```bash
python scripts/test_onnx_models.py            # fp32
python scripts/test_onnx_models.py --fp16     # also fp16 variants
python -m pytest scripts/test_onnx_models.py -v
```

Run inference with the ONNX models via `PerformRecastONNX` (onnxruntime). It
mirrors the PyTorch wrapper API. All models keep float32 graph I/O, so the
calling code is identical for fp32 and fp16; in `fp16=True` mode, models
without an fp16 variant (W, G) transparently fall back to their fp32 files:

```python
from scripts.onnx_inference import PerformRecastONNX
runner = PerformRecastONNX("onnx-models", fp16=False, provider="auto")
feature_3d = runner.appearance(source_image)        # F
he         = runner.motion(driving_crop_256)         # M
image      = runner.warp_decode(feature_3d, x_s, x_d)  # W + G
```

```bash
# Smoke-test every exported model on dummy inputs
python scripts/onnx_inference.py --self-test
python scripts/onnx_inference.py --self-test --fp16 --provider cuda
```

> **GPU (onnxruntime-gpu).** The scripts auto-register a CUDA 12.x runtime for
> the CUDA EP: if `CUDA_PATH` points at a 13.x toolkit, they look for a 12.x
> toolkit (`CUDA_PATH_V12_*`, providing `cublasLt64_12.dll` + cuDNN 9) and add
> its `bin` to the DLL search path. No package changes are needed — torch ships
> its own CUDA 12.8 runtime and onnxruntime-gpu 1.26 accepts any CUDA 12.x.

> **Note on the appearance extractor (F).** Its DINO ViT resamples positional
> embeddings with *anti-aliased bicubic* interpolation, which ONNX Runtime
> cannot reproduce on upscaling. Since the input crop is a fixed 512×512, the
> exporter bakes the resampled embedding in as a constant, so the ONNX graph
> matches PyTorch exactly. The warping module uses 5-D `grid_sample`, which
> requires **opset 20** (the default).


## Quick start

```bash
python3 inference.py \
    -s ./assets/source/source.mp4 \
    -d ./assets/driving/driving.mp4 \
    -o ./animations/ \
    --inference-mode 1
```

Three videos are produced for every run, sharing the prefix
`<source>__<driving>__<timestamp>`:

| Suffix          | Description                                                                          |
| --------------- | ------------------------------------------------------------------------------------ |
| `*.mp4`         | Final paste-back result in the original source resolution.                            |
| `*_crop.mp4`    | Edited face cropped at 512×512 (no paste-back).                                       |
| `*_concat.mp4`  | Side-by-side `[reference \| driving \| source-crop \| edited-crop]` for diagnosis.   |

> **Frame counts.** If the source and driving videos have a different
> number of frames, the pipeline processes only the first
> `min(len(source), len(driving))` frames of each — the tail of the
> longer clip is **silently dropped** (no looping or interpolation).
> Trim or pad your inputs in advance if you need a specific alignment.
> The output FPS is inherited from the **source** video.

> **Resolution.** There is no hard resolution requirement for either
> input — the pipeline never resamples your videos beyond the internal
> face crops (source → `512×512`, driving → `256×256`), and the final
> paste-back result is written at the **source video's original
> resolution**. In practice:
>
> - Use a source where the face is reasonably large (we recommend at
>   least `512×512` for the face crop region; faces shorter than ~80 px
>   may not be detected by the InsightFace `buffalo_l` detector, which
>   itself runs at `512×512`).
> - The driving video can be smaller — anything `≥ 256×256` for the
>   face region is enough, since driving frames are downsampled to
>   `256×256` for motion extraction. Going higher than that costs
>   loading time without improving quality.
> - Aspect ratio is free for both videos; cropping is square and
>   centred on the detected face.

Useful flags (see `python3 inference.py --help` for the full list):

| Flag                                  | Meaning                                                                |
| ------------------------------------- | ---------------------------------------------------------------------- |
| `-s / --source PATH`                  | Source portrait video.                                                 |
| `-d / --driving PATH`                 | Driving portrait video.                                                |
| `-o / --output-dir PATH`              | Output directory.                                                      |
| `--inference-mode {1,2}`              | Expression composition mode (see table above).                         |
| `--ref-flag {0,1} --reference PATH`   | Use an external image as the neutral expression reference.             |
| `--scale / --vy-ratio / --vx-ratio`   | Source crop scale / offset.                                            |
| `--drv-scale / --drv-flag-align`      | Driving crop parameters.                                               |
| `--flag-smooth`                       | Kalman-smooth driving expression sequence.                             |
| `--flag-use-half-precision`           | FP16 inference (default `True`; disable if you see black frames).      |
| `--device-id INT`                     | CUDA device index.                                                     |

### Using an external neutral-expression reference

In **Enhancement** mode (`--inference-mode 2`) the per-frame driving
delta is computed against a *neutral* reference. By default this
reference is the **first frame of the driving video** — which is fine
when the actor starts from a roughly neutral face, but biases the
result if frame 0 is already mid-smile, mid-talk, etc. (Replacement
mode, `--inference-mode 1`, ignores the reference entirely.)

To override the reference with an explicit image, pass `--ref-flag 1`
together with `--reference <path>`. Two sample reference images ship
with the repository:

```bash
python3 inference.py \
    -s ./assets/source/source.mp4 \
    -d ./assets/driving/driving.mp4 \
    --ref-flag 1 \
    --reference path/to/reference.png \
    -o ./animations/ \
    --inference-mode 2
```

The reference image is auto-resized to the driving frame size and run
through the same crop / motion-extraction pipeline as the driving frames,
so any reasonably tight portrait crop works.

## 3DMM-based face tracking

The 3DMM-based face tracking used in our paper is implemented in a
separate repository:
[ymxbj/face_tracking](https://github.com/ymxbj/face_tracking).

## Release

- [x] Inference code
- [ ] Training code
- [ ] Expression editing benchmark

## Citation

If you find PerformRecast useful in your research, please consider citing our paper:

```bibtex
@article{liang2026performrecast,
  title={PerformRecast: Expression and Head Pose Disentanglement for Portrait Video Editing},
  author={Liang, Jiadong and Xiong, Bojun and Tian, Jie and Li, Hua and Long, Xiao and Zheng, Yong and Fu, Huan},
  journal={arXiv preprint arXiv:2603.19731},
  year={2026}
}
```

## Acknowledgements

This work is built on top of, and uses code / models from, several excellent
open-source projects:

- [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) — the appearance feature extractor, motion extractor, warping module, SPADE-generator architectures and the keypoint-based animation framework.
- [InsightFace](https://github.com/deepinsight/insightface) — face detection
  and ArcFace embeddings used by the cropper.
- [DINOv2](https://github.com/facebookresearch/dinov2) — the appearance
  feature backbone for *F*.
- [ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2) — the motion
  extractor backbone for *M*.

We thank the authors of these projects for making their work available.

## Contact

If you have any questions, please contact
[liangjiadong.ljd@alibaba-inc.com](mailto:liangjiadong.ljd@alibaba-inc.com)
or [xiongbojun@pku.edu.cn](mailto:xiongbojun@pku.edu.cn).

## License

This project is released under the [MIT License](LICENSE). Note that the
upstream models (LivePortrait checkpoints, InsightFace detectors, FLAME mesh,
etc.) carry their own licenses; please review them before any commercial use.
In particular, **InsightFace's pretrained models are released for non-commercial
research only** — to use this repository commercially you must replace those
detection / landmark models with permissively-licensed alternatives.
