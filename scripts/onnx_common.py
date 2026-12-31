# coding: utf-8
"""Shared helpers for PerformRecast ONNX export / testing / inference.

This module centralises:

  * Construction of the four trainable PerformRecast sub-networks
    (F appearance extractor, M motion extractor, W warping module,
    G SPADE generator) from the YAML config + ``.pth`` checkpoints, with a
    selectable device.
  * Export-time graph cleanups that preserve exact PyTorch semantics while
    making the exported ONNX models clean, fast, and compatible with
    ONNX Runtime (CPU/CUDA), TensorRT, and TensorRT-RTX:
      - G: folds ``spectral_norm`` hooks into static Conv weights (removes
        ~116 MB of dead ``weight_orig``/``u``/``v`` tensors and 54 runtime
        spectral-norm nodes), plus shared SPADE ``seg`` upsamples.
      - M: converts ConvNeXtV2 ``Block``s to native NCHW ``1x1 Conv2d``
        pointwise projections (eliminates 36 NCHW<->NHWC transposes and
        avoids TensorRT-RTX's ``pwconv`` MatMul fusion bug natively).
      - W: registers a precomputed ``(1, 16, 64, 64, 3)`` identity coordinate
        grid buffer (eliminating 3x runtime ``Range``/``Tile`` grid rebuilds)
        and keeps all intermediate tensors strictly <=5D under static batch=1.
      - F: replaces ``Einsum('blc->bcl')`` with ``Transpose`` and bakes DINO
        anti-aliased bicubic positional-embedding resampling to a constant.
  * A declarative spec for each model: its ONNX file name, input/output names,
    optional dynamic axes, per-model FP16 block lists, and deterministic dummy
    inputs.

Both ``export_onnx.py``, ``test_onnx_models.py`` and ``onnx_inference.py``
import from here so the contract (names, shapes, ordering) is defined once.
"""
import contextlib
import os
import os.path as osp
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

# Make the repo importable when this file is run from anywhere.
REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.modules.dinov2_3d_feature_extractor import Dinov2FeatureExtractor  # noqa: E402
from src.modules.convnextv2 import Block as ConvNeXtV2Block, ConvNeXtV2MotionExtractor  # noqa: E402
from src.modules.util import make_coordinate_grid  # noqa: E402
from src.modules.warping_network import WarpingNetwork  # noqa: E402
from src.modules.spade_generator import SPADEDecoder  # noqa: E402

DEFAULT_CONFIG = osp.join(REPO_ROOT, "src", "config", "performrecast_models.yaml")
DEFAULT_PRETRAINED = os.environ.get(
    "PERFORMRECAST_PRETRAINED", osp.join(REPO_ROOT, "pretrained_weights"))
DEFAULT_OPSET = 20  # opset 20 is the first with 5D GridSample support (needed by W)

# Already-ONNX auxiliary models that ship as .onnx and only need to be copied
# into the export directory (they are not converted from PyTorch).
PREBUILT_ONNX = [
    ("landmark.onnx", "landmark.onnx"),
    (osp.join("insightface", "models", "buffalo_l", "det_10g.onnx"), "buffalo_l_det_10g.onnx"),
    (osp.join("insightface", "models", "buffalo_l", "2d106det.onnx"), "buffalo_l_2d106det.onnx"),
]


def load_model_params(config_path: str = DEFAULT_CONFIG) -> dict:
    with open(config_path, "r") as f:
        return yaml.load(f, Loader=yaml.SafeLoader)["model_params"]


_CUDA_DLL_ADDED = False


def enable_onnxruntime_cuda() -> bool:
    """Make onnxruntime's ``CUDAExecutionProvider`` loadable on Windows.

    onnxruntime-gpu needs a CUDA 12.x runtime (``cublasLt64_12.dll``) plus
    cuDNN 9 on the DLL search path.  The machine's default toolkit
    (``CUDA_PATH``) may be a 13.x install, so we hunt for a 12.x toolkit
    (``CUDA_PATH_V12_*`` env vars, or a standard install dir that actually
    contains ``cublasLt64_12.dll``) and register its ``bin`` directory.

    Returns True if a suitable CUDA 12.x bin was added (or already present).
    """
    global _CUDA_DLL_ADDED
    if _CUDA_DLL_ADDED:
        return True
    import glob
    candidates = [v for k, v in os.environ.items()
                  if k.startswith("CUDA_PATH_V12") and v]
    candidates += glob.glob(
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*")
    for base in candidates:
        binp = osp.join(base, "bin")
        if osp.isfile(osp.join(binp, "cublasLt64_12.dll")):
            try:
                os.add_dll_directory(binp)  # Windows / Python 3.8+
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = binp + os.pathsep + os.environ.get("PATH", "")
            _CUDA_DLL_ADDED = True
            return True
    return False


_CUSTOM_OPS_REGISTERED = False


def register_custom_symbolics(opset: int = DEFAULT_OPSET):
    """Teach the legacy TorchScript ONNX exporter about ops it lacks.

    ``aten::_upsample_bicubic2d_aa`` (anti-aliased bicubic interpolation) has no
    built-in ONNX symbolic, yet the DINO ViT inside the appearance extractor
    relies on it to resample positional embeddings when fed 512x512 images.
    ONNX ``Resize`` (opset >= 18) supports ``mode='cubic'`` together with
    ``antialias=1``, which reproduces PyTorch's anti-aliased bicubic exactly, so
    we register a symbolic that lowers the aten op to such a Resize node.
    """
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    import torch.onnx
    import torch._C._onnx as _C_onnx
    from torch.onnx._internal.torchscript_exporter import symbolic_helper as sym

    def _upsample_bicubic2d_aa(g, input, output_size, *args):
        align_corners = sym._maybe_get_scalar(args[0]) if args else 0
        coord_mode = "align_corners" if align_corners else "half_pixel"
        input_size = g.op("Shape", input)
        nc = sym._slice_helper(g, input_size, axes=[0], ends=[2], starts=[0])
        out_hw = g.op("Cast", output_size, to_i=_C_onnx.TensorProtoDataType.INT64)
        sizes = g.op("Concat", nc, out_hw, axis_i=0)
        empty_roi = sym._optional_input_placeholder_tensor(g)
        empty_scales = sym._optional_input_placeholder_tensor(g)
        return g.op(
            "Resize", input, empty_roi, empty_scales, sizes,
            coordinate_transformation_mode_s=coord_mode,
            cubic_coeff_a_f=-0.75,
            mode_s="cubic",
            nearest_mode_s="floor",
            antialias_i=1,
        )

    torch.onnx.register_custom_op_symbolic(
        "aten::_upsample_bicubic2d_aa", _upsample_bicubic2d_aa, opset)
    _CUSTOM_OPS_REGISTERED = True


@contextlib.contextmanager
def bake_vit_pos_embed(model, inputs):
    """Freeze the DINO ViT's positional-embedding resampling to a constant.

    The appearance extractor's DINO ViT resamples its positional embedding to
    the token grid on every forward using *anti-aliased bicubic* interpolation.
    PyTorch applies anti-aliasing even when upscaling, but ONNX Runtime's
    ``Resize`` ignores the ``antialias`` flag on upscaling, so the op cannot be
    reproduced faithfully.  Because the appearance extractor always sees a fixed
    512x512 crop, the resampled embedding is a constant: we pre-compute it
    eagerly (exact PyTorch values) and patch timm's resample function to return
    that constant, so the exported graph bakes in the values with no
    interpolation op and matches PyTorch exactly.

    Use as a context manager around the ``torch.onnx.export`` call for F.
    """
    import timm.models.vision_transformer as vit_mod
    real = vit_mod.resample_abs_pos_embed
    cache = {}

    def patched(posemb, *args, **kwargs):
        key = tuple(int(s) for s in posemb.shape)
        if key not in cache:
            cache[key] = real(posemb, *args, **kwargs).detach().clone()
        return cache[key]

    vit_mod.resample_abs_pos_embed = patched
    try:
        with torch.no_grad():
            model(*inputs)
        yield
    finally:
        vit_mod.resample_abs_pos_embed = real


# --------------------------------------------------------------------------
# Export-time graph optimisers (applied AFTER loading .pth checkpoints).
# --------------------------------------------------------------------------
class _NCHWConvNeXtBlock(torch.nn.Module):
    """Export-time NCHW equivalent of ConvNeXtV2 ``Block``.

    Keeps the entire residual block in NCHW by converting ``pwconv1`` and
    ``pwconv2`` to ``1x1 Conv2d`` and running LayerNorm + GRN directly along
    NCHW axes. Eliminates 36 NCHW<->NHWC transposes from ``motion_extractor.onnx``
    and avoids TensorRT-RTX's ``pwconv`` MatMul fusion bug natively.
    """

    def __init__(self, block: ConvNeXtV2Block):
        super().__init__()
        self.dwconv = block.dwconv
        dim = int(block.norm.weight.shape[0])
        self.norm_eps = float(block.norm.eps)
        self.norm_weight = torch.nn.Parameter(
            block.norm.weight.detach().clone().view(1, dim, 1, 1)
        )
        self.norm_bias = torch.nn.Parameter(
            block.norm.bias.detach().clone().view(1, dim, 1, 1)
        )

        self.pwconv1 = torch.nn.Conv2d(
            block.pwconv1.in_features,
            block.pwconv1.out_features,
            kernel_size=1,
            bias=block.pwconv1.bias is not None,
        )
        with torch.no_grad():
            self.pwconv1.weight.copy_(
                block.pwconv1.weight.detach().view(
                    block.pwconv1.out_features, block.pwconv1.in_features, 1, 1
                )
            )
            if block.pwconv1.bias is not None:
                self.pwconv1.bias.copy_(block.pwconv1.bias.detach())

        self.act = block.act
        grn_dim = int(block.grn.gamma.shape[-1])
        self.grn_gamma = torch.nn.Parameter(
            block.grn.gamma.detach().clone().view(1, grn_dim, 1, 1)
        )
        self.grn_beta = torch.nn.Parameter(
            block.grn.beta.detach().clone().view(1, grn_dim, 1, 1)
        )

        self.pwconv2 = torch.nn.Conv2d(
            block.pwconv2.in_features,
            block.pwconv2.out_features,
            kernel_size=1,
            bias=block.pwconv2.bias is not None,
        )
        with torch.no_grad():
            self.pwconv2.weight.copy_(
                block.pwconv2.weight.detach().view(
                    block.pwconv2.out_features, block.pwconv2.in_features, 1, 1
                )
            )
            if block.pwconv2.bias is not None:
                self.pwconv2.bias.copy_(block.pwconv2.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        u = x.mean(dim=1, keepdim=True)
        diff = x - u
        s = (diff * diff).mean(dim=1, keepdim=True)
        x = diff / torch.sqrt(s + self.norm_eps)
        x = self.norm_weight * x + self.norm_bias
        x = self.pwconv1(x)
        x = self.act(x)
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        x = self.grn_gamma * (x * nx) + self.grn_beta + x
        x = self.pwconv2(x)
        return residual + x


def prepare_motion_for_export(model: torch.nn.Module) -> torch.nn.Module:
    """Replace ConvNeXtV2 NHWC blocks with mathematically identical NCHW blocks."""
    stages = getattr(model, "stages", None)
    if stages is None:
        return model
    for stage in stages:
        for idx, block in enumerate(stage):
            if isinstance(block, ConvNeXtV2Block):
                stage[idx] = _NCHWConvNeXtBlock(block)
    return model


def prepare_spade_for_export(model: torch.nn.Module) -> torch.nn.Module:
    """Fold PyTorch ``spectral_norm`` hooks into static Conv weights.

    In ``eval()`` mode ``spectral_norm`` computes ``W / sigma`` without power
    iteration; ``remove_spectral_norm`` bakes that exact weight into ``.weight``
    and removes ``weight_orig`` / ``weight_u`` / ``weight_v`` (~116 MB saved and
    54 runtime MatMul/Div ops eliminated).
    """
    for module in model.modules():
        if hasattr(module, "weight_orig") and hasattr(module, "weight_u"):
            torch.nn.utils.remove_spectral_norm(module)
    return model


def prepare_warping_for_export(
    model: torch.nn.Module,
    spatial_size: Tuple[int, int, int] = (16, 64, 64),
    static_batch_one: bool = True,
) -> torch.nn.Module:
    """Precompute the 3D identity coordinate grid and enable <=5D batch=1 tracing."""
    dmn = getattr(model, "dense_motion_network", None)
    if dmn is None:
        return model
    device = next(model.parameters()).device
    ref = torch.zeros(1, dtype=torch.float32, device=device)
    grid = make_coordinate_grid(spatial_size, ref=ref).view(1, *spatial_size, 3).contiguous()
    dmn.register_buffer("_static_identity_grid", grid, persistent=False)
    dmn._export_static_batch_one = bool(static_batch_one)
    return model


# --------------------------------------------------------------------------
# Model builders (mirror src/wrapper.py, but device-flexible & dict-free).
# --------------------------------------------------------------------------
def _load_state(model: torch.nn.Module, ckpt: str, device: str) -> torch.nn.Module:
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def build_appearance_extractor(params, ckpt_dir, device):
    p = params["appearance_feature_extractor_params"]
    model = Dinov2FeatureExtractor(**p)
    return _load_state(model, osp.join(ckpt_dir, "performrecast",
                                       "appearance_feature_extractor.pth"), device)


def build_motion_extractor(params, ckpt_dir, device):
    p = params["motion_extractor_params"]
    model = ConvNeXtV2MotionExtractor(**p)
    return _load_state(model, osp.join(ckpt_dir, "performrecast",
                                       "motion_extractor.pth"), device)


def build_warping_module(params, ckpt_dir, device):
    p = params["warping_module_params"]
    model = WarpingNetwork(**p)
    return _load_state(model, osp.join(ckpt_dir, "performrecast",
                                       "warping_module.pth"), device)


def build_spade_generator(params, ckpt_dir, device):
    p = params["spade_generator_params"]
    model = SPADEDecoder(**p)
    return _load_state(model, osp.join(ckpt_dir, "performrecast",
                                       "spade_generator.pth"), device)


# --------------------------------------------------------------------------
# Thin forward wrappers so every exported graph returns a plain tuple of
# tensors (torch.onnx flattens dict outputs, but explicit tuples keep the
# output ordering unambiguous and identical between export & validation).
# --------------------------------------------------------------------------
class MotionExtractorTuple(torch.nn.Module):
    """ConvNeXtV2 motion extractor returning a fixed-order tuple."""
    OUTPUTS = ["pitch", "yaw", "roll", "t", "exp", "scale", "kp"]

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        d = self.model(x)
        return tuple(d[k] for k in self.OUTPUTS)


class WarpingTuple(torch.nn.Module):
    """Warping module returning ``(occlusion_map, deformation, out)`` or ``(out,)``."""
    OUTPUTS = ["occlusion_map", "deformation", "out"]

    def __init__(self, model, outputs: Optional[List[str]] = None):
        super().__init__()
        self.model = model
        self._outputs = list(outputs) if outputs is not None else list(self.OUTPUTS)

    def forward(self, feature_3d, kp_driving, kp_source):
        d = self.model(feature_3d, kp_driving=kp_driving, kp_source=kp_source)
        if len(self._outputs) == 1:
            return d[self._outputs[0]]
        return tuple(d[k] for k in self._outputs)


# --------------------------------------------------------------------------
# Per-model specification.
# --------------------------------------------------------------------------
NUM_KP = 49  # from performrecast_models.yaml common_params.num_kp

# Default FP32-protected ops per model when generating *_fp16.onnx variants:
# - F: keep LayerNormalization / Resize / Range in FP32 to prevent ViT norm drift.
# - M: keep GRN (ReduceL2) and channels-first LayerNorm reductions in FP32 to
#      prevent Ada/Blackwell FP16 overflow (56x56 L2 norm > 65504).
# - W: keep 5D GridSample, Softmax, Resize, Range, and Gaussian Pow/Exp in FP32
#      so the heavy 3D Hourglass & Conv3d run in FP16 while GridSample stays valid
#      across CPU ORT, CUDA ORT, classic TensorRT, and TensorRT-RTX.
# - G: keep InstanceNormalization, Resize, and Range in FP32 while all 18 folded
#      SPADE convolutions + MLPs run in FP16.
FP16_OP_BLOCK_F = ["Resize", "Range", "LayerNormalization"]
FP16_OP_BLOCK_M = ["Resize", "Range", "LayerNormalization", "ReduceL2", "ReduceMean", "Pow", "Sqrt"]
FP16_OP_BLOCK_W = ["GridSample", "Softmax", "Resize", "Range", "Exp", "Pow"]
FP16_OP_BLOCK_G = ["InstanceNormalization", "Resize", "Range"]


@dataclass
class ModelSpec:
    key: str                       # short id: F / M / W / G
    name: str                      # human-readable
    filename: str                  # onnx file name (without _fp16 suffix)
    build: Callable                # (params, ckpt_dir, device) -> nn.Module
    wrap: Callable                 # (nn.Module) -> nn.Module exported as-is
    input_names: List[str]
    output_names: List[str]
    make_inputs: Callable          # (device) -> tuple[torch.Tensor, ...]
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None
    prepare_export: Optional[Callable[[torch.nn.Module], torch.nn.Module]] = None
    fp16: bool = True
    fp16_reason: str = ""
    fp16_op_block_list: List[str] = field(default_factory=list)


def _rng(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _spec_F(dynamic_batch: bool = False) -> ModelSpec:
    def make_inputs(device):
        g = _rng(0)
        x = torch.rand(1, 3, 512, 512, generator=g)
        return (x.to(device),)
    dyn = {"source_image": {0: "batch"}, "feature_3d": {0: "batch"}} if dynamic_batch else None
    return ModelSpec(
        key="F", name="Appearance feature extractor",
        filename="appearance_feature_extractor.onnx",
        build=build_appearance_extractor, wrap=lambda m: m,
        input_names=["source_image"], output_names=["feature_3d"],
        make_inputs=make_inputs,
        dynamic_axes=dyn,
        fp16=True,
        fp16_op_block_list=list(FP16_OP_BLOCK_F),
    )


def _spec_M(dynamic_batch: bool = False) -> ModelSpec:
    def make_inputs(device):
        g = _rng(1)
        x = torch.rand(1, 3, 256, 256, generator=g)
        return (x.to(device),)
    outs = MotionExtractorTuple.OUTPUTS
    dyn = ({"image": {0: "batch"}, **{o: {0: "batch"} for o in outs}}
           if dynamic_batch else None)
    return ModelSpec(
        key="M", name="Motion extractor",
        filename="motion_extractor.onnx",
        build=build_motion_extractor, wrap=MotionExtractorTuple,
        input_names=["image"], output_names=list(outs),
        make_inputs=make_inputs,
        dynamic_axes=dyn,
        prepare_export=prepare_motion_for_export,
        fp16=True,
        fp16_op_block_list=list(FP16_OP_BLOCK_M),
    )


def _spec_W(dynamic_batch: bool = False, drop_unused_outputs: bool = False) -> ModelSpec:
    def make_inputs(device):
        g = _rng(2)
        feature_3d = torch.rand(1, 32, 16, 64, 64, generator=g)
        kp_driving = (torch.rand(1, NUM_KP, 3, generator=g) * 2 - 1) * 0.5
        kp_source = (torch.rand(1, NUM_KP, 3, generator=g) * 2 - 1) * 0.5
        return (feature_3d.to(device), kp_driving.to(device), kp_source.to(device))
    outs = ["out"] if drop_unused_outputs else list(WarpingTuple.OUTPUTS)
    dyn = ({
        "feature_3d": {0: "batch"}, "kp_driving": {0: "batch"},
        "kp_source": {0: "batch"}, **{o: {0: "batch"} for o in outs},
    } if dynamic_batch else None)
    return ModelSpec(
        key="W", name="Warping module",
        filename="warping_module.onnx",
        build=build_warping_module,
        wrap=lambda m: WarpingTuple(m, outputs=outs),
        input_names=["feature_3d", "kp_driving", "kp_source"],
        output_names=outs,
        make_inputs=make_inputs,
        dynamic_axes=dyn,
        prepare_export=lambda m: prepare_warping_for_export(
            m, spatial_size=(16, 64, 64), static_batch_one=not dynamic_batch
        ),
        fp16=True,
        fp16_op_block_list=list(FP16_OP_BLOCK_W),
    )


def _spec_G(dynamic_batch: bool = False) -> ModelSpec:
    def make_inputs(device):
        g = _rng(3)
        feature = torch.rand(1, 256, 64, 64, generator=g)
        return (feature.to(device),)
    dyn = {"feature": {0: "batch"}, "out": {0: "batch"}} if dynamic_batch else None
    return ModelSpec(
        key="G", name="SPADE generator",
        filename="spade_generator.onnx",
        build=build_spade_generator, wrap=lambda m: m,
        input_names=["feature"], output_names=["out"],
        make_inputs=make_inputs,
        dynamic_axes=dyn,
        prepare_export=prepare_spade_for_export,
        fp16=True,
        fp16_op_block_list=list(FP16_OP_BLOCK_G),
    )


def all_specs(
    dynamic_batch: bool = False,
    drop_unused_w_outputs: bool = False,
) -> Dict[str, ModelSpec]:
    return {
        s.key: s
        for s in (
            _spec_F(dynamic_batch=dynamic_batch),
            _spec_M(dynamic_batch=dynamic_batch),
            _spec_W(dynamic_batch=dynamic_batch, drop_unused_outputs=drop_unused_w_outputs),
            _spec_G(dynamic_batch=dynamic_batch),
        )
    }


def build_for_export(
    spec: ModelSpec,
    ckpt_dir: str,
    device: str,
    params=None,
    apply_export_prep: bool = True,
) -> torch.nn.Module:
    """Build + load + optionally optimize + wrap a model ready for ONNX export."""
    if params is None:
        params = load_model_params()
    base = spec.build(params, ckpt_dir, device)
    if apply_export_prep and spec.prepare_export is not None:
        base = spec.prepare_export(base)
    wrapped = spec.wrap(base).to(device).eval()
    return wrapped


@torch.no_grad()
def torch_reference(model: torch.nn.Module,
                    inputs: Tuple[torch.Tensor, ...]) -> List[np.ndarray]:
    """Run the wrapped model and return outputs as a flat list of np arrays."""
    out = model(*inputs)
    if isinstance(out, torch.Tensor):
        out = (out,)
    return [o.detach().cpu().float().numpy() for o in out]
