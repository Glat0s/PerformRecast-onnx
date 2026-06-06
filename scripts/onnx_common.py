# coding: utf-8
"""Shared helpers for PerformRecast ONNX export / testing / inference.

This module centralises:

  * Construction of the four trainable PerformRecast sub-networks
    (F appearance extractor, M motion extractor, W warping module,
    G SPADE generator) from the YAML config + ``.pth`` checkpoints, with a
    selectable device.
  * A declarative spec for each model: its ONNX file name, the input/output
    tensor names, the dynamic axes, and a factory that produces deterministic
    dummy inputs of the correct shape/dtype.

Both ``export_onnx.py``, ``test_onnx_models.py`` and ``onnx_inference.py``
import from here so the contract (names, shapes, ordering) is defined once.
"""
import contextlib
import os
import os.path as osp
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import yaml

# Make the repo importable when this file is run from anywhere.
REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.modules.dinov2_3d_feature_extractor import Dinov2FeatureExtractor  # noqa: E402
from src.modules.convnextv2 import ConvNeXtV2MotionExtractor  # noqa: E402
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
        # args is (align_corners, scales_h, scales_w) but arity can vary by
        # the exact aten overload; only align_corners affects size-based resize.
        align_corners = sym._maybe_get_scalar(args[0]) if args else 0
        coord_mode = "align_corners" if align_corners else "half_pixel"
        # Build sizes = concat(input.shape[:2], output_size) as int64.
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
        # Key on the (static) pos_embed shape only.  new_size is derived from
        # the input grid and appears as traced tensors during export, which
        # would never hash-match the eager warm-up pass -> cache miss -> the op
        # gets recorded.  The fixed 512x512 input means a single resample call.
        key = tuple(int(s) for s in posemb.shape)
        if key not in cache:
            # Computed eagerly (no active trace) -> a plain constant tensor.
            cache[key] = real(posemb, *args, **kwargs).detach().clone()
        return cache[key]

    vit_mod.resample_abs_pos_embed = patched
    try:
        # Warm the cache with one eager pass so the export trace hits the
        # constant branch (and never records the interpolation op).
        import torch as _torch
        with _torch.no_grad():
            model(*inputs)
        yield
    finally:
        vit_mod.resample_abs_pos_embed = real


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
    """Warping module returning (occlusion_map, deformation, out)."""
    OUTPUTS = ["occlusion_map", "deformation", "out"]

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, feature_3d, kp_driving, kp_source):
        d = self.model(feature_3d, kp_driving=kp_driving, kp_source=kp_source)
        return tuple(d[k] for k in self.OUTPUTS)


# --------------------------------------------------------------------------
# Per-model specification.
# --------------------------------------------------------------------------
NUM_KP = 49  # from performrecast_models.yaml common_params.num_kp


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
    dynamic_axes: Dict[str, Dict[int, str]] = field(default_factory=dict)
    # Whether an fp16 variant is supported/exported for this model, and if not
    # why (surfaced by export_onnx.py).
    fp16: bool = True
    fp16_reason: str = ""


def _rng(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _spec_F() -> ModelSpec:
    def make_inputs(device):
        g = _rng(0)
        # Source portrait crop, float32 in [0, 1], 512x512.
        x = torch.rand(1, 3, 512, 512, generator=g)
        return (x.to(device),)
    return ModelSpec(
        key="F", name="Appearance feature extractor",
        filename="appearance_feature_extractor.onnx",
        build=build_appearance_extractor, wrap=lambda m: m,
        input_names=["source_image"], output_names=["feature_3d"],
        make_inputs=make_inputs,
        dynamic_axes={"source_image": {0: "batch"}, "feature_3d": {0: "batch"}},
    )


def _spec_M() -> ModelSpec:
    def make_inputs(device):
        g = _rng(1)
        x = torch.rand(1, 3, 256, 256, generator=g)
        return (x.to(device),)
    outs = MotionExtractorTuple.OUTPUTS
    return ModelSpec(
        key="M", name="Motion extractor",
        filename="motion_extractor.onnx",
        build=build_motion_extractor, wrap=MotionExtractorTuple,
        input_names=["image"], output_names=list(outs),
        make_inputs=make_inputs,
        dynamic_axes={"image": {0: "batch"}, **{o: {0: "batch"} for o in outs}},
    )


def _spec_W() -> ModelSpec:
    def make_inputs(device):
        g = _rng(2)
        feature_3d = torch.rand(1, 32, 16, 64, 64, generator=g)
        # Implicit keypoints live roughly in the normalised [-1, 1] grid range.
        kp_driving = (torch.rand(1, NUM_KP, 3, generator=g) * 2 - 1) * 0.5
        kp_source = (torch.rand(1, NUM_KP, 3, generator=g) * 2 - 1) * 0.5
        return (feature_3d.to(device), kp_driving.to(device), kp_source.to(device))
    return ModelSpec(
        key="W", name="Warping module",
        filename="warping_module.onnx",
        build=build_warping_module, wrap=WarpingTuple,
        input_names=["feature_3d", "kp_driving", "kp_source"],
        output_names=["occlusion_map", "deformation", "out"],
        make_inputs=make_inputs,
        dynamic_axes={
            "feature_3d": {0: "batch"}, "kp_driving": {0: "batch"},
            "kp_source": {0: "batch"}, "occlusion_map": {0: "batch"},
            "deformation": {0: "batch"}, "out": {0: "batch"}},
        fp16=False,
        fp16_reason="5-D grid_sample has no fp16 kernel in onnxruntime "
                    "(no CPU kernel; crashes the CUDA EP) — kept fp32.",
    )


def _spec_G() -> ModelSpec:
    def make_inputs(device):
        g = _rng(3)
        feature = torch.rand(1, 256, 64, 64, generator=g)
        return (feature.to(device),)
    return ModelSpec(
        key="G", name="SPADE generator",
        filename="spade_generator.onnx",
        build=build_spade_generator, wrap=lambda m: m,
        input_names=["feature"], output_names=["out"],
        make_inputs=make_inputs,
        dynamic_axes={"feature": {0: "batch"}, "out": {0: "batch"}},
        fp16=False,
        fp16_reason="kept fp32 as the decode counterpart to the fp32 warping "
                    "module (W); the stock fp16 converter mangles its SPADE "
                    "convolutions.",
    )


def all_specs() -> Dict[str, ModelSpec]:
    return {s.key: s for s in (_spec_F(), _spec_M(), _spec_W(), _spec_G())}


def build_for_export(spec: ModelSpec, ckpt_dir: str, device: str,
                     params=None) -> torch.nn.Module:
    """Build + load + wrap a model ready for ONNX export / torch reference."""
    if params is None:
        params = load_model_params()
    base = spec.build(params, ckpt_dir, device)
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
