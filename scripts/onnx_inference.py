# coding: utf-8
"""ONNX-runtime inference for the exported PerformRecast models.

Provides :class:`PerformRecastONNX`, a thin onnxruntime wrapper that mirrors
the PyTorch ``PerformRecastWrapper`` API so the exported ``onnx-models/`` can
be used as a drop-in replacement for the four core sub-networks:

    appearance(source_image)            -> 3D feature volume      (F)
    motion(image)                       -> pose / expression dict (M)
    warp(feature_3d, kp_drv, kp_src)    -> warped feature + maps   (W)
    generate(feature)                   -> RGB image               (G)
    warp_decode(feature_3d, kp_src, kp_drv) -> RGB image          (W + G)

Because the fp16 models are exported with ``keep_io_types=True`` (fp32 graph
inputs/outputs, fp16 internals), the calling code is identical for fp16 and
fp32 — always feed/receive float32.

CLI demo (runs each model once on deterministic dummy input):

    python scripts/onnx_inference.py --self-test
    python scripts/onnx_inference.py --self-test --fp16 --provider cuda
"""
import argparse
import os.path as osp

import numpy as np
import onnxruntime as ort

import onnx_common as C

DEFAULT_ONNX_DIR = osp.join(C.REPO_ROOT, "onnx-models")

_FILES = {
    "F": "appearance_feature_extractor.onnx",
    "M": "motion_extractor.onnx",
    "W": "warping_module.onnx",
    "G": "spade_generator.onnx",
}


def resolve_providers(provider: str):
    """Return an onnxruntime provider list for the requested preference."""
    if provider in ("auto", "cuda"):
        # Put a CUDA 12.x runtime on the DLL path so the CUDA EP can load.
        C.enable_onnxruntime_cuda()
    available = ort.get_available_providers()
    if provider == "cpu":
        return ["CPUExecutionProvider"]
    if provider == "cuda":
        chain = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in available]
        return chain or ["CPUExecutionProvider"]
    # auto
    for p in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        if p in available:
            return [p] + (["CPUExecutionProvider"] if p != "CPUExecutionProvider" else [])
    return ["CPUExecutionProvider"]


class PerformRecastONNX:
    """onnxruntime-backed runner for the four PerformRecast sub-networks."""

    def __init__(self, onnx_dir=DEFAULT_ONNX_DIR, fp16=False, provider="auto",
                 models=("F", "M", "W", "G")):
        self.onnx_dir = onnx_dir
        self.fp16 = fp16
        self.providers = resolve_providers(provider)
        so = ort.SessionOptions()
        self.sessions = {}
        self.precision = {}
        for key in models:
            path = None
            if fp16:
                # Prefer the fp16 variant; fall back to fp32 for models that
                # have no fp16 export (W, G) so warp_decode still works.
                fp16_path = osp.join(onnx_dir, _FILES[key].replace(".onnx", "_fp16.onnx"))
                if osp.exists(fp16_path):
                    path, prec = fp16_path, "fp16"
            if path is None:
                fp32_path = osp.join(onnx_dir, _FILES[key])
                path, prec = fp32_path, "fp32"
            if not osp.exists(path):
                raise FileNotFoundError(
                    f"Missing ONNX model for '{key}': {path}. "
                    f"Run scripts/export_onnx.py{' --fp16' if fp16 else ''} first.")
            self.sessions[key] = ort.InferenceSession(
                path, sess_options=so, providers=self.providers)
            self.precision[key] = prec

    # -- low-level -------------------------------------------------------
    def _run(self, key, feeds):
        sess = self.sessions[key]
        feeds = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in feeds.items()}
        names = [o.name for o in sess.get_outputs()]
        outs = sess.run(None, feeds)
        return dict(zip(names, outs))

    # -- model-level API (mirrors src/wrapper.py) ------------------------
    def appearance(self, source_image: np.ndarray) -> np.ndarray:
        """F: (B,3,512,512) source image in [0,1] -> (B,32,16,64,64) feature."""
        return self._run("F", {"source_image": source_image})["feature_3d"]

    def motion(self, image: np.ndarray) -> dict:
        """M: (B,3,256,256) image in [0,1] -> dict of pose/expr/kp tensors."""
        return self._run("M", {"image": image})

    def warp(self, feature_3d: np.ndarray, kp_driving: np.ndarray,
             kp_source: np.ndarray) -> dict:
        """W: warp the source feature volume by the driving/source keypoints."""
        return self._run("W", {
            "feature_3d": feature_3d,
            "kp_driving": kp_driving,
            "kp_source": kp_source,
        })

    def generate(self, feature: np.ndarray) -> np.ndarray:
        """G: (B,256,64,64) warped feature -> (B,3,512,512) RGB in [0,1]."""
        return self._run("G", {"feature": feature})["out"]

    def warp_decode(self, feature_3d: np.ndarray, kp_source: np.ndarray,
                    kp_driving: np.ndarray) -> np.ndarray:
        """W + G: D(W(f_s; x_s, x_d)). Returns (B,3,512,512) RGB in [0,1]."""
        warped = self.warp(feature_3d, kp_driving, kp_source)["out"]
        return self.generate(warped)

    @staticmethod
    def parse_output(out: np.ndarray) -> np.ndarray:
        """(B,3,H,W) float [0,1] -> (B,H,W,3) uint8 RGB."""
        out = np.transpose(out, (0, 2, 3, 1))
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out


def _self_test(onnx_dir, fp16, provider):
    """Run each available model on the same deterministic dummy inputs."""
    print(f"Providers: {resolve_providers(provider)}  fp16={fp16}\n")
    specs = C.all_specs()
    # A model is usable if its fp32 file exists (fp16 mode falls back to fp32).
    present = [k for k in ("F", "M", "W", "G")
               if osp.exists(osp.join(onnx_dir, _FILES[k]))]
    if not present:
        raise SystemExit(f"No ONNX models found in {onnx_dir}.")
    runner = PerformRecastONNX(onnx_dir, fp16=fp16, provider=provider, models=present)

    for key in present:
        spec = specs[key]
        inputs = spec.make_inputs("cpu")
        feeds = {n: t.detach().cpu().numpy() for n, t in zip(spec.input_names, inputs)}
        out = runner._run(key, feeds)
        shapes = {n: tuple(v.shape) for n, v in out.items()}
        print(f"[{key}] {spec.name} [{runner.precision[key]}]: outputs {shapes}")

    # End-to-end W->G chain if both are present.
    if "W" in present and "G" in present:
        f = C.all_specs()["W"].make_inputs("cpu")
        feeds = {n: t.detach().cpu().numpy()
                 for n, t in zip(C.all_specs()["W"].input_names, f)}
        img = runner.warp_decode(feeds["feature_3d"], feeds["kp_source"],
                                 feeds["kp_driving"])
        print(f"\n[W->G] warp_decode output: {img.shape} "
              f"range=[{img.min():.3f}, {img.max():.3f}]")
    print("\nSelf-test complete.")


def main():
    ap = argparse.ArgumentParser(description="ONNX inference for PerformRecast models.")
    ap.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR)
    ap.add_argument("--fp16", action="store_true", help="Use the *_fp16.onnx variants.")
    ap.add_argument("--provider", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--self-test", action="store_true",
                    help="Run each model once on dummy input and print shapes.")
    args = ap.parse_args()

    if args.self_test:
        _self_test(args.onnx_dir, args.fp16, args.provider)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
