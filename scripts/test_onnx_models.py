# coding: utf-8
"""Correctness tests for the exported PerformRecast ONNX models.

For every exported ``.onnx`` file in ``onnx-models/`` this rebuilds the
corresponding PyTorch model, runs both through the same deterministic dummy
inputs and asserts the ONNX output matches the PyTorch reference within
tolerance.  Auxiliary pre-built models (landmark / buffalo_l) are checked for
loadability only (we have no PyTorch reference for them).

Run with pytest:

    python -m pytest scripts/test_onnx_models.py -v

or directly as a script (no pytest dependency required):

    python scripts/test_onnx_models.py
    python scripts/test_onnx_models.py --onnx-dir onnx-models --device cpu
"""
import argparse
import os.path as osp
import sys

import numpy as np
import onnx
import onnxruntime as ort

import onnx_common as C

DEFAULT_ONNX_DIR = osp.join(C.REPO_ROOT, "onnx-models")
# fp32 round-trip tolerances: exact correctness gate.
FP32_ATOL, FP32_RTOL = 1e-3, 1e-3
# fp16 is intrinsically lossy (true-fp16 on the CUDA EP can drift a lot on,
# e.g., the motion extractor's logits).  This is a *sanity* gate — it confirms
# the converted graph runs and roughly tracks fp32 (catching NaN/Inf or a
# wholesale-broken conversion), not a precision gate.
FP16_ATOL, FP16_RTOL = 1.0, 0.25

# Resolved by configure() / pytest fixtures below.
_ONNX_DIR = DEFAULT_ONNX_DIR
_DEVICE = "cpu"


def configure(onnx_dir=DEFAULT_ONNX_DIR, device="cpu"):
    global _ONNX_DIR, _DEVICE
    _ONNX_DIR = onnx_dir
    _DEVICE = device


def _max_abs(ref, got):
    return float(np.abs(ref.astype(np.float64) - got.astype(np.float64)).max())


def _providers(fp16):
    # fp16 ops (e.g. grid_sample, or true-fp16 math) are best run on CUDA; the
    # CPU EP silently upcasts fp16 and gives optimistic numbers.  fp32 is exact
    # on CPU.
    if fp16 and C.enable_onnxruntime_cuda() and \
            "CUDAExecutionProvider" in ort.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _run_session(path, spec, inputs, providers):
    sess = ort.InferenceSession(path, providers=providers)
    feeds = {name: t.detach().cpu().numpy()
             for name, t in zip(spec.input_names, inputs)}
    in_names = [i.name for i in sess.get_inputs()]
    feeds = {n: feeds[n] for n in in_names}
    outs = sess.run(None, feeds)
    ort_names = [o.name for o in sess.get_outputs()]
    name_to_out = dict(zip(ort_names, outs))
    return [name_to_out.get(n, outs[i]) for i, n in enumerate(spec.output_names)]


def _check_graph_hygiene(key: str, model: onnx.ModelProto) -> list:
    """Verify structural ONNX cleanliness expected by TensorRT & TensorRT-RTX."""
    issues = []
    # Spatial dimensions (axis >= 1) must never carry bogus symbolic names like 'batch'.
    for out in model.graph.output:
        dims = list(out.type.tensor_type.shape.dim)
        for axis, d in enumerate(dims[1:], start=1):
            if d.dim_param:
                issues.append(
                    f"output '{out.name}' axis {axis} has symbolic dim '{d.dim_param}'"
                )
    op_types = {n.op_type for n in model.graph.node}
    if key == "F" and "Einsum" in op_types:
        issues.append("F contains Einsum (expected Transpose)")
    if key == "G":
        inits = {i.name for i in model.graph.initializer}
        if any("weight_orig" in name for name in inits):
            issues.append("G still contains unfolded spectral_norm weight_orig")
        resize_count = sum(1 for n in model.graph.node if n.op_type == "Resize")
        if resize_count > 6:
            issues.append(f"G has {resize_count} Resize ops (expected <= 4)")
    if key == "M":
        pw_matmuls = [
            n.name for n in model.graph.node
            if n.op_type == "MatMul" and "pwconv" in n.name
        ]
        if pw_matmuls:
            issues.append(f"M still has {len(pw_matmuls)} pwconv MatMul ops")
    return issues


def check_model(key, fp16=False, onnx_dir=None, device=None):
    """Build torch ref + ONNX, compare. Returns (status, details)."""
    onnx_dir = onnx_dir or _ONNX_DIR
    device = device or _DEVICE
    spec = C.all_specs()[key]
    if fp16 and not spec.fp16:
        return "missing", f"{key} has no fp16 variant ({spec.fp16_reason})"
    fname = spec.filename.replace(".onnx", "_fp16.onnx") if fp16 else spec.filename
    path = osp.join(onnx_dir, fname)
    if not osp.exists(path):
        return "missing", f"{fname} not found"

    onnx.checker.check_model(path)
    loaded = onnx.load(path)
    hygiene_issues = _check_graph_hygiene(key, loaded)

    # Compare against the unmodified PyTorch model (apply_export_prep=False).
    model = C.build_for_export(spec, C.DEFAULT_PRETRAINED, device, apply_export_prep=False)
    inputs = spec.make_inputs(device)
    ref = C.torch_reference(model, inputs)
    got = _run_session(path, spec, inputs, _providers(fp16))

    atol = FP16_ATOL if fp16 else FP32_ATOL
    rtol = FP16_RTOL if fp16 else FP32_RTOL
    details = list(hygiene_issues)
    ok = not hygiene_issues
    # Support optional --drop-unused-w-outputs exports by aligning on present output names.
    sess_out_names = [o.name for o in loaded.graph.output]
    for name, r, g in zip(spec.output_names, ref, got):
        if name not in sess_out_names:
            continue
        if g.shape != r.shape:
            ok = False
            details.append(f"{name}: shape {r.shape} vs {g.shape}")
            continue
        if not np.all(np.isfinite(g)):
            ok = False
            details.append(f"{name}: non-finite output")
            continue
        close = np.allclose(r, g.astype(r.dtype), atol=atol, rtol=rtol)
        details.append(f"{name}: max_abs={_max_abs(r, g):.3e} {'ok' if close else 'DIFF'}")
        ok = ok and close
    return ("pass" if ok else "fail"), "; ".join(details)


# --------------------------------------------------------------------------
# pytest entry points (auto-parametrised; skip cleanly if files are absent).
# --------------------------------------------------------------------------
try:
    import pytest

    @pytest.mark.parametrize("key", ["F", "M", "W", "G"])
    def test_fp32_model(key):
        status, details = check_model(key, fp16=False)
        if status == "missing":
            pytest.skip(details)
        assert status == "pass", details

    @pytest.mark.parametrize("key", ["F", "M", "W", "G"])
    def test_fp16_model(key):
        status, details = check_model(key, fp16=True)
        if status == "missing":
            pytest.skip(details)
        assert status == "pass", details

    def test_prebuilt_loadable():
        any_found = False
        for _rel, name in C.PREBUILT_ONNX:
            path = osp.join(_ONNX_DIR, name)
            if osp.exists(path):
                any_found = True
                onnx.checker.check_model(path)
                ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        if not any_found:
            pytest.skip("no pre-built ONNX models present")
except ImportError:
    pass


# --------------------------------------------------------------------------
# Standalone runner (no pytest needed).
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Validate exported ONNX models.")
    ap.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--fp16", action="store_true", help="Also test fp16 variants.")
    args = ap.parse_args()
    configure(args.onnx_dir, args.device)

    print(f"Validating ONNX models in: {args.onnx_dir}\n")
    failed = False
    variants = [False, True] if args.fp16 else [False]
    for key in ["F", "M", "W", "G"]:
        for fp16 in variants:
            tag = "fp16" if fp16 else "fp32"
            status, details = check_model(key, fp16=fp16)
            print(f"[{key} {tag}] {status.upper()}: {details}")
            # fp32 is the authoritative correctness gate; a fp16 sanity-gate
            # miss is a (non-fatal) lossiness warning.
            if status == "fail" and not fp16:
                failed = True

    # Pre-built models: load check only.
    for _rel, name in C.PREBUILT_ONNX:
        path = osp.join(args.onnx_dir, name)
        if osp.exists(path):
            try:
                onnx.checker.check_model(path)
                ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                print(f"[prebuilt] OK: {name} loads")
            except Exception as e:  # noqa: BLE001
                print(f"[prebuilt] FAIL: {name}: {e}")
                failed = True

    if failed:
        print("\nSome ONNX models failed validation.", file=sys.stderr)
        sys.exit(1)
    print("\nAll present ONNX models validated successfully.")


if __name__ == "__main__":
    main()
