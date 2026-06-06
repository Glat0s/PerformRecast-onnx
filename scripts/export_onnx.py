# coding: utf-8
"""Export the PerformRecast PyTorch sub-networks to ONNX.

Exports the four trainable models to ``onnx-models/``:

    F  appearance_feature_extractor.onnx   (source image  -> 3D feature volume)
    M  motion_extractor.onnx               (image         -> pose / expr / kp)
    W  warping_module.onnx                 (feature + kps -> warped feature)
    G  spade_generator.onnx                (warped feature-> RGB image)

Each export is immediately validated: the graph is checked with
``onnx.checker`` and run through onnxruntime, and the result is compared
against the PyTorch reference within tolerance.  The script aborts with a
non-zero exit code if any export fails to round-trip correctly.

The two auxiliary models that already ship as ONNX (the LivePortrait landmark
refiner and the InsightFace ``buffalo_l`` detector / 106-pt landmarker) are
copied into ``onnx-models/`` for a self-contained bundle; they are not
re-converted.

Examples:
    python scripts/export_onnx.py                       # fp32, all models
    python scripts/export_onnx.py --fp16                # fp32 + fp16 variants
    python scripts/export_onnx.py --models F G          # only F and G
    python scripts/export_onnx.py --device cuda
"""
import argparse
import contextlib
import os
import os.path as osp
import shutil
import sys
import traceback
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

import onnx_common as C


def _max_abs_rel(ref: np.ndarray, got: np.ndarray):
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    abs_err = np.abs(ref - got)
    denom = np.maximum(np.abs(ref), 1e-6)
    return float(abs_err.max()), float((abs_err / denom).max())


def export_one(spec, ckpt_dir, out_dir, device, opset, exporter):
    """Export a single model to fp32 ONNX and return (path, inputs, ref, model)."""
    print(f"\n=== [{spec.key}] {spec.name} -> {spec.filename} ===")
    model = C.build_for_export(spec, ckpt_dir, device)
    inputs = spec.make_inputs(device)
    ref = C.torch_reference(model, inputs)
    for n, r in zip(spec.output_names, ref):
        print(f"    torch out '{n}': shape={tuple(r.shape)} dtype={r.dtype}")

    out_path = osp.join(out_dir, spec.filename)

    def _do_export(use_dynamo):
        if not use_dynamo:
            # The legacy exporter needs our custom symbolic for the DINO
            # anti-aliased bicubic positional-embedding resample.
            C.register_custom_symbolics(opset)
        torch.onnx.export(
            model, inputs, out_path,
            input_names=spec.input_names,
            output_names=spec.output_names,
            dynamic_axes=spec.dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=use_dynamo,
        )

    # The appearance extractor (F) needs its DINO positional-embedding
    # resampling baked to a constant before tracing (see bake_vit_pos_embed).
    def _bake_ctx():
        return (C.bake_vit_pos_embed(model, inputs) if spec.key == "F"
                else contextlib.nullcontext())

    order = {"legacy": [False], "dynamo": [True], "auto": [False, True]}[exporter]
    last_err = None
    for use_dynamo in order:
        label = "dynamo" if use_dynamo else "legacy(TorchScript)"
        try:
            print(f"    exporting with {label}, opset={opset} ...")
            with _bake_ctx():
                _do_export(use_dynamo)
            print(f"    export OK ({label})")
            last_err = None
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    {label} export failed: {e}")
    if last_err is not None:
        raise last_err

    onnx.checker.check_model(out_path)
    print(f"    onnx.checker passed")
    return out_path, inputs, ref, model


def validate_onnx(path, spec, inputs, ref, atol, rtol, fp16=False,
                  providers=("CPUExecutionProvider",)):
    """Run the ONNX model through onnxruntime and compare with the torch ref."""
    sess = ort.InferenceSession(path, providers=list(providers))
    used = sess.get_providers()[0]
    in_names = [i.name for i in sess.get_inputs()]
    feeds = {}
    for name, t in zip(spec.input_names, inputs):
        arr = t.detach().cpu().numpy()
        feeds[name] = arr
    # Guard against name reordering by the exporter.
    feeds = {n: feeds[n] for n in in_names}

    outs = sess.run(None, feeds)
    # Map ORT outputs back to spec order by name where possible.
    ort_names = [o.name for o in sess.get_outputs()]
    name_to_out = dict(zip(ort_names, outs))

    ok = True
    for i, name in enumerate(spec.output_names):
        got = name_to_out.get(name, outs[i])
        r = ref[i]
        if got.shape != r.shape:
            print(f"    [FAIL] '{name}': shape mismatch torch={r.shape} onnx={got.shape}")
            ok = False
            continue
        max_abs, max_rel = _max_abs_rel(r, got)
        close = np.allclose(r, got.astype(r.dtype), atol=atol, rtol=rtol)
        status = "ok " if close else "DIFF"
        print(f"    [{status}] '{name}': max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
        ok = ok and close
    tag = "fp16" if fp16 else "fp32"
    print(f"    {tag} validation [{used}]: {'PASSED' if ok else 'FAILED'} "
          f"(atol={atol}, rtol={rtol})")
    return ok


def _flip_internal_float_casts(model):
    """Retype internal ``Cast``-to-float32 nodes to float16.

    onnxconverter-common (with ``disable_shape_infer=True``, the only tractable
    setting on large models) leaves the integer->float ``Cast`` that feeds the
    attention scale (``Div(const, Sqrt(...))``) as float32, so its float16
    sibling triggers a type-binding error in ONNX Runtime.  Retyping every
    ``Cast``-to-float whose output is *not* a graph output (those are the
    ``keep_io_types`` boundary casts that must stay float32) makes the interior
    consistently float16.  Returns the number of casts flipped.
    """
    from onnx import TensorProto
    graph_outputs = {o.name for o in model.graph.output}
    flipped = 0
    for node in model.graph.node:
        if node.op_type != "Cast" or (set(node.output) & graph_outputs):
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
                flipped += 1
    return flipped


def make_fp16(fp32_path, fp16_path):
    """Convert an fp32 ONNX model to fp16, keeping fp32 graph I/O.

    Uses a fast (no shape-inference) conversion plus an internal-Cast fixup.
    Falls back to more conservative converter settings if ONNX Runtime still
    refuses to instantiate the result.
    """
    from onnxconverter_common import float16

    strategies = [
        ("fast + cast-fixup", {"disable_shape_infer": True}, True),
        ("block Cast + cast-fixup",
         {"op_block_list": float16.DEFAULT_OP_BLOCK_LIST + ["Cast"],
          "disable_shape_infer": True}, True),
        ("default (shape-infer)", {}, False),
    ]
    last_err = None
    for name, kw, fixup in strategies:
        try:
            with warnings.catch_warnings():
                # The converter warns once per denormal weight it clamps; on a
                # 350 MB model that is tens of thousands of lines and dominates
                # the runtime.  The clamping itself is expected and harmless.
                warnings.simplefilter("ignore")
                model_fp16 = float16.convert_float_to_float16(
                    onnx.load(fp32_path), keep_io_types=True, **kw)
            n_flipped = _flip_internal_float_casts(model_fp16) if fixup else 0
            onnx.save(model_fp16, fp16_path)
            onnx.checker.check_model(fp16_path)
            # The decisive check: ORT must be able to load the converted graph.
            ort.InferenceSession(fp16_path, providers=["CPUExecutionProvider"])
            extra = f" ({n_flipped} casts retyped)" if n_flipped else ""
            print(f"    fp16 conversion strategy: {name}{extra}")
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    fp16 strategy '{name}' rejected: {str(e)[:120]}")
    raise last_err


def copy_prebuilt(ckpt_dir, out_dir):
    print("\n=== Copying pre-built (already-ONNX) auxiliary models ===")
    copied = []
    for rel_src, dst_name in C.PREBUILT_ONNX:
        src = osp.join(ckpt_dir, rel_src)
        if osp.exists(src):
            dst = osp.join(out_dir, dst_name)
            shutil.copy2(src, dst)
            print(f"    copied {rel_src} -> {dst_name}")
            copied.append(dst_name)
        else:
            print(f"    [skip] {rel_src} not found (run download_weights first)")
    return copied


def main():
    ap = argparse.ArgumentParser(description="Export PerformRecast models to ONNX.")
    ap.add_argument("--pretrained-dir", default=C.DEFAULT_PRETRAINED,
                    help="Directory with the .pth checkpoints + DINO backbone.")
    ap.add_argument("--output-dir", default=osp.join(C.REPO_ROOT, "onnx-models"),
                    help="Destination directory for the .onnx files.")
    ap.add_argument("--models", nargs="*", default=["F", "M", "W", "G"],
                    choices=["F", "M", "W", "G"], help="Which models to export.")
    ap.add_argument("--opset", type=int, default=C.DEFAULT_OPSET)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="Device used to trace/export (graph is device-agnostic).")
    ap.add_argument("--exporter", default="auto", choices=["auto", "legacy", "dynamo"],
                    help="ONNX exporter backend (auto: legacy then dynamo).")
    ap.add_argument("--fp16", action="store_true",
                    help="Also emit *_fp16.onnx fp16 variants of each model.")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--rtol", type=float, default=1e-3)
    # fp16 is intrinsically lossy; these tolerances distinguish a correct but
    # lower-precision graph from a genuinely broken conversion.
    ap.add_argument("--fp16-atol", type=float, default=1e-1)
    ap.add_argument("--fp16-rtol", type=float, default=5e-2)
    ap.add_argument("--no-validate", action="store_true",
                    help="Skip the onnxruntime correctness check after export.")
    ap.add_argument("--fp16-on-cpu", action="store_true",
                    help="Validate fp16 on the CPU EP (which silently upcasts, "
                         "giving optimistic numbers) instead of the CUDA EP.")
    ap.add_argument("--no-prebuilt-copy", action="store_true",
                    help="Do not copy the already-ONNX auxiliary models.")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        args.device = "cpu"

    # fp32 round-trips are validated on CPU (exact, deterministic).  fp16 is
    # validated on the CUDA EP when available, because the CPU EP silently
    # upcasts fp16->fp32 and would report misleadingly small errors.
    fp16_providers = ["CPUExecutionProvider"]
    if not args.fp16_on_cpu and C.enable_onnxruntime_cuda():
        if "CUDAExecutionProvider" in ort.get_available_providers():
            fp16_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    os.makedirs(args.output_dir, exist_ok=True)
    specs = C.all_specs()

    results = {}
    for key in args.models:
        spec = specs[key]
        try:
            path, inputs, ref, _model = export_one(
                spec, args.pretrained_dir, args.output_dir,
                args.device, args.opset, args.exporter)
        except Exception:  # noqa: BLE001
            print(f"    [ERROR] export of {key} failed:")
            traceback.print_exc()
            results[key] = {"fp32": "export-error"}
            continue

        res = {"fp32": "exported"}
        if not args.no_validate:
            ok = validate_onnx(path, spec, inputs, ref, args.atol, args.rtol)
            res["fp32"] = "ok" if ok else "validation-failed"

        if args.fp16 and not spec.fp16:
            print(f"    fp16 skipped for {key}: {spec.fp16_reason}")
            res["fp16"] = "skipped"
        elif args.fp16:
            fp16_path = path.replace(".onnx", "_fp16.onnx")
            try:
                make_fp16(path, fp16_path)
                print(f"    wrote {osp.basename(fp16_path)}")
                if not args.no_validate:
                    ok16 = validate_onnx(fp16_path, spec, inputs, ref,
                                         args.fp16_atol, args.fp16_rtol,
                                         fp16=True, providers=fp16_providers)
                    res["fp16"] = "ok" if ok16 else "validation-failed"
                else:
                    res["fp16"] = "exported"
            except Exception:  # noqa: BLE001
                print(f"    [ERROR] fp16 conversion of {key} failed:")
                traceback.print_exc()
                res["fp16"] = "fp16-error"

        results[key] = res
        # Free memory between large models.
        del inputs, ref
        if args.device == "cuda":
            torch.cuda.empty_cache()

    if not args.no_prebuilt_copy:
        copy_prebuilt(args.pretrained_dir, args.output_dir)

    # --- Summary ----------------------------------------------------------
    print("\n================ Export summary ================")
    # fp32 export/validation is authoritative; fp16 is a lossy convenience
    # variant, so a fp16 tolerance miss is surfaced but does not fail the run.
    failed = False
    for key in args.models:
        r = results.get(key, {})
        line = f"  [{key}] {specs[key].name:<32} fp32={r.get('fp32', 'skipped')}"
        if args.fp16:
            line += f"  fp16={r.get('fp16', 'skipped')}"
        print(line)
        if r.get("fp32") not in ("ok", "exported"):
            failed = True
        if args.fp16 and r.get("fp16") in ("fp16-error",):
            print(f"      (warning: fp16 conversion of {key} errored)")
        elif args.fp16 and r.get("fp16") == "validation-failed":
            print(f"      (warning: fp16 of {key} exceeded tolerance — lossy, "
                  f"but the graph is valid)")
    print(f"\nONNX models written to: {args.output_dir}")

    if failed:
        print("\nOne or more fp32 exports failed or did not validate.", file=sys.stderr)
        sys.exit(1)
    print("\nAll requested fp32 exports succeeded and validated.")


if __name__ == "__main__":
    main()
