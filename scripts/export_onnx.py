# coding: utf-8
"""Export the PerformRecast PyTorch sub-networks to ONNX.

Exports the four trainable models to ``onnx-models/``:

    F  appearance_feature_extractor.onnx   (source image  -> 3D feature volume)
    M  motion_extractor.onnx               (image         -> pose / expr / kp)
    W  warping_module.onnx                 (feature + kps -> warped feature)
    G  spade_generator.onnx                (warped feature-> RGB image)

Models are exported with **static batch=1** shapes by default so TensorRT,
TensorRT-RTX, and CUDA Graphs can compile every subgraph with fully known
shapes (fixing G's dynamic-dim height bug and avoiding W's 5D GridSample
shape-inference issues). Pass ``--dynamic-batch`` to export legacy dynamic
batch axes instead.

Each export is post-processed (constant folding, dead-initializer pruning,
ONNX shape inference) and immediately validated: the graph is checked with
``onnx.checker`` and run through onnxruntime, and the result is compared
against the unmodified PyTorch reference within tolerance.

Examples:
    python scripts/export_onnx.py                       # static fp32, all models
    python scripts/export_onnx.py --fp16                # fp32 + mixed-precision fp16
    python scripts/export_onnx.py --models F G          # only F and G
    python scripts/export_onnx.py --dynamic-batch       # legacy dynamic batch axis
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
from collections import defaultdict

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


def _drop_unused_nodes_and_initializers(graph: onnx.GraphProto) -> None:
    """Prune unreachable nodes and unreferenced initializers."""
    while True:
        used = {name for node in graph.node for name in node.input if name}
        used |= {output.name for output in graph.output}
        unused = [n for n in graph.node if not used.intersection(n.output)]
        if not unused:
            break
        for node in unused:
            graph.node.remove(node)

    used_names = {name for node in graph.node for name in node.input if name}
    used_names |= {output.name for output in graph.output}
    kept_inits = [i for i in graph.initializer if i.name in used_names]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)


def _fold_graph_constants(model: onnx.ModelProto) -> onnx.ModelProto:
    """Evaluate and fold pure-constant nodes (e.g. Shape/SDPA scale/cls_token).

    Uses ``onnx.reference.ReferenceEvaluator`` on CPU so folding is deterministic
    and never mutates graph structure or reorders runtime ops.
    """
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    graph = model.graph
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    graph_outputs = {o.name for o in graph.output}
    # Never fold giant tensors (>4 MB) that were produced by e.g. Expand/Tile
    # unless they are genuine constant weights/small grids.
    max_fold_bytes = 4 * 1024 * 1024

    kept_nodes = []
    for node in graph.node:
        if node.op_type == "Constant":
            kept_nodes.append(node)
            continue
        if graph_outputs.intersection(node.output):
            kept_nodes.append(node)
            continue
        non_empty_inputs = [name for name in node.input if name]
        if not non_empty_inputs or any(name not in constants for name in non_empty_inputs):
            kept_nodes.append(node)
            continue
        try:
            alone = helper.make_graph(
                [node],
                "const_fold",
                [helper.make_empty_tensor_value_info(name) for name in non_empty_inputs],
                [helper.make_empty_tensor_value_info(name) for name in node.output],
            )
            sub_model = helper.make_model(alone, opset_imports=model.opset_import)
            values = ReferenceEvaluator(sub_model).run(
                None, {name: constants[name] for name in non_empty_inputs}
            )
            if any(np.asarray(v).nbytes > max_fold_bytes for v in values):
                kept_nodes.append(node)
                continue
            for out_name, val in zip(node.output, values):
                arr = np.asarray(val)
                constants[out_name] = arr
                graph.initializer.append(numpy_helper.from_array(arr, out_name))
        except Exception:  # noqa: BLE001
            kept_nodes.append(node)

    del graph.node[:]
    graph.node.extend(kept_nodes)
    _drop_unused_nodes_and_initializers(graph)
    return model


def _postprocess_onnx(path: str) -> onnx.ModelProto:
    """Fold constants, prune dead tensors, infer concrete shapes, and save."""
    model = onnx.load(path)
    # Remove any initializers erroneously listed as graph inputs.
    init_names = {i.name for i in model.graph.initializer}
    for inp in list(model.graph.input):
        if inp.name in init_names:
            model.graph.input.remove(inp)
    model = _fold_graph_constants(model)
    del model.graph.value_info[:]
    try:
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=False)
    except Exception as exc:  # noqa: BLE001
        print(f"    [warn] shape inference skipped ({exc})")
    onnx.save(model, path)
    onnx.checker.check_model(path)
    return model


def export_one(spec, ckpt_dir, out_dir, device, opset, exporter):
    """Export a single model to fp32 ONNX and return (path, inputs, ref, model)."""
    print(f"\n=== [{spec.key}] {spec.name} -> {spec.filename} ===")
    # Compute ground-truth PyTorch reference on the unmodified network BEFORE
    # export-time graph transforms so validation proves exact mathematical equivalence.
    ref_model = C.build_for_export(spec, ckpt_dir, device, apply_export_prep=False)
    inputs = spec.make_inputs(device)
    ref = C.torch_reference(ref_model, inputs)
    for n, r in zip(spec.output_names, ref):
        print(f"    torch out '{n}': shape={tuple(r.shape)} dtype={r.dtype}")
    del ref_model

    model = C.build_for_export(spec, ckpt_dir, device, apply_export_prep=True)
    out_path = osp.join(out_dir, spec.filename)

    def _do_export(use_dynamo):
        if not use_dynamo:
            C.register_custom_symbolics(opset)
        export_kwargs = dict(
            input_names=spec.input_names,
            output_names=spec.output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=use_dynamo,
        )
        if spec.dynamic_axes is not None:
            export_kwargs["dynamic_axes"] = spec.dynamic_axes
        torch.onnx.export(model, inputs, out_path, **export_kwargs)

    def _bake_ctx():
        return (C.bake_vit_pos_embed(model, inputs) if spec.key == "F"
                else contextlib.nullcontext())

    order = {"legacy": [False], "dynamo": [True], "auto": [False, True]}[exporter]
    last_err = None
    for use_dynamo in order:
        label = "dynamo" if use_dynamo else "legacy(TorchScript)"
        try:
            print(f"    exporting with {label}, opset={opset}, "
                  f"batch={'dynamic' if spec.dynamic_axes else 'static(1)'} ...")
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

    exported = _postprocess_onnx(out_path)
    out_shapes = {
        o.name: [d.dim_value if d.dim_value else d.dim_param
                 for d in o.type.tensor_type.shape.dim]
        for o in exported.graph.output
    }
    size_mb = osp.getsize(out_path) / (1024 * 1024)
    print(f"    post-processed OK ({size_mb:.1f} MB, {len(exported.graph.node)} nodes, "
          f"outputs={out_shapes})")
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
    feeds = {n: feeds[n] for n in in_names}

    outs = sess.run(None, feeds)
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
        if not np.all(np.isfinite(got)):
            print(f"    [FAIL] '{name}': non-finite output (NaN/Inf)")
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


def _sort_nodes(graph: onnx.GraphProto) -> None:
    """Topologically sort nodes so every producer precedes its consumers."""
    waiting = list(graph.node)
    known = {i.name for i in graph.initializer} | {i.name for i in graph.input} | {""}
    ordered = []
    while waiting:
        ready = [n for n in waiting if known.issuperset(n.input)]
        if not ready:
            raise RuntimeError("ONNX graph contains a cycle or missing tensor.")
        ordered.extend(ready)
        known.update(out for n in ready for out in n.output)
        done = {id(n) for n in ready}
        waiting = [n for n in waiting if id(n) not in done]
    del graph.node[:]
    graph.node.extend(ordered)


def _remove_fp16_round_trips(graph: onnx.GraphProto) -> None:
    """Eliminate redundant FP32 -> FP16 -> FP32 Cast pairs between FP32-blocked ops."""
    from onnx import TensorProto

    producers = {out: node for node in graph.node for out in node.output}

    def _casts_to(node, target_type: int) -> bool:
        return (
            node is not None
            and node.op_type == "Cast"
            and any(a.name == "to" and a.i == target_type for a in node.attribute)
        )

    graph_inputs = {i.name for i in graph.input}
    direct = {}
    for node in graph.node:
        if _casts_to(node, TensorProto.FLOAT):
            prev = producers.get(node.input[0])
            if _casts_to(prev, TensorProto.FLOAT16) and prev.input[0] not in graph_inputs:
                direct[node.output[0]] = prev.input[0]
    if not direct:
        return
    for node in graph.node:
        for idx, name in enumerate(node.input):
            if name in direct:
                node.input[idx] = direct[name]
    _drop_unused_nodes_and_initializers(graph)


def _flip_internal_float_casts(model: onnx.ModelProto, blocked_ops: set) -> int:
    """Retype unblocked internal ``Cast``-to-float32 nodes to float16.

    Only flips ``Cast(to=FLOAT)`` nodes whose consumers are NOT in ``blocked_ops``
    and not graph outputs, so FP32-protected ops (``GridSample``, ``Resize``,
    ``InstanceNormalization``, etc.) keep their FP32 inputs intact.
    """
    from onnx import TensorProto

    graph = model.graph
    graph_outputs = {o.name for o in graph.output}
    users = defaultdict(list)
    for node in graph.node:
        for inp in node.input:
            if inp:
                users[inp].append(node)

    flipped = 0
    for node in graph.node:
        if node.op_type != "Cast" or (set(node.output) & graph_outputs):
            continue
        consumers = [u for out in node.output for u in users[out]]
        if any(c.op_type in blocked_ops for c in consumers):
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
                flipped += 1
    return flipped


def make_fp16(fp32_path: str, fp16_path: str, op_block_list=None):
    """Convert an fp32 ONNX model to mixed-precision fp16, keeping fp32 graph I/O.

    Uses ``op_block_list`` (e.g. ``GridSample``, ``InstanceNormalization``,
    ``Resize``, ``ReduceL2``, ``Softmax``) so sensitive/FP32-only ops remain in
    FP32 while heavy convolutions and GEMMs execute in FP16 across ORT CUDA,
    classic TensorRT, and TensorRT-RTX.
    """
    try:
        from onnxruntime.transformers.float16 import (
            DEFAULT_OP_BLOCK_LIST,
            convert_float_to_float16,
        )
    except ImportError:
        from onnxconverter_common.float16 import (
            DEFAULT_OP_BLOCK_LIST,
            convert_float_to_float16,
        )

    extra_block = list(op_block_list or [])
    merged_block = sorted(set(DEFAULT_OP_BLOCK_LIST) | set(extra_block))
    blocked_set = set(merged_block)

    strategies = [
        ("shape-inferred mixed-fp16",
         {"op_block_list": merged_block, "disable_shape_infer": False}, False),
        ("fast mixed-fp16 + cast-fixup",
         {"op_block_list": merged_block, "disable_shape_infer": True}, True),
        ("fast mixed-fp16 (block Cast)",
         {"op_block_list": sorted(blocked_set | {"Cast"}), "disable_shape_infer": True},
         False),
    ]
    last_err = None
    for name, kw, fixup in strategies:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_fp16 = convert_float_to_float16(
                    onnx.load(fp32_path), keep_io_types=True, **kw
                )
            n_flipped = _flip_internal_float_casts(model_fp16, blocked_set) if fixup else 0
            _remove_fp16_round_trips(model_fp16.graph)
            _sort_nodes(model_fp16.graph)
            onnx.save(model_fp16, fp16_path)
            onnx.checker.check_model(fp16_path)
            # Decisive check: ORT must instantiate the converted graph cleanly.
            so = ort.SessionOptions()
            so.log_severity_level = 3
            ort.InferenceSession(fp16_path, sess_options=so, providers=["CPUExecutionProvider"])
            extra = f" ({n_flipped} casts retyped)" if n_flipped else ""
            size_mb = osp.getsize(fp16_path) / (1024 * 1024)
            print(f"    fp16 conversion strategy: {name}{extra} ({size_mb:.1f} MB)")
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    fp16 strategy '{name}' rejected: {str(e)[:160]}")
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
    ap.add_argument("--dynamic-batch", action="store_true",
                    help="Export dynamic batch axis instead of static batch=1 "
                         "(static batch=1 is recommended for TensorRT / TensorRT-RTX).")
    ap.add_argument("--drop-unused-w-outputs", action="store_true",
                    help="Export W with only the 'out' tensor (omits 'occlusion_map' "
                         "and 'deformation' outputs).")
    ap.add_argument("--fp16", action="store_true",
                    help="Also emit *_fp16.onnx mixed-precision fp16 variants.")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--fp16-atol", type=float, default=1e-1)
    ap.add_argument("--fp16-rtol", type=float, default=5e-2)
    ap.add_argument("--no-validate", action="store_true",
                    help="Skip the onnxruntime correctness check after export.")
    ap.add_argument("--fp16-on-cpu", action="store_true",
                    help="Validate fp16 on the CPU EP instead of the CUDA EP.")
    ap.add_argument("--no-prebuilt-copy", action="store_true",
                    help="Do not copy the already-ONNX auxiliary models.")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        args.device = "cpu"

    fp16_providers = ["CPUExecutionProvider"]
    if not args.fp16_on_cpu and C.enable_onnxruntime_cuda():
        if "CUDAExecutionProvider" in ort.get_available_providers():
            fp16_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    os.makedirs(args.output_dir, exist_ok=True)
    specs = C.all_specs(
        dynamic_batch=args.dynamic_batch,
        drop_unused_w_outputs=args.drop_unused_w_outputs,
    )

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
                make_fp16(path, fp16_path, op_block_list=spec.fp16_op_block_list)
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
        del inputs, ref
        if args.device == "cuda":
            torch.cuda.empty_cache()

    if not args.no_prebuilt_copy:
        copy_prebuilt(args.pretrained_dir, args.output_dir)

    print("\n================ Export summary ================")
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
