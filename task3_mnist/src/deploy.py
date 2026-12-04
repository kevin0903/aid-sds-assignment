"""Deployment check: PyTorch -> ONNX -> ONNX Runtime FP32 -> INT8 (static, QDQ) quantisation.

Answers the practical question "can this model be shipped to a CPU / edge box, and what does
quantisation cost in accuracy?". Accuracy is measured on the full 10,000-image test set;
latency is the median of repeated runs on this machine's CPU (single image and batch of 256).

    python -m src.deploy --run imb_logit_adjusted
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .models import build_model
from .train import RESULTS


def _latency(fn, x, reps=200, warm=20):
    for _ in range(warm):
        fn(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def run(run_name="imb_logit_adjusted", seed=0, threads=4):
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    torch.set_num_threads(threads)
    out = RESULTS / "deploy"
    out.mkdir(parents=True, exist_ok=True)
    m = build_model("mini_inception")
    m.load_state_dict(torch.load(RESULTS / "runs" / run_name / f"seed{seed}" / "model.pt", map_location="cpu"))
    m.eval()

    train, _, test = D.get_splits("imbalanced")
    xt = D.to_float(test.x).numpy()
    yt = test.y.numpy()

    # ONNX's C++ file I/O on Windows cannot open paths with non-ASCII characters, so the export and
    # quantisation run in an ASCII temp folder; the two final models are copied to results/deploy.
    work = Path(tempfile.mkdtemp(prefix="onnx_"))
    try:
        fp32 = work / "mini_inception_fp32.onnx"
        torch.onnx.export(m, torch.zeros(1, 1, 28, 28), str(fp32), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
        pre = work / "mini_inception_fp32_pre.onnx"
        quant_pre_process(str(fp32), str(pre))

        class Reader(CalibrationDataReader):
            """Calibration on 512 *training* images (class-balanced so the rare digits are represented)."""

            def __init__(self):
                g = torch.Generator().manual_seed(0)
                idx = D.class_balanced_indices(train.y, 512, g)
                x = D.to_float(train.x[idx]).numpy()
                self.it = iter([{"image": x[i:i + 32]} for i in range(0, 512, 32)])

            def get_next(self):
                return next(self.it, None)

        int8 = work / "mini_inception_int8.onnx"
        quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        sessions = {"ONNX Runtime FP32": ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"]),
                    "ONNX Runtime INT8": ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])}

        def torch_fn(x):
            with torch.no_grad():
                return m(torch.from_numpy(x)).numpy()

        rows = []
        variants = [("PyTorch FP32", torch_fn, None)] + [(k, (lambda s: lambda x: s.run(None, {"image": x})[0])(s), k)
                                                           for k, s in sessions.items()]
        ref = None
        for name, fn, key in variants:
            logits = np.concatenate([fn(xt[i:i + 500]) for i in range(0, len(xt), 500)])
            pred = logits.argmax(1)
            if ref is None:
                ref = pred
            rec = [(pred[yt == k] == k).mean() for k in range(10)]
            size = os.path.getsize(fp32 if key == "ONNX Runtime FP32" else int8) / 1024 if key else \
                sum(p.numel() * 4 for p in m.parameters()) / 1024
            rows.append({
                "variant": name, "test_acc_%": float(100 * (pred == yt).mean()),
                "minority_recall_%": float(100 * np.mean([rec[k] for k in D.MINORITY])),
                "agree_with_pytorch_%": float(100 * (pred == ref).mean()),
                "size_KB": float(size),
                "latency_ms_batch1": _latency(fn, xt[:1]),
                "latency_ms_batch256": _latency(fn, xt[:256], reps=30, warm=5),
            })
        shutil.copy(fp32, out / fp32.name)
        shutil.copy(int8, out / int8.name)
        (out / "deploy_results.json").write_text(json.dumps(rows, indent=1))
        for r in rows:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        return rows
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="imb_logit_adjusted")
    a = ap.parse_args()
    run(a.run)
