"""Capture official RVC DirectML (torch_directml + onnxruntime DML) intermediate tensors
for the A/B against the C++ ONNX Runtime DirectML prototype.

Runs inside the reference RVC environment (see rvc_cpp/tools/refenv) with two extra
directory overlays on PYTHONPATH:

  * out/pyenv/rvc_directml  -- torch_directml 0.2.5 overlay (torch 2.4.1+cpu comes from refenv)
  * out/pyenv/rvc_runtime   -- onnxruntime-directml 1.24.4 python package used by the
                               official RMVPE DML path (infer/rmvpe.py:512-519)

The script feeds the exact golden tensors produced by export_rvc_onnx.py --golden-dir
(real 16 kHz speech plus controlled noise for net_g) into the official modules, so every
comparison in compare_onnx_runtime.py isolates implementation differences instead of
input differences.  Outputs go to <out-dir> as raw float32 files plus a summary.json
holding shapes and wall-clock timings.

Usage:
  python code/backend/inference/models/rvc/common/tools/dml/capture_rvc_dml_ref.py \
      --rvc-root <RVC repository> \
      --golden-dir out/tmp/dml_proto/golden \
      --out-dir out/tmp/dml_proto/official_dml
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch


def save_raw(path, tensor):
    array = tensor.detach().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor)
    array = np.ascontiguousarray(array.astype(np.float32))
    array.tofile(path)
    return {"file": os.path.basename(path), "shape": list(array.shape)}


def timed(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    runs = []
    result = None
    for _ in range(iters):
        start = time.perf_counter()
        result = fn()
        runs.append((time.perf_counter() - start) * 1000.0)
    return result, {"median_ms": statistics.median(runs), "runs_ms": runs}


def load_golden(golden_dir, name):
    report_path = os.path.join(os.path.dirname(os.path.abspath(golden_dir)), "onnx", "export_report.json")
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    for model, entry in report.items():
        if not isinstance(entry, dict):
            continue
        for meta in entry.get("golden", {}).values():
            if meta.get("file") == name:
                array = np.fromfile(os.path.join(golden_dir, name), dtype=np.float32)
                return array.reshape(meta["shape"]), meta
    raise SystemExit(f"golden tensor {name} not found in {report_path}")


def export_report(golden_dir):
    report_path = os.path.join(os.path.dirname(os.path.abspath(golden_dir)), "onnx", "export_report.json")
    with open(report_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_net_g(rvc_root, checkpoint):
    from infer.module.models import SynthesizerTrnMs768NSFsid

    cpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = list(cpt["config"])
    config[-3] = int(cpt["weight"]["emb_g.weight"].shape[0])
    net_g = SynthesizerTrnMs768NSFsid(*config, is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    return net_g.eval().float()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rvc-root", required=True)
    parser.add_argument("--golden-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    root = os.path.abspath(args.rvc_root)
    os.chdir(root)
    sys.path.insert(0, root)
    os.environ.setdefault("weight_root", os.path.join(root, "assets", "weights"))
    os.environ.setdefault("rmvpe_root", os.path.join(root, "assets", "rmvpe"))
    sys.argv = ["rvc", "--dml"]

    from configs.config import Config

    config = Config()
    device = config.device
    print("device =", device, "is_half =", config.is_half, "dml =", config.dml, flush=True)
    if "privateuseone" not in str(device):
        raise SystemExit("official DML device not selected; check torch_directml overlay")

    try:
        import torch_directml

        device_name = torch_directml.device_name(0)
    except Exception as exc:  # pragma: no cover
        device_name = f"unknown ({exc})"
    print("DML device name =", device_name, flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"device": str(device), "device_name": device_name, "torch": torch.__version__, "timings": {}, "outputs": {}}

    audio, audio_meta = load_golden(args.golden_dir, "hubert_input.bin")
    audio_t = torch.from_numpy(np.ascontiguousarray(audio))

    # ---------------------------------------------------------------- HuBERT (DML)
    from infer.hubert import extract_hubert_features, load_hubert_model

    start = time.perf_counter()
    hubert = load_hubert_model(device, is_half=False)
    summary["timings"]["hubert_load_ms"] = (time.perf_counter() - start) * 1000.0
    x = audio_t.to(device)
    mask = torch.BoolTensor(x.shape).to(device).fill_(False)

    def run_hubert():
        with torch.no_grad():
            return extract_hubert_features(hubert, x, "v2", padding_mask=mask)

    feats, timing = timed(run_hubert, warmup=1, iters=3)
    summary["timings"]["hubert_ms"] = timing
    summary["outputs"]["hubert_feat_v2.bin"] = save_raw(os.path.join(args.out_dir, "hubert_feat_v2.bin"), feats)
    print("hubert ->", tuple(feats.shape), "median", round(timing["median_ms"], 2), "ms", flush=True)

    # ---------------------------------------------------------------- RMVPE (DML)
    from infer.rmvpe import RMVPE

    start = time.perf_counter()
    rmvpe = RMVPE(os.path.join(root, "assets", "rmvpe", "rmvpe.pt"), is_half=False, device=device)
    summary["timings"]["rmvpe_load_ms"] = (time.perf_counter() - start) * 1000.0

    # First infer_from_audio creates the ORT-DML session and the DML STFT buffers; the
    # official probe log (out/ref/rvc_source_dml.log) shows 6.51 s for the first F0 call.
    start = time.perf_counter()
    rmvpe.infer_from_audio(torch.from_numpy(audio[0]), thred=0.03)
    summary["timings"]["rmvpe_first_call_ms"] = (time.perf_counter() - start) * 1000.0

    mel, mel_timing = timed(lambda: rmvpe.extract_mel(torch.from_numpy(audio[0]), center=True), warmup=1, iters=3)
    summary["timings"]["rmvpe_mel_ms"] = mel_timing
    mel_np = mel.detach().float().cpu().numpy()
    summary["outputs"]["rmvpe_mel.bin"] = save_raw(os.path.join(args.out_dir, "rmvpe_mel.bin"), mel_np)
    # mel2hidden pads the time axis to a multiple of 32 before the network
    # (infer/rmvpe.py:543-546); save that exact padded input so the C++ ORT prototype can
    # be fed the identical tensor.
    pad = 32 * ((mel_np.shape[-1] - 1) // 32 + 1) - mel_np.shape[-1]
    mel_padded = np.pad(mel_np, ((0, 0), (0, 0), (0, pad)), mode="constant") if pad > 0 else mel_np
    summary["outputs"]["rmvpe_mel_padded.bin"] = save_raw(
        os.path.join(args.out_dir, "rmvpe_mel_padded.bin"), mel_padded
    )
    hidden, hidden_timing = timed(lambda: rmvpe.mel2hidden(mel), warmup=1, iters=3)
    summary["timings"]["rmvpe_hidden_ms"] = hidden_timing
    hidden_np = np.asarray(hidden)
    summary["outputs"]["rmvpe_hidden.bin"] = save_raw(os.path.join(args.out_dir, "rmvpe_hidden.bin"), hidden_np)
    f0 = rmvpe.decode(hidden_np[0], thred=0.03)
    summary["outputs"]["rmvpe_f0.bin"] = save_raw(os.path.join(args.out_dir, "rmvpe_f0.bin"), f0)
    print("rmvpe mel ->", mel_np.shape, "hidden ->", hidden_np.shape,
          "mel", round(mel_timing["median_ms"], 2), "ms hidden", round(hidden_timing["median_ms"], 2), "ms", flush=True)

    # ---------------------------------------------------------------- net_g (DML)
    report = export_report(args.golden_dir)
    netg_golden = report["net_g"]["golden"]
    feeds = {}
    for key, meta in netg_golden.items():
        if key in ("netg_ref", "netg_ort"):
            continue
        dtype = np.int64 if meta["dtype"] == "int64" else np.float32
        feeds[key] = torch.from_numpy(np.fromfile(os.path.join(args.golden_dir, meta["file"]), dtype=dtype).reshape(meta["shape"]))
    checkpoint = os.path.join(root, "assets", "weights", "variants", "v2-48k-f0.pth")
    net_g = build_net_g(root, checkpoint)
    start = time.perf_counter()
    net_g = net_g.to(device)
    summary["timings"]["net_g_load_ms"] = (time.perf_counter() - start) * 1000.0

    z_noise = feeds["z_noise"]
    src_noise = feeds["src_noise"]

    def run_net_g():
        sequence = iter([z_noise, src_noise])
        original = torch.randn_like

        def patched(tensor, *a, **kw):
            return next(sequence).to(device=tensor.device, dtype=tensor.dtype)

        torch.randn_like = patched
        try:
            with torch.no_grad():
                return net_g.infer(
                    feeds["phone"].to(device),
                    feeds["phone_lengths"].to(device),
                    feeds["pitch"].to(device),
                    feeds["pitchf"].to(device),
                    feeds["sid"].to(device),
                )[0]
        finally:
            torch.randn_like = original

    audio_out, timing = timed(run_net_g, warmup=1, iters=3)
    summary["timings"]["net_g_ms"] = timing
    summary["outputs"]["netg_audio.bin"] = save_raw(os.path.join(args.out_dir, "netg_audio.bin"), audio_out)
    print("net_g ->", tuple(audio_out.shape), "median", round(timing["median_ms"], 2), "ms", flush=True)

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print("summary written to", os.path.join(args.out_dir, "summary.json"), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
