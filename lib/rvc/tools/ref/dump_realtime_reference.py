#!/usr/bin/env python3
"""导出实时（VST worker）路径的参考数据：输入块序列 → 每块输出 + 随机噪声。

直接复用 RVCRealtimeVST/worker/rvc_worker.py 的 RVCStreamEngine（与插件运行的 worker 完全同一实现），
用固定输入块 + 捕获 torch.randn_like 的方式得到可重放参考，供 C++ RealtimeEngine 对照。

产物（默认 rvc_cpp/out/ref/realtime）：
  meta.json            sample_rate/block_frame/sola_*/params/block_count 等
  input.bin            [block_count * block_frame] float32
  output.bin           [block_count * block_frame] float32
  noise_<i>.bin        每次 randn_like 的噪声（按调用顺序：net_g z 噪声、SineGen 谐波源噪声、...）
  manifest.json        shape/dtype（rvc::io::load_reference_set 可读；meta.json 单独放非张量参数）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", default=".")
    parser.add_argument("--out", default="rvc_cpp/out/ref/realtime")
    parser.add_argument("--model", default="assets/weights/f0G48k_infer.pth")
    parser.add_argument("--index", default="", help="FAISS index path relative to the RVC root")
    parser.add_argument("--input-wav", type=Path, help="Use audio from a WAV instead of the synthetic fixture")
    parser.add_argument("--require-cuda-fp16", action="store_true")
    parser.add_argument("--block-ms", type=float, default=100.0)
    parser.add_argument("--crossfade-ms", type=float, default=40.0)
    parser.add_argument("--extra-ms", type=float, default=2000.0)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--pitch", type=float, default=12.0)
    parser.add_argument("--formant", type=float, default=0.0)
    parser.add_argument("--index-rate", type=float, default=0.0)
    parser.add_argument("--rms-mix", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=-60.0)
    parser.add_argument("--f0-method", type=int, default=0)
    return parser.parse_args()


def synth_signal(count: int, sample_rate: int, seed: int) -> np.ndarray:
    """类语音信号（基频轮廓 + 谐波 + 噪声），与 C++ 侧同公式。"""
    t = np.arange(count, dtype=np.float64) / sample_rate
    f0 = 150.0 + 45.0 * np.sin(2.0 * np.pi * 0.9 * t) + 15.0 * np.sin(2.0 * np.pi * 0.31 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    signal = (
        0.34 * np.sin(phase)
        + 0.16 * np.sin(2.0 * phase + 0.4)
        + 0.07 * np.sin(3.0 * phase + 1.2)
    )
    signal *= 0.55 + 0.45 * np.sin(2.0 * np.pi * 1.7 * t)
    rng = np.random.default_rng(seed)
    signal += 0.003 * rng.standard_normal(count)
    return signal.astype(np.float32)


def save_tensor(out_dir: Path, manifest: dict, name: str, value) -> None:
    if isinstance(value, torch.Tensor):
        value = value.detach().to("cpu").contiguous().numpy()
    value = np.ascontiguousarray(value)
    if value.dtype != np.float32:
        value = value.astype(np.float32)
    value.tofile(out_dir / (name + ".bin"))
    manifest[name] = {"shape": list(value.shape), "dtype": "float32"}


def main() -> int:
    args = parse_args()
    repo = Path(args.rvc_root).resolve()
    input_wav = args.input_wav.resolve() if args.input_wav is not None else None
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ.setdefault("rmvpe_root", str(repo / "assets" / "rmvpe"))
    os.environ.setdefault("weight_root", str(repo / "assets" / "weights"))
    os.environ.setdefault("index_root", str(repo / "assets" / "indices"))
    # CUDA Graph replay does not call the Python randn_like hook for each block.
    os.environ["RVC_CUDA_GRAPH"] = "0"

    # RVC 的 configs.config 在 import 时会 argparse 解析 sys.argv（供 WebUI 用），
    # 这里先收走自己的命令行，避免它把 --rvc-root/--out 当成非法参数（与 rvc_worker.py 一致）。
    sys.argv = [sys.argv[0]]

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    worker_path = repo / "RVCRealtimeVST" / "worker" / "rvc_worker.py"
    spec = importlib.util.spec_from_file_location("rvc_worker_reference", worker_path)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load " + str(worker_path))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    config = {
        "rvc_root": str(repo),
        "model_path": str((repo / args.model).resolve()),
        "index_path": str((repo / args.index).resolve()) if args.index else "",
        "sample_rate": 48000,
        "block_ms": args.block_ms,
        "crossfade_ms": args.crossfade_ms,
        "extra_ms": args.extra_ms,
    }
    engine = worker.RVCStreamEngine(config)
    device = torch.device(engine.config.device)
    if args.require_cuda_fp16 and (device.type != "cuda" or not engine.config.is_half):
        raise SystemExit(f"Expected CUDA FP16, got {device}, is_half={engine.config.is_half}")

    captured: list[torch.Tensor] = []
    original_randn_like = torch.randn_like

    def capture_randn(tensor, *call_args, **call_kwargs):
        noise = original_randn_like(tensor, *call_args, **call_kwargs)
        captured.append(noise.detach().clone())
        return noise

    torch.randn_like = capture_randn
    engine.prewarm()
    captured.clear()

    block_frame = int(engine.block_frame)
    sample_rate = int(engine.sample_rate)
    count = block_frame * args.blocks
    if input_wav is None:
        audio = synth_signal(count, sample_rate, args.seed)
    else:
        audio, _ = engine.librosa.load(input_wav, sr=sample_rate, mono=True)
        if len(audio) < count:
            raise SystemExit(f"Input WAV has {len(audio)} samples, need {count}")
        audio = audio[:count]
    outputs = []
    for index in range(args.blocks):
        block = audio[index * block_frame : (index + 1) * block_frame]
        out = engine.process(
            block,
            args.pitch,
            args.formant,
            args.index_rate,
            args.rms_mix,
            args.threshold,
            args.f0_method,
        )
        outputs.append(np.asarray(out, dtype=np.float32).copy())
        if index % 4 == 0:
            print("[ref-rt] block", index, "peak", float(np.abs(out).max()))
    torch.randn_like = original_randn_like

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    save_tensor(out_dir, manifest, "input", audio)
    save_tensor(out_dir, manifest, "output", np.concatenate(outputs, axis=0))
    for noise_index, noise in enumerate(captured):
        save_tensor(out_dir, manifest, "noise_%d" % noise_index, noise)

    meta = {
        "device": str(device),
        "model_dtype": "float16" if engine.config.is_half else "float32",
        "model_path": args.model,
        "index_path": args.index,
        "sample_rate": sample_rate,
        "block_frame": block_frame,
        "sola_buffer_frame": int(engine.sola_buffer_frame),
        "sola_search_frame": int(engine.sola_search_frame),
        "extra_frame": int(engine.extra_frame),
        "block_ms": args.block_ms,
        "crossfade_ms": args.crossfade_ms,
        "extra_ms": args.extra_ms,
        "blocks": args.blocks,
        "params": {
            "pitch": args.pitch,
            "formant": args.formant,
            "index_rate": args.index_rate,
            "rms_mix": args.rms_mix,
            "threshold": args.threshold,
            "f0_method": args.f0_method,
        },
        "noise_count": len(captured),
        "noise_shapes": [list(noise.shape) for noise in captured],
        "seed": args.seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[ref-rt] 完成：", out_dir, "blocks", args.blocks, "noise", len(captured),
          "output", np.concatenate(outputs, axis=0).shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
