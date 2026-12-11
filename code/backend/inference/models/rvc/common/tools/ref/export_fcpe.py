# -*- coding: utf-8 -*-
"""导出 FCPE（torchfcpe 0.0.4 内置权重 fcpe_c_v001.pt）为 TorchScript 图。

    python export_fcpe.py --out <rvc_root>/assets/fcpe/fcpe.pt [--ref-dir out/tmp/rvc_fcpe_ref/refs]

图接口：wav16k [1,N] float32 -> f0 [1,T,1] float32（Hz；清音帧为 0，T = N//160+1，100 fps），
与官方 RVC infer/fcpe.py::FCPEInfer.infer(..., decoder_mode="local_argmax", threshold=0.006)
在其非 DirectML 路径（CPU/CUDA 无 cuda_graph）下**数值一致**（导出时自检）。

依赖：torchfcpe 0.0.4（pip install --no-deps --target out/pyenv/fcpe_pkgs torchfcpe；
脚本自动把该目录加入 sys.path，使用当前解释器的 torch）。
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch


def ensure_torchfcpe() -> None:
    source = Path(__file__).resolve()
    root = next((p.parent for p in source.parents if p.name == "code"), source.parents[4])
    candidates = [
        os.environ.get("FCPE_PKGS_DIR", ""),
        os.path.join(root, "out", "pyenv", "fcpe_pkgs"),
        os.path.join(root, "gsv_cpp", "out", "pyenv", "fcpe_pkgs"),
    ]
    for item in candidates:
        if item and os.path.isdir(item) and item not in sys.path:
            sys.path.insert(0, item)


class TraceWrapper(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # 官方 RVC pipeline.py:118-123：decoder_mode="local_argmax", threshold=0.006
        return self.inner.forward(wav, 16000, "local_argmax", 0.006)


def make_speech_like(seconds: float, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n = int(16000 * seconds)
    t = torch.arange(n, dtype=torch.float32) / 16000.0
    f0 = 120.0 + 40.0 * torch.sin(2.0 * torch.pi * 0.7 * t)
    phase = torch.cumsum(2.0 * torch.pi * f0 / 16000.0, dim=0)
    x = torch.sin(phase) * 0.3
    noise = torch.randn(n, generator=gen) * 0.01
    return (x + noise).unsqueeze(0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export torchfcpe bundled model to TorchScript (fcpe.pt)")
    parser.add_argument("--out", default="", help="输出路径（默认 <rvc_root>/assets/fcpe/fcpe.pt）")
    parser.add_argument("--ref-dir", default="", help="可选：把 Python 参考 f0 写到该目录（.f32 单精度，逐帧 Hz）")
    args = parser.parse_args()

    ensure_torchfcpe()
    import torchfcpe
    from torchfcpe import spawn_bundled_infer_model

    print("[fcpe] torchfcpe", getattr(torchfcpe, "__version__", "?"), "torch", torch.__version__)
    inner = spawn_bundled_infer_model("cpu").eval()
    wrapper = TraceWrapper(inner).eval()

    example = make_speech_like(4.0)
    with torch.no_grad():
        ref = wrapper(example)
    print("[fcpe] 参考输出 shape", tuple(ref.shape), "f0 范围", float(ref.min()), float(ref.max()))

    traced = torch.jit.trace(wrapper, example, strict=False, check_trace=False)
    with torch.no_grad():
        got = traced(example)
    diff = (got - ref).abs().max().item() if got.shape == ref.shape else float("inf")
    print("[fcpe] trace 自检 max|Δ| =", diff)
    if diff > 1e-4:
        print("[fcpe] ERROR: traced 图与原生 torchfcpe 输出差异过大")
        return 1

    out = args.out
    if not out:
        here = os.path.dirname(os.path.abspath(__file__))          # code/backend/inference/models/rvc/common/tools/ref
        rvc_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here)))))
        out = os.path.join(rvc_root, "assets", "fcpe", "fcpe.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    traced.save(out)
    print("[fcpe] 已保存", out, "%.1f MB" % (os.path.getsize(out) / 1048576.0))

    if args.ref_dir:
        os.makedirs(args.ref_dir, exist_ok=True)
        import json
        import wave
        cases = {
            "speech_like": make_speech_like(4.0),
            "sine_220": (torch.sin(2.0 * torch.pi * 220.0 * torch.arange(16000 * 3) / 16000.0) * 0.3).unsqueeze(0),
            "silence": torch.zeros(1, 16000 * 2),
        }
        meta = []
        with torch.no_grad():
            for name, wav in cases.items():
                # 输入音频（PCM16 WAV @16k）：C++ 测试用；参考 f0 必须基于「同一份量化后音频」
                # 计算（否则近阈值帧会因 PCM16 量化造成清浊翻转，不是移植差异）。
                pcm = np.clip(wav.squeeze(0).numpy() * 32768.0, -32768.0, 32767.0).astype(np.int16)
                wav_path = os.path.join(args.ref_dir, name + ".wav")
                with wave.open(wav_path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(pcm.tobytes())
                with wave.open(wav_path, "rb") as rf:
                    quantized = np.frombuffer(rf.readframes(rf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                wav_q = torch.from_numpy(quantized).unsqueeze(0)
                f0 = inner.infer(wav_q, 16000, decoder_mode="local_argmax", threshold=0.006)
                arr = f0.squeeze(0).squeeze(-1).numpy().astype(np.float32)
                with open(os.path.join(args.ref_dir, name + ".fcpe_f0.f32"), "wb") as fh:
                    fh.write(arr.tobytes())
                meta.append({"name": name, "frames": int(arr.size), "voiced": int((arr > 0).sum()),
                             "median": float(np.median(arr[arr > 0])) if (arr > 0).any() else 0.0})
        with open(os.path.join(args.ref_dir, "index.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print("[fcpe] 参考 f0/输入 wav 已写入", args.ref_dir, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())