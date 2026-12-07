#!/usr/bin/env python3
"""生成 RVC C++ 训练链（M-T6 dataset 预处理）的 Python 参考数据。

用法（refenv Python；在 RVC 仓库根目录执行，--wav/--out 相对路径以 cwd 为基准）：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        ../code/tools/ref/dump_dataset_preprocess_ref.py \
        --wav rvc_cpp/out/ref/ab_compare/ako/python_run1.wav \
        --out rvc_cpp/out/ref/dataset_preprocess

参考链路（严格照 RVC train/preprocess.py）：
    audio = load_audio(path, sr)                    # 任意采样率 → sr 单声道（本脚本用 float32）
    bh, ah = scipy.signal.butter(N=5, Wn=48, btype="high", fs=sr)
    audio  = scipy.signal.lfilter(bh, ah, audio)    # 单向 IIR（不是 filtfilt），float32 输入 → float64 输出
    tmp_audio = audio / peak * (0.9 * 0.75) + (1 - 0.75) * audio
    wavfile.write(..., sr, tmp_audio.astype(np.float32))

产物：
    python_run1_hp_norm_48k.wav   参考处理后音频（IEEE float32 WAV，48 kHz 单声道）
    manifest.json                 sr/samples/peak/rms + 内置 scipy butter 系数（6 个采样率）
C++ 侧（rvc::train::preprocess_audio）与 wav 的 float32 样本比较 max_abs <= 1e-4。
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import soundfile as sf
from scipy import signal

HIGHPASS_HZ = 48.0
BUTTER_ORDER = 5
NORMALIZE_TARGET_PEAK = 0.9   # preprocess.py: self.max
NORMALIZE_ALPHA = 0.75        # preprocess.py: self.alpha
MAX_PEAK = 2.5                # preprocess.py::norm_write: tmp_max > 2.5 丢弃
SUPPORTED_RATES = (16000, 24000, 32000, 40000, 44100, 48000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default="rvc_cpp/out/ref/ab_compare/ako/python_run1.wav",
                        help="输入 wav（相对 cwd）")
    parser.add_argument("--out", default="rvc_cpp/out/ref/dataset_preprocess",
                        help="输出目录（相对 cwd）")
    parser.add_argument("--sr", type=int, default=48000, help="目标采样率（默认 48000）")
    parser.add_argument("--name", default="python_run1_hp_norm",
                        help="输出 wav 文件名前缀（默认 python_run1_hp_norm）")
    return parser.parse_args()


def butter_highpass(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """RVC preprocess.py: scipy.signal.butter(5, 48, btype='high', fs=sr)。"""
    return signal.butter(BUTTER_ORDER, HIGHPASS_HZ, btype="high", fs=sample_rate)


def rvc_preprocess(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, dict]:
    """高通 + 峰值归一化（norm_write 公式），返回 float32 处理后音频与统计信息。"""
    b, a = butter_highpass(sample_rate)
    filtered = signal.lfilter(b, a, audio)  # float32 -> float64（scipy 按 float64 计算）
    peak = float(np.abs(filtered).max())
    if not np.isfinite(peak) or peak <= 0.0 or peak > MAX_PEAK:
        raise SystemExit(f"norm_write 拒绝：peak={peak}（要求 finite / >0 / <= {MAX_PEAK}）")
    processed = (filtered / peak * (NORMALIZE_TARGET_PEAK * NORMALIZE_ALPHA)) + (
        1.0 - NORMALIZE_ALPHA
    ) * filtered
    out = np.ascontiguousarray(processed.astype(np.float32))
    rms = float(np.sqrt(np.mean(processed.astype(np.float64) ** 2)))
    return out, {
        "filtered_peak": peak,
        "output_peak": float(np.abs(out).max()),
        "rms": rms,
        "num_samples": int(out.shape[0]),
    }


def main() -> int:
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    audio, file_sr = sf.read(args.wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        print("[ref] 多声道 -> 单声道平均")
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if file_sr != args.sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=args.sr).astype(np.float32)
        print(f"[ref] 重采样 {file_sr} -> {args.sr} Hz")
    print(f"[ref] wav={args.wav} sr={args.sr} samples={audio.shape[0]} "
          f"duration={audio.shape[0] / args.sr:.2f}s peak={float(np.abs(audio).max()):.6f}")

    processed, stats = rvc_preprocess(audio, args.sr)
    wav_path = os.path.join(out_dir, f"{args.name}_{args.sr // 1000}k.wav")
    sf.write(wav_path, processed, args.sr, subtype="FLOAT")  # IEEE float32，比较时无量化损失
    print(f"[ref] 处理后: peak={stats['output_peak']:.6f} rms={stats['rms']:.6f} "
          f"-> {wav_path}")

    coefficients = {}
    for rate in SUPPORTED_RATES:
        b, a = butter_highpass(rate)
        coefficients[str(rate)] = {"b": [float(v) for v in b], "a": [float(v) for v in a]}

    manifest = {
        "format": "rvc_dataset_preprocess_ref",
        "version": 1,
        "sample_rate": args.sr,
        "source_wav": os.path.abspath(args.wav).replace(os.sep, "/"),
        "output_wav": os.path.abspath(wav_path).replace(os.sep, "/"),
        "highpass_hz": HIGHPASS_HZ,
        "butter_order": BUTTER_ORDER,
        "normalize_target_peak": NORMALIZE_TARGET_PEAK,
        "normalize_alpha": NORMALIZE_ALPHA,
        "max_peak": MAX_PEAK,
        **stats,
        "butter_coefficients": coefficients,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f"[ref] manifest: {os.path.join(out_dir, 'manifest.json')}")
    print(f"[ref] 完成：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
