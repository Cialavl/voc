#!/usr/bin/env python3
"""生成官方 RVC 数据预处理（train/preprocess.py + train/dataset/slicer2.py）的 Python 参考。

用法（refenv Python；在 RVC 仓库根目录执行，--wav/--out 相对 cwd）：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        ../code/tools/ref/dump_dataset_official_ref.py \
        --wav rvc_cpp/out/ref/ab_compare/ako/python_run1.wav \
        --out rvc_cpp/out/ref/dataset_official

严格复刻官方链路（直接 import RVC 仓库的 slicer2.Slicer，保证切片逻辑与官方逐字一致）：
    audio = librosa.load(wav, sr=sr)                      # float32 单声道
    b, a  = scipy.signal.butter(5, 48, btype="high", fs=sr)
    audio = scipy.signal.lfilter(b, a, audio)             # float64（官方 preprocess.py 同样）
    slicer = Slicer(sr=sr, threshold=-42, min_length=1500,
                    min_interval=400, hop_size=15, max_sil_kept=500)
    for slice in slicer.slice(audio):
        i = 0
        while True:
            start = int(sr * (per - overlap) * i); i += 1
            if len(slice[start:]) > tail * sr:
                chunk = slice[start : start + int(per * sr)]
            else:
                chunk = slice[start:]
            # norm_write
            peak = np.abs(chunk).max()
            if not np.isfinite(peak) or peak <= 0 or peak > 2.5: 跳过
            y = chunk / peak * (0.9 * 0.75) + (1 - 0.75) * chunk
            写 chunk_XXXX.wav（float32）
            if 是 tail 分支: break

产物：
    chunk_XXXX.wav      每个通过 norm_write 的 chunk（IEEE float32，sr 单声道）
    manifest.json       per/overlap/tail、slicer 参数、slices 边界、chunks 列表、skipped
C++ 侧（DatasetOptions.official_slicer=true）与此参考比较：
    - chunk 数、每 chunk 采样数/时长一致；
    - 每 chunk 归一化后音频 max_abs <= 1e-4（高通的浮点运算顺序差异 ~1e-5）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy import signal

# RVC preprocess.py 的固定参数
HIGHPASS_HZ = 48.0
BUTTER_ORDER = 5
SLICER_THRESHOLD_DB = -42.0
SLICER_MIN_LENGTH_MS = 1500
SLICER_MIN_INTERVAL_MS = 400
SLICER_HOP_SIZE_MS = 15
SLICER_MAX_SIL_KEPT_MS = 500
PER_SECONDS = 3.7
OVERLAP_SECONDS = 0.3
TAIL_SECONDS = PER_SECONDS + OVERLAP_SECONDS
NORM_TARGET_PEAK = 0.9      # preprocess.py: self.max
NORM_ALPHA = 0.75           # preprocess.py: self.alpha
MAX_PEAK = 2.5              # preprocess.py::norm_write


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", default="rvc_cpp/out/ref/ab_compare/ako/python_run1.wav",
                        help="输入 wav（相对 cwd）")
    parser.add_argument("--out", default="rvc_cpp/out/ref/dataset_official",
                        help="输出目录（相对 cwd）")
    parser.add_argument("--sr", type=int, default=48000, help="目标采样率（默认 48000）")
    parser.add_argument("--rvc-root", default=os.getcwd(),
                        help="RVC 仓库根目录（用于 import train/dataset/slicer2.py）")
    return parser.parse_args()


def load_slicer_class(rvc_root: str):
    """直接按文件路径加载 slicer2.py，避免触发 RVC 的 train 包其它 import。"""
    path = os.path.join(rvc_root, "train", "dataset", "slicer2.py")
    if not os.path.isfile(path):
        raise SystemExit(f"找不到官方 slicer2.py：{path}")
    spec = importlib.util.spec_from_file_location("rvc_official_slicer2", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Slicer


def array_offset(view: np.ndarray, base: np.ndarray) -> int:
    """view 相对 base 的样本偏移（slicer2 返回的是切片视图）。"""
    return (view.__array_interface__["data"][0] - base.__array_interface__["data"][0]) // base.itemsize


def main() -> int:
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    Slicer = load_slicer_class(os.path.abspath(args.rvc_root))

    audio, file_sr = sf.read(args.wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if file_sr != args.sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=args.sr).astype(np.float32)
        print(f"[ref] 重采样 {file_sr} -> {args.sr} Hz")
    print(f"[ref] wav={args.wav} sr={args.sr} samples={audio.shape[0]} "
          f"duration={audio.shape[0] / args.sr:.2f}s")

    # 官方 preprocess.py：整段高通（float32 -> scipy lfilter -> float64），不归一化
    b, a = signal.butter(BUTTER_ORDER, HIGHPASS_HZ, btype="high", fs=args.sr)
    highpassed = signal.lfilter(b, a, audio)
    print(f"[ref] 高通后：dtype={highpassed.dtype} peak={float(np.abs(highpassed).max()):.6f}")

    slicer = Slicer(
        sr=args.sr,
        threshold=SLICER_THRESHOLD_DB,
        min_length=SLICER_MIN_LENGTH_MS,
        min_interval=SLICER_MIN_INTERVAL_MS,
        hop_size=SLICER_HOP_SIZE_MS,
        max_sil_kept=SLICER_MAX_SIL_KEPT_MS,
    )
    slices = slicer.slice(highpassed)
    slice_infos = []
    for index, view in enumerate(slices):
        begin = array_offset(view, highpassed)
        slice_infos.append({"index": index, "begin": int(begin),
                            "end": int(begin + view.shape[0]),
                            "samples": int(view.shape[0])})
    print(f"[ref] Slicer2 切出 {len(slices)} 个 slice："
          f"{[(s['begin'], s['end']) for s in slice_infos]}")

    chunks = []
    skipped = []
    chunk_index = 0
    for slice_index, view in enumerate(slices):
        slice_length = int(view.shape[0])
        i = 0
        while True:
            start = int(args.sr * (PER_SECONDS - OVERLAP_SECONDS) * i)
            i += 1
            remaining = max(0, slice_length - start)
            if remaining > TAIL_SECONDS * args.sr:
                chunk = view[start: start + int(PER_SECONDS * args.sr)]
                is_tail = False
            else:
                chunk = view[start:]
                is_tail = True
            peak = float(np.abs(chunk).max()) if chunk.size > 0 else 0.0
            if not np.isfinite(peak) or peak <= 0.0 or peak > MAX_PEAK:
                skipped.append({"slice": slice_index, "start": start,
                                "samples": int(chunk.shape[0]), "reason": f"peak={peak}"})
            else:
                processed = (chunk / peak * (NORM_TARGET_PEAK * NORM_ALPHA)) + (
                    1.0 - NORM_ALPHA
                ) * chunk
                out_f32 = np.ascontiguousarray(processed.astype(np.float32))
                wav_name = f"chunk_{chunk_index:04d}.wav"
                sf.write(os.path.join(out_dir, wav_name), out_f32, args.sr, subtype="FLOAT")
                rms = float(np.sqrt(np.mean(out_f32.astype(np.float64) ** 2)))
                absolute_begin = array_offset(chunk, highpassed)
                chunks.append({
                    "index": chunk_index,
                    "slice_index": slice_index,
                    "begin": int(absolute_begin),
                    "samples": int(out_f32.shape[0]),
                    "duration": float(out_f32.shape[0]) / args.sr,
                    "peak_before": peak,
                    "peak_after": float(np.abs(out_f32).max()),
                    "rms": rms,
                    "wav": wav_name,
                })
                print(f"[ref] chunk {chunk_index:04d}: slice={slice_index} begin={absolute_begin} "
                      f"samples={out_f32.shape[0]} duration={out_f32.shape[0] / args.sr:.3f}s "
                      f"peak={peak:.4f} rms={rms:.6f}")
                chunk_index += 1
            if is_tail:
                break

    manifest = {
        "format": "rvc_dataset_official_ref",
        "version": 1,
        "sample_rate": args.sr,
        "source_wav": os.path.abspath(args.wav).replace(os.sep, "/"),
        "highpass_hz": HIGHPASS_HZ,
        "butter_order": BUTTER_ORDER,
        "slicer": {
            "threshold_db": SLICER_THRESHOLD_DB,
            "min_length_ms": SLICER_MIN_LENGTH_MS,
            "min_interval_ms": SLICER_MIN_INTERVAL_MS,
            "hop_size_ms": SLICER_HOP_SIZE_MS,
            "max_sil_kept_ms": SLICER_MAX_SIL_KEPT_MS,
        },
        "chunk_params": {
            "per_seconds": PER_SECONDS,
            "overlap_seconds": OVERLAP_SECONDS,
            "tail_seconds": TAIL_SECONDS,
            "norm_target_peak": NORM_TARGET_PEAK,
            "norm_alpha": NORM_ALPHA,
            "max_peak": MAX_PEAK,
        },
        "slices": slice_infos,
        "chunks": chunks,
        "skipped": skipped,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f"[ref] 完成：{len(chunks)} chunks, {len(skipped)} skipped -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
