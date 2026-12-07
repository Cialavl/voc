#!/usr/bin/env python3
"""生成 RVC C++ 训练链（rvc::train 特征/mel）的 Python 参考数据（P0-3 官方口径）。

官方参考 = RVC 仓库 train/mel_processing.py::mel_spectrogram_torch(center=False)：
    y   = F.pad(y, (int((n_fft-hop)/2), int((n_fft-hop)/2)), mode="reflect")
    spec= torch.stft(y, n_fft, hop, win, hann_window, center=False, ...)
    mag = sqrt(spec.real^2 + spec.imag^2 + 2e-7)
    mel = librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=False) @ mag
    out = ln(clamp(mel, min=2e-6))
参数按官方 configs（32k：1024/320/80；40k：2048/400/125；48k：2048/480/128；
fmax=null → sr/2；segment_size 32k=12800、40k=12800、48k v1=11520、48k v2=17280）。

本脚本只用于「生成参考张量」，C++ 测试运行时不依赖 RVC 仓库/Python：
产物落在 voc 的 out/ref/train_features（被 .gitignore 忽略），测试按
out/ref/train_features（或环境变量 RVC_TRAIN_FEATURES_DIR）读取。

用法（voc 根目录，gsv_cpp venv Python）：
    gsv_cpp/out/pyenv/venv/Scripts/python.exe code/tools/ref/dump_train_features_ref.py
    # 可选：--wav <48k wav>  --out <dir>  --rvc-root <RVC 仓库>

产物（little-endian 裸数据，shape 存同名 .shape 文本）：
    audio_48k / audio_40k / audio_32k       输入音频 float32 [N]（由同一源重采样）
    mel_basis_ref_48k / 40k / 32k           librosa mel 基 float32 [n_mels, n_fft/2+1]
    mel_ref_f32_48k / 40k / 32k             官方 mel_spectrogram_torch（float32 输入）[n_mels, T]
    mel_ref_f64_48k / 40k / 32k             官方 mel_spectrogram_torch（float64 输入）[n_mels, T]
    yhat_audio_48k / 40k / 32k              训练段长切片（模拟 y_hat，segment_size 样本）
    yhat_mel_ref_f32_48k / 40k / 32k        该切片的官方 mel（float32 输入）[n_mels, segment_frames]
    params.json                             参数表/帧数（供 C++ 测试断言）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch

TARGET_SAMPLE_RATES = (48000, 40000, 32000)

# 官方 configs 的 segment_size（样本）按 (sr, version)；32k/40k 只有 v1/v2 同值。
# 48k v1=11520（24 帧 @480），48k v2=17280（36 帧 @480）。
SEGMENT_VERSION = {48000: "v2", 40000: "v1", 32000: "v2"}
SEGMENT_SAMPLES = {48000: 17280, 40000: 12800, 32000: 12800}


def default_voc_root() -> str:
    """脚本位于 <voc>/code/tools/ref/，向上 3 层即 voc 根。"""
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", ".."))


def default_rvc_root(voc_root: str) -> str:
    return os.path.join(voc_root, "Retrieval-based-Voice-Conversion-WebUI")


def parse_args() -> argparse.Namespace:
    voc_root = default_voc_root()
    parser = argparse.ArgumentParser(description="生成 RVC 训练 mel 官方参考张量")
    parser.add_argument("--wav", default="", help="48k 单声道 wav（缺省自动找 or 合成）")
    parser.add_argument("--out", default=os.path.join(voc_root, "out", "ref", "train_features"),
                        help="输出目录（默认 <voc>/out/ref/train_features）")
    parser.add_argument("--rvc-root", default=default_rvc_root(voc_root),
                        help="RVC 官方仓库（读取 train/mel_processing.py 与 configs/*.json）")
    return parser.parse_args()


def load_official_mel_module(rvc_root: str):
    """按文件路径加载官方 train/mel_processing.py（不要求 RVC 仓库是包/在 sys.path）。"""
    path = os.path.join(rvc_root, "train", "mel_processing.py")
    if not os.path.isfile(path):
        return None, path
    spec = importlib.util.spec_from_file_location("rvc_official_mel_processing", path)
    if spec is None or spec.loader is None:
        return None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def official_config(rvc_root: str, sample_rate: int) -> dict:
    """从官方 configs/*.json 读取 mel 参数；缺文件时回落到硬编码表（值相同）。"""
    name = {48000: "v2/48k.json", 40000: "v1/40k.json", 32000: "v2/32k.json"}[sample_rate]
    path = os.path.join(rvc_root, "configs", name)
    config = {
        48000: dict(filter_length=2048, hop_length=480, win_length=2048, n_mel_channels=128),
        40000: dict(filter_length=2048, hop_length=400, win_length=2048, n_mel_channels=125),
        32000: dict(filter_length=1024, hop_length=320, win_length=1024, n_mel_channels=80),
    }[sample_rate]
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as stream:
                data = json.load(stream)["data"]
            config = dict(
                filter_length=int(data["filter_length"]),
                hop_length=int(data["hop_length"]),
                win_length=int(data["win_length"]),
                n_mel_channels=int(data["n_mel_channels"]),
            )
        except Exception as error:  # noqa: BLE001 - 参考生成失败时显式打印
            print(f"[ref][warn] 读取 {path} 失败（{error}），用内置表")
    mel_fmax = float(sample_rate) / 2.0  # 官方 configs: mel_fmax = null → librosa 取 sr/2
    config["mel_fmin"] = 0.0
    config["mel_fmax"] = mel_fmax
    config["config_path"] = path if os.path.isfile(path) else ""
    return config


def load_source_audio(wav_path: str) -> tuple[np.ndarray, int, str]:
    """读 wav → (float32 mono, sr, 描述)。wav 不存在时用确定性合成音频。"""
    if wav_path and os.path.isfile(wav_path):
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr), wav_path
    sr = 48000
    seconds = 8.34
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    # 确定性（无随机数）测试信号：基频 + 调制 + 高频 + 近静音段（覆盖 log clamp 路径）。
    signal = 0.5 * np.sin(2.0 * np.pi * 220.0 * t) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 1.3 * t))
    signal += 0.25 * np.sin(2.0 * np.pi * (3000.0 + 800.0 * t) * t)
    signal += 0.1 * np.sin(2.0 * np.pi * 12000.0 * t)
    signal[: int(0.5 * sr)] *= 1e-4
    return np.ascontiguousarray(signal, dtype=np.float32), sr, "synthetic"


def resample_to(audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    if src_sr == target_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)
    out = librosa.resample(audio.astype(np.float32), orig_sr=src_sr, target_sr=target_sr)
    return np.ascontiguousarray(out, dtype=np.float32)


def official_log_mel(official, audio: np.ndarray, sample_rate: int, config: dict, dtype) -> np.ndarray:
    """调用官方 mel_processing.mel_spectrogram_torch(center=False)，返回 float64 → float32。"""
    if official is not None:
        y = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64)).unsqueeze(0)
        if dtype == torch.float32:
            y = y.to(torch.float32)
        mel = official.mel_spectrogram_torch(
            y,
            config["filter_length"],
            config["n_mel_channels"],
            sample_rate,
            config["hop_length"],
            config["win_length"],
            config["mel_fmin"],
            config["mel_fmax"],
            center=False,
        )
        # 官方返回 [B=1, n_mels, frames]；参考张量按 [n_mels, frames] 存。
        return mel.detach().to(torch.float64)[0].numpy().astype(np.float32)
    # 官方仓库缺失时的等价实现（公式逐行一致，librosa + torch）。
    basis = librosa.filters.mel(sr=sample_rate, n_fft=config["filter_length"],
                                n_mels=config["n_mel_channels"], fmin=config["mel_fmin"],
                                fmax=config["mel_fmax"], htk=False)
    y = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64)).unsqueeze(0)
    window = torch.hann_window(config["win_length"], periodic=True, dtype=y.dtype)
    pad = (config["filter_length"] - config["hop_length"]) // 2
    padded = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(padded, n_fft=config["filter_length"], hop_length=config["hop_length"],
                      win_length=config["win_length"], window=window, center=False,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 2e-7)
    mel = torch.from_numpy(basis.astype(np.float64)) @ mag
    return torch.log(torch.clamp(mel, min=2e-6))[0].numpy().astype(np.float32)


def official_log_mel_exact_window(official, audio: np.ndarray, sample_rate: int, config: dict) -> np.ndarray:
    """官方 mel_spectrogram_torch 的「精确公式」参考：输入 float64 + 预置 double hann 窗。

    官方代码本身 `torch.hann_window(win_size)` 是 float32 窗再 .to(y.dtype)，其 float32 cos
    的计算结果随 torch 版本/CPU 向量化实现有 1 ulp 差异，经 ln 在低能量 bin 放大到 ~1e-4；
    这不是公式口径差异。为了给「公式实现」一个可复现的 1e-5 级判据，这里把官方模块的窗缓存
    （key = "<win>_torch.float64_cpu"）预置为 double hann 窗后再调用官方 mel_spectrogram_torch。
    """
    if official is None:
        # 官方仓库缺失：等价实现（与 mel_processing.py 逐行一致，double 窗）。
        basis = librosa.filters.mel(sr=sample_rate, n_fft=config["filter_length"],
                                    n_mels=config["n_mel_channels"], fmin=config["mel_fmin"],
                                    fmax=config["mel_fmax"], htk=False)
        y = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64)).unsqueeze(0)
        window = torch.hann_window(config["win_length"], periodic=True, dtype=torch.float64)
        pad = (config["filter_length"] - config["hop_length"]) // 2
        padded = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(padded, n_fft=config["filter_length"], hop_length=config["hop_length"],
                          win_length=config["win_length"], window=window, center=False,
                          pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 2e-7)
        mel = torch.from_numpy(basis.astype(np.float64)) @ mag
        return torch.log(torch.clamp(mel, min=2e-6))[0].numpy().astype(np.float32)
    y = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64)).unsqueeze(0)
    cache_key = f"{config['win_length']}_torch.float64_cpu"
    official.hann_window[cache_key] = torch.hann_window(
        config["win_length"], periodic=True, dtype=torch.float64)
    mel = official.mel_spectrogram_torch(
        y,
        config["filter_length"],
        config["n_mel_channels"],
        sample_rate,
        config["hop_length"],
        config["win_length"],
        config["mel_fmin"],
        config["mel_fmax"],
        center=False,
    )
    return mel.detach().to(torch.float64)[0].numpy().astype(np.float32)


def mel_filterbank(sample_rate: int, config: dict) -> np.ndarray:
    """librosa.filters.mel(htk=False, norm="slaney")（官方 mel_processing.py 同款）。"""
    return librosa.filters.mel(sr=sample_rate, n_fft=config["filter_length"],
                               n_mels=config["n_mel_channels"], fmin=config["mel_fmin"],
                               fmax=config["mel_fmax"], htk=False).astype(np.float32)


def save_bin(out_dir: str, name: str, value: np.ndarray) -> None:
    value = np.ascontiguousarray(value)
    value.tofile(os.path.join(out_dir, name + ".bin"))
    with open(os.path.join(out_dir, name + ".shape"), "w", encoding="utf-8") as stream:
        stream.write(" ".join(str(int(dim)) for dim in value.shape))
    print(f"[ref] {name:<26} shape={tuple(value.shape)} dtype={value.dtype}")


def pitch_from_f0(f0_list: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """复刻 infer/vc/pipeline.py::get_f0 的 coarse/fine 转换（f0_up_key=0）。"""
    f0 = np.asarray(f0_list, dtype=np.float64).copy()
    f0_min, f0_max = 50.0, 1100.0
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    uv = f0 == 0
    if np.any(~uv):
        try:
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        except Exception:  # 与 pipeline 的 try/except 行为一致
            pass
    f0bak = f0.copy()
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1] = 1.0
    f0_mel[f0_mel > 255] = 255.0
    coarse = np.rint(f0_mel).astype(np.int64)
    return coarse, f0bak.astype(np.float32)


def main() -> int:
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    official, official_path = load_official_mel_module(args.rvc_root)
    if official is None:
        print(f"[ref][warn] 未找到官方 {official_path}，改用等价实现（公式一致）")
    else:
        print(f"[ref] 官方 mel_processing：{official_path}")

    wav_path = args.wav
    if not wav_path:
        candidates = [
            os.path.join(default_voc_root(), "out", "rvc_train", "heldout_48k.wav"),
            os.path.join(args.rvc_root, "rvc_cpp", "out", "ref", "ab_compare", "ako", "python_run1.wav"),
        ]
        wav_path = next((path for path in candidates if os.path.isfile(path)), "")
    source, source_sr, source_desc = load_source_audio(wav_path)
    print(f"[ref] 源音频：{source_desc} sr={source_sr} samples={source.shape[0]} "
          f"duration={source.shape[0] / source_sr:.2f}s min={source.min():.4f} max={source.max():.4f}")

    params = {
        "source": source_desc,
        "source_sample_rate": source_sr,
        "frame_rate": 100,
        "sample_rates": {},
    }

    for sample_rate in TARGET_SAMPLE_RATES:
        config = official_config(args.rvc_root, sample_rate)
        audio = resample_to(source, source_sr, sample_rate)
        hop = config["hop_length"]
        n_fft = config["filter_length"]
        n_mels = config["n_mel_channels"]
        frames = int(audio.shape[0] // hop)
        print(f"\n[ref] === {sample_rate} Hz：n_fft={n_fft} win={config['win_length']} hop={hop} "
              f"n_mels={n_mels} fmax={config['mel_fmax']}  frames=floor(N/hop)={frames} "
              f"（config={config['config_path'] or '内置表'}）")

        save_bin(out_dir, f"audio_{sample_rate // 1000}k", audio)
        save_bin(out_dir, f"mel_basis_ref_{sample_rate // 1000}k", mel_filterbank(sample_rate, config))

        mel_f32 = official_log_mel(official, audio, sample_rate, config, torch.float32)
        mel_f64 = official_log_mel(official, audio, sample_rate, config, torch.float64)
        mel_exact = official_log_mel_exact_window(official, audio, sample_rate, config)
        if tuple(mel_f32.shape) != (n_mels, frames) or \
                tuple(mel_f64.shape) != (n_mels, frames) or \
                tuple(mel_exact.shape) != (n_mels, frames):
            raise SystemExit(f"[ref][FATAL] {sample_rate} Hz mel 帧数不符：{mel_f32.shape} / "
                             f"{mel_f64.shape} / {mel_exact.shape}，期望 {(n_mels, frames)}")
        diff = float(np.abs(mel_f32 - mel_f64).max())
        diff_exact = float(np.abs(mel_f32 - mel_exact).max())
        print(f"[ref] 官方 f32 vs 官方 f64（同 float32 窗）mel max_abs={diff:.3e}（官方自身 fp32 噪声）")
        print(f"[ref] 官方 f32 vs 精确公式（double 窗）mel max_abs={diff_exact:.3e}")
        save_bin(out_dir, f"mel_ref_f32_{sample_rate // 1000}k", mel_f32)
        save_bin(out_dir, f"mel_ref_f64_{sample_rate // 1000}k", mel_f64)
        save_bin(out_dir, f"mel_ref_exact_{sample_rate // 1000}k", mel_exact)

        segment_samples = SEGMENT_SAMPLES[sample_rate]
        segment_frames = segment_samples // hop
        offset = min(int(0.2 * sample_rate), max(0, audio.shape[0] - segment_samples))
        yhat = audio[offset:offset + segment_samples]
        if yhat.shape[0] != segment_samples:
            raise SystemExit(f"[ref][FATAL] {sample_rate} Hz 音频太短，无法切 {segment_samples} 样本段")
        yhat_mel = official_log_mel(official, yhat, sample_rate, config, torch.float32)
        yhat_mel64 = official_log_mel(official, yhat, sample_rate, config, torch.float64)
        yhat_mel_exact = official_log_mel_exact_window(official, yhat, sample_rate, config)
        if tuple(yhat_mel.shape) != (n_mels, segment_frames) or \
                tuple(yhat_mel64.shape) != (n_mels, segment_frames) or \
                tuple(yhat_mel_exact.shape) != (n_mels, segment_frames):
            raise SystemExit(f"[ref][FATAL] {sample_rate} Hz y_hat mel 帧数 {yhat_mel.shape} / "
                             f"{yhat_mel64.shape} / {yhat_mel_exact.shape} != {(n_mels, segment_frames)}")
        print(f"[ref] y_hat 段：offset={offset} samples={segment_samples} → {segment_frames} 帧 @hop={hop}")
        save_bin(out_dir, f"yhat_audio_{sample_rate // 1000}k", yhat)
        save_bin(out_dir, f"yhat_mel_ref_f32_{sample_rate // 1000}k", yhat_mel)
        save_bin(out_dir, f"yhat_mel_ref_f64_{sample_rate // 1000}k", yhat_mel64)
        save_bin(out_dir, f"yhat_mel_ref_exact_{sample_rate // 1000}k", yhat_mel_exact)

        params["sample_rates"][str(sample_rate)] = {
            "n_fft": n_fft,
            "win_length": config["win_length"],
            "hop_length": hop,
            "n_mels": n_mels,
            "fmin": config["mel_fmin"],
            "fmax": config["mel_fmax"],
            "center": False,
            "frames": frames,
            "segment_version": SEGMENT_VERSION[sample_rate],
            "segment_samples": segment_samples,
            "segment_frames": segment_frames,
            "yhat_offset": offset,
        }

    # 固定 f0 序列 → coarse/fine 参考（C++ 测试里硬编码这些期望值；本文件留档/可复查）。
    pitch_cases = [
        [0, 0, 100, 1100, 50, 300.5, 0, 55, 2000, 49.9, 700, 0],
        [120, 130, 140, 150],
        [0, 0, 0],
        [0, 220.25, 0, 0, 330.75, 0],
    ]
    params["pitch_cases"] = []
    with open(os.path.join(out_dir, "pitch_ref.txt"), "w", encoding="utf-8") as stream:
        for case in pitch_cases:
            coarse, fine = pitch_from_f0(case)
            stream.write("f0=" + ",".join(f"{v:g}" for v in case) + "\n")
            stream.write("coarse=" + ",".join(str(int(v)) for v in coarse) + "\n")
            stream.write("fine=" + ",".join(f"{float(v):.9g}" for v in fine) + "\n\n")
            params["pitch_cases"].append({
                "f0": case,
                "coarse": [int(v) for v in coarse],
                "fine": [float(v) for v in fine],
            })
            print(f"[ref] pitch f0={case} -> coarse={coarse.tolist()} fine={fine.tolist()}")

    with open(os.path.join(out_dir, "params.json"), "w", encoding="utf-8") as stream:
        json.dump(params, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"\n[ref] 完成：{out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
