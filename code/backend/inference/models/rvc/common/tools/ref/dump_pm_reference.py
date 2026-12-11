#!/usr/bin/env python3
"""导出 RVC pm（Praat AC）方法的参考 f0，供 rvc_test_pm 逐帧对拍。

背景：
  RVC 官方 pm 分支（infer/vc/pipeline.py::get_f0）调用
    parselmouth.Sound(x, 16000).to_pitch_ac(time_step=0.01,
        voicing_threshold=0.6, pitch_floor=50, pitch_ceiling=1100)
  本工程用 C++ 移植（code/backend/inference/models/rvc/common/src/models/pm.cpp）替代之；本脚本用
  parselmouth（Praat 本体，parselmouth 0.4.7）生成参考张量，验证移植的逐帧一致性。
  本机 parselmouth 位于 RVC 仓库的 pixi 参考环境：
    Retrieval-based-Voice-Conversion-WebUI/rvc_cpp/tools/refenv/.pixi/envs/default/python.exe

用法（在 voc 工作区根目录）：
  <refenv-python> code/backend/inference/models/rvc/common/tools/ref/dump_pm_reference.py \
      --out out/tmp/rvc_pm_ref/refs [--speech gsv_cpp/input/ref/ref.wav]

产物（--out 目录下）：
  <name>.wav        16-bit PCM WAV（信号先量化到 int16 再写；C++ 侧 load_wav 按 /32768 读回，
                    因此两侧输入逐位一致）
  <name>.pm_f0.f32  parselmouth selected_array["frequency"]（float32 小端；0 = 清音）
  <name>.meta.json  帧数/参数/峰值
  index.json        所有用例清单
  speech16k.wav     用于 RVC 端到端 A/B 的真实语音（16 kHz 单声道 PCM16）

注意：参考 f0 是「未做 p_len 居中补零」的 Praat 原始帧序列；官方 pipeline 的
pad/uv 插值/移调/粗量化在 C++ pipeline 内完成，与本脚本无关。
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

SR = 16000
TIME_STEP = 0.01
PITCH_FLOOR = 50.0
PITCH_CEILING = 1100.0
VOICING_THRESHOLD = 0.6


def write_wav_pcm16(path: Path, samples: np.ndarray) -> np.ndarray:
    """把 [-1,1] 浮点信号量化成 int16 PCM WAV，返回量化后的浮点值（= C++ load_wav 的结果）。"""
    quantized = np.clip(np.rint(samples.astype(np.float64) * 32768.0), -32768.0, 32767.0)
    pcm = quantized.astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())
    return pcm.astype(np.float64) / 32768.0


def harmonic_complex(f0: np.ndarray, amplitudes: list[float], phase0: float = 0.0) -> np.ndarray:
    phase = 2.0 * np.pi * np.cumsum(f0) / SR
    signal = np.zeros_like(f0)
    for index, amplitude in enumerate(amplitudes, start=1):
        signal += amplitude * np.sin(index * phase + phase0 * index)
    return signal


def synth_signals() -> dict[str, np.ndarray]:
    """构造覆盖清音/浊音/倍频/扫频的合成用例。"""
    signals: dict[str, np.ndarray] = {}

    # 1) 220 Hz 正弦 + 二次谐波，前 0.5 s 静音（检查起止与清浊判决）
    t = np.arange(int(2.0 * SR)) / SR
    sine = 0.30 * np.sin(2.0 * np.pi * 220.0 * t) + 0.06 * np.sin(2.0 * np.pi * 440.0 * t)
    sine[: int(0.5 * SR)] = 0.0
    signals["sine_220"] = sine

    # 2) 120 Hz 谐波复合（低音区，检查低音候选与路径）
    f0 = np.full(int(2.0 * SR), 120.0)
    signals["harm_120"] = 0.18 * harmonic_complex(f0, [1.0, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6])

    # 3) 100→400 Hz 对数扫频（检查帧内/帧间跟踪，含移调前的原始 Hz）
    t3 = np.arange(int(3.0 * SR)) / SR
    f0_chirp = 100.0 * np.power(4.0, t3 / t3[-1])
    signals["chirp_100_400"] = 0.20 * harmonic_complex(f0_chirp, [1.0, 1 / 2, 1 / 3])

    # 4) 150 Hz 但只含 2、3 次谐波（检查 octaveCost 是否抑制倍频误判）
    f0_oct = np.full(int(2.0 * SR), 150.0)
    signals["harm_missing_fundamental"] = 0.20 * harmonic_complex(f0_oct, [0.0, 1.0, 0.7])

    # 5) 白噪声（应为绝大部分清音）
    rng = np.random.default_rng(20261123)
    signals["noise"] = 0.10 * rng.standard_normal(int(2.0 * SR))

    # 6) 全静音
    signals["silence"] = np.zeros(int(1.0 * SR))

    # 7) 半秒 200 Hz 方波式偶次谐波 + 半秒清音，检查清浊边界
    half = int(0.5 * SR)
    t7 = np.arange(int(1.5 * SR)) / SR
    mixed = 0.25 * harmonic_complex(np.full(t7.size, 200.0), [1.0, 1 / 2, 1 / 3])
    mixed[half : half + half] = 0.0
    signals["voiced_unvoiced_mix"] = mixed
    return signals


def load_speech_reference(path: Path) -> np.ndarray | None:
    """把真实语音读成 16 kHz 单声道；用 librosa（RVC refenv 已装）。取前 4 秒。"""
    if not path.is_file():
        print(f"[skip] 找不到语音参考：{path}")
        return None
    import librosa

    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    if audio.size > 4 * SR:
        audio = audio[: 4 * SR]
    # 归一化到 0.5 峰值，避免 16-bit 量化前的削波
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio / peak * 0.5
    return audio.astype(np.float64)


def praat_f0(samples: np.ndarray) -> np.ndarray:
    """调用 parselmouth（Praat）求 f0；返回 selected_array["frequency"]（float64）。"""
    import parselmouth

    sound = parselmouth.Sound(samples.astype(np.float64), SR)
    pitch = sound.to_pitch_ac(
        time_step=TIME_STEP,
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING,
        voicing_threshold=VOICING_THRESHOLD,
    )
    return np.asarray(pitch.selected_array["frequency"], dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="out/tmp/rvc_pm_ref/refs")
    parser.add_argument("--speech", default="gsv_cpp/input/ref/ref.wav")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    signals = synth_signals()
    speech = load_speech_reference(Path(args.speech).resolve())
    if speech is not None:
        signals["speech_ref"] = speech

    index: list[dict] = []
    for name, raw in signals.items():
        wav_path = out_dir / f"{name}.wav"
        samples = write_wav_pcm16(wav_path, raw)
        f0 = praat_f0(samples)
        (out_dir / f"{name}.pm_f0.f32").write_bytes(f0.astype("<f4").tobytes())
        voiced = int(np.count_nonzero(f0 > 0.0))
        meta = {
            "name": name,
            "samples": int(samples.size),
            "frames": int(f0.size),
            "voiced": voiced,
            "peak": float(np.max(np.abs(samples))) if samples.size else 0.0,
            "params": {
                "time_step": TIME_STEP,
                "pitch_floor": PITCH_FLOOR,
                "pitch_ceiling": PITCH_CEILING,
                "voicing_threshold": VOICING_THRESHOLD,
            },
        }
        (out_dir / f"{name}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        index.append(meta)
        print(f"[ref] {name}: samples={meta['samples']} frames={meta['frames']} "
              f"voiced={voiced} peak={meta['peak']:.3f}")

    if speech is not None:
        write_wav_pcm16(out_dir / "speech16k.wav", speech)

    (out_dir / "index.json").write_text(
        json.dumps({"cases": index, "sampling_rate": SR}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[ref] 完成：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
