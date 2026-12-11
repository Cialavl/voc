#!/usr/bin/env python3
"""导出实时（rtrvc.py）pm f0 的参考数据，供 rvc_test_realtime_pm 逐块对拍。

官方实现路径：infer/rtrvc.py::RVC.get_f0 的 pm 分支（含 get_f0_post）。
本脚本不加载模型（RVC.__new__ 绕过 __init__，只填 get_f0/get_f0_post 需要的属性），
直接调用官方代码，保证参数（floor=65、pad 370/371、p_len、uv 插值、移调、粗量化）与
RVCRealtimeVST worker 完全一致。

用法（在 voc 工作区根目录）：
  <refenv-python> code/backend/inference/models/rvc/common/tools/ref/dump_realtime_pm_reference.py \
      --rvc-root Retrieval-based-Voice-Conversion-WebUI \
      --out out/tmp/rvc_realtime_pm/refs [--speech <16k wav>]

产物（--out）：
  index.json              用例列表（name / key_shift / window）
  <name>.in.f32           输入窗口（16 kHz float32）
  <name>.coarse.i64       官方 get_f0_post 的粗量化桶
  <name>.fine.f32         官方 get_f0_post 的 fine（Hz，已 uv 插值 + 移调）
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

BLOCK_FRAMES_16K = 1600   # 100 ms @ 16 kHz host（worker config sample_rate=16000, block_ms=100）


def load_official_rvc(rvc_root: Path):
    """import infer/rtrvc.py 并构造一个只填 f0 相关属性的实例（不加载模型）。"""
    sys.path.insert(0, str(rvc_root))
    os.chdir(rvc_root)
    # RVC 的 configs.config 会解析进程 argv；先清空（与 rvc_worker.py 一致）
    sys.argv = [sys.argv[0]]
    from infer import rtrvc  # noqa: E402

    obj = rtrvc.RVC.__new__(rtrvc.RVC)
    obj.f0_min = 50
    obj.f0_max = 1100
    obj.f0_mel_min = 1127.0 * np.log(1.0 + obj.f0_min / 700.0)
    obj.f0_mel_max = 1127.0 * np.log(1.0 + obj.f0_max / 700.0)
    obj.device = torch.device("cpu")
    obj.is_half = False
    return obj


def official_pm_f0(obj, audio: np.ndarray, key_shift: float):
    """调官方 rtrvc.RVC.get_f0(..., method="pm")。"""
    x = torch.from_numpy(audio.astype(np.float32))
    coarse, fine = obj.get_f0(x, key_shift, method="pm")
    return (
        np.asarray(coarse.detach().cpu().numpy(), dtype=np.int64).reshape(-1),
        np.asarray(fine.detach().cpu().numpy(), dtype=np.float32).reshape(-1),
    )


def write_case(out_dir: Path, entries: list, name: str, audio: np.ndarray, key_shift: float, obj):
    coarse, fine = official_pm_f0(obj, audio, key_shift)
    np.ascontiguousarray(audio.astype(np.float32)).tofile(out_dir / (name + ".in.f32"))
    np.ascontiguousarray(coarse.astype("<i8")).tofile(out_dir / (name + ".coarse.i64"))
    np.ascontiguousarray(fine.astype("<f4")).tofile(out_dir / (name + ".fine.f32"))
    entries.append(
        {
            "name": name,
            "key_shift": float(key_shift),
            "window": int(audio.size),
            "frames": int(fine.size),
        }
    )
    print(f"[ref-rtpm] {name}: window={audio.size} frames={fine.size} key_shift={key_shift}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", default="Retrieval-based-Voice-Conversion-WebUI")
    parser.add_argument("--out", default="out/tmp/rvc_realtime_pm/refs")
    parser.add_argument("--speech", default="", help="16 kHz 单声道 WAV（默认自动找 gsv 参考音并重采样）")
    parser.add_argument("--blocks", type=int, default=8, help="流式用例的块数（100 ms/块）")
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rvc_root = Path(args.rvc_root).resolve()
    # load_official_rvc 会 chdir 到 RVC 根目录，先把素材路径解析成绝对路径
    workspace = Path.cwd()
    speech_override = Path(args.speech).resolve() if args.speech else None
    obj = load_official_rvc(rvc_root)

    # 16 kHz 语音素材：优先 --speech，否则用 gsv_cpp 参考音重采样
    speech = np.zeros(0, dtype=np.float32)
    speech_path = speech_override
    if speech_path is None:
        candidate = workspace / "gsv_cpp" / "input" / "ref" / "ref.wav"
        if candidate.is_file():
            speech_path = candidate
    if speech_path is not None and speech_path.is_file():
        import librosa
        audio, _ = librosa.load(str(speech_path), sr=16000, mono=True)
        speech = audio.astype(np.float32)
        peak = float(np.max(np.abs(speech))) if speech.size else 0.0
        if peak > 0:
            speech = (speech / peak * 0.5).astype(np.float32)
        print(f"[ref-rtpm] 语音素材：{speech_path}（{speech.size} 采样 @16k）")
    else:
        # 合成类语音（与 dump_realtime_reference.py 同公式，16 kHz）
        count = BLOCK_FRAMES_16K * args.blocks
        t = np.arange(count, dtype=np.float64) / 16000.0
        f0 = 150.0 + 45.0 * np.sin(2.0 * np.pi * 0.9 * t) + 15.0 * np.sin(2.0 * np.pi * 0.31 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / 16000.0
        speech = (
            0.34 * np.sin(phase) + 0.16 * np.sin(2.0 * phase + 0.4) + 0.07 * np.sin(3.0 * phase + 1.2)
        ).astype(np.float32)
        print(f"[ref-rtpm] 合成素材：{speech.size} 采样")

    window = BLOCK_FRAMES_16K + 800  # rtrvc.py: f0_extractor_frame = block_frame_16k + 800
    entries: list = []

    # ---- 用例 A：流式逐块（与引擎 infer() 完全相同的窗口：最后 window 个采样，前面补零）----
    stream_windows: list = []
    for block in range(args.blocks):
        end = (block + 1) * BLOCK_FRAMES_16K
        start = end - window
        chunk = np.zeros(window, dtype=np.float32)
        valid_start = max(0, start)
        if valid_start < end and valid_start < speech.size:
            count = min(end, speech.size) - valid_start
            chunk[window - (end - valid_start) : window - (end - valid_start) + count] = speech[
                valid_start : valid_start + count
            ]
        key_shift = 12.0  # 官方 worker 默认 pitch=12（VST 默认参数）
        write_case(out_dir, entries, f"stream_b{block:02d}", chunk, key_shift, obj)
        stream_windows.append(chunk)

    # ---- 用例 B：不同移调（同窗口）----
    base = stream_windows[min(len(stream_windows) - 1, 2)]
    for key_shift in (-5.0, 0.0, 7.0, 12.0):
        write_case(out_dir, entries, f"shift_{int(key_shift):+d}", base, key_shift, obj)

    # ---- 用例 C：纯音（220 Hz）+ 静音，覆盖清浊边界 ----
    t = np.arange(window, dtype=np.float64) / 16000.0
    tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    tone[: window // 3] = 0.0
    write_case(out_dir, entries, "tone_220", tone, 12.0, obj)
    write_case(out_dir, entries, "silence", np.zeros(window, dtype=np.float32), 12.0, obj)

    (out_dir / "index.json").write_text(
        json.dumps({"cases": entries, "sampling_rate": 16000}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[ref-rtpm] 完成：{out_dir}（{len(entries)} 个用例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
