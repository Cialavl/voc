#!/usr/bin/env python3
"""生成「官方输入重采样路径」的 16 kHz 参考，用于 rvc_test_norm_pcm16 的 resample_ffmpeg 用例。

官方 RVC 推理的输入解码走 infer/audio.py::_load_audio_ffmpeg：
    ffmpeg.input(file, threads=0).output("-", format="f32le", acodec="pcm_f32le",
                                         ac=1, ar=16000).run(cmd=["ffmpeg", "-nostdin"], ...)
即「ffmpeg 解码时直接 -ar 16000」，重采样器是 ffmpeg 内置 swresample（非 soxr，除非打包的
ffmpeg 开了 libsoxr）。本脚本用同一组参数生成参考 float32 原始样本，供 C++ 侧对比
core::resample_inference_input 的原生多相输入滤波器（审计 #18 的数值证据）。

产物（--out 目录）：
    input_<rate>.wav        源采样率测试输入（单声道 PCM16；由 --source 转出）
    input_<rate>_16k_ref.f32 官方 ffmpeg 路径的 16 kHz float32 小端原始样本
    resample_refs.txt       文件清单 + 采样数 + md5（证据）
    resample_refs.json      同上（机器可读）

用法：
    python dump_resample_reference.py --source in.wav --out out/tmp/rvc_resample_refs
    $env:RVC_RESAMPLE_REF_DIR = "out/tmp/rvc_resample_refs"; out/bin/rvc_test_norm_pcm16.exe

ffmpeg 查找顺序：--ffmpeg 参数 > 环境变量 FFMPEG > PATH 里的 ffmpeg > 工作区
<voc>/out/pyenv/source_tools/bin/ffmpeg.exe。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_FFMPEG = Path(__file__).resolve().parents[7] / "out" / "pyenv" / "source_tools" / "bin" / "ffmpeg.exe"


def find_ffmpeg(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("FFMPEG"):
        candidates.append(Path(os.environ["FFMPEG"]))
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    candidates.append(WORKSPACE_FFMPEG)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("找不到 ffmpeg：用 --ffmpeg 指定，或设置 FFMPEG 环境变量")


def run(command: list[str], capture_stdout: bool = False) -> bytes:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "命令失败：%s\n%s" % (" ".join(command), result.stderr.decode("utf-8", "replace"))
        )
    return result.stdout if capture_stdout else b""


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="任意采样率的源音频（wav/flac/...）")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument(
        "--rates",
        default="44100,48000",
        help="要生成的各种源采样率（逗号分隔，默认 44100,48000）",
    )
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg.exe 路径（默认自动查找）")
    args = parser.parse_args(argv)

    ffmpeg = find_ffmpeg(args.ffmpeg)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.source).resolve()
    if not source.is_file():
        raise FileNotFoundError("源音频不存在：%s" % source)
    rates = [int(item) for item in args.rates.split(",") if item.strip()]

    entries: list[dict[str, object]] = []
    # 1) 生成各采样率的测试输入（单声道 PCM16，避免解码器差异影响对比的输入一致性）。
    for rate in rates:
        input_wav = out / ("input_%d.wav" % rate)
        run(
            [
                str(ffmpeg),
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-c:a",
                "pcm_s16le",
                str(input_wav),
            ]
        )

    # 2) 官方 16 kHz 路径（与 infer/audio.py::_load_audio_ffmpeg 同参数），落 float32 原始样本。
    for rate in rates:
        input_wav = out / ("input_%d.wav" % rate)
        reference = out / ("input_%d_16k_ref.f32" % rate)
        raw = run(
            [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_wav),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-",
            ],
            capture_stdout=True,
        )
        reference.write_bytes(raw)
        entries.append(
            {
                "input": input_wav.name,
                "reference": reference.name,
                "source_rate": rate,
                "target_rate": 16000,
                "reference_samples": len(raw) // 4,
                "reference_md5": md5_bytes(raw),
            }
        )

    manifest = {
        "source": str(source),
        "ffmpeg": str(ffmpeg),
        "ffmpeg_version": subprocess.run(
            [str(ffmpeg), "-version"], capture_output=True, text=True, check=False
        ).stdout.splitlines()[0],
        "entries": entries,
    }
    (out / "resample_refs.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["# ffmpeg: %s" % manifest["ffmpeg_version"]]
    for entry in entries:
        lines.append(
            "%-18s %-26s rate=%d->16000 samples=%d md5=%s"
            % (
                entry["input"],
                entry["reference"],
                entry["source_rate"],
                entry["reference_samples"],
                entry["reference_md5"],
            )
        )
    (out / "resample_refs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("参考目录：%s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
