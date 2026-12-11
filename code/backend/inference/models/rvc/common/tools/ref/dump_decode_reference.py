#!/usr/bin/env python3
"""生成多格式输入解码的参考数据（PyAV/ffmpeg 独立解码器），供 rvc_test_audio_decode 对拍。

背景：RVC 推理输入多格式（审计 P1-2）——WAV 走内置读取器（数值不变），flac/mp3/m4a/aac 等
走 Windows Media Foundation（MF）动态加载解码。本脚本用 PyAV（ffmpeg）生成测试素材并解码出
权威 float32 参考，验证 MF 解码器：
  - 无损（wav/flac）：必须与 PyAV 解码逐位一致（MF 请求 PCM16 输出，与 WAV 路径同口径）；
  - 有损（mp3/m4a/aac）：比较 0 延迟 SNR 与最佳对齐 SNR（编码器 delay / decoder priming）。

用法（在 voc 工作区根目录；PyAV 在 gsv_cpp/out/pyenv/venv）：
  <gsv-pyenv-python> code/backend/inference/models/rvc/common/tools/ref/dump_decode_reference.py \
      --out out/tmp/rvc_decode_refs [--master <16k wav>]

产物：<out>/index.json + 各素材 + <name>.ref.f32（PyAV 解码：s16 mono native sr → /32768）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.signal

VOC = None  # 运行时解析


def read_wav_pcm16(path: Path):
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="int16", always_2d=True)
    return data[:, 0].copy(), int(sr)


def write_wav_pcm16(path: Path, samples: np.ndarray, sr: int):
    import soundfile as sf

    sf.write(str(path), samples.astype(np.int16), sr, subtype="PCM_16")


def encode_av(path: Path, codec: str, samples: np.ndarray, sr: int, bit_rate: int | None = None):
    """用 PyAV（ffmpeg 编码器）把 s16 单声道 PCM 编码成目标容器。"""
    import av

    container = av.open(str(path), "w", format=None)
    stream = container.add_stream(codec, rate=sr)
    stream.layout = "mono"
    if bit_rate is not None:
        stream.bit_rate = bit_rate
    target_format = stream.codec_context.format.name
    resampler = av.AudioResampler(format=target_format, layout="mono", rate=sr)
    frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = sr
    frame.pts = 0
    for resampled in resampler.resample(frame):
        for packet in stream.encode(resampled):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


def decode_av(path: Path):
    """PyAV 解码为 s16 单声道 + native sr，返回 (float32 /32768, sr)。"""
    import av

    container = av.open(str(path))
    stream = container.streams.audio[0]
    sr = int(stream.codec_context.sample_rate or 0)
    chunks = []
    resampler = None
    for frame in container.decode(stream):
        if resampler is None:
            if sr == 0:
                sr = int(frame.sample_rate or 0)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for out in resampler.resample(frame):
            arr = out.to_ndarray()
            chunks.append(np.asarray(arr).reshape(-1))
    for out in resampler.resample(None):
        arr = out.to_ndarray()
        chunks.append(np.asarray(arr).reshape(-1))
    container.close()
    if not chunks:
        raise RuntimeError(f"PyAV 解码为空: {path}")
    pcm = np.concatenate(chunks).astype(np.int16)
    return pcm.astype(np.float64) / 32768.0, sr


def main() -> int:
    global VOC
    default_voc = next(p.parent for p in Path(__file__).resolve().parents if p.name == "code" and (p / "CMakeLists.txt").is_file())
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", default=str(default_voc))
    parser.add_argument("--out", default="out/tmp/rvc_decode_refs")
    parser.add_argument("--master", default="",
                        help="可选母带（任意采样率/单声道或多声道 WAV；默认自动找）")
    args = parser.parse_args()

    voc = Path(args.voc_root).resolve()
    VOC = voc
    out_dir = (Path.cwd() / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    master = None
    if args.master:
        master = (Path.cwd() / args.master).resolve() if not Path(args.master).is_absolute() else Path(args.master)
    else:
        for candidate in (
            voc / "out/tmp/rvc_pm_ref/refs/speech16k.wav",
            voc / "gsv_cpp/input/ref/ref.wav",
        ):
            if candidate.is_file():
                master = candidate
                break
    if master is None or not master.is_file():
        print("[decode-ref] 找不到母带（用 --master 指定任意 WAV）", file=sys.stderr)
        return 2

    import soundfile as sf

    raw, raw_sr = sf.read(str(master), dtype="float64", always_2d=True)
    mono = raw.mean(axis=1)
    if raw_sr != 16000:
        gcd = int(np.gcd(raw_sr, 16000))
        mono = scipy.signal.resample_poly(mono, 16000 // gcd, raw_sr // gcd)
    samples16 = np.clip(np.rint(mono * 32768.0), -32768, 32767).astype(np.int16)
    sr16 = 16000
    peak = float(np.max(np.abs(samples16))) / 32768.0
    print(f"[decode-ref] 母带：{master}（{raw_sr} Hz → 16 kHz，{samples16.size} 采样，峰值 {peak:.3f}）")

    # 44.1 kHz 版本（MP3/AAC 的标准采样率；MF 对 MPEG-2.5 的 16 kHz MP3 支持不可靠）
    sr44 = 44100
    samples44 = scipy.signal.resample_poly(samples16.astype(np.float64), 441, 160)
    samples44 = np.clip(np.rint(samples44), -32768, 32767).astype(np.int16)
    if samples44.size != int(round(samples16.size * sr44 / sr16)):
        print(f"[decode-ref] 警告：重采样长度 {samples44.size}", file=sys.stderr)

    cases = []

    def add(name: str, filename: str, exact: bool, produce):
        path = out_dir / filename
        produce(path)
        ref, sr = decode_av(path)
        ref_path = out_dir / f"{name}.ref.f32"
        ref.astype("<f4").tofile(ref_path)
        cases.append(
            {
                "name": name,
                "file": filename,
                "ref": ref_path.name,
                "sample_rate": int(sr),
                "frames": int(ref.size),
                "exact": bool(exact),
            }
        )
        print(f"[decode-ref] {name:<18} {filename:<22} frames={ref.size:<7} sr={sr} exact={exact}")

    # 16 kHz：WAV 与无损 FLAC（母带已统一成 16k 单声道 PCM16）
    add("wav_16k", "speech16k.wav", True, lambda p: write_wav_pcm16(p, samples16, sr16))
    add("flac_16k", "speech16k.flac", True,
        lambda p: __import__("soundfile").write(str(p), samples16, sr16, format="FLAC",
                                                subtype="PCM_16"))

    # 44.1 kHz：WAV / FLAC（无损）+ MP3 / M4A(AAC) / AAC(ADTS)（有损）
    add("wav_44k", "speech44k.wav", True, lambda p: write_wav_pcm16(p, samples44, sr44))
    add("flac_44k", "speech44k.flac", True,
        lambda p: __import__("soundfile").write(str(p), samples44, sr44, format="FLAC",
                                                subtype="PCM_16"))
    add("mp3_44k", "speech44k.mp3", False,
        lambda p: encode_av(p, "libmp3lame", samples44, sr44, bit_rate=192_000))
    add("m4a_44k", "speech44k.m4a", False,
        lambda p: encode_av(p, "aac", samples44, sr44, bit_rate=192_000))
    try:
        add("aac_44k", "speech44k.aac", False,
            lambda p: encode_av(p, "aac", samples44, sr44, bit_rate=192_000))
    except Exception as error:  # ADTS 容器在部分 PyAV 构建里不可写
        print(f"[decode-ref] 跳过 aac(ADTS)：{error}", file=sys.stderr)

    # 独立解码器交叉校验：soundfile（libsndfile）对无损格式应与 PyAV 逐位一致
    import soundfile as sf

    for name in ("wav_16k", "flac_16k", "wav_44k", "flac_44k"):
        entry = next(c for c in cases if c["name"] == name)
        data, sr = sf.read(str(out_dir / entry["file"]), dtype="int16", always_2d=True)
        pcm = data[:, 0]
        ref = np.fromfile(out_dir / entry["ref"], dtype="<f4").astype(np.float64)
        same = pcm.size == ref.size and np.array_equal(pcm.astype(np.float64) / 32768.0, ref)
        print(f"[decode-ref] 交叉校验 {name}: soundfile vs PyAV {'逐位一致' if same else '不一致'}")
        entry["soundfile_identical"] = bool(same)

    index = {
        "note": "PyAV/ffmpeg 独立解码参考（s16 mono native sr → /32768）",
        "master": str(master),
        "cases": cases,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    print(f"[decode-ref] 完成：{out_dir}（{len(cases)} 个用例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
