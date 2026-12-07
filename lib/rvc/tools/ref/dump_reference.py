#!/usr/bin/env python3
"""导出 RVC 推理各阶段的参考张量，供 C++ 引擎做逐层数值对齐。

用法（在仓库根目录，pixi 参考环境）：
  pixi run --manifest-path rvc_cpp/tools/refenv/pixi.toml python rvc_cpp/tools/ref/dump_reference.py \
      --out rvc_cpp/out/ref

产物：
  out/ref/input.bin          16k float32 合成语音输入
  out/ref/<stage>.bin        各阶段张量（little-endian）
  out/ref/manifest.json      每个张量的 shape/dtype
  out/ref/checkpoint.txt     Python 侧读取 .pth 的结构摘要（对照 C++ probe）

固定随机源：输入信号用 numpy seed，模型噪声用 torch seed，保证可重复。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", default=".", help="RVC 仓库根目录")
    parser.add_argument("--out", default="rvc_cpp/out/ref", help="输出目录")
    parser.add_argument("--model", default="assets/pretrained_v2/f0G48k.pth")
    parser.add_argument("--rmvpe", default="assets/rmvpe/rmvpe.pt")
    parser.add_argument("--index", default="rvc_cpp/out/ref/index/test.index",
                        help="可选：带索引 pipeline 参考用的 faiss 索引")
    parser.add_argument("--hubert", default="assets/hubert_base")
    parser.add_argument("--seconds", type=float, default=3.2)
    parser.add_argument("--seed", type=int, default=20261121)
    return parser.parse_args()


def synth_input(seconds: float, seed: int) -> np.ndarray:
    """合成一段带基频轮廓的类语音信号（16 kHz float32）；与 C++ 侧用同一公式。"""
    sample_rate = 16000
    count = int(seconds * sample_rate)
    t = np.arange(count, dtype=np.float64) / sample_rate
    f0 = 140.0 + 55.0 * np.sin(2.0 * np.pi * 1.3 * t) + 20.0 * np.sin(2.0 * np.pi * 0.37 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    signal = (
        0.35 * np.sin(phase)
        + 0.18 * np.sin(2.0 * phase + 0.3)
        + 0.08 * np.sin(3.0 * phase + 1.1)
    )
    signal *= 0.6 + 0.4 * np.sin(2.0 * np.pi * 2.2 * t)
    rng = np.random.default_rng(seed)
    signal += 0.004 * rng.standard_normal(count)
    return signal.astype(np.float32)


def save_tensor(out_dir: Path, manifest: dict, name: str, value, dtype: str | None = None) -> None:
    """把张量写成裸二进制（little-endian），形状记进 manifest。"""
    if isinstance(value, torch.Tensor):
        value = value.detach().to("cpu").contiguous().numpy()
    value = np.ascontiguousarray(value)
    target_dtype = dtype or str(value.dtype)
    if target_dtype.startswith("float") and value.dtype != np.float32:
        value = value.astype(np.float32)
        target_dtype = "float32"
    if target_dtype.startswith("int") and value.dtype != np.int64:
        value = value.astype(np.int64)
        target_dtype = "int64"
    value.tofile(out_dir / (name + ".bin"))
    manifest[name] = {"shape": list(value.shape), "dtype": target_dtype}


def save_checkpoint_summary(out_dir: Path, model_path: Path) -> None:
    """用 Python torch 读一遍 .pth，输出结构摘要（C++ probe 的对照基线）。"""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    lines = []
    lines.append("top_level_keys=" + ",".join(str(k) for k in checkpoint.keys()))
    lines.append("config=" + repr(checkpoint.get("config")))
    lines.append("f0=" + repr(checkpoint.get("f0")))
    lines.append("version=" + repr(checkpoint.get("version")))
    lines.append("sr=" + repr(checkpoint.get("sr")))
    lines.append("weight_count=" + str(len(checkpoint["weight"])))
    for key in sorted(checkpoint["weight"].keys())[:8]:
        lines.append("weight %s shape=%s dtype=%s" % (key, tuple(checkpoint["weight"][key].shape), checkpoint["weight"][key].dtype))
    (out_dir / "checkpoint.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def f0_to_pitch(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """复刻 infer/vc/pipeline.py::get_f0 的 coarse/fine 转换（f0_up_key=0）。"""
    f0 = f0.copy()
    uv = f0 == 0
    if np.any(~uv):
        f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    f0bak = f0.copy()
    f0_min, f0_max = 50, 1100
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)
    f0_mel = 1127 * np.log(1 + f0 / 700)
    above = f0_mel > 0
    f0_mel[above] = (f0_mel[above] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    f0_coarse = np.rint(f0_mel).astype(np.int64)
    return f0_coarse, f0bak.astype(np.float32)


def main() -> int:
    args = parse_args()
    repo = Path(args.rvc_root).resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    # infer/vc/pipeline.py 用环境变量定位 rmvpe 模型；参考环境里显式设置
    os.environ.setdefault("rmvpe_root", str(repo / "assets" / "rmvpe"))
    os.environ.setdefault("weight_root", str(repo / "assets" / "weights"))
    os.environ.setdefault("index_root", str(repo / "assets" / "indices"))

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    # ---- 输入信号 ----
    audio = synth_input(args.seconds, args.seed)
    save_tensor(out_dir, manifest, "input_16k", audio, "float32")
    audio_t = torch.from_numpy(audio)

    # ---- 前置高通（与 infer/vc/pipeline.py 的 bh/ah 相同）----
    from scipy import signal as scipy_signal

    bh, ah = scipy_signal.butter(N=5, Wn=48, btype="high", fs=16000)
    hp_audio = scipy_signal.filtfilt(bh, ah, audio.astype(np.float64))
    save_tensor(out_dir, manifest, "hp_16k", hp_audio.astype(np.float32), "float32")

    # ---- HuBERT ----
    from infer.hubert import extract_hubert_features, load_hubert_model

    hubert = load_hubert_model(torch.device("cpu"), is_half=False)
    feats_v1 = extract_hubert_features(hubert, audio_t.view(1, -1), "v1")
    feats_v2 = extract_hubert_features(hubert, audio_t.view(1, -1), "v2")
    save_tensor(out_dir, manifest, "hubert_v1", feats_v1)
    save_tensor(out_dir, manifest, "hubert_v2", feats_v2)
    print("[ref] hubert v1", tuple(feats_v1.shape), "v2", tuple(feats_v2.shape))

    # ---- RMVPE ----
    from infer.rmvpe import RMVPE

    rmvpe = RMVPE(str(repo / args.rmvpe), is_half=False, device="cpu")
    mel = rmvpe.extract_mel(audio_t, center=True)
    hidden = rmvpe.mel2hidden(mel)
    f0 = rmvpe.decode(hidden.squeeze(0).cpu().numpy(), thred=0.03)
    save_tensor(out_dir, manifest, "rmvpe_mel", mel)
    save_tensor(out_dir, manifest, "rmvpe_hidden", hidden)
    save_tensor(out_dir, manifest, "rmvpe_f0", f0.astype(np.float32), "float32")
    print("[ref] rmvpe mel", tuple(mel.shape), "hidden", tuple(hidden.shape), "f0", f0.shape)

    # ---- net_g ----
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    checkpoint = torch.load(repo / args.model, map_location="cpu", weights_only=False)
    config = list(checkpoint["config"])
    config[-3] = int(checkpoint["weight"]["emb_g.weight"].shape[0])
    if_f0 = int(checkpoint.get("f0", 1))
    version = str(checkpoint.get("version", "v1"))
    tgt_sr = int(config[-1])
    classes = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }
    net_g = classes[(version, if_f0)](*config, is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(checkpoint["weight"], strict=False)
    net_g = net_g.float().eval()
    net_g.remove_weight_norm()
    print("[ref] net_g", version, "f0=", if_f0, "sr=", tgt_sr, "config=", config)

    # 特征 x2 与音高
    feats_x2 = F.interpolate(feats_v2.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    p_len = int(feats_x2.shape[1])
    save_tensor(out_dir, manifest, "feats_x2", feats_x2)
    pitch_np, pitchf_np = f0_to_pitch(f0)
    pitch = torch.from_numpy(pitch_np.astype(np.int64)).unsqueeze(0)
    pitchf = torch.from_numpy(pitchf_np).unsqueeze(0)
    # 与 pipeline 一致：pitch/pitchf 截到 p_len
    pitch = pitch[:, :p_len]
    pitchf = pitchf[:, :p_len]
    save_tensor(out_dir, manifest, "pitch", pitch)
    save_tensor(out_dir, manifest, "pitchf", pitchf)

    # 确定性噪声（C++ 侧读同一份），用于对齐 net_g 的随机采样
    generator = torch.Generator().manual_seed(args.seed + 1)
    noise = torch.randn(1, int(config[2]), p_len, generator=generator)  # config[2] = inter_channels
    save_tensor(out_dir, manifest, "z_noise", noise)

    sid = torch.LongTensor([0])
    g = net_g.emb_g(sid).unsqueeze(-1)
    m_p, logs_p, x_mask = net_g.enc_p(feats_x2, pitch, torch.LongTensor([p_len]))
    save_tensor(out_dir, manifest, "enc_p_m", m_p)
    save_tensor(out_dir, manifest, "enc_p_logs", logs_p)
    z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
    save_tensor(out_dir, manifest, "z_p", z_p)
    z = net_g.flow(z_p, x_mask, g=g, reverse=True)
    save_tensor(out_dir, manifest, "flow_z", z)
    # dec 内部 SineGen 用 randn_like 生成谐波源噪声；捕获后落盘，C++ 测试端注入重放
    dec_noise: list = []
    original_randn_like = torch.randn_like

    def capture_dec_randn(tensor, *call_args, **call_kwargs):
        noise = original_randn_like(tensor, *call_args, **call_kwargs)
        dec_noise.append(noise.clone())
        return noise

    torch.randn_like = capture_dec_randn
    audio_out = net_g.dec(z * x_mask, pitchf, g=g)
    torch.randn_like = original_randn_like
    for index, noise in enumerate(dec_noise):
        save_tensor(out_dir, manifest, "dec_noise_%d" % index, noise)
    save_tensor(out_dir, manifest, "net_g_audio", audio_out)
    print("[ref] net_g audio", tuple(audio_out.shape))

    # ---- 完整离线 pipeline（index_rate=0, protect=0.33, rms_mix=1.0）----
    from types import SimpleNamespace
    from infer.vc.pipeline import Pipeline

    pipeline_config = SimpleNamespace(
        x_pad=3, x_query=10, x_center=60, x_max=65, is_half=False, device="cpu"
    )
    pipeline = Pipeline(tgt_sr, pipeline_config)
    times = [0.0, 0.0, 0.0]
    # 捕获 pipeline 内部 net_g.infer 的 randn_like，保存下来供 C++ 端重放
    captured_noise: list = []
    original_randn_like = torch.randn_like

    def capture_randn_like(tensor, *call_args, **call_kwargs):
        noise = original_randn_like(tensor, *call_args, **call_kwargs)
        captured_noise.append(noise.clone())
        return noise

    torch.randn_like = capture_randn_like
    protected = pipeline.pipeline(
        hubert,
        net_g,
        0,
        audio.copy(),
        times,
        f0_up_key=0,
        f0_method="rmvpe",
        file_index="",
        index_rate=0.0,
        if_f0=if_f0,
        tgt_sr=tgt_sr,
        resample_sr=0,
        rms_mix_rate=1.0,
        version=version,
        protect=0.33,
    )
    torch.randn_like = original_randn_like
    save_tensor(out_dir, manifest, "pipeline_pcm16", protected.astype(np.int16), "int64")
    for index, noise in enumerate(captured_noise):
        save_tensor(out_dir, manifest, "pipeline_noise_%d" % index, noise)
    print("[ref] pipeline pcm", protected.shape, "times", times, "noise_count", len(captured_noise))

    # ---- 带索引的 pipeline（index_rate=0.75，验证 faiss 检索混合路径）----
    index_path = (repo / args.index).resolve()
    if index_path.exists():
        captured_index_noise: list = []

        def capture_index_randn(tensor, *call_args, **call_kwargs):
            noise = original_randn_like(tensor, *call_args, **call_kwargs)
            captured_index_noise.append(noise.clone())
            return noise

        torch.randn_like = capture_index_randn
        protected_index = pipeline.pipeline(
            hubert,
            net_g,
            0,
            audio.copy(),
            [0.0, 0.0, 0.0],
            f0_up_key=0,
            f0_method="rmvpe",
            file_index=str(index_path),
            index_rate=0.75,
            if_f0=if_f0,
            tgt_sr=tgt_sr,
            resample_sr=0,
            rms_mix_rate=1.0,
            version=version,
            protect=0.33,
        )
        torch.randn_like = original_randn_like
        save_tensor(out_dir, manifest, "pipeline_index_pcm16", protected_index.astype(np.int16), "int64")
        for noise_index, noise in enumerate(captured_index_noise):
            save_tensor(out_dir, manifest, "pipeline_index_noise_%d" % noise_index, noise)
        print("[ref] pipeline(index 0.75) pcm", protected_index.shape,
              "noise_count", len(captured_index_noise))
    else:
        print("[ref] 跳过带索引 pipeline（找不到 %s）" % index_path)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    save_checkpoint_summary(out_dir, repo / args.model)
    print("[ref] 完成：", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
