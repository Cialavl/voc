#!/usr/bin/env python3
"""为 10 个模型变体（v1/v2 × 32k/40k/48k × f0/nof0）生成逐层 + pipeline 参考数据。

共享部分（input_16k / hubert_v1 / hubert_v2 / rmvpe_f0）生成一次；
每个变体目录包含：feats_x2、pitch/pitchf（f0 模型）、z_noise、enc_p_m/logs、z_p、flow_z、
net_g_audio、dec_noise_0（有谐波源时）、pipeline_pcm16、pipeline_noise_*、meta.json。
另在根目录写 variants/index.json，C++ test_variants 按它逐个验证。

用法（仓库根目录）：
  pixi run --manifest-path rvc_cpp/tools/refenv/pixi.toml python rvc_cpp/tools/ref/dump_variants.py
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

VARIANTS = [
    ("v1-32k-f0", "v1", 32000, 1),
    ("v1-32k-nof0", "v1", 32000, 0),
    ("v1-40k-f0", "v1", 40000, 1),
    ("v1-40k-nof0", "v1", 40000, 0),
    ("v1-48k-f0", "v1", 48000, 1),
    ("v1-48k-nof0", "v1", 48000, 0),
    ("v2-32k-f0", "v2", 32000, 1),
    ("v2-32k-nof0", "v2", 32000, 0),
    ("v2-48k-f0", "v2", 48000, 1),
    ("v2-48k-nof0", "v2", 48000, 0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rvc-root", default=".")
    parser.add_argument("--out", default="rvc_cpp/out/ref")
    parser.add_argument("--weights", default="assets/weights/variants")
    parser.add_argument("--seconds", type=float, default=3.2)
    parser.add_argument("--seed", type=int, default=20261121)
    return parser.parse_args()


def synth_input(seconds: float, seed: int) -> np.ndarray:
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
    if isinstance(value, torch.Tensor):
        value = value.detach().to("cpu").contiguous().numpy()
    value = np.ascontiguousarray(value)
    target = dtype or str(value.dtype)
    if target.startswith("float") and value.dtype != np.float32:
        value = value.astype(np.float32)
        target = "float32"
    if target.startswith("int") and value.dtype != np.int64:
        value = value.astype(np.int64)
        target = "int64"
    value.tofile(out_dir / (name + ".bin"))
    manifest[name] = {"shape": list(value.shape), "dtype": target}


def f0_to_pitch(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    return np.rint(f0_mel).astype(np.int64), f0bak.astype(np.float32)


def main() -> int:
    args = parse_args()
    repo = Path(args.rvc_root).resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ.setdefault("rmvpe_root", str(repo / "assets" / "rmvpe"))
    os.environ.setdefault("weight_root", str(repo / "assets" / "weights"))
    os.environ.setdefault("index_root", str(repo / "assets" / "indices"))

    out_root = Path(args.out).resolve()
    variants_root = out_root / "variants"
    variants_root.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    audio = synth_input(args.seconds, args.seed)
    audio_t = torch.from_numpy(audio)
    shared_dir = out_root
    shared_manifest: dict = {}
    save_tensor(shared_dir, shared_manifest, "input_16k", audio, "float32")

    from infer.hubert import extract_hubert_features, load_hubert_model
    from infer.rmvpe import RMVPE

    hubert = load_hubert_model(torch.device("cpu"), is_half=False)
    feats_v1 = extract_hubert_features(hubert, audio_t.view(1, -1), "v1")
    feats_v2 = extract_hubert_features(hubert, audio_t.view(1, -1), "v2")
    save_tensor(shared_dir, shared_manifest, "hubert_v1", feats_v1)
    save_tensor(shared_dir, shared_manifest, "hubert_v2", feats_v2)
    print("[var-ref] shared hubert", tuple(feats_v1.shape), tuple(feats_v2.shape))

    rmvpe = RMVPE(str(repo / "assets/rmvpe/rmvpe.pt"), is_half=False, device="cpu")
    rmvpe_mel = rmvpe.extract_mel(audio_t, center=True)
    rmvpe_hidden = rmvpe.mel2hidden(rmvpe_mel)
    f0 = rmvpe.decode(rmvpe_hidden.squeeze(0).cpu().numpy(), thred=0.03)
    save_tensor(shared_dir, shared_manifest, "rmvpe_f0", f0.astype(np.float32), "float32")
    print("[var-ref] shared rmvpe f0", f0.shape)
    merged_manifest_path = shared_dir / "manifest.json"
    merged_manifest: dict = {}
    if merged_manifest_path.exists():
        try:
            merged_manifest = json.loads(merged_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            merged_manifest = {}
    merged_manifest.update(shared_manifest)
    merged_manifest_path.write_text(json.dumps(merged_manifest, indent=2), encoding="utf-8")

    from infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )
    from types import SimpleNamespace
    from infer.vc.pipeline import Pipeline

    classes = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }
    weights_root = (repo / args.weights).resolve()
    index_entries = []
    for name, version, sample_rate, if_f0 in VARIANTS:
        model_path = weights_root / (name + ".pth")
        if not model_path.exists():
            raise SystemExit("缺少模型：" + str(model_path) + "（先运行 make_infer_model.py 转换基座）")
        variant_dir = variants_root / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict = {}
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        config = list(checkpoint["config"])
        config[-3] = int(checkpoint["weight"]["emb_g.weight"].shape[0])
        net_g = classes[(version, int(if_f0))](*config, is_half=False)
        del net_g.enc_q
        net_g.load_state_dict(checkpoint["weight"], strict=False)
        net_g = net_g.float().eval()
        net_g.remove_weight_norm()
        tgt_sr = int(config[-1])
        if tgt_sr != sample_rate:
            raise SystemExit("模型采样率不匹配：" + name)

        base_feats = feats_v1 if version == "v1" else feats_v2
        feats_x2 = F.interpolate(base_feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        p_len = int(feats_x2.shape[1])
        save_tensor(variant_dir, manifest, "feats_x2", feats_x2)
        lengths = torch.LongTensor([p_len])
        sid = torch.LongTensor([0])
        generator = torch.Generator().manual_seed(args.seed + 17)
        noise = torch.randn(1, int(config[2]), p_len, generator=generator)
        save_tensor(variant_dir, manifest, "z_noise", noise)
        if if_f0:
            pitch_np, pitchf_np = f0_to_pitch(f0)
            pitch = torch.from_numpy(pitch_np).unsqueeze(0)[:, :p_len]
            pitchf = torch.from_numpy(pitchf_np).unsqueeze(0)[:, :p_len]
            save_tensor(variant_dir, manifest, "pitch", pitch)
            save_tensor(variant_dir, manifest, "pitchf", pitchf)
            m_p, logs_p, x_mask = net_g.enc_p(feats_x2, pitch, lengths)
            z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        else:
            m_p, logs_p, x_mask = net_g.enc_p(feats_x2, None, lengths)
            z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        save_tensor(variant_dir, manifest, "enc_p_m", m_p)
        save_tensor(variant_dir, manifest, "enc_p_logs", logs_p)
        save_tensor(variant_dir, manifest, "z_p", z_p)
        g = net_g.emb_g(sid).unsqueeze(-1)
        z = net_g.flow(z_p, x_mask, g=g, reverse=True)
        save_tensor(variant_dir, manifest, "flow_z", z)
        captured: list = []
        original_randn_like = torch.randn_like

        def capture_randn(tensor, *call_args, **call_kwargs):
            value = original_randn_like(tensor, *call_args, **call_kwargs)
            captured.append(value.clone())
            return value

        torch.randn_like = capture_randn
        if if_f0:
            audio_out = net_g.dec(z * x_mask, pitchf, g=g)
        else:
            audio_out = net_g.dec(z * x_mask, g=g)
        torch.randn_like = original_randn_like
        for index, value in enumerate(captured):
            save_tensor(variant_dir, manifest, "dec_noise_%d" % index, value)
        save_tensor(variant_dir, manifest, "net_g_audio", audio_out)
        print("[var-ref]", name, "stage audio", tuple(audio_out.shape), "dec_noise", len(captured))

        # pipeline（CPU 档切段参数 1/6/38/41）
        pipeline = Pipeline(tgt_sr, SimpleNamespace(x_pad=1, x_query=6, x_center=38, x_max=41,
                                                    is_half=False, device="cpu"))
        pipeline_noise: list = []

        def capture_pipeline_randn(tensor, *call_args, **call_kwargs):
            value = original_randn_like(tensor, *call_args, **call_kwargs)
            pipeline_noise.append(value.clone())
            return value

        torch.randn_like = capture_pipeline_randn
        with torch.no_grad():
            protected = pipeline.pipeline(
                hubert, net_g, 0, audio.copy(), [0.0, 0.0, 0.0],
                f0_up_key=0, f0_method="rmvpe", file_index="", index_rate=0.0,
                if_f0=if_f0, tgt_sr=tgt_sr, resample_sr=0, rms_mix_rate=1.0,
                version=version, protect=0.33,
            )
        torch.randn_like = original_randn_like
        save_tensor(variant_dir, manifest, "pipeline_pcm16", protected.astype(np.int16), "int64")
        for index, value in enumerate(pipeline_noise):
            save_tensor(variant_dir, manifest, "pipeline_noise_%d" % index, value)
        meta = {"name": name, "version": version, "sample_rate": tgt_sr, "if_f0": int(if_f0),
                "frames": p_len, "pipeline_noise": len(pipeline_noise)}
        (variant_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (variant_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        index_entries.append({"name": name, "version": version, "sample_rate": tgt_sr,
                              "if_f0": int(if_f0), "ref_dir": name})
        print("[var-ref]", name, "pipeline pcm", protected.shape, "noise", len(pipeline_noise))

    (variants_root / "index.json").write_text(json.dumps({"variants": index_entries}, indent=2),
                                              encoding="utf-8")
    print("[var-ref] 完成：", variants_root, "变体", len(index_entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
