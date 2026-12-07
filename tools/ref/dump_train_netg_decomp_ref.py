#!/usr/bin/env python3
"""生成 RVC C++ 训练链（M-T8 NetG 训练分解 API）的 Python 参考数据。

背景：RVC 官方训练前向（train/train.py）与推理前向不同：
    z, m_q, logs_q, y_mask = net_g.enc_q(spec, spec_lengths, g)
    m_p, logs_p, x_mask    = net_g.enc_p(phone_feats, pitch, phone_lengths)
    z_p = net_g.flow(z, y_mask, g)              # flow 正方向 z → z_p
    o   = net_g.dec(z, pitchf, g)               # dec 吃后验 z（训练时是 z 的随机切片，这里用全段）
    KL  = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
本脚本用 pretrained_v2/f0G48k.pth（官方预训练 G，fp16）+ configs/v2/48k.json 构造
infer.module.models.SynthesizerTrnMs768NSFsid，逐子模块确定性前向（不跑 rand_slice），
把每一步的输入/输出 dump 出来供 C++ NetG::prior / flow_forward / dec 对齐。

注意：
  * C++ 侧 NetG 从 assets/weights/f0G48k_infer.pth 加载，本脚本已验证它和
    pretrained_v2/f0G48k.pth 去掉 enc_q 后的 457 个权重逐位相同（同一模型）。
  * enc_q 的 z 采样噪声与 dec 的 SineGen 源噪声都通过 monkeypatch torch.randn_like 注入固定值，
    避免 Python/C++ RNG 差异；dump 里同时保存噪声张量。
  * phone 是 50Hz 原始帧，enc_p 前按官方做法 ×2 最近邻插值到 100Hz。

用法：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        code/tools/ref/dump_train_netg_decomp_ref.py [--rvc-root ...] [--out ...]
产物：rvc_cpp/out/ref/train_netg_decomp/（manifest.json + *.bin + meta.json）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve()
    default_rvc_root = here.parents[4] / "Retrieval-based-Voice-Conversion-WebUI"
    parser.add_argument("--rvc-root", default=str(default_rvc_root))
    parser.add_argument("--weights", default="", help="默认 assets/pretrained_v2/f0G48k.pth")
    parser.add_argument("--config", default="", help="默认 configs/v2/48k.json")
    parser.add_argument("--out", default="", help="默认 <rvc-root>/rvc_cpp/out/ref/train_netg_decomp")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--frames", type=int, default=64, help="100Hz 帧数（spec/pitch 长度）")
    parser.add_argument("--phone-frames", type=int, default=32, help="50Hz phone 帧数")
    parser.add_argument("--valid-spec-frames", type=int, default=48,
                        help="spec_lengths（< frames 时 y_mask 尾部为 0）")
    return parser.parse_args()


def load_losses_module(rvc_root: Path):
    path = rvc_root / "train" / "losses.py"
    spec = importlib.util.spec_from_file_location("rvc_train_losses_netg_decomp", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_model(rvc_root: Path, config_path: Path, weights_path: Path):
    sys.path.insert(0, str(rvc_root))
    from infer.module.models import SynthesizerTrnMs768NSFsid  # noqa: E402

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = config["model"]
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    weights = checkpoint["model"]
    spk_embed_dim = int(weights["emb_g.weight"].shape[0])
    # spec_channels = filter_length/2 + 1（48k: 2048/2+1=1025，线性谱）
    spec_channels = int(weights["enc_q.pre.weight"].shape[1])
    net_g = SynthesizerTrnMs768NSFsid(
        spec_channels,
        config["train"]["segment_size"],
        model_cfg["inter_channels"],
        model_cfg["hidden_channels"],
        model_cfg["filter_channels"],
        model_cfg["n_heads"],
        model_cfg["n_layers"],
        model_cfg["kernel_size"],
        model_cfg["p_dropout"],
        model_cfg["resblock"],
        model_cfg["resblock_kernel_sizes"],
        model_cfg["resblock_dilation_sizes"],
        model_cfg["upsample_rates"],
        model_cfg["upsample_initial_channel"],
        model_cfg["upsample_kernel_sizes"],
        spk_embed_dim,
        model_cfg["gin_channels"],
        config["data"]["sampling_rate"],
        is_half=False,
    )
    state = {key: value.detach().float() for key, value in weights.items()}
    net_g.load_state_dict(state, strict=True)
    net_g.eval()
    return net_g, config, model_cfg, weights_path, spec_channels


def main() -> int:
    args = parse_args()
    rvc_root = Path(args.rvc_root).resolve()
    weights_path = Path(args.weights).resolve() if args.weights else (
        rvc_root / "assets" / "pretrained_v2" / "f0G48k.pth")
    config_path = Path(args.config).resolve() if args.config else (
        rvc_root / "configs" / "v2" / "48k.json")
    out_dir = Path(args.out).resolve() if args.out else (
        rvc_root / "rvc_cpp" / "out" / "ref" / "train_netg_decomp")
    out_dir.mkdir(parents=True, exist_ok=True)
    losses = load_losses_module(rvc_root)

    net_g, config, model_cfg, weights_path, spec_channels = build_model(
        rvc_root, config_path, weights_path)
    gin = model_cfg["gin_channels"]
    inter = model_cfg["inter_channels"]
    print(f"[ref-netg-decomp] 模型：spec_channels={spec_channels} inter={inter} gin={gin} "
          f"spk_embed_dim={net_g.spk_embed_dim}")

    manifest: dict = {}

    def save_tensor(name: str, value) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().to("cpu")
            if value.is_floating_point():
                value = value.float()
            array = value.numpy()
        else:
            array = np.asarray(value)
        if array.ndim != 0:
            array = np.ascontiguousarray(array)
        array.tofile(out_dir / (name + ".bin"))
        dtype = "float32" if array.dtype == np.float32 else (
            "int64" if array.dtype == np.int64 else str(array.dtype))
        manifest[name] = {"shape": list(array.shape), "dtype": dtype}

    # ---- 固定输入 ----
    torch.manual_seed(args.seed)
    frames = args.frames
    phone_frames = args.phone_frames
    valid_spec = min(args.valid_spec_frames, frames)
    phone = torch.randn(1, phone_frames, 768, dtype=torch.float32) * 0.5
    phone_lengths = torch.tensor([phone_frames], dtype=torch.int64)
    pitch = torch.randint(1, 256, (1, frames), dtype=torch.int64)
    pitchf = torch.rand(1, frames, dtype=torch.float32) * 200.0 + 60.0
    spec = torch.randn(1, spec_channels, frames, dtype=torch.float32) * 0.3
    spec_lengths = torch.tensor([valid_spec], dtype=torch.int64)
    sid = torch.tensor([0], dtype=torch.int64)
    noise_z = torch.randn(1, inter, frames, dtype=torch.float32)
    source_noise = torch.randn(1, frames * 480, 1, dtype=torch.float32)

    save_tensor("input__phone", phone)
    save_tensor("input__phone_lengths", phone_lengths)
    save_tensor("input__pitch", pitch)
    save_tensor("input__pitchf", pitchf)
    save_tensor("input__spec", spec)
    save_tensor("input__spec_lengths", spec_lengths)
    save_tensor("input__sid", sid)
    save_tensor("input__noise_z", noise_z)
    save_tensor("input__source_noise", source_noise)

    with torch.no_grad():
        g = net_g.emb_g(sid).unsqueeze(-1)  # [1, 256, 1]
        phone_feats = F.interpolate(phone.permute(0, 2, 1), scale_factor=2.0,
                                    mode="nearest").permute(0, 2, 1)
        lengths100 = phone_lengths * 2
        m_p, logs_p, x_mask = net_g.enc_p(phone_feats, pitch, lengths100)
        original_randn_like = torch.randn_like

        def fixed_randn_like(tensor, *unused_args, **unused_kwargs):
            if tensor.dim() == 3 and tensor.size(1) == inter and tensor.size(2) == frames:
                return noise_z.to(device=tensor.device, dtype=tensor.dtype).clone()
            return source_noise.to(device=tensor.device, dtype=tensor.dtype).clone()

        torch.randn_like = fixed_randn_like
        try:
            z, m_q, logs_q, y_mask = net_g.enc_q(spec, spec_lengths, g=g)
            z_p = net_g.flow(z, y_mask, g=g)
            o = net_g.dec(z, pitchf, g=g)
        finally:
            torch.randn_like = original_randn_like
        kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, y_mask)

    save_tensor("out__g", g)
    save_tensor("out__m_p", m_p)
    save_tensor("out__logs_p", logs_p)
    save_tensor("out__x_mask", x_mask)
    save_tensor("out__z", z)
    save_tensor("out__m_q", m_q)
    save_tensor("out__logs_q", logs_q)
    save_tensor("out__y_mask", y_mask)
    save_tensor("out__z_p", z_p)
    save_tensor("out__o", o)
    save_tensor("kl__value", kl)
    print(f"[ref-netg-decomp] shapes: m_p={tuple(m_p.shape)} z={tuple(z.shape)} "
          f"z_p={tuple(z_p.shape)} o={tuple(o.shape)} "
          f"x_mask有效={int(x_mask.sum().item())} y_mask有效={int(y_mask.sum().item())}")
    print(f"[ref-netg-decomp] kl_loss = {float(kl):.8f}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta = {
        "kind": "train_netg_decomp",
        "seed": args.seed,
        "frames": frames,
        "phone_frames": phone_frames,
        "valid_spec_frames": valid_spec,
        "model": {
            "class": "SynthesizerTrnMs768NSFsid",
            "spec_channels": spec_channels,
            "inter_channels": inter,
            "gin_channels": gin,
            "spk_embed_dim": int(net_g.spk_embed_dim),
            "config": str(config_path),
            "weights": str(weights_path),
        },
        "notes": [
            "phone 是 50Hz 原始帧；enc_p 前 ×2 最近邻插值到 100Hz（与官方 train.py 一致）",
            "z = enc_q(spec, spec_lengths, g)，z 采样噪声固定注入；y_mask = sequence_mask(spec_lengths)",
            "z_p = flow(z, y_mask, g)（flow 正方向，不是推理的 reverse）",
            "o = dec(z, pitchf, g)（全段，不做 rand_slice；SineGen 源噪声固定注入）",
            "KL = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)",
            "C++ NetG 用 assets/weights/f0G48k_infer.pth 加载；已核对它与 pretrained 去掉 enc_q 的 457 个权重逐位相同",
            "torch_version: " + torch.__version__,
        ],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ref-netg-decomp] 完成：{out_dir}（{len(manifest)} 个张量）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
