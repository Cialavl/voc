#!/usr/bin/env python3
"""把 RVC 的训练检查点（pretrained_v2/*.pth，顶层键 model/iteration）转成推理模型
（savee 格式：weight/config/f0/version/sr/info），用于 C++ 推理测试。

注意：这是开发期一次性转换脚本，不是运行时依赖。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="训练检查点，如 assets/pretrained_v2/f0G48k.pth")
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--sr", type=int, default=48000, choices=[32000, 40000, 48000])
    parser.add_argument("--f0", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config_path = Path("configs") / args.version / ("%dk.json" % (args.sr // 1000))
    hps = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state = checkpoint["model"]
    elif "weight" in checkpoint and isinstance(checkpoint["weight"], dict):
        state = checkpoint["weight"]
    else:
        raise SystemExit("无法识别的检查点格式：顶层键 %s" % list(checkpoint.keys()))

    model_hps = hps["model"]
    data_hps = hps["data"]
    spec_channels = data_hps["filter_length"] // 2 + 1
    spk_embed_dim = int(state["emb_g.weight"].shape[0])
    config = [
        spec_channels,
        32,  # segment_size // hop_length；推理不用
        model_hps["inter_channels"],
        model_hps["hidden_channels"],
        model_hps["filter_channels"],
        model_hps["n_heads"],
        model_hps["n_layers"],
        model_hps["kernel_size"],
        model_hps["p_dropout"],
        model_hps["resblock"],
        model_hps["resblock_kernel_sizes"],
        model_hps["resblock_dilation_sizes"],
        model_hps["upsample_rates"],
        model_hps["upsample_initial_channel"],
        model_hps["upsample_kernel_sizes"],
        spk_embed_dim,
        model_hps["gin_channels"],
        data_hps["sampling_rate"],
    ]
    weight = {name: tensor.detach().float() for name, tensor in state.items() if "enc_q" not in name}
    if "emb_g.weight" in weight:
        config[-3] = int(weight["emb_g.weight"].shape[0])
    payload = {
        "weight": weight,
        "config": config,
        "info": "converted from %s" % args.ckpt,
        "sr": args.sr,
        "f0": args.f0,
        "version": args.version,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print("wrote", out, "config=", config, "weights=", len(weight))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
