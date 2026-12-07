#!/usr/bin/env python3
"""生成 RVC C++ 训练链（M-T7 PosteriorEncoder enc_q + KL 损失）的 Python 参考数据。

参考实现（RVC 仓库）：
  infer/module/models.py::PosteriorEncoder（enc_q：pre + WN(16 层, kernel 5, dilation 1) + proj）
  SynthesizerTrnMs256NSFsid/SynthesizerTrnMs768NSFsid 里：
      self.enc_q = PosteriorEncoder(spec_channels, inter_channels, hidden_channels, 5, 1, 16,
                                    gin_channels=gin_channels)
  train/losses.py::kl_loss
  train/train.py：spec 是**线性幅度谱** [B, spec_channels=filter_length/2+1, T]（48k → 1025），
                  z_mask = enc_q 返回的 y_mask，loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
  （注意：任务书里写的 "[B,128,T] 对数 mel" 与 RVC 实际不符；enc_q 的输入是线性谱 1025 通道，
    128 通道的是 mel loss 用的 spec→mel，和 enc_q 无关。）

用法（refenv Python；输出到 RVC 仓库 rvc_cpp/out/ref/train_posterior/）：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        code/tools/ref/dump_train_posterior_ref.py \
        --rvc-root <RVC 仓库根目录> [--weights <pretrained_v2/f0G48k.pth>]

产物（manifest.json + 每个张量一个 .bin，rvc::io::load_reference_set 可直接读）：
    input__spec          [1, 1025, 64] float32（线性谱）
    input__lengths       [1] int64（48，故意 < T，用于验证 y_mask）
    input__g             [1, 256, 1] float32（emb_g(sid)）
    input__noise         [1, 192, 64] float32（注入给 z 的 randn_like 等价噪声）
    state__enc_q__<key>  Python enc_q.state_dict() 的 103 个张量（fp16→fp32），键已去掉 "enc_q." 前缀
    out__enc_q__{z,m_q,logs_q,y_mask}
    kl__z_p / kl__m_p / kl__logs_p / kl__logs_q / kl__z_mask + kl__value（Python kl_loss 标量）
    meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve()
    default_rvc_root = here.parents[4] / "Retrieval-based-Voice-Conversion-WebUI"
    parser.add_argument("--rvc-root", default=str(default_rvc_root))
    parser.add_argument("--weights", default="",
                        help="默认 <rvc-root>/assets/pretrained_v2/f0G48k.pth")
    parser.add_argument("--out", default="",
                        help="默认 <rvc-root>/rvc_cpp/out/ref/train_posterior")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--valid-frames", type=int, default=48)
    return parser.parse_args()


def load_losses_module(rvc_root: Path):
    path = rvc_root / "train" / "losses.py"
    spec = importlib.util.spec_from_file_location("rvc_train_losses_posterior", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    args = parse_args()
    rvc_root = Path(args.rvc_root).resolve()
    weights_path = Path(args.weights).resolve() if args.weights else (
        rvc_root / "assets" / "pretrained_v2" / "f0G48k.pth")
    out_dir = Path(args.out).resolve() if args.out else (
        rvc_root / "rvc_cpp" / "out" / "ref" / "train_posterior")
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(rvc_root))
    from infer.module.models import PosteriorEncoder  # noqa: E402

    losses = load_losses_module(rvc_root)

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = checkpoint["model"]
    enc_q_state = {}
    for key, value in model.items():
        if key.startswith("enc_q."):
            enc_q_state[key[len("enc_q."):]] = value.detach().to(torch.float32)
    if not enc_q_state:
        raise SystemExit(f"{weights_path} 的 model 里没有 enc_q.* 张量")

    # 从权重形状推导 PosteriorEncoder 的超参（官方是 1025→192/192, kernel 5, dilation 1, 16 层, gin 256）
    in_channels = int(enc_q_state["pre.weight"].shape[1])
    hidden_channels = int(enc_q_state["pre.weight"].shape[0])
    out_channels = int(enc_q_state["proj.weight"].shape[0]) // 2
    kernel_size = int(enc_q_state["enc.in_layers.0.weight_v"].shape[2])
    n_layers = sum(1 for key in enc_q_state if key.startswith("enc.in_layers.") and
                   key.endswith(".weight_v"))
    cond_weight = enc_q_state["enc.cond_layer.weight_v"]
    gin_channels = int(cond_weight.shape[1])
    encoder = PosteriorEncoder(in_channels, out_channels, hidden_channels, kernel_size, 1,
                               n_layers, gin_channels=gin_channels)
    encoder.load_state_dict(enc_q_state, strict=True)
    encoder.eval()
    print(f"[ref-posterior] enc_q: in={in_channels} out={out_channels} hidden={hidden_channels} "
          f"kernel={kernel_size} n_layers={n_layers} gin={gin_channels} "
          f"state={len(enc_q_state)}")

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

    # ---- enc_q 权重（fp16 → fp32，键去掉 enc_q. 前缀，与 Python module.state_dict() 一致）----
    for key, value in sorted(enc_q_state.items()):
        save_tensor("state__enc_q__" + key, value)

    # ---- 固定输入 ----
    torch.manual_seed(args.seed)
    frames = args.frames
    valid_frames = min(args.valid_frames, frames)
    spec = torch.randn(1, in_channels, frames, dtype=torch.float32) * 0.3
    g = torch.randn(1, gin_channels, 1, dtype=torch.float32) * 0.5
    lengths = torch.tensor([valid_frames], dtype=torch.int64)
    noise = torch.randn(1, out_channels, frames, dtype=torch.float32)
    save_tensor("input__spec", spec)
    save_tensor("input__g", g)
    save_tensor("input__lengths", lengths)
    save_tensor("input__noise", noise)

    # ---- enc_q 前向（注入固定噪声，避免 Python/C++ RNG 对齐问题）----
    original_randn_like = torch.randn_like

    def fixed_randn_like(tensor, *unused_args, **unused_kwargs):
        return noise.to(device=tensor.device, dtype=tensor.dtype).clone()

    torch.randn_like = fixed_randn_like
    try:
        with torch.no_grad():
            z, m_q, logs_q, y_mask = encoder(spec, lengths, g=g)
    finally:
        torch.randn_like = original_randn_like
    save_tensor("out__enc_q__z", z)
    save_tensor("out__enc_q__m_q", m_q)
    save_tensor("out__enc_q__logs_q", logs_q)
    save_tensor("out__enc_q__y_mask", y_mask)
    print(f"[ref-posterior] forward: spec={tuple(spec.shape)} z={tuple(z.shape)} "
          f"y_mask={tuple(y_mask.shape)} 有效帧={int(y_mask.sum().item())}")

    # ---- KL 参考（train/losses.py::kl_loss，z_mask 用上面的 y_mask）----
    torch.manual_seed(args.seed + 1)
    z_p = torch.randn(1, out_channels, frames, dtype=torch.float32)
    m_p = torch.randn(1, out_channels, frames, dtype=torch.float32)
    logs_p = torch.randn(1, out_channels, frames, dtype=torch.float32) * 0.5
    logs_q_ref = torch.randn(1, out_channels, frames, dtype=torch.float32) * 0.5
    z_mask = y_mask
    kl_value = losses.kl_loss(z_p, logs_q_ref, m_p, logs_p, z_mask)
    save_tensor("kl__z_p", z_p)
    save_tensor("kl__m_p", m_p)
    save_tensor("kl__logs_p", logs_p)
    save_tensor("kl__logs_q", logs_q_ref)
    save_tensor("kl__z_mask", z_mask)
    save_tensor("kl__value", kl_value)
    print(f"[ref-posterior] kl_loss = {float(kl_value):.8f}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta = {
        "kind": "train_posterior",
        "enc_q": {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "hidden_channels": hidden_channels,
            "kernel_size": kernel_size,
            "dilation_rate": 1,
            "n_layers": n_layers,
            "gin_channels": gin_channels,
        },
        "frames": frames,
        "valid_frames": valid_frames,
        "seed": args.seed,
        "weights": str(weights_path),
        "torch_version": torch.__version__,
        "notes": [
            "enc_q 输入是线性幅度谱 [B, filter_length/2+1, T]（48k → 1025），不是 128 通道 log-mel",
            "enc_q 结构：pre 1x1 Conv1d + WN(16 层, kernel 5, dilation_rate 1, gin 256) + proj 1x1 Conv1d；"
            "pre/proj 是普通 Conv1d（state 键 weight/bias），WN 内是 weight_g/weight_v",
            "y_mask = sequence_mask(lengths, T)；z = (m_q + noise * exp(logs_q)) * y_mask",
            "kl_loss 公式见 train/losses.py：分母是 z_mask.sum()（只算 mask 元素数），"
            "分子对 log/方差项按通道广播后求和",
        ],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ref-posterior] 完成：{out_dir}（{len(manifest)} 个张量）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
