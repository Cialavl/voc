#!/usr/bin/env python3
"""生成 RVC C++ 训练链（M-T5 判别器 MPD/MSD + GAN 损失）的 Python 参考数据。

参考实现（RVC 仓库）：
  infer/module/models.py__MultiPeriodDiscriminator / DiscriminatorS / DiscriminatorP
  MultiScaleDiscriminator 采用官方 infer/lib/train/models.py 的结构：
      3 × DiscriminatorS，scale 之间 nn.AvgPool1d(4, 2, 2)（第一个 scale 用原始音频）
  train/losses.py__feature_loss / discriminator_loss / generator_loss

用法（refenv Python；在任意 cwd 执行，--rvc-root / --out 可用相对或绝对路径）：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        code/tools/ref/dump_train_disc_ref.py \
        --rvc-root <RVC 仓库根目录> --out <RVC 仓库>/rvc_cpp/out/ref/train_disc

产物（--out 目录下）：
    manifest.json       {name: {shape, dtype}}（rvc__io__load_reference_set 可直接读）
    <name>.bin          little-endian 裸张量
    meta.json           结构/种子/输入说明

命名约定（名字里 "__" 是分隔符；state_dict 键本身只含 "." 和单个 "_"）：
    input, fake                                     [1,1,N] 输入音频
    state__<variant>__<python_state_key>            判别器 state_dict（weight_g/v/orig/u/v/bias）
    out__<variant>__eval__logits__<i>               每个子判别器的 logits
    out__<variant>__eval__fmap__<i>__<j>            每个子判别器的逐层 fmap（含 conv_post）
    out__mpd_sn__train__...                         spectral_norm 训练模式前向（同一初始 u/v）
    state__mpd_sn_post__<key>                       SN 训练前向之后更新过的 weight_u/weight_v
    loss__<variant>__{feature,disc,gen}             GAN 损失（标量，float32）
    loss__<variant>__disc_real__<i> / disc_fake__<i> discriminator_loss 分支（float32）
    loss__<variant>__gen_term__<i>                  generator_loss 分支（float32）

变体：mpd_wn（weight_norm MPD）、mpd_sn（spectral_norm MPD）、msd_wn（weight_norm MSD）。
所有判别器在 torch.manual_seed(seed) 之后按 Python 默认初始化构造（每个变体重新播种）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

VARIANTS = ("mpd_wn", "mpd_sn", "msd_wn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve()
    default_rvc_root = here.parents[4] / "Retrieval-based-Voice-Conversion-WebUI"
    parser.add_argument("--rvc-root", default=str(default_rvc_root),
                        help="RVC 仓库根目录（含 infer/module/models.py 与 train/losses.py）")
    parser.add_argument("--out", default="", help="输出目录（默认 <rvc-root>/rvc_cpp/out/ref/train_disc）")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--sr", type=int, default=48000, help="判别器输入采样率（仅用于生成合成音频）")
    parser.add_argument("--seconds", type=float, default=0.5, help="输入音频时长（默认 0.5s）")
    return parser.parse_args()


def load_losses_module(rvc_root: Path):
    path = rvc_root / "train" / "losses.py"
    spec = importlib.util.spec_from_file_location("rvc_train_losses", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synth_real(count: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """确定性的 0.5s 类语音波形（float32 [1,1,N]）。"""
    t = np.arange(count, dtype=np.float64) / sr
    signal = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 330.0 * t + 0.4)
        + 0.06 * np.sin(2.0 * np.pi * 660.0 * t + 1.1)
    )
    signal *= 0.6 + 0.4 * np.sin(2.0 * np.pi * 2.5 * t)
    signal += 0.01 * rng.standard_normal(count)
    peak = np.max(np.abs(signal)) + 1e-9
    signal = 0.5 * signal / peak
    return signal.astype(np.float32).reshape(1, 1, count)


def synth_fake(count: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """另一段确定性波形（模拟生成器输出；float32 [1,1,N]）。"""
    t = np.arange(count, dtype=np.float64) / sr
    signal = (
        0.22 * np.sin(2.0 * np.pi * 175.0 * t + 0.2)
        + 0.10 * np.sin(2.0 * np.pi * 349.0 * t + 0.9)
        + 0.05 * np.sin(2.0 * np.pi * 523.0 * t + 0.3)
    )
    signal = np.tanh(1.5 * signal)
    signal += 0.008 * rng.standard_normal(count)
    peak = np.max(np.abs(signal)) + 1e-9
    signal = 0.35 * signal / peak
    return signal.astype(np.float32).reshape(1, 1, count)


class MultiScaleDiscriminator(nn.Module):
    """官方 RVC infer/lib/train/models.py__MultiScaleDiscriminator（3 × DiscriminatorS + AvgPool1d）。"""

    def __init__(self, discriminator_s_cls):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [discriminator_s_cls(), discriminator_s_cls(), discriminator_s_cls()]
        )
        self.meanpools = nn.ModuleList([nn.AvgPool1d(4, 2, 2), nn.AvgPool1d(4, 2, 2)])


def forward_single(model, audio: torch.Tensor):
    """对一个音频跑判别器，返回 (logits list, fmap list)；MultiScale 内部逐级 AvgPool。"""
    logits = []
    feats = []
    current = audio
    discriminators = model.discriminators
    is_scale = hasattr(model, "meanpools")
    for index, disc in enumerate(discriminators):
        if is_scale and index != 0:
            current = model.meanpools[index - 1](current)
        out, fmap = disc(current)
        logits.append(out)
        feats.append(fmap)
    return logits, feats


def main() -> int:
    args = parse_args()
    rvc_root = Path(args.rvc_root).resolve()
    out_dir = Path(args.out).resolve() if args.out else rvc_root / "rvc_cpp" / "out" / "ref" / "train_disc"
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(rvc_root))
    from infer.module.models import DiscriminatorS, MultiPeriodDiscriminator  # noqa: E402

    losses = load_losses_module(rvc_root)

    manifest: dict = {}

    def save_tensor(name: str, value) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().to("cpu").float().numpy()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 0:  # 0 维标量必须保持 0 维（np.ascontiguousarray 会提升为 1 维）
            array = np.ascontiguousarray(array)
        array.tofile(out_dir / (name + ".bin"))
        manifest[name] = {"shape": list(array.shape), "dtype": "float32"}

    # ---- 输入音频（确定性）----
    rng = np.random.default_rng(args.seed)
    count = int(round(args.seconds * args.sr))
    real_np = synth_real(count, args.sr, rng)
    fake_np = synth_fake(count, args.sr, rng)
    real = torch.from_numpy(real_np.copy())
    fake = torch.from_numpy(fake_np.copy())
    save_tensor("input", real)
    save_tensor("fake", fake)
    print(f"[ref-disc] 输入 {tuple(real.shape)} @ {args.sr} Hz（{args.seconds}s）")

    def build(variant: str):
        torch.manual_seed(args.seed)  # 每个变体用同一 seed 构造，保证参考可复现
        if variant == "mpd_wn":
            return MultiPeriodDiscriminator(use_spectral_norm=False)
        if variant == "mpd_sn":
            return MultiPeriodDiscriminator(use_spectral_norm=True)
        if variant == "msd_wn":
            return MultiScaleDiscriminator(DiscriminatorS)
        raise ValueError(variant)

    def save_state(prefix: str, model) -> dict:
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        for key, value in state.items():
            save_tensor(prefix + "__" + key, value)
        return state

    def save_outputs(prefix: str, logits, feats) -> None:
        for index, value in enumerate(logits):
            save_tensor(prefix + "__logits__" + str(index), value)
        for index, fmap in enumerate(feats):
            for layer, value in enumerate(fmap):
                save_tensor(prefix + "__fmap__" + str(index) + "__" + str(layer), value)

    for variant in VARIANTS:
        model = build(variant)
        if variant == "mpd_sn":
            # spectral_norm 的 u/v 初始是随机单位向量（未收敛），直接用 eval 前向会让
            # weight_orig / sigma 放大到不可比的程度。这里先按训练模式跑几次前向（power
            # iteration 会原地更新 u/v），得到稳定的 u/v 后再 dump 参考。
            model.train()
            with torch.no_grad():
                for _ in range(8):
                    forward_single(model, real)
        model.eval()
        state_pre = save_state("state__" + variant, model)
        with torch.no_grad():
            logits_r, feats_r = forward_single(model, real)
            logits_g, feats_g = forward_single(model, fake)
        save_outputs("out__" + variant + "__eval", logits_r, feats_r)
        save_outputs("out__" + variant + "__eval_fake", logits_g, feats_g)

        # ---- GAN 损失（与 train/losses.py 完全一致）----
        feature = losses.feature_loss(feats_r, feats_g)
        disc_loss, disc_r, disc_g = losses.discriminator_loss(logits_r, logits_g)
        gen_loss, gen_terms = losses.generator_loss(logits_g)
        save_tensor("loss__" + variant + "__feature", feature)
        save_tensor("loss__" + variant + "__disc", disc_loss)
        save_tensor("loss__" + variant + "__gen", gen_loss)
        for index, value in enumerate(disc_r):
            save_tensor("loss__" + variant + "__disc_real__" + str(index), np.float32(value))
        for index, value in enumerate(disc_g):
            save_tensor("loss__" + variant + "__disc_fake__" + str(index), np.float32(value))
        for index, value in enumerate(gen_terms):
            save_tensor("loss__" + variant + "__gen_term__" + str(index), value)
        print(f"[ref-disc] {variant}: discs={len(model.discriminators)} "
              f"state={len(state_pre)} feature={float(feature):.6f} disc={float(disc_loss):.6f} "
              f"gen={float(gen_loss):.6f}")

        # ---- spectral_norm 训练模式：power iteration 更新 u/v 后的输出 ----
        if variant == "mpd_sn":
            model.train()
            with torch.no_grad():
                logits_train, feats_train = forward_single(model, real)
            save_outputs("out__mpd_sn__train", logits_train, feats_train)
            state_post = model.state_dict()
            for key in sorted(state_post.keys()):
                if key.endswith("_u") or key.endswith("_v"):
                    save_tensor("state__mpd_sn_post__" + key, state_post[key])
            print(f"[ref-disc] mpd_sn: train-mode u/v buffers = "
                  f"{sum(1 for k in state_post if k.endswith('_u') or k.endswith('_v'))}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta = {
        "kind": "train_discriminators",
        "seed": args.seed,
        "sample_rate": args.sr,
        "seconds": args.seconds,
        "samples": count,
        "variants": list(VARIANTS),
        "notes": [
            "MPD: 1 x DiscriminatorS + DiscriminatorP(periods=[2,3,5,7,11,17])，与 RVC infer/module/models.py 一致",
            "MSD: 3 x DiscriminatorS + AvgPool1d(4,2,2)，与官方 infer/lib/train/models.py 一致",
            "weight_norm 用 legacy torch.nn.utils.weight_norm（state keys weight_g/weight_v）",
            "spectral_norm 用 legacy torch.nn.utils.spectral_norm（state keys weight_orig/weight_u/weight_v，"
            "训练模式 forward 每次做 1 次 power iteration、eps=1e-12、dim=0）",
            "输入为确定性合成波形（非外部 wav 资产），见脚本 synth_real/synth_fake",
        ],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ref-disc] 完成：{out_dir}（{len(manifest)} 个张量）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
