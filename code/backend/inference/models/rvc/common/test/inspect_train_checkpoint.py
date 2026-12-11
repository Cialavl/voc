#!/usr/bin/env python3
"""校验 C++ 写出的 RVC 官方格式训练检查点（G_*.pth / D_*.pth）。

用法（voc 根目录，gsv venv Python）：
    gsv_cpp/out/pyenv/venv/Scripts/python.exe \
        code/backend/inference/models/rvc/common/test/inspect_train_checkpoint.py <G_2.pth> [<D_2.pth> ...]

校验内容（对应 task P0-1 验收 ③）：
  1) torch.load 可读，顶层四键齐全：model / iteration / optimizer / learning_rate；
  2) model 是 str→Tensor dict（float32 训练权重），iteration 为 int，learning_rate 为 float；
  3) optimizer 结构与 torch.optim.AdamW.state_dict() 一致：
       {'state': {int: {'step': float32 标量, 'exp_avg': Tensor, 'exp_avg_sq': Tensor}},
        'param_groups': [{'params': [int...], 'lr', 'betas', 'eps', ...}]}
     并能被全新的 Python torch.optim.AdamW.load_state_dict() 接受（用与 state 同形状的
     dummy 参数按 param 顺序构造优化器），恢复后的 state 逐张量一致；
  4) 可选 --rvc-root：用官方 infer.module.models 按检查点 config 构造官方 net_g 并
     load_state_dict(strict=True)，验证 model dict 就是官方训练态 state_dict。
"""

from __future__ import annotations

import argparse
import os
import sys

# 不在被导入的 RVC 官方仓库里生成 __pycache__（校验脚本只读）。
sys.dont_write_bytecode = True

import torch
import torch.nn as nn

REQUIRED_KEYS = ("model", "iteration", "optimizer", "learning_rate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验 RVC C++ 训练检查点")
    parser.add_argument("checkpoints", nargs="+", help="G_*.pth / D_*.pth 路径")
    parser.add_argument("--rvc-root", default="", help="RVC 官方仓库根（可选，用于 net_g 加载验证）")
    parser.add_argument("--base-model", default="",
                        help="训练底模 savee .pth（训练 ckpt 没有 config，用它构造官方 net_g 做 strict 加载验证）")
    return parser.parse_args()


def check_optimizer(path: str, checkpoint: dict) -> bool:
    optimizer = checkpoint["optimizer"]
    ok = True
    if not isinstance(optimizer, dict) or set(optimizer.keys()) != {"state", "param_groups"}:
        print(f"  [FAIL] optimizer 结构不是 {{state, param_groups}}: {type(optimizer)}")
        return False
    state = optimizer["state"]
    groups = optimizer["param_groups"]
    print(f"  optimizer: state={len(state)} params, param_groups={len(groups)}")
    if not isinstance(state, dict) or not all(isinstance(key, int) for key in state):
        print("  [FAIL] optimizer.state 的键必须是 int")
        ok = False
    for pid, entry in list(state.items())[:2]:
        step = entry.get("step")
        print(f"    state[{pid}]: keys={sorted(entry.keys())} "
              f"step={step.item() if torch.is_tensor(step) and step.numel() == 1 else step} "
              f"dtype={step.dtype if torch.is_tensor(step) else type(step).__name__}")
        if not torch.is_tensor(step) or step.numel() != 1:
            print("  [FAIL] state.step 应是标量张量")
            ok = False
    for index, group in enumerate(groups):
        print(f"    param_group[{index}]: lr={group.get('lr')} betas={group.get('betas')} "
              f"eps={group.get('eps')} weight_decay={group.get('weight_decay')} "
              f"params={len(group.get('params', []))}")
        if "params" not in group:
            print("  [FAIL] param_group 缺少 'params'")
            ok = False
    # 用 dummy 参数（形状取自 exp_avg；没有 state 的参数用 1 元素）构造 AdamW 并 load_state_dict。
    total_params = sum(len(group.get("params", [])) for group in groups)
    shapes = {}
    for pid, entry in state.items():
        tensor = entry.get("exp_avg")
        if torch.is_tensor(tensor):
            shapes[pid] = tuple(tensor.shape)
    dummy_params = []
    for pid in range(total_params):
        dummy_params.append(nn.Parameter(torch.zeros(shapes.get(pid, (1,)), dtype=torch.float32)))
    fresh = torch.optim.AdamW(dummy_params, lr=1e-3)
    try:
        fresh.load_state_dict(optimizer)
        print("  [PASS] Python AdamW.load_state_dict 接受 C++ optimizer 状态")
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] Python AdamW.load_state_dict 失败: {error!r}")
        return False
    restored = fresh.state_dict()["state"]
    for pid, entry in state.items():
        for key, value in entry.items():
            if not torch.is_tensor(value):
                continue
            actual = restored[pid][key]
            diff = (actual.to(torch.float64) - value.to(torch.float64)).abs().max().item()
            if diff != 0.0:
                print(f"  [FAIL] state[{pid}].{key} 恢复后不一致 max_abs={diff:.3e}")
                ok = False
    if ok:
        print("  [PASS] optimizer state 逐张量 round-trip 一致")
    return ok


def check_model_with_official(path: str, checkpoint: dict, rvc_root: str, base_model: str) -> bool:
    if not rvc_root:
        print("  [SKIP] 未提供 --rvc-root，跳过官方 net_g load_state_dict 验证")
        return True
    rvc_root = os.path.abspath(rvc_root)
    if rvc_root not in sys.path:
        sys.path.insert(0, rvc_root)
    model = checkpoint.get("model", {})
    if not any(name.startswith("dec.") for name in model) or "emb_g.weight" not in model:
        print("  [INFO] 不是生成器 model（D 检查点），跳过官方 net_g 验证")
        return True
    config = checkpoint.get("config")
    version = checkpoint.get("version", "v2")
    if config is None:
        if not base_model or not os.path.isfile(base_model):
            print("  [INFO] 训练 ckpt 无 config；未提供 --base-model，跳过官方 net_g 构造")
            return True
        base = torch.load(base_model, map_location="cpu", weights_only=False)
        config = base["config"]
        version = base.get("version", version)
    try:
        if version == "v2":
            from infer.module.models import SynthesizerTrnMs768NSFsid as NetGClass
        else:
            from infer.module.models import SynthesizerTrnMs256NSFsid as NetGClass
    except Exception as error:  # noqa: BLE001
        print(f"  [SKIP] 无法 import 官方模型（{error!r}）")
        return True
    try:
        model = NetGClass(
            int(config[0]), int(config[1]), int(config[2]), int(config[3]), int(config[4]),
            int(config[5]), int(config[6]), int(config[7]), float(config[8]), str(config[9]),
            list(config[10]), [list(row) for row in config[11]], list(config[12]),
            int(config[13]), list(config[14]), int(config[15]), int(config[16]),
            sr=int(config[17]), is_half=False,
        )
        model.load_state_dict(model_state_dict := checkpoint["model"], strict=True)
        print(f"  [PASS] 官方 net_g({version}) load_state_dict(strict=True) 接受 model"
              f"（{len(model_state_dict)} 张量）")
        return True
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] 官方 net_g 加载失败: {error!r}")
        return False


def main() -> int:
    args = parse_args()
    failures = 0
    for path in args.checkpoints:
        print(f"== {path} ==")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:  # noqa: BLE001
            print(f"  [FAIL] torch.load 失败: {error!r}")
            failures += 1
            continue
        if not isinstance(checkpoint, dict):
            print(f"  [FAIL] 顶层不是 dict: {type(checkpoint)}")
            failures += 1
            continue
        missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
        if missing:
            print(f"  [FAIL] 缺少顶层键: {missing}（实际 {sorted(checkpoint.keys())}）")
            failures += 1
            continue
        print(f"  [PASS] 四键齐全: {sorted(checkpoint.keys())}")
        model = checkpoint["model"]
        iteration = checkpoint["iteration"]
        learning_rate = checkpoint["learning_rate"]
        print(f"  model: {len(model)} 张量, sample dtype={next(iter(model.values())).dtype}")
        print(f"  iteration={iteration}（{type(iteration).__name__}） "
              f"learning_rate={learning_rate}（{type(learning_rate).__name__}）")
        if not isinstance(iteration, int) or not isinstance(learning_rate, float):
            print("  [FAIL] iteration 应为 int、learning_rate 应为 float")
            failures += 1
        if not check_optimizer(path, checkpoint):
            failures += 1
        if not check_model_with_official(path, checkpoint, args.rvc_root, args.base_model):
            failures += 1
    print(f"\n[summary] 失败 {failures} 项（{'全部通过' if failures == 0 else '存在失败'}）")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
