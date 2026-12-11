#!/usr/bin/env python3
"""对比 C++ 导出的 savee .pth 与官方 process_ckpt.savee 语义（P1-9）。

用法（voc 根目录，gsv venv Python）：
    gsv_cpp/out/pyenv/venv/Scripts/python.exe code/backend/inference/models/rvc/common/test/compare_savee.py \
        --exported out/rvc_train/smoke_p03/smoke_48k_v2_savee.pth \
        --official assets/weights/f0G48k_infer.pth \
        --rvc-root Retrieval-based-Voice-Conversion-WebUI

校验（对齐官方 train/process_ckpt.py:31-69）：
  1) 顶层字段顺序 = ['weight','config','info','sr','f0','version']（单说话人无 speaker_info）；
  2) weight 全部 float16、剔除 enc_q、与官方参考 key 集合一致；
  3) config 与官方参考逐项相等；sr/f0/version 类型+数值一致；
  4) 可选 --rvc-root：用官方 infer.module.models 构造 net_g，load_state_dict(strict=False)
     必须 0 unexpected（缺的只有 enc_q）。
--official 也可以传官方 download 布局（{'model':...}）的路径，脚本会临时复刻 process_ckpt.savee
生成官方参考（写到临时目录，不改 RVC 仓库）。
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import OrderedDict, Counter

sys.dont_write_bytecode = True

import torch

EXPECTED_FIELDS = ["weight", "config", "info", "sr", "f0", "version"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对比 C++ savee 导出与官方 process_ckpt.savee")
    parser.add_argument("--exported", required=True, help="C++ 导出的 savee .pth")
    parser.add_argument("--official", required=True,
                        help="官方 savee .pth，或官方 download 布局 .pth（脚本会复刻官方 savee）")
    parser.add_argument("--rvc-root", default="", help="RVC 官方仓库根（用于官方 net_g 加载验证）")
    parser.add_argument("--version", default="", help="download 布局参考的 version（默认读文件名）")
    parser.add_argument("--sr", type=int, default=48000, help="download 布局参考的采样率")
    return parser.parse_args()


def replicate_official_savee(source: str, sr: int, if_f0: int, version: str, out_path: str) -> dict:
    """按官方 train/process_ckpt.py::savee 逐行复刻（只改落盘位置），返回 dict。"""
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    if "model" not in ckpt:
        return ckpt
    weight = ckpt["model"]
    opt = OrderedDict()
    opt["weight"] = {}
    for key in weight.keys():
        if "enc_q" in key:
            continue
        opt["weight"][key] = weight[key].half()
    if version == "v1":
        ups, kernels = ([10, 4, 2, 2, 2], [16, 16, 4, 4, 4]) if sr == 32000 else (
            [10, 10, 2, 2], [16, 16, 4, 4]) if sr == 40000 else (
            [10, 6, 2, 2, 2], [16, 16, 4, 4, 4])
    else:
        ups, kernels = ([10, 8, 2, 2], [20, 16, 4, 4]) if sr == 32000 else (
            [12, 10, 2, 2], [24, 20, 4, 4])
    opt["config"] = [
        (1024 if sr == 32000 else 2048) // 2 + 1, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]], ups, 512, kernels, 109, 256, sr,
    ]
    opt["info"] = "official process_ckpt.savee (replicated)"
    opt["sr"] = sr
    opt["f0"] = if_f0
    opt["version"] = version
    torch.save(opt, out_path)
    return opt


def main() -> int:
    args = parse_args()
    failures = 0
    exported = torch.load(args.exported, map_location="cpu", weights_only=False)
    official = torch.load(args.official, map_location="cpu", weights_only=False)
    if "model" in official and "config" not in official:
        version = args.version or ("v1" if "pretrained_v1" in args.official else "v2")
        tmp_path = os.path.join(tempfile.mkdtemp(prefix="rvc_official_savee_"), "official.pth")
        official = replicate_official_savee(args.official, args.sr, 1, version, tmp_path)
        print(f"[info] 官方 download 布局 → 已按 process_ckpt.savee 复刻参考：{tmp_path}")

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<28} {detail}")
        if not ok:
            failures += 1

    check("field_order", list(exported.keys()) == EXPECTED_FIELDS,
          f"{list(exported.keys())}（官方 {EXPECTED_FIELDS}）")
    exported_dtypes = Counter(str(t.dtype) for t in exported["weight"].values())
    check("weight_dtype_half",
          exported_dtypes == Counter({"torch.float16": len(exported["weight"])}),
          str(dict(exported_dtypes)))
    check("no_enc_q", all("enc_q" not in k for k in exported["weight"]),
          f"enc_q keys={len([k for k in exported['weight'] if 'enc_q' in k])}")
    check("weight_key_set", set(exported["weight"]) == set(official["weight"]),
          f"C++={len(exported['weight'])} official={len(official['weight'])}")
    check("config_equal", exported["config"] == official["config"], f"{exported['config']}")
    check("sr_f0_version",
          (exported["sr"], exported["f0"], exported["version"]) ==
          (official["sr"], official["f0"], official["version"]),
          f"{exported['sr']}/{exported['f0']}/{exported['version']}")
    check("speaker_info_absent",
          exported.get("speaker_info") == official.get("speaker_info") is None,
          f"C++={exported.get('speaker_info')} official={official.get('speaker_info')}")
    check("types",
          isinstance(exported["sr"], int) and isinstance(exported["f0"], int) and
          isinstance(exported["version"], str) and isinstance(exported["info"], str),
          "sr:int f0:int version:str info:str")

    if args.rvc_root:
        rvc_root = os.path.abspath(args.rvc_root)
        if rvc_root not in sys.path:
            sys.path.insert(0, rvc_root)
        try:
            from infer.module.models import SynthesizerTrnMs768NSFsid, SynthesizerTrnMs256NSFsid
            config = exported["config"]
            model_class = (SynthesizerTrnMs256NSFsid if exported["version"] == "v1"
                           else SynthesizerTrnMs768NSFsid)
            model = model_class(
                config[0], config[1], config[2], config[3], config[4], config[5], config[6],
                config[7], float(config[8]), config[9], config[10], config[11], config[12],
                config[13], config[14], config[15], config[16], sr=config[17], is_half=False)
            incompat = model.load_state_dict(exported["weight"], strict=False)
            non_encq_missing = [k for k in incompat.missing_keys if not k.startswith("enc_q")]
            check("official_netg_load",
                  not incompat.unexpected_keys and not non_encq_missing,
                  f"unexpected={len(incompat.unexpected_keys)} missing(non-enc_q)={non_encq_missing}")
        except Exception as error:  # noqa: BLE001
            check("official_netg_load", False, repr(error))
    else:
        print("[SKIP] 未提供 --rvc-root，跳过官方 net_g 加载验证")

    print(f"\n[summary] 失败 {failures} 项（{'全部通过' if failures == 0 else '存在失败'}）")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
