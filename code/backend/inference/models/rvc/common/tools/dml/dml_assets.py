"""RVC DirectML ONNX 资产布局与 meta.json 生成（export_rvc_onnx.py 的辅助模块）。

C++ 侧 `rvc::models::dml`（code/backend/inference/models/rvc/common/src/models/dml/）和本模块必须保持下面这套
目录/文件名/字段约定一致；改动任何一项都要同时改两边并在 wave2 报告里记录。

目录布局（onnx_root 默认 <rvc_root>/assets/onnx）::

    <onnx_root>/
      hubert.onnx             HuBERT/ContentVec 图（一次前向同时给 v1/v2 特征）
      hubert.meta.json        输入输出名/维度/帧数公式/校验数值
      rmvpe.onnx              RMVPE 网络（mel → salience；mel 与 decode 在 CPU）
      rmvpe.meta.json         mel 参数（1024/160/128/30/8000、32 帧对齐）/阈值/校验数值
      manifest.json           顶层索引：图清单 + 每个 net_g 模型的签名
      <model_stem>/
        net_g.onnx            与该 .pth 一一对应的生成器图（emb_g 权重已烘焙）
        net_g.meta.json       版本/采样率/f0/说话人数/通道/上采样乘积/噪声输入/校验数值

net_g 图必须**从要转换的同一个 .pth 导出**（emb_g 行与权重都烘焙进图）；meta.json 里记录
checkpoint 路径、大小与 sha256，C++ 启动 DML 前用 version/f0/sr/n_spk/inter_channels/
upsample_rate_product 六项签名与 .pth 的 config 对拍，不匹配就给出可读错误（提示重新导出）。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

FORMAT_VERSION = 1

HUBERT_ONNX = "hubert.onnx"
HUBERT_META = "hubert.meta.json"
RMVPE_ONNX = "rmvpe.onnx"
RMVPE_META = "rmvpe.meta.json"
NET_G_ONNX = "net_g.onnx"
NET_G_META = "net_g.meta.json"
MANIFEST = "manifest.json"

#: net_g 图的输入名（与 C++ rvc::models::dml 的常量一致）。
NET_G_INPUT_NAMES = (
    "phone",
    "phone_lengths",
    "pitch",
    "pitchf",
    "sid",
    "z_noise",
    "src_noise",
)
#: if_f0 == 0（nono）模型的输入集合。
NET_G_INPUT_NAMES_NOF0 = ("phone", "phone_lengths", "sid", "z_noise", "src_noise")
NET_G_OUTPUT_NAME = "audio"

#: RMVPE mel 前端参数（官方 infer/rmvpe.py MelSpectrogram + C++ models/rmvpe.cpp）。
RMVPE_MEL = {
    "sample_rate": 16000,
    "n_fft": 1024,
    "hop_length": 160,
    "win_length": 1024,
    "n_mels": 128,
    "fmin": 30.0,
    "fmax": 8000.0,
    "log_clamp": 1e-5,
    "center": True,
    "pad_mode": "reflect",
    "frames_alignment": 32,
    "decode_threshold": 0.03,
}

HUBERT_FRAME_HOP = 320
HUBERT_CONV_FRONT_END = 400
HUBERT_SAMPLE_RATE = 16000


def onnx_root_default(rvc_root: Path) -> Path:
    """默认 ONNX 资产根：<rvc_root>/assets/onnx（与 C++ layout 约定一致）。"""
    return Path(rvc_root) / "assets" / "onnx"


def model_dir(onnx_root: Path, model_stem: str) -> Path:
    return Path(onnx_root) / model_stem


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _finite_json(value):
    """把非有限浮点（inf/NaN，例如逐位一致的 SNR=inf）转成 null。

    Python json 默认会写 `Infinity`/`NaN`——这不是合法 JSON，C++ 侧用 boost::json 解析会直接
    报 syntax error（实测）。这里统一降级为 null，保证 meta.json 是标准 JSON。
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    """缩进 JSON（UTF-8、无 BOM、标准 JSON）；先写临时文件再替换，避免半写文件被 C++ 读到。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_finite_json(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _runtime_strings(torch_version: str, onnx_version, ort_version) -> dict:
    return {
        "torch": torch_version,
        "onnx": onnx_version,
        "onnxruntime": ort_version,
    }


def hubert_meta(
    *,
    size_bytes: int,
    rvc_root: Path,
    hubert_dir: Path,
    torch_version: str,
    onnx_version,
    ort_version,
    opset: int,
    verification: list,
    torch_ref_vs_eager: list,
    input_samples: int,
    output_frames: int,
) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "kind": "hubert",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": HUBERT_ONNX,
        "size_bytes": int(size_bytes),
        "opset": int(opset),
        "source_model": str(hubert_dir),
        "rvc_root": str(rvc_root),
        "runtime": _runtime_strings(torch_version, onnx_version, ort_version),
        "sample_rate": HUBERT_SAMPLE_RATE,
        "attention": "eager",
        "frames": {
            "conv_front_end": HUBERT_CONV_FRONT_END,
            "hop": HUBERT_FRAME_HOP,
            "formula": "floor((samples - 400) / 320) + 1",
        },
        "input": {
            "name": "input_values",
            "dtype": "float32",
            "shape": ["batch", "samples"],
            "sample_rate": HUBERT_SAMPLE_RATE,
        },
        "outputs": [
            {
                "name": "feat_v1",
                "dtype": "float32",
                "shape": ["batch", "frames", 256],
                "hubert_version": "v1",
                "tap": "hidden_states[9] -> final_proj",
            },
            {
                "name": "feat_v2",
                "dtype": "float32",
                "shape": ["batch", "frames", 768],
                "hubert_version": "v2",
                "tap": "last_hidden_state",
            },
        ],
        "example": {"input_samples": int(input_samples), "output_frames": int(output_frames)},
        "verification": {
            "torch_ref_vs_eager": torch_ref_vs_eager,
            "torch_vs_ort_cpu": verification,
        },
    }


def rmvpe_meta(
    *,
    size_bytes: int,
    rvc_root: Path,
    model_path: Path,
    torch_version: str,
    onnx_version,
    ort_version,
    opset: int,
    verification: list,
    official_onnx: dict | None,
    mel_frames: int,
    mel_padded_frames: int,
) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "kind": "rmvpe",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": RMVPE_ONNX,
        "size_bytes": int(size_bytes),
        "opset": int(opset),
        "source_model": str(model_path),
        "rvc_root": str(rvc_root),
        "runtime": _runtime_strings(torch_version, onnx_version, ort_version),
        "mel": RMVPE_MEL,
        "input": {
            "name": "mel",
            "dtype": "float32",
            "shape": ["batch", 128, "frames_padded"],
            "note": "log(clamp(mel, min=1e-5))；frames_padded 必须是 32 的倍数（C++ 侧补齐后送网络）",
        },
        "output": {
            "name": "salience",
            "dtype": "float32",
            "shape": ["batch", "frames_padded", 360],
            "note": "网络输出后裁回原始 mel 帧数，再在 CPU 做 local-average cents 解码",
        },
        "example": {"mel_frames": int(mel_frames), "mel_padded_frames": int(mel_padded_frames)},
        "official_onnx_asset": official_onnx,
        "verification": {"torch_vs_ort_cpu": verification},
    }


def net_g_meta(
    *,
    size_bytes: int,
    model_stem: str,
    checkpoint: Path,
    checkpoint_size_bytes: int,
    checkpoint_sha256: str,
    model: dict,
    torch_version: str,
    onnx_version,
    ort_version,
    opset: int,
    relative_attention_patch: int,
    equivalence_note: str,
    dynamic_frames: list,
    export_vs_official_infer: dict,
    equivalence_with_official_infer: bool,
    verification: list,
    weight_norm_removed: bool,
    frames: int,
    nsf_samples: int,
) -> dict:
    if_f0 = int(model["f0"])
    inputs = []
    for name in NET_G_INPUT_NAMES if if_f0 else NET_G_INPUT_NAMES_NOF0:
        if name == "phone":
            dtype, shape = "float32", ["batch", "frames", int(model["text_channels"])]
        elif name in ("phone_lengths", "sid"):
            dtype, shape = "int64", ["batch"]
        elif name == "pitch":
            dtype, shape = "int64", ["batch", "frames"]
        elif name == "pitchf":
            dtype, shape = "float32", ["batch", "frames"]
        elif name == "z_noise":
            dtype, shape = "float32", ["batch", int(model["inter_channels"]), "frames"]
        elif name == "src_noise":
            dtype, shape = "float32", ["batch", "nsf_samples", 1]
        else:  # pragma: no cover - 常量表与分支保持同步
            raise AssertionError(name)
        inputs.append({"name": name, "dtype": dtype, "shape": shape})
    return {
        "format_version": FORMAT_VERSION,
        "kind": "net_g",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": NET_G_ONNX,
        "size_bytes": int(size_bytes),
        "opset": int(opset),
        "model_stem": model_stem,
        "model": {
            "checkpoint": str(checkpoint),
            "checkpoint_size_bytes": int(checkpoint_size_bytes),
            "checkpoint_sha256": checkpoint_sha256,
            "version": model["version"],
            "f0": int(model["f0"]),
            "sr": int(model["target_sr"]),
            "n_spk": int(model["n_spk"]),
            "inter_channels": int(model["inter_channels"]),
            "text_channels": int(model["text_channels"]),
            "upsample_rate_product": int(model["upsample_rate_product"]),
            "nsf_upsample": int(model["upsample_rate_product"]),
            "hubert_version": model["version"],
        },
        "runtime": _runtime_strings(torch_version, onnx_version, ort_version),
        "inputs": inputs,
        "outputs": [
            {
                "name": NET_G_OUTPUT_NAME,
                "dtype": "float32",
                "shape": ["batch", 1, "samples"],
                "note": "samples = frames * upsample_rate_product",
            }
        ],
        "noise": {
            "z_noise": "替换官方 infer() 的 randn_like(m_p)（0.66666 缩放仍在图内）",
            "src_noise": "替换 SineGen 的 noise_amp * randn_like(sine_waves)，形状 [1, frames*upp, 1]",
            "rand_ini": "harmonic_num=0 → dim=1 → rand_ini 恒 0，等价 zeros（导出时断言 dim==1）",
        },
        "example": {"frames": int(frames), "nsf_samples": int(nsf_samples)},
        "weight_norm_removed": bool(weight_norm_removed),
        "relative_attention": {
            "patched_modules": int(relative_attention_patch),
            "note": "官方相对位置注意力的数据依赖 pad 会被 torch.onnx.export 固化成 trace 长度；"
            "导出时用 attention_patch.dynamic_attention（matmul/gather/arange）重写，"
            "图在任意 T 上数值正确（dynamic_frames 自检，见报告 §导出 bug）。",
        },
        "export_vs_official_infer": export_vs_official_infer,
        "equivalence_note": equivalence_note,
        "equivalence_with_official_infer": bool(equivalence_with_official_infer),
        "dynamic_frames": dynamic_frames,
        "verification": {"torch_vs_ort_cpu": verification},
    }


def manifest(
    *,
    rvc_root: Path,
    onnx_root: Path,
    graphs: dict,
    models: dict,
    runtime: dict,
    torch_version: str,
) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": "rvc_onnx_manifest",
        "rvc_root": str(rvc_root),
        "onnx_root": str(onnx_root),
        "layout": {
            "hubert": HUBERT_ONNX,
            "hubert_meta": HUBERT_META,
            "rmvpe": RMVPE_ONNX,
            "rmvpe_meta": RMVPE_META,
            "net_g": "<model_stem>/" + NET_G_ONNX,
            "net_g_meta": "<model_stem>/" + NET_G_META,
        },
        "graphs": graphs,
        "models": models,
        "runtime": runtime,
        "exporter": {
            "script": "code/backend/inference/models/rvc/common/tools/dml/export_rvc_onnx.py",
            "helper": "code/backend/inference/models/rvc/common/tools/dml/dml_assets.py",
            "torch": torch_version,
        },
    }


def graph_entry(path: Path, meta_name: str) -> dict:
    return {
        "file": path.name,
        "meta": meta_name,
        "size_bytes": int(path.stat().st_size) if path.is_file() else 0,
    }
