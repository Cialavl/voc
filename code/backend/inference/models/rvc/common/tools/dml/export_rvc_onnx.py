"""Export RVC inference networks to ONNX so a native C++ engine can run them on
ONNX Runtime's DirectML execution provider.

Background
----------
Official RVC (Retrieval-based-Voice-Conversion-WebUI, commit 81eed5e) supports three
inference backends in Python:

  * CUDA / CPU (configs/config.py:21-66,104-128,222-285),
  * DirectML via torch_directml when no eligible CUDA device exists
    (configs/config.py:89-128,271-278; --dml forces it).

The voc C++ engine links a CPU-only static LibTorch 2.15, which has no DirectML
(privateuseone) backend, so the native equivalent of the official DML path is:
export the neural networks to ONNX and run them through ONNX Runtime's DML EP,
keeping every DSP/index/audio-IO stage on the CPU.  The official code already does
exactly this for RMVPE on DML (infer/rmvpe.py:512-519,541-562 uses onnxruntime with
DmlExecutionProvider and the shipped assets/rmvpe/rmvpe.onnx), so ONNX Runtime is the
established DML execution path in the reference implementation as well.

Graphs exported here (all float32, batch fixed to 1, time axis dynamic)
-----------------------------------------------------------------------
1. hubert.onnx -- infer/hubert.py:68-127 (what pipeline.vc feeds to net_g)
     input : input_values[1, N]            raw 16 kHz mono waveform
     outputs: feat_v1[1, T, 256]           layer 9 + final_proj  (RVC v1)
              feat_v2[1, T, 768]           last_hidden_state     (RVC v2)
   T = floor((N - 400) / 320) + 1 for the ContentVec/HuBERT conv front-end.

2. rmvpe.onnx -- infer/rmvpe.py:362-401,484-608
     input : mel[1, 128, T32]              log-mel (log(clamp(mel, min=1e-5))),
                                           T32 = padded up to a multiple of 32
     output: salience[1, T32, 360]         per-frame cents salience, sigmoid output;
                                           decode()/to_local_average_cents stay in C++

3. net_g.onnx -- infer/module/models.py:531-737 SynthesizerTrnMs*NSFsid.infer
     inputs : phone[1, T, 768]             HuBERT features after the x2 interpolation
                                           of infer/vc/pipeline.py:198
              phone_lengths[1]            int64 p_len
              pitch[1, T]                 int64 coarse f0 buckets (1..255)
              pitchf[1, T]                float continuous f0
              sid[1]                      int64 speaker id
              z_noise[1, 192, T]          standard normal noise for z_p
              src_noise[1, T*480, 1]      standard normal noise for the NSF excitation
     output : audio[1, 1, T*480]           waveform at the model sample rate

   相对位置注意力：官方 infer/module/attentions.py 的 _relative_position_to_absolute_position /
   _absolute_position_to_relative_position 用 data-dependent Python int 计算 Pad/view 边界，
   torch.onnx.export 会把这些 int 固化成 trace 长度的常量（导出的图只在 traced T 正确 ——
   wave1 原型恰好用 T=198 未暴露）。本脚本导出时用 attention_patch.dynamic_attention 把这三个
   辅助函数重写为 matmul/gather/arange 等价实现，并逐 T 对拍（--verify 的 dynamic_frames）。

   Official infer draws two Gaussian tensors:
     * z_p = (m_p + exp(logs_p) * randn_like(m_p) * 0.66666) * x_mask
       (infer/module/models.py:675-677),
     * NSF excitation noise = noise_amp * randn_like(sine_waves)
       (infer/module/models.py:334-344).
   Both are lifted to explicit inputs here so the exported graph is deterministic;
   C++ generates the noise with its own RNG and can therefore be compared sample by
   sample against the Python reference.  The rest of infer (emb_g, enc_p, flow
   reverse, decoder) is the official module code, unmodified.

Verification (--verify, default on; requires onnxruntime)
----------------------------------------------------------
For every graph: CPU torch eager vs ORT CPU EP on identical inputs (max abs / SNR),
plus net_g graph vs the unmodified official infer() under a patched torch.randn_like,
and rmvpe vs the official assets/rmvpe/rmvpe.onnx.  --golden-dir DIR additionally writes
the raw float32 inputs plus torch reference outputs so the standalone C++ prototype in
out/tmp/dml_proto (and the official torch-directml capture) can consume exactly the
same tensors.

Asset layout / meta.json (consumed by code/backend/inference/models/rvc/common/src/models/dml, keep in sync)
----------------------------------------------------------------------------------
Default output root = <rvc-root>/assets/onnx (override with --onnx-dir):

    hubert.onnx + hubert.meta.json        shared by every model
    rmvpe.onnx  + rmvpe.meta.json         shared by every model
    manifest.json                         index (graphs + per-model signatures)
    <model_stem>/net_g.onnx               one graph PER .pth (emb_g weights baked in)
    <model_stem>/net_g.meta.json          version/f0/sr/n_spk/inter/upsample + sha256

net_g 图必须从要转换的同一个 .pth 导出；C++ 侧用 meta.json 的六项签名与 .pth 的
config 对拍，不匹配就报错（提示重新导出）。布局常量与 meta 字段定义在
code/backend/inference/models/rvc/common/tools/dml/dml_assets.py。

Typical invocations (reference env with torch 2.4.1 and the RVC source tree):

    # 1) 共享图 + 两个内置 48k 变体（最低验收集）：
    python code/backend/inference/models/rvc/common/tools/dml/export_rvc_onnx.py --rvc-root <RVC repo> \
        --variants v1-48k-f0,v2-48k-f0

    # 2) 用户模型（每个要跑 DML 的 .pth 一张图）：
    python code/backend/inference/models/rvc/common/tools/dml/export_rvc_onnx.py --rvc-root <RVC repo> \
        --models net_g --net-g-checkpoints <a.pth>,<b.pth>

    # 3) 兼容 wave1 原型目录（旧 --out-dir / --golden-dir 用法）：
    python code/backend/inference/models/rvc/common/tools/dml/export_rvc_onnx.py --rvc-root <RVC repo> \
        --out-dir out/tmp/dml_proto/onnx --golden-dir out/tmp/dml_proto/golden \
        --net-g-checkpoint <RVC>/assets/weights/variants/v2-48k-f0.pth

默认写 <rvc-root>/assets/onnx（用户显式要求 DML 资产随 RVC 包布局）；除此之外不修改
参考仓库文件；已存在的图 + meta 默认跳过（--force 重新导出）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import attention_patch
import dml_assets

# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

DEFAULT_SEED = 20261125

#: RVC NSF source module upsamples f0 by prod(upsample_rates) = 12*10*2*2 for 48 kHz
#: models (infer/module/models.py:474).  Baked into the export graph; the C++ side must
#: generate src_noise at this length.
NETG_NSF_UPSAMPLE = 480


def log(msg: str) -> None:
    print(f"[export] {msg}", flush=True)


def snr_db(ref: np.ndarray, out: np.ndarray) -> float:
    """Signal-to-noise ratio of out against ref (dB)."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    out = np.asarray(out, dtype=np.float64).ravel()
    noise = ref - out
    denom = float(np.sum(noise * noise))
    if denom == 0.0:
        return float("inf")
    return 10.0 * math.log10(float(np.sum(ref * ref)) / denom)


def compare(name: str, ref, out) -> dict:
    a = ref.detach().cpu().numpy() if torch.is_tensor(ref) else np.asarray(ref)
    b = out.detach().cpu().numpy() if torch.is_tensor(out) else np.asarray(out)
    if a.shape != b.shape:
        raise SystemExit(f"[export] {name}: shape mismatch ref={a.shape} out={b.shape}")
    max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
    result = {"name": name, "shape": list(a.shape), "max_abs": max_abs, "snr_db": snr_db(a, b)}
    log(f"{name}: shape={list(a.shape)} max_abs={max_abs:.3e} snr={result['snr_db']:.1f} dB")
    return result


def save_raw(path: Path, tensor) -> dict:
    arr = tensor.detach().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor)
    if arr.dtype == np.int64:
        arr = np.ascontiguousarray(arr.astype(np.int64))
        dtype = "int64"
    else:
        arr = np.ascontiguousarray(arr.astype(np.float32))
        dtype = "float32"
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return {"file": path.name, "shape": list(arr.shape), "dtype": dtype}


def load_audio_16k(path: Path, max_samples: int | None = None) -> np.ndarray:
    """Decode path to mono float32 16 kHz.

    Export verification only needs a representative waveform, so soundfile + librosa
    resampling is enough; the exact 16 kHz array used by the official-DML A/B capture is
    dumped separately by capture_rvc_dml_ref.py.
    """
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    audio = np.asarray(audio, dtype=np.float32)
    if max_samples is not None:
        audio = audio[:max_samples]
    return audio


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    """Official input peak normalisation (infer/vc/modules.py:243-245)."""
    audio_max = float(np.abs(audio).max()) / 0.95
    if audio_max > 1:
        audio = audio / audio_max
    return np.asarray(audio, dtype=np.float32)


# --------------------------------------------------------------------------------------
# HuBERT
# --------------------------------------------------------------------------------------


class HubertExport(torch.nn.Module):
    """Official RVC feature taps, infer/hubert.py:68-127.

    v1 = final_proj(hidden_states[9]) (256 channels), v2 = last_hidden_state (768).
    attention_mask is None because the inference pipeline always runs a single unpadded
    utterance (infer/vc/pipeline.py:165-174).
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor):
        with torch.no_grad():
            outputs = self.model(
                input_values=input_values,
                attention_mask=None,
                output_hidden_states=True,
                return_dict=True,
            )
            return self.model.final_proj(outputs.hidden_states[9]), outputs.last_hidden_state


def load_hubert_eager(rvc_root: Path):
    """Load local ContentVec/HuBERT with eager attention, like the official DML path.

    infer/hubert.py:43-45 forces attn_implementation="eager" for DirectML.  Using the same
    attention implementation for the ONNX graph keeps the exported math equal to what
    torch-directml executes and avoids exporting scaled_dot_product_attention.
    """
    from infer.hubert import HubertModelWithFinalProj

    model_path = rvc_root / "assets" / "hubert_base"
    model = HubertModelWithFinalProj.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    return model.to(torch.device("cpu")).eval()


def export_hubert(args, report: dict) -> dict:
    """导出 hubert.onnx + hubert.meta.json；返回 manifest 的 graph 条目。"""
    from infer.hubert import extract_hubert_features, load_hubert_model

    onnx_root = args.onnx_root
    out_path = onnx_root / dml_assets.HUBERT_ONNX
    meta_path = onnx_root / dml_assets.HUBERT_META
    log("loading HuBERT (reference attention backend + eager for export)")
    t0 = time.time()
    ref_model = load_hubert_model(torch.device("cpu"), is_half=False)
    exp_model = load_hubert_eager(args.rvc_root)
    log(f"hubert loaded in {time.time() - t0:.1f}s")

    audio = peak_normalize(load_audio_16k(args.audio, max_samples=args.audio_samples))
    dummy = torch.from_numpy(audio).unsqueeze(0)
    with torch.no_grad():
        ref_v1 = extract_hubert_features(ref_model, dummy, "v1", padding_mask=None)
        ref_v2 = extract_hubert_features(ref_model, dummy, "v2", padding_mask=None)

    wrapper = HubertExport(exp_model).eval()
    with torch.no_grad():
        torch_v1, torch_v2 = wrapper(dummy)

    report["hubert_torch_ref_vs_eager"] = [
        compare("hubert.torch_ref_vs_eager.v1", ref_v1, torch_v1),
        compare("hubert.torch_ref_vs_eager.v2", ref_v2, torch_v2),
    ]

    t0 = time.time()
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["input_values"],
        output_names=["feat_v1", "feat_v2"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "samples"},
            "feat_v1": {0: "batch", 1: "frames"},
            "feat_v2": {0: "batch", 1: "frames"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
    )
    export_s = time.time() - t0
    log(f"hubert.onnx exported in {export_s:.1f}s ({out_path.stat().st_size / 1e6:.1f} MB)")

    report["hubert"] = {
        "file": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "export_s": export_s,
        "input_samples": int(dummy.shape[1]),
        "output_frames": int(torch_v2.shape[1]),
        "torch_ref_vs_eager": report["hubert_torch_ref_vs_eager"],
        "verification": [],
    }

    if args.verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_v1, ort_v2 = sess.run(None, {"input_values": dummy.numpy()})
        report["hubert"]["verification"] = [
            compare("hubert.ort_cpu.v1", torch_v1, ort_v1),
            compare("hubert.ort_cpu.v2", torch_v2, ort_v2),
        ]
        if args.golden_dir is not None:
            g = args.golden_dir
            shapes = {}
            shapes["hubert_input"] = save_raw(g / "hubert_input.bin", dummy)
            shapes["hubert_ref_v1"] = save_raw(g / "hubert_ref_v1.bin", ref_v1)
            shapes["hubert_ref_v2"] = save_raw(g / "hubert_ref_v2.bin", ref_v2)
            shapes["hubert_ort_v2"] = save_raw(g / "hubert_ort_v2.bin", ort_v2)
            report["hubert"]["golden"] = shapes
        report["hubert"]["ort"] = {"version": ort.__version__}

    ort_version = report["hubert"].get("ort", {}).get("version")
    dml_assets.write_json(
        meta_path,
        dml_assets.hubert_meta(
            size_bytes=out_path.stat().st_size,
            rvc_root=args.rvc_root,
            hubert_dir=args.rvc_root / "assets" / "hubert_base",
            torch_version=torch.__version__,
            onnx_version=report.get("onnx"),
            ort_version=ort_version,
            opset=args.opset,
            verification=report["hubert"]["verification"],
            torch_ref_vs_eager=report["hubert_torch_ref_vs_eager"],
            input_samples=int(dummy.shape[1]),
            output_frames=int(torch_v2.shape[1]),
        ),
    )
    report["hubert"]["meta"] = str(meta_path)
    log(f"hubert meta written to {meta_path}")
    return dml_assets.graph_entry(out_path, dml_assets.HUBERT_META)


# --------------------------------------------------------------------------------------
# RMVPE (mel -> salience network only; decode stays in C++)
# --------------------------------------------------------------------------------------


def export_rmvpe(args, report: dict) -> dict:
    """导出 rmvpe.onnx + rmvpe.meta.json；返回 manifest 的 graph 条目。"""
    from infer.rmvpe import E2E, MelSpectrogram

    onnx_root = args.onnx_root
    out_path = onnx_root / dml_assets.RMVPE_ONNX
    meta_path = onnx_root / dml_assets.RMVPE_META
    model_path = args.rvc_root / "assets" / "rmvpe" / "rmvpe.pt"
    log(f"loading RMVPE from {model_path}")
    t0 = time.time()
    e2e = E2E(4, 1, (2, 2))
    e2e.load_state_dict(torch.load(str(model_path), map_location="cpu", weights_only=False))
    e2e.eval().float()
    log(f"rmvpe loaded in {time.time() - t0:.1f}s")

    audio = peak_normalize(load_audio_16k(args.audio, max_samples=args.audio_samples))
    mel_extractor = MelSpectrogram(False, 128, 16000, 1024, 160, None, 30, 8000).to("cpu")
    with torch.no_grad():
        mel = mel_extractor(torch.from_numpy(audio).unsqueeze(0), center=True)
    n_frames = int(mel.shape[-1])
    n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
    if n_pad > 0:
        mel = F.pad(mel, (0, n_pad), mode="constant")
    log(f"rmvpe mel: {n_frames} frames (padded to {mel.shape[-1]})")

    with torch.no_grad():
        torch_out = e2e(mel)[:, :n_frames]

    t0 = time.time()
    torch.onnx.export(
        e2e,
        (mel,),
        str(out_path),
        input_names=["mel"],
        output_names=["salience"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "salience": {0: "batch", 1: "frames"}},
        opset_version=args.opset,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
    )
    export_s = time.time() - t0
    log(f"rmvpe.onnx exported in {export_s:.1f}s ({out_path.stat().st_size / 1e6:.1f} MB)")

    report["rmvpe"] = {
        "file": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "export_s": export_s,
        "mel_frames": n_frames,
        "mel_padded_frames": int(mel.shape[-1]),
        "verification": [],
    }

    if args.verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"mel": mel.numpy()})[0][:, :n_frames]
        report["rmvpe"]["verification"].append(compare("rmvpe.ort_cpu", torch_out, ort_out))

        official = args.rvc_root / "assets" / "rmvpe" / "rmvpe.onnx"
        if official.is_file():
            off_sess = ort.InferenceSession(str(official), providers=["CPUExecutionProvider"])
            off_out = off_sess.run(None, {"input": mel.numpy()})[0][:, :n_frames]
            report["rmvpe"]["verification"].append(
                compare("rmvpe.official_onnx_asset", off_out, ort_out)
            )
            report["rmvpe"]["official_onnx"] = {
                "file": str(official.relative_to(args.rvc_root)),
                "size_bytes": official.stat().st_size,
            }
        if args.golden_dir is not None:
            g = args.golden_dir
            shapes = {}
            shapes["rmvpe_mel"] = save_raw(g / "rmvpe_mel.bin", mel)
            shapes["rmvpe_ref"] = save_raw(g / "rmvpe_ref.bin", torch_out)
            shapes["rmvpe_ort"] = save_raw(g / "rmvpe_ort.bin", ort_out)
            report["rmvpe"]["golden"] = shapes
        report["rmvpe"]["ort"] = {"version": ort.__version__}

    ort_version = report["rmvpe"].get("ort", {}).get("version")
    dml_assets.write_json(
        meta_path,
        dml_assets.rmvpe_meta(
            size_bytes=out_path.stat().st_size,
            rvc_root=args.rvc_root,
            model_path=model_path,
            torch_version=torch.__version__,
            onnx_version=report.get("onnx"),
            ort_version=ort_version,
            opset=args.opset,
            verification=report["rmvpe"]["verification"],
            official_onnx=report["rmvpe"].get("official_onnx"),
            mel_frames=n_frames,
            mel_padded_frames=int(mel.shape[-1]),
        ),
    )
    report["rmvpe"]["meta"] = str(meta_path)
    log(f"rmvpe meta written to {meta_path}")
    return dml_assets.graph_entry(out_path, dml_assets.RMVPE_META)


# --------------------------------------------------------------------------------------
# net_g (SynthesizerTrnMs*NSFsid.infer, deterministic noise inputs)
# --------------------------------------------------------------------------------------


def _sine_gen_forward_with_noise(self, f0, upp):
    """Official SineGen.forward (infer/module/models.py:327-344) with the two random
    draws replaced by externally supplied deterministic values.

    * rand_ini = torch.rand(1, 1, self.dim); rand_ini[..., 0] = 0 in _f02sine
      (infer/module/models.py:322-324).  RVC constructs SineGen with harmonic_num=0
      (infer/module/models.py:380-382), hence dim == harmonic_num + 1 == 1 and the tensor
      is all zeros; adding it is a no-op, so substituting zeros is exactly equivalent.
    * noise = noise_amp * torch.randn_like(sine_waves) becomes
      noise_amp * self._pending_noise where _pending_noise is the graph input.
    """
    noise = self._pending_noise
    f0 = f0[:, None].transpose(1, 2)
    rad = f0 / self.sampling_rate * torch.arange(1, upp + 1, device=f0.device)
    rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
    rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
    rad = rad + F.pad(rad_acc, (0, 0, 1, 0))[:, :-1]
    rad = rad.reshape(f0.shape[0], -1, 1)
    rad = torch.multiply(rad, torch.arange(1, self.dim + 1, device=f0.device).reshape(1, 1, -1))
    rad = rad + torch.zeros(1, 1, self.dim, device=f0.device, dtype=rad.dtype)
    sine_waves = torch.sin(2 * np.pi * rad) * self.sine_amp
    uv = self._f02uv(f0)
    uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
    noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
    sine_waves = sine_waves * uv + noise_amp * noise
    return sine_waves, uv, noise


class NetGExport(torch.nn.Module):
    """Official SynthesizerTrnMs*NSFsid.infer (infer/module/models.py:647-679) with the
    two random draws lifted to inputs.

    z_noise replaces torch.randn_like(m_p); src_noise (consumed by the patched
    SineGen.forward above) replaces torch.randn_like(sine_waves).  Everything else --
    emb_g, enc_p, flow(reverse), dec(GeneratorNSF) -- is the official module code.
    """

    def __init__(self, net_g: torch.nn.Module) -> None:
        super().__init__()
        self.net_g = net_g
        sin_gen = net_g.dec.m_source.l_sin_gen
        if sin_gen.dim != 1:
            raise SystemExit(
                "SineGen.dim != 1: the rand_ini==zeros simplification used by this exporter "
                "is only valid for harmonic_num=0 (infer/module/models.py:380-382)"
            )
        sin_gen.forward = types.MethodType(_sine_gen_forward_with_noise, sin_gen)

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        sid: torch.Tensor,
        z_noise: torch.Tensor,
        src_noise: torch.Tensor,
    ):
        net_g = self.net_g
        sin_gen = net_g.dec.m_source.l_sin_gen
        sin_gen._pending_noise = src_noise
        with torch.no_grad():
            g = net_g.emb_g(sid).unsqueeze(-1)
            m_p, logs_p, x_mask = net_g.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * z_noise * 0.66666) * x_mask
            z = net_g.flow(z_p, x_mask, g=g, reverse=True)
            o = net_g.dec(z * x_mask, pitchf, g=g)
        return o


def build_net_g(checkpoint: Path, is_half: bool = False):
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    cpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    config = list(cpt["config"])
    # Official VC.get_vc rewrites config[-3] from emb_g before instantiating
    # (infer/vc/modules.py:174-193).
    config[-3] = int(cpt["weight"]["emb_g.weight"].shape[0])
    version = cpt.get("version", "v1")
    if_f0 = int(cpt.get("f0", 1))
    classes = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }
    net_g = classes[(version, if_f0)](*config, is_half=is_half)
    del net_g.enc_q
    missing, unexpected = net_g.load_state_dict(cpt["weight"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"net_g state_dict mismatch: missing={missing} unexpected={unexpected}")
    net_g.eval()
    net_g = net_g.float()
    info = {
        "checkpoint": str(checkpoint),
        "version": version,
        "f0": if_f0,
        "target_sr": int(cpt["config"][-1]),
        "n_spk": int(config[-3]),
        "inter_channels": int(cpt["config"][2]),
        "upsample_rate_product": int(np.prod(cpt["config"][12])),
    }
    return net_g, info


def build_netg_inputs(frames: int, info: dict, seed: int = DEFAULT_SEED):
    """为 net_g 图准备一组确定性输入（动态帧数自检 / 等价性对拍共用）。"""
    rng = np.random.default_rng(seed)
    phone = torch.from_numpy(
        rng.standard_normal((1, frames, info["text_channels"])).astype(np.float32)
    )
    lengths = torch.tensor([frames], dtype=torch.long)
    pitch = torch.from_numpy(rng.integers(1, 256, size=(1, frames)).astype(np.int64))
    pitchf = torch.from_numpy(rng.uniform(50.0, 1100.0, size=(1, frames)).astype(np.float32))
    pitchf[:, :4] = 0.0
    sid = torch.tensor([0], dtype=torch.long)
    z_noise = torch.from_numpy(
        rng.standard_normal((1, info["inter_channels"], frames)).astype(np.float32)
    )
    src_noise = torch.from_numpy(
        rng.standard_normal((1, frames * info["upsample_rate_product"], 1)).astype(np.float32)
    )
    return phone, lengths, pitch, pitchf, sid, z_noise, src_noise


NET_G_INPUT_NAMES = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "z_noise", "src_noise"]


def export_net_g(args, report: dict, checkpoint: Path, onnx_root: Path) -> dict:
    """导出单个模型的 net_g.onnx + net_g.meta.json；返回 manifest 的 model 条目。

    net_g 图的 emb_g 权重与说话人行数都烘焙在图里，所以必须与要转换的 .pth 一一对应；
    meta.json 记录 checkpoint 路径/大小/sha256 与六项模型签名，C++ 侧据此对拍。
    """
    model_stem = checkpoint.stem
    out_dir = dml_assets.model_dir(onnx_root, model_stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / dml_assets.NET_G_ONNX
    meta_path = out_dir / dml_assets.NET_G_META
    log(f"loading net_g from {checkpoint} → {out_dir}")
    t0 = time.time()
    net_g, info = build_net_g(checkpoint, is_half=False)
    info["text_channels"] = 768 if info["version"] == "v2" else 256
    log(f"net_g loaded in {time.time() - t0:.1f}s: {info}")
    # 参考模型：独立再建一份「未 patch 的原版」，用于等价性验证（不能 deepcopy：weight_norm
    # 的参数不是 graph leaf，torch 2.4 会拒绝）。
    log("loading independent reference net_g (unpatched) for equivalence check ...")
    ref_net_g, _ = build_net_g(checkpoint, is_half=False)

    audio = peak_normalize(load_audio_16k(args.audio, max_samples=args.audio_samples))
    rng = np.random.default_rng(DEFAULT_SEED)
    from infer.hubert import extract_hubert_features, load_hubert_model

    hubert = load_hubert_model(torch.device("cpu"), is_half=False)
    with torch.no_grad():
        feats = extract_hubert_features(
            hubert, torch.from_numpy(audio).unsqueeze(0), info["version"], padding_mask=None
        )
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    del hubert
    frames = int(feats.shape[1])
    p_len = torch.tensor([frames], dtype=torch.long)
    pitch = torch.from_numpy(rng.integers(1, 256, size=(1, frames)).astype(np.int64))
    pitchf = torch.from_numpy(rng.uniform(50.0, 1100.0, size=(1, frames)).astype(np.float32))
    pitchf[:, :4] = 0.0
    sid = torch.tensor([0], dtype=torch.long)
    z_noise = torch.from_numpy(rng.standard_normal((1, info["inter_channels"], frames)).astype(np.float32))
    nsf_len = frames * info["upsample_rate_product"]
    src_noise = torch.from_numpy(rng.standard_normal((1, nsf_len, 1)).astype(np.float32))
    log(f"net_g inputs: phone={tuple(feats.shape)} frames={frames} nsf_len={nsf_len}")

    # —— 动态相对位置注意力补丁（task-11 关键修复）——
    # 官方 MultiHeadAttention 的 _relative_position_to_absolute_position /
    # _absolute_position_to_relative_position 用 data-dependent Python int 计算 Pad/view 边界；
    # torch.onnx.export 会把这些 int 固化成 trace 长度上的常量，导致导出的图**只在 T=traced
    # 时数值正确**（wave1 原型恰好用 T=198 没发现；任意其它 T 会 Reshape size mismatch，
    # CPU/DML EP 都一样）。attention_patch.dynamic_attention 用 matmul/gather/arange 实现同一
    # 数学，逐 T 对拍见 --verify 的 dynamic_frames 检查。
    patched_attention = attention_patch.patch_relative_attention(net_g)
    log(f"relative attention patched: {patched_attention} MultiHeadAttention modules")
    export_model = NetGExport(net_g).eval()
    with torch.no_grad():
        torch_out = export_model(feats, p_len, pitch, pitchf, sid, z_noise, src_noise)
    log(f"net_g torch output: {tuple(torch_out.shape)}")

    # Equivalence with the unmodified official infer(): ref_net_g is an independent load of the
    # official module (original SineGen.forward + original relative attention), and the two random
    # draws are supplied by patching torch.randn_like in the order infer() consumes them
    # (z_p first, then the NSF excitation).
    noise_sequence = iter([z_noise, src_noise])
    original_randn_like = torch.randn_like
    eq_ok = False
    try:
        def _patched_randn_like(tensor, *a, **kw):
            return next(noise_sequence).to(device=tensor.device, dtype=tensor.dtype)

        torch.randn_like = _patched_randn_like
        with torch.no_grad():
            official_out = ref_net_g.infer(feats, p_len, pitch, pitchf, sid)[0]
        eq_ok = True
    finally:
        torch.randn_like = original_randn_like
    equivalence = compare(f"net_g.{model_stem}.export_vs_official_infer", official_out, torch_out)
    # patch 后的 attention 与官方实现只差浮点归约顺序（不是逐位一致），用 1e-5 / 100 dB 判定
    # 数学等价；net_g 图在任意 T 的可用性由 --verify 的 dynamic_frames 自检覆盖。
    equivalence_ok = equivalence["max_abs"] <= 1e-5 and equivalence["snr_db"] >= 100.0
    log(f"net_g.{model_stem}: patch-vs-official "
        f"{'PASS' if equivalence_ok else 'FAIL'}（tolerance max_abs<=1e-5 / SNR>=100 dB）")
    del ref_net_g

    input_names = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "z_noise", "src_noise"]
    dynamic_axes = {
        "phone": {0: "batch", 1: "frames"},
        "pitch": {0: "batch", 1: "frames"},
        "pitchf": {0: "batch", 1: "frames"},
        "z_noise": {0: "batch", 2: "frames"},
        "src_noise": {0: "batch", 1: "nsf_samples"},
        "audio": {0: "batch", 2: "samples"},
    }
    export_args = (feats, p_len, pitch, pitchf, sid, z_noise, src_noise)

    weight_norm_removed = False
    t0 = time.time()
    try:
        torch.onnx.export(
            export_model,
            export_args,
            str(out_path),
            input_names=input_names,
            output_names=["audio"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            training=torch.onnx.TrainingMode.EVAL,
        )
    except Exception as exc:
        log(f"export with weight_norm failed ({type(exc).__name__}: {exc}); retrying after remove_weight_norm()")
        # Numerically identical: weight_norm materialises weight = g * v / ||v||, which is
        # what the module computes in every forward pass.
        net_g.remove_weight_norm()
        export_model = NetGExport(net_g).eval()
        with torch.no_grad():
            torch_out = export_model(*export_args)
        equivalence = compare(f"net_g.{model_stem}.export_vs_official_infer", official_out, torch_out)
        equivalence_ok = equivalence["max_abs"] <= 1e-5 and equivalence["snr_db"] >= 100.0
        torch.onnx.export(
            export_model,
            export_args,
            str(out_path),
            input_names=input_names,
            output_names=["audio"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            training=torch.onnx.TrainingMode.EVAL,
        )
        weight_norm_removed = True
    export_s = time.time() - t0
    log(f"net_g.onnx exported in {export_s:.1f}s ({out_path.stat().st_size / 1e6:.1f} MB)")

    report.setdefault("models", {})
    report["models"][model_stem] = {
        "dir": out_dir.name,
        "file": out_path.name,
        "meta": dml_assets.NET_G_META,
        "size_bytes": out_path.stat().st_size,
        "export_s": export_s,
        "weight_norm_removed": weight_norm_removed,
        "model": info,
        "frames": frames,
        "nsf_samples": nsf_len,
        "relative_attention_patch": patched_attention,
        "export_vs_official_infer": equivalence,
        "equivalence_with_official_infer": equivalence_ok and eq_ok,
        "equivalence_note": "relative attention 用动态 gather 重写；与官方实现只差浮点归约顺序",
        "verification": [],
        "dynamic_frames": [],
    }
    feed = {
        "phone": feats.numpy(),
        "phone_lengths": p_len.numpy(),
        "pitch": pitch.numpy(),
        "pitchf": pitchf.numpy(),
        "sid": sid.numpy(),
        "z_noise": z_noise.numpy(),
        "src_noise": src_noise.numpy(),
    }

    if args.verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, feed)[0]
        report["models"][model_stem]["verification"].append(
            compare(f"net_g.{model_stem}.ort_cpu", torch_out, ort_out)
        )
        # —— 动态帧数自检（task-11 发现的导出 bug 回归覆盖）——
        # 同一张图必须在非 trace 长度上也数值正确，否则任意时长的端到端转换会失败/算错。
        dynamic_frames = []
        probe_frames = sorted({max(40, frames // 2), frames, frames * 2})
        for probe in probe_frames:
            inputs = build_netg_inputs(probe, info, seed=DEFAULT_SEED + probe)
            with torch.no_grad():
                probe_ref = export_model(*inputs)
            probe_feed = {name: tensor.numpy() for name, tensor in zip(NET_G_INPUT_NAMES, inputs)}
            probe_out = sess.run(None, probe_feed)[0]
            probe_cmp = compare(f"net_g.{model_stem}.dynamic_{probe}", probe_ref, probe_out)
            dynamic_frames.append(
                {
                    "frames": probe,
                    "max_abs": probe_cmp["max_abs"],
                    "snr_db": probe_cmp["snr_db"],
                    "ok": probe_cmp["max_abs"] <= 1e-4 and probe_cmp["snr_db"] >= 80.0,
                }
            )
        report["models"][model_stem]["dynamic_frames"] = dynamic_frames
        if not all(item["ok"] for item in dynamic_frames):
            log(f"WARNING net_g.{model_stem}: 动态帧数自检失败（导出图在非 trace 长度上不可用）")
        if args.golden_dir is not None:
            g = args.golden_dir / model_stem
            shapes = {name: save_raw(g / f"netg_{name}.bin", value) for name, value in feed.items()}
            shapes["netg_ref"] = save_raw(g / "netg_ref_audio.bin", torch_out)
            shapes["netg_ort"] = save_raw(g / "netg_ort_audio.bin", ort_out)
            report["models"][model_stem]["golden"] = shapes
        report["models"][model_stem]["ort"] = {"version": ort.__version__}

    checkpoint_size = checkpoint.stat().st_size
    log(f"checkpoint sha256 ({checkpoint_size / 1e6:.1f} MB): {model_stem}")
    checkpoint_sha = dml_assets.sha256_of_file(checkpoint)
    dml_assets.write_json(
        meta_path,
        dml_assets.net_g_meta(
            size_bytes=out_path.stat().st_size,
            model_stem=model_stem,
            checkpoint=checkpoint,
            checkpoint_size_bytes=checkpoint_size,
            checkpoint_sha256=checkpoint_sha,
            model=info,
            torch_version=torch.__version__,
            onnx_version=report.get("onnx"),
            ort_version=report["models"][model_stem].get("ort", {}).get("version"),
            opset=args.opset,
            relative_attention_patch=patched_attention,
            equivalence_note="relative attention 用动态 gather 重写；与官方实现只差浮点归约顺序",
            dynamic_frames=report["models"][model_stem]["dynamic_frames"],
            export_vs_official_infer=equivalence,
            equivalence_with_official_infer=bool(eq_ok),
            verification=report["models"][model_stem]["verification"],
            weight_norm_removed=weight_norm_removed,
            frames=frames,
            nsf_samples=nsf_len,
        ),
    )
    report["models"][model_stem]["meta"] = str(meta_path)
    log(f"net_g meta written to {meta_path}")
    return {
        "dir": out_dir.name,
        "net_g": str(out_path.relative_to(onnx_root)).replace("\\", "/"),
        "meta": str(meta_path.relative_to(onnx_root)).replace("\\", "/"),
        "checkpoint": str(checkpoint),
        "version": info["version"],
        "f0": int(info["f0"]),
        "sr": int(info["target_sr"]),
        "n_spk": int(info["n_spk"]),
        "inter_channels": int(info["inter_channels"]),
        "upsample_rate_product": int(info["upsample_rate_product"]),
        "size_bytes": int(out_path.stat().st_size),
    }


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def _split_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--rvc-root",
        type=Path,
        default=Path("Retrieval-based-Voice-Conversion-WebUI"),
        help="reference RVC repository root (contains infer/ and assets/)",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=None,
        help="ONNX 资产输出根目录（默认 <rvc-root>/assets/onnx；布局见 dml_assets.py）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="兼容旧用法：等价于 --onnx-dir（wave1 原型目录可用此参数复现）",
    )
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=None,
        help="可选：导出 golden 张量（hubert/rmvpe 写根目录，net_g 写 <dir>/<model_stem>/）",
    )
    parser.add_argument(
        "--net-g-checkpoint",
        type=Path,
        default=None,
        help="单个 net_g .pth（兼容旧用法；默认内置 v2-48k-f0 变体）",
    )
    parser.add_argument(
        "--net-g-checkpoints",
        default="",
        help="逗号分隔的多个 net_g .pth（每个模型导出到 <onnx-dir>/<model_stem>/）",
    )
    parser.add_argument(
        "--variants",
        default="",
        help="逗号分隔的内置变体名（<rvc-root>/assets/weights/variants/<name>.pth），"
        "如 v1-48k-f0,v2-48k-f0",
    )
    parser.add_argument("--audio", type=Path, default=Path("out/ref/wave5_check/in.wav"))
    parser.add_argument("--audio-samples", type=int, default=32000)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--models", default="hubert,rmvpe,net_g")
    parser.add_argument(
        "--force",
        action="store_true",
        help="已有 ONNX + meta 时也重新导出（默认跳过已存在的图，只补缺）",
    )
    parser.add_argument("--verify", dest="verify", action="store_true", default=True)
    parser.add_argument("--no-verify", dest="verify", action="store_false")
    return parser.parse_args(argv)


def resolve_net_g_checkpoints(args) -> list[Path]:
    """合并 --net-g-checkpoint / --net-g-checkpoints / --variants 得到去重后的 .pth。"""
    checkpoints: list[Path] = []
    if args.net_g_checkpoint is not None:
        checkpoints.append(args.net_g_checkpoint)
    for text in _split_list(args.net_g_checkpoints):
        checkpoints.append(Path(text))
    for stem in _split_list(args.variants):
        checkpoints.append(args.rvc_root / "assets" / "weights" / "variants" / f"{stem}.pth")
    seen: set[Path] = set()
    unique: list[Path] = []
    for checkpoint in checkpoints:
        resolved = checkpoint.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _graph_manifest_entry(onnx_root: Path, stem: str) -> dict:
    """已存在（被跳过）的 net_g 模型：从 meta.json 读回签名，保证 manifest 完整。"""
    directory = dml_assets.model_dir(onnx_root, stem)
    onnx_path = directory / dml_assets.NET_G_ONNX
    meta_path = directory / dml_assets.NET_G_META
    meta = dml_assets.read_json(meta_path)
    model = meta.get("model", {}) if isinstance(meta, dict) else {}
    checkpoint = model.get("checkpoint")
    return {
        "dir": stem,
        "net_g": str(onnx_path.relative_to(onnx_root)).replace("\\", "/"),
        "meta": str(meta_path.relative_to(onnx_root)).replace("\\", "/"),
        "checkpoint": checkpoint,
        "version": model.get("version"),
        "f0": model.get("f0"),
        "sr": model.get("sr"),
        "n_spk": model.get("n_spk"),
        "inter_channels": model.get("inter_channels"),
        "upsample_rate_product": model.get("upsample_rate_product"),
        "size_bytes": int(onnx_path.stat().st_size) if onnx_path.is_file() else 0,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    args.rvc_root = args.rvc_root.resolve()
    if not (args.rvc_root / "infer" / "hubert.py").is_file():
        raise SystemExit(f"not an RVC reference root: {args.rvc_root}")
    # 解析输出路径必须在 chdir() 之前完成，否则相对路径会落到参考仓库里。
    if args.onnx_dir is not None and args.out_dir is not None:
        raise SystemExit("--onnx-dir 与 --out-dir 只能给一个（--out-dir 是旧别名）")
    onnx_root = args.onnx_dir if args.onnx_dir is not None else args.out_dir
    if onnx_root is None:
        onnx_root = dml_assets.onnx_root_default(args.rvc_root)
    args.onnx_root = Path(onnx_root).resolve()
    if args.golden_dir is not None:
        args.golden_dir = args.golden_dir.resolve()
    args.onnx_root.mkdir(parents=True, exist_ok=True)
    if args.golden_dir is not None:
        args.golden_dir.mkdir(parents=True, exist_ok=True)
    args.audio = args.audio.resolve()

    wanted = _split_list(args.models)
    unknown = [name for name in wanted if name not in ("hubert", "rmvpe", "net_g", "fcpe")]
    if unknown:
        raise SystemExit(f"unknown --models entries: {unknown}（支持 hubert,rmvpe,net_g,fcpe）")
    if "fcpe" in wanted:
        log("FCPE ONNX 导出未实现（保留 TorchScript CPU 路径；DML 模式下 FCPE 仍走 CPU）——已跳过")
        wanted.remove("fcpe")

    checkpoints: list[Path] = []
    if "net_g" in wanted:
        checkpoints = resolve_net_g_checkpoints(args)
        if not checkpoints:
            # 兼容 wave1 默认：只导内置 v2-48k-f0 变体
            checkpoints = [
                (args.rvc_root / "assets" / "weights" / "variants" / "v2-48k-f0.pth").resolve()
            ]
        for checkpoint in checkpoints:
            if not checkpoint.is_file():
                raise SystemExit(f"net_g checkpoint 不存在：{checkpoint}")

    sys.path.insert(0, str(args.rvc_root))
    os.chdir(args.rvc_root)
    os.environ.setdefault("rmvpe_root", str(args.rvc_root / "assets" / "rmvpe"))
    os.environ.setdefault("weight_root", str(args.rvc_root / "assets" / "weights"))
    torch.manual_seed(DEFAULT_SEED)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "rvc_root": str(args.rvc_root),
        "onnx_root": str(args.onnx_root),
        "opset": args.opset,
        "seed": DEFAULT_SEED,
        "graphs": {},
        "models": {},
    }
    try:
        import onnx

        report["onnx"] = onnx.__version__
    except Exception:
        report["onnx"] = None
    try:
        import onnxruntime

        report["onnxruntime"] = onnxruntime.__version__
    except Exception:
        report["onnxruntime"] = None

    t_all = time.time()
    try:
        if "hubert" in wanted:
            if (
                not args.force
                and (args.onnx_root / dml_assets.HUBERT_ONNX).is_file()
                and (args.onnx_root / dml_assets.HUBERT_META).is_file()
            ):
                log("hubert.onnx 已存在（--force 可重新导出），跳过")
                report["graphs"]["hubert"] = dml_assets.graph_entry(
                    args.onnx_root / dml_assets.HUBERT_ONNX, dml_assets.HUBERT_META
                )
            else:
                report["graphs"]["hubert"] = export_hubert(args, report)
        if "rmvpe" in wanted:
            if (
                not args.force
                and (args.onnx_root / dml_assets.RMVPE_ONNX).is_file()
                and (args.onnx_root / dml_assets.RMVPE_META).is_file()
            ):
                log("rmvpe.onnx 已存在（--force 可重新导出），跳过")
                report["graphs"]["rmvpe"] = dml_assets.graph_entry(
                    args.onnx_root / dml_assets.RMVPE_ONNX, dml_assets.RMVPE_META
                )
            else:
                report["graphs"]["rmvpe"] = export_rmvpe(args, report)
        for checkpoint in checkpoints:
            directory = dml_assets.model_dir(args.onnx_root, checkpoint.stem)
            onnx_path = directory / dml_assets.NET_G_ONNX
            meta_path = directory / dml_assets.NET_G_META
            if not args.force and onnx_path.is_file() and meta_path.is_file():
                log(f"net_g({checkpoint.stem}) 已存在（--force 可重新导出），跳过")
                report["models"][checkpoint.stem] = _graph_manifest_entry(
                    args.onnx_root, checkpoint.stem
                )
            else:
                # export_net_g 内部已写入完整 report 条目（含 verification/dynamic_frames），
                # 这里把返回的 manifest 摘要 merge 进去，避免覆盖掉完整证据。
                entry = export_net_g(args, report, checkpoint, args.onnx_root)
                merged_entry = dict(report.get("models", {}).get(checkpoint.stem) or {})
                merged_entry.update(entry)
                report["models"][checkpoint.stem] = merged_entry
    finally:
        report["total_export_s"] = time.time() - t_all

    # 合并上一次的 report（子集运行不丢其它模型/图的结果）。
    report_path = args.onnx_root / "export_report.json"
    if report_path.is_file():
        previous = dml_assets.read_json(report_path)
        if isinstance(previous, dict):
            merged = dict(previous)
            merged.update(
                {key: value for key, value in report.items() if key not in ("graphs", "models")}
            )
            merged_graphs = dict(previous.get("graphs") or {})
            merged_graphs.update(report.get("graphs") or {})
            merged_models = dict(previous.get("models") or {})
            merged_models.update(report.get("models") or {})
            merged["graphs"] = merged_graphs
            merged["models"] = merged_models
            report = merged
    dml_assets.write_json(report_path, report)
    log(f"report written to {report_path}")

    # manifest.json：资产索引（C++ 不依赖它，meta.json 才是加载必需项；方便排查/交付核对）。
    manifest_path = args.onnx_root / dml_assets.MANIFEST
    previous_manifest = dml_assets.read_json(manifest_path)
    graphs = dict(previous_manifest.get("graphs") or {})
    graphs.update(report.get("graphs") or {})
    models = dict(previous_manifest.get("models") or {})
    models.update(report.get("models") or {})
    dml_assets.write_json(
        manifest_path,
        dml_assets.manifest(
            rvc_root=args.rvc_root,
            onnx_root=args.onnx_root,
            graphs=graphs,
            models=models,
            runtime={
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "onnx": report.get("onnx"),
                "onnxruntime": report.get("onnxruntime"),
            },
            torch_version=torch.__version__,
        ),
    )
    log(f"manifest written to {manifest_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
