"""Compare the C++ ONNX Runtime prototype outputs against the torch reference and,
when available, against the official torch-directml DML capture.

Inputs
  golden dir  : torch reference tensors produced by export_rvc_onnx.py --golden-dir
  out dir     : raw .bin outputs + logs produced by run_ort_proto.ps1
  (optional) official-dml dir : capture_rvc_dml_ref.py output

Outputs a JSON report and a human readable table.  Pure numpy; run with any Python 3.11+.

Usage
  python code/backend/inference/models/rvc/common/tools/dml/compare_onnx_runtime.py --proto-out out/tmp/dml_proto/out       --golden out/tmp/dml_proto/golden --report out/tmp/dml_proto/proto_report.json       [--official-dml out/tmp/dml_proto/official_dml]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np

#: model tag -> (graph output name, golden reference tensor key, official capture file)
MODELS = {
    "hubert": ("feat_v2", "hubert_ref_v2", "hubert_feat_v2.bin"),
    "rmvpe": ("salience", "rmvpe_ref", "rmvpe_hidden.bin"),
    "net_g": ("audio", "netg_ref", "netg_audio.bin"),
}

TIMING_RE = re.compile(
    r"^TIMING tag=(?P<tag>\S+) ep=(?P<ep>\S+) load_ms=(?P<load>[0-9.]+) median_ms=(?P<median>[0-9.]+) "
    r"min_ms=(?P<min>[0-9.]+) mean_ms=(?P<mean>[0-9.]+) max_ms=(?P<max>[0-9.]+) iters=(?P<iters>\d+)"
)
OUTPUT_RE = re.compile(
    r"^OUTPUT name=(?P<name>\S+) shape=(?P<shape>[0-9x?]+) dtype=(?P<dtype>\S+) file=(?P<file>\S+)"
)


def read_log(path):
    timing = None
    outputs = {}
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            match = TIMING_RE.match(line)
            if match:
                timing = {
                    "load_ms": float(match.group("load")),
                    "median_ms": float(match.group("median")),
                    "min_ms": float(match.group("min")),
                    "mean_ms": float(match.group("mean")),
                    "max_ms": float(match.group("max")),
                    "iters": int(match.group("iters")),
                }
            match = OUTPUT_RE.match(line)
            if match:
                outputs[match.group("name")] = {
                    "shape": [int(v) if v.isdigit() else -1 for v in match.group("shape").split("x")],
                    "file": match.group("file"),
                }
    return timing, outputs


def load_bin(path, shape):
    data = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(shape))
    if data.size != expected:
        raise SystemExit(f"{path}: {data.size} floats, expected {expected} for shape {shape}")
    return data.reshape(shape)


def align(actual, reference, name):
    """Crop *actual* to the reference shape when the graph returns extra frames.

    Official RMVPE discards the padding it adds before the network
    (infer/rmvpe.py:541-562: pad the mel to a multiple of 32, run, then slice
    hidden[:, :n_frames]).  The exported graph therefore outputs salience for the
    padded time axis and the C++ prototype persists it verbatim; comparing the leading
    n_frames frames is the faithful comparison.
    """
    reference = np.asarray(reference)
    actual = np.asarray(actual)
    if actual.shape == reference.shape:
        return actual
    if actual.ndim != reference.ndim:
        raise SystemExit(f"{name}: rank mismatch {reference.shape} vs {actual.shape}")
    cropped = actual
    for axis, (ref_dim, act_dim) in enumerate(zip(reference.shape, actual.shape)):
        if ref_dim != act_dim:
            if act_dim < ref_dim:
                raise SystemExit(f"{name}: actual dim {axis} {act_dim} < reference {ref_dim}")
            cropped = np.take(cropped, np.arange(ref_dim), axis=axis)
    return cropped


def compare(name, reference, actual):
    reference = np.asarray(reference)
    actual = align(actual, reference, name)
    reference = reference.astype(np.float64).ravel()
    actual = actual.astype(np.float64).ravel()
    if reference.size != actual.size:
        raise SystemExit(f"{name}: size mismatch {reference.size} vs {actual.size}")
    diff = reference - actual
    noise = float(np.sum(diff * diff))
    signal = float(np.sum(reference * reference))
    snr = float("inf") if noise == 0.0 else 10.0 * math.log10(signal / noise)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    if reference.size > 1 and np.std(reference) > 0 and np.std(actual) > 0:
        corr = float(np.corrcoef(reference, actual)[0, 1])
    else:
        corr = 1.0
    result = {
        "name": name,
        "shape": list(np.asarray(reference).shape),
        "max_abs": max_abs,
        "snr_db": snr,
        "corr": corr,
    }
    print(
        f"{name:<34} shape={str(result['shape']):<18} max_abs={max_abs:.3e} "
        f"snr={snr:7.2f} dB corr={corr:.9f}"
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proto-out", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--official-dml", default=None)
    args = parser.parse_args(argv)

    golden_report_path = os.path.join(os.path.dirname(os.path.abspath(args.golden)), "onnx", "export_report.json")
    with open(golden_report_path, "r", encoding="utf-8") as handle:
        export_report = json.load(handle)

    report = {
        "golden": os.path.abspath(args.golden),
        "proto_out": os.path.abspath(args.proto_out),
        "timing": {},
        "numerics": {},
    }
    if args.official_dml is not None and os.path.isdir(args.official_dml):
        summary_path = os.path.join(args.official_dml, "summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as handle:
                report["official_dml"] = json.load(handle)

    print("=== C++ ONNX Runtime prototype vs torch reference ===")
    for tag, (output_name, ref_key, official_file) in MODELS.items():
        entry = export_report[tag]
        golden_meta = entry["golden"][ref_key]
        reference = load_bin(os.path.join(args.golden, golden_meta["file"]), golden_meta["shape"])
        model_numerics = {}
        model_timing = {}
        for ep in ("cpu", "dml"):
            log_path = os.path.join(args.proto_out, f"log_{tag}_{ep}.txt")
            if not os.path.exists(log_path):
                print(f"WARNING: missing log {log_path}")
                continue
            timing, outputs = read_log(log_path)
            if timing is None or output_name not in outputs:
                print(f"WARNING: log {log_path} has no TIMING/OUTPUT for {output_name}")
                continue
            model_timing[ep] = timing
            actual = load_bin(os.path.join(args.proto_out, outputs[output_name]["file"]),
                              outputs[output_name]["shape"])
            model_numerics[f"ort_{ep}_vs_torch"] = compare(
                f"{tag}.ort_{ep}_vs_torch", reference, actual
            )
            report.setdefault("_arrays", {})[f"{tag}_{ep}"] = actual
        if "ort_cpu_vs_torch" in model_numerics and "ort_dml_vs_torch" in model_numerics:
            cpu = report["_arrays"][f"{tag}_cpu"]
            dml = report["_arrays"][f"{tag}_dml"]
            model_numerics["ort_dml_vs_ort_cpu"] = compare(f"{tag}.ort_dml_vs_ort_cpu", cpu, dml)
        if model_timing:
            cpu_median = model_timing.get("cpu", {}).get("median_ms")
            dml_median = model_timing.get("dml", {}).get("median_ms")
            if cpu_median and dml_median:
                model_timing["speedup_cpu_over_dml"] = cpu_median / dml_median
        report["timing"][tag] = model_timing
        report["numerics"][tag] = model_numerics

        # Official torch-directml A/B on exactly the same inputs.
        if args.official_dml is not None:
            official_path = os.path.join(args.official_dml, official_file)
            if os.path.exists(official_path):
                official_meta = report.get("official_dml", {}).get("outputs", {}).get(official_file)
                shape = official_meta["shape"] if official_meta else None
                if shape is None:
                    print(f"WARNING: no shape metadata for official capture {official_file}")
                else:
                    official = load_bin(official_path, shape)
                    model_numerics["official_dml_vs_torch"] = compare(
                        f"{tag}.official_dml_vs_torch", reference, official
                    )
                    if "ort_dml_vs_torch" in model_numerics:
                        dml = report["_arrays"][f"{tag}_dml"]
                        model_numerics["ort_dml_vs_official_dml"] = compare(
                            f"{tag}.ort_dml_vs_official_dml", official, dml
                        )

    # RMVPE official-DML A/B on the exact same mel tensor.
    #
    # The official DML path computes the mel with the DML STFT module and runs the network
    # through a python ORT-DML session (infer/rmvpe.py:509-562).  Feeding that same padded
    # mel to the C++ ORT-DML prototype isolates the network; comparing the two mel tensors
    # separately quantifies the front-end (DML conv STFT vs CPU torch.stft) difference.
    if args.official_dml is not None and os.path.isdir(args.official_dml):
        official_meta = report.get("official_dml", {}).get("outputs", {})
        padded_meta = official_meta.get("rmvpe_mel_padded.bin")
        hidden_meta = official_meta.get("rmvpe_hidden.bin")
        if padded_meta and hidden_meta:
            n_frames = export_report["rmvpe"]["mel_frames"]
            golden_mel_meta = export_report["rmvpe"]["golden"]["rmvpe_mel"]
            golden_mel = load_bin(os.path.join(args.golden, golden_mel_meta["file"]), golden_mel_meta["shape"])
            official_mel = load_bin(os.path.join(args.official_dml, padded_meta["file"]), padded_meta["shape"])
            report["numerics"].setdefault("rmvpe_frontend", {})["dml_stft_vs_cpu_stft"] = compare(
                "rmvpe.mel.dml_stft_vs_cpu_stft",
                golden_mel[:, :, :n_frames],
                official_mel[:, :, :n_frames],
            )
            log_path = os.path.join(args.proto_out, "log_rmvpe_offmel_dml.txt")
            if os.path.exists(log_path):
                timing, outputs = read_log(log_path)
                if "salience" in outputs:
                    cpp_hidden = load_bin(
                        os.path.join(args.proto_out, outputs["salience"]["file"]), outputs["salience"]["shape"]
                    )
                    official_hidden = load_bin(
                        os.path.join(args.official_dml, hidden_meta["file"]), hidden_meta["shape"]
                    )
                    report["numerics"]["rmvpe"]["ort_dml_vs_official_dml_same_mel"] = compare(
                        "rmvpe.ort_dml_vs_official_dml_same_mel", official_hidden, cpp_hidden
                    )
                    report["timing"]["rmvpe_official_mel"] = {"dml": timing}

    report.pop("_arrays", None)

    print("")
    print("=== timing (median of timed runs, session load separately) ===")
    for tag in MODELS:
        timing = report["timing"].get(tag, {})
        cpu = timing.get("cpu", {})
        dml = timing.get("dml", {})
        speedup = timing.get("speedup_cpu_over_dml")
        print(
            f"{tag:<8} cpu {cpu.get('median_ms', float('nan')):8.3f} ms  "
            f"dml {dml.get('median_ms', float('nan')):8.3f} ms  "
            f"speedup x{speedup if speedup else float('nan'):.2f}  "
            f"load cpu {cpu.get('load_ms', float('nan')):.0f} ms dml {dml.get('load_ms', float('nan')):.0f} ms"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print("")
    print("report:", os.path.abspath(args.report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
