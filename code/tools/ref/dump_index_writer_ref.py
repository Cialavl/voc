#!/usr/bin/env python3
"""用 refenv faiss 读取 C++ 写入器产出的 .index，导出对齐参考（M-T4）。

用法（refenv Python；--index/--queries/--out 可用相对或绝对路径）：
    rvc_cpp/tools/refenv/.pixi/envs/default/python.exe \
        code/tools/ref/dump_index_writer_ref.py \
        --index out/tmp/index_writer_test/test.index \
        --queries out/tmp/index_writer_test/queries.bin \
        --out out/tmp/index_writer_test/python_ref --k 8 --n 20

产物（--out 目录；manifest.json + 裸 little-endian 张量，rvc::io::load_reference_set
可直接读取，供 rvc_test_index_writer 断言）：
    queries.bin         [n, d]        float32  从 --queries 读入的前 n 条查询（回显）
    search_ids.bin      [n, k]        int64    faiss search 的倒排索引
    search_scores.bin   [n, k]        float32  faiss search 的平方 L2 距离
    reconstruct.bin     [r, d]        float32  reconstruct_n(0, r)，r = min(32, ntotal)
    meta.txt                              "d / ntotal / nlist / nprobe / k / n"

脚本还会在 stdout 打印前 20 条 query 的 ids / distances，便于人工核对；
并校验 index 结构（四类字段）能被 faiss 正常读入与搜索。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import faiss
except ImportError as exc:  # pragma: no cover - 仅缺依赖时触发
    raise SystemExit(f"import faiss failed: {exc}\n请用 refenv 的 python（含 faiss-cpu）运行本脚本") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="dump faiss reference for the C++ IVF writer test")
    parser.add_argument("--index", required=True, help="C++ 写入器产出的 .index")
    parser.add_argument("--queries", required=True, help="裸 float32 查询文件 [n, d]（little-endian）")
    parser.add_argument("--out", required=True, help="参考输出目录")
    parser.add_argument("--k", type=int, default=8, help="search 的 k（默认 8）")
    parser.add_argument("--n", type=int, default=20, help="最多取多少条 query（默认 20）")
    parser.add_argument("--nprobe", type=int, default=0, help="覆盖 index.nprobe；0 表示沿用文件里的值")
    parser.add_argument("--reconstruct", type=int, default=32, help="reconstruct_n 行数上限（默认 32）")
    return parser.parse_args()


def save(out_dir: Path, manifest: dict, name: str, array: np.ndarray) -> None:
    array = np.ascontiguousarray(array)
    if array.dtype.kind == "f":
        array = array.astype(np.float32)
        dtype = "float32"
    elif array.dtype.kind in ("i", "u"):
        array = array.astype(np.int64)
        dtype = "int64"
    else:
        raise SystemExit(f"{name}: unsupported dtype {array.dtype}")
    array.tofile(out_dir / (name + ".bin"))
    manifest[name] = {"shape": [int(dim) for dim in array.shape], "dtype": dtype}
    print(f"[ref] {name:<14} shape={tuple(array.shape)} dtype={dtype}")


def main() -> int:
    args = parse_args()
    index_path = Path(args.index).resolve()
    queries_path = Path(args.queries).resolve()
    out_dir = Path(args.out).resolve()

    index = faiss.read_index(str(index_path))
    dim = int(index.d)
    if args.nprobe > 0:
        index.nprobe = int(args.nprobe)
    nprobe = int(index.nprobe)
    if args.k <= 0:
        raise SystemExit(f"--k must be >= 1, got {args.k}")
    if args.n <= 0:
        raise SystemExit(f"--n must be >= 1, got {args.n}")

    print(
        f"[ref] index={index_path.name} type={type(index).__name__} d={dim} "
        f"ntotal={int(index.ntotal)} nlist={int(index.nlist)} nprobe={nprobe} "
        f"code_size={int(index.code_size)} metric={int(index.metric_type)}"
    )
    try:
        direct_map = index.direct_map
        array = direct_map.array
        array_size = int(array.size()) if hasattr(array, "size") else len(array)
        print(f"[ref] direct_map type={int(direct_map.type)} array={array_size}")
    except (AttributeError, TypeError, RuntimeError) as exc:
        print(f"[ref] direct_map: (not exposed: {exc})")

    raw = np.fromfile(queries_path, dtype="<f4")
    if raw.size == 0:
        raise SystemExit(f"queries file is empty: {queries_path}")
    if raw.size % dim != 0:
        raise SystemExit(f"queries file size {raw.size} is not a multiple of d={dim}")
    all_queries = raw.reshape(-1, dim)
    count = min(int(args.n), all_queries.shape[0])
    queries = np.ascontiguousarray(all_queries[:count], dtype=np.float32)
    print(f"[ref] queries: {queries.shape[0]} x {dim} (file has {all_queries.shape[0]})")

    search_scores, search_ids = index.search(queries, int(args.k))
    if search_ids.shape != (count, args.k) or search_scores.shape != (count, args.k):
        raise SystemExit(
            f"unexpected faiss search output: ids={search_ids.shape} scores={search_scores.shape}"
        )
    print(
        f"[ref] search: ids={search_ids.shape} scores={search_scores.shape} "
        f"score min={float(np.min(search_scores)):.6g} max={float(np.max(search_scores)):.6g}"
    )

    reconstruct_rows = max(0, min(int(args.reconstruct), int(index.ntotal)))
    if reconstruct_rows > 0:
        reconstructed = index.reconstruct_n(0, reconstruct_rows).astype(np.float32)
    else:
        reconstructed = np.zeros((0, dim), dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    save(out_dir, manifest, "queries", queries)
    save(out_dir, manifest, "search_ids", search_ids.astype(np.int64))
    save(out_dir, manifest, "search_scores", search_scores.astype(np.float32))
    save(out_dir, manifest, "reconstruct", reconstructed)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    meta = {
        "d": dim,
        "ntotal": int(index.ntotal),
        "nlist": int(index.nlist),
        "nprobe": nprobe,
        "k": int(args.k),
        "n": count,
        "reconstruct": reconstruct_rows,
    }
    (out_dir / "meta.txt").write_text(
        "".join(f"{key} {value}\n" for key, value in meta.items()), encoding="utf-8"
    )

    print("[ref] first 20 queries: ids / distances")
    for row in range(min(20, count)):
        ids_text = ",".join(str(int(value)) for value in search_ids[row])
        distances_text = ",".join(f"{float(value):.6f}" for value in search_scores[row])
        print(f"  q{row:02d} ids=[{ids_text}] dist=[{distances_text}]")

    print(f"[ref] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
