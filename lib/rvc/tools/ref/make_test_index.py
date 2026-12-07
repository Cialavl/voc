#!/usr/bin/env python3
"""生成 faiss IndexIVFFlat 参考数据，供 C++ 索引读取器做对照。

产物目录 rvc_cpp/out/ref/index：
  test.index       faiss.write_index 的 IndexIVFFlat（RVC 的 added_*.index 同格式）
  queries.bin      [20, 768] float32   查询特征（训练特征 + 0.05 噪声 + 4 个纯随机）
  search_scores.bin[20, 8]  float32    faiss search 的 L2 距离
  search_ids.bin   [20, 8]  int64       faiss search 的索引
  vectors.bin      [500, 768] float32  reconstruct_n(0, ntotal)
  mixed.bin        [20, 768] float32   index_rate=0.75 时 Python 公式的混合结果
  manifest.json    shape/dtype（rvc::io::load_reference_set 可直接读）
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


def save(out: Path, manifest: dict, name: str, array: np.ndarray, dtype: str | None = None) -> None:
    array = np.ascontiguousarray(array)
    target = dtype or str(array.dtype)
    if target.startswith("float"):
        array = array.astype(np.float32)
        target = "float32"
    elif target.startswith("int"):
        array = array.astype(np.int64)
        target = "int64"
    array.tofile(out / (name + ".bin"))
    manifest[name] = {"shape": list(array.shape), "dtype": target}


def main() -> int:
    out = Path("rvc_cpp/out/ref/index")
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}

    rng = np.random.default_rng(7)
    dimension = 768
    count = 500
    vectors = (rng.standard_normal((count, dimension)) * 0.3).astype(np.float32)

    index = faiss.index_factory(dimension, "IVF16,Flat")
    index.train(vectors[:400])
    index.add(vectors)
    index.nprobe = 1
    faiss.write_index(index, str(out / "test.index"))

    queries = np.concatenate(
        [vectors[:16] + 0.05 * rng.standard_normal((16, dimension)).astype(np.float32),
         rng.standard_normal((4, dimension)).astype(np.float32) * 0.3],
        axis=0,
    ).astype(np.float32)
    scores, ids = index.search(queries, 8)
    rebuilt = index.reconstruct_n(0, index.ntotal)

    weight = np.square(1.0 / scores)
    weight /= weight.sum(axis=1, keepdims=True)
    mixed = np.sum(rebuilt[ids] * np.expand_dims(weight, axis=2), axis=1)

    save(out, manifest, "queries", queries)
    save(out, manifest, "search_scores", scores.astype(np.float32), "float32")
    save(out, manifest, "search_ids", ids.astype(np.int64), "int64")
    save(out, manifest, "vectors", rebuilt.astype(np.float32), "float32")
    save(out, manifest, "mixed", mixed.astype(np.float32), "float32")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("wrote", out, "nlist=16 ntotal=", index.ntotal, "code_size=", index.code_size,
          "d=", index.d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
