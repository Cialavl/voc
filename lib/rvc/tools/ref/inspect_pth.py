#!/usr/bin/env python3
"""打印 .pth（torch.save）结构，作为 C++ probe 的对照。"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    checkpoint = torch.load(args.path, map_location="cpu", weights_only=False)
    print("type:", type(checkpoint).__name__)
    if isinstance(checkpoint, dict):
        for key, value in checkpoint.items():
            if isinstance(value, torch.Tensor):
                print(" ", key, "Tensor", tuple(value.shape), value.dtype)
            elif isinstance(value, dict):
                print(" ", key, "dict", len(value), "entries")
                for index, (name, tensor) in enumerate(value.items()):
                    if index >= 5:
                        break
                    print("    ", name, tuple(tensor.shape), tensor.dtype)
            elif isinstance(value, (list, tuple)):
                print(" ", key, "list", len(value), repr(value)[:300])
            else:
                print(" ", key, type(value).__name__, repr(value)[:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
