# -*- coding: utf-8 -*-
"""Inspect FoleyBench dataset structure to understand video field format."""
import sys
from huggingface_hub import login
from datasets import load_dataset

TOKEN = sys.argv[1] if len(sys.argv) > 1 else ""
if TOKEN:
    login(token=TOKEN, add_to_git_credential=False)
    print("Login OK")

ds = load_dataset("FoleyBench/foleybench", split="train[0:3]", token=TOKEN or None)
row = ds[0]
print("KEYS:", list(row.keys()))
for k, v in row.items():
    vtype = type(v).__name__
    vlen  = len(v) if hasattr(v, "__len__") else "n/a"
    print(f"  {k}: {vtype}, len={vlen}", end="")
    if isinstance(v, (str, int, float, bool)):
        print(f"  val={repr(str(v))[:100]}", end="")
    if isinstance(v, dict):
        print(f"  dict_keys={list(v.keys())}", end="")
        for dk, dv in v.items():
            dlen = len(dv) if hasattr(dv, "__len__") else "n/a"
            print(f"\n      [{dk}]: {type(dv).__name__}, len={dlen}", end="")
    print()
