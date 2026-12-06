# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source-pinned reproduction launcher. Check/monitor your own GPU occupancy."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--native", type=Path, required=True)
p.add_argument("--lab", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--arm", choices=["master", "previous", "candidate"], required=True)
p.add_argument("worker", type=Path)
p.add_argument("args", nargs="*")
a = p.parse_args()
source, native, out = a.source.resolve(), a.native.resolve(), a.out.resolve()
out.mkdir(parents=True, exist_ok=False)
os.environ.update(CSR_LAB=str(a.lab.resolve()), CSR_OUT=str(out), CSR_ARM=a.arm)
for finder in list(sys.meta_path):
    if "deepmd" in getattr(finder, "known_source_files", {}):
        sys.meta_path.remove(finder)
sys.path.insert(0, str(source))
import deepmd

deepmd.__path__.append(str(native.parent.parent))
import torch

torch.ops.load_library(str(native))
from deepmd.pt_expt.infer import deep_eval
from deepmd.pt_expt.utils import canonical_graph, vesin_graph_builder

modules = [deep_eval, canonical_graph, vesin_graph_builder]
assert all(Path(m.__file__).resolve().is_relative_to(source) for m in modules)
receipt = {
    "revision": subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip(),
    "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
    "torch": torch.__version__,
    "source_sha256": {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in modules
    },
    "flags": {
        k: os.environ.get(k)
        for k in [
            "CUDA_VISIBLE_DEVICES",
            "DP_CUDA_INFER",
            "DP_TRITON_INFER",
            "DP_TF32_INFER",
            "DP_AMP_INFER",
        ]
    },
}
(out / "source-receipt.json").write_text(json.dumps(receipt, indent=2))
sys.argv = [str(a.worker.resolve()), *a.args]
runpy.run_path(str(a.worker.resolve()), run_name="__main__")
