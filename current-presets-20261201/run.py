"""Source-pinned reproduction launcher, using one unchanged native library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--native", type=Path, required=True)
p.add_argument("--lab", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("worker", type=Path)
p.add_argument("args", nargs="*")
a = p.parse_args()
source, native, out = a.source.resolve(), a.native.resolve(), a.out.resolve()
out.mkdir(parents=True, exist_ok=False)
os.environ.update(CSR_LAB=str(a.lab.resolve()), CSR_OUT=str(out))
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

modules = (deep_eval, canonical_graph, vesin_graph_builder)
assert all(Path(m.__file__).resolve().is_relative_to(source) for m in modules)
receipt = dict(
    revision=subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip(),
    status=subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    ),
    native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
    source_sha256={
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in modules
    },
    worker_sha256=hashlib.sha256(a.worker.read_bytes()).hexdigest(),
    flags={
        k: os.environ.get(k)
        for k in (
            "CUDA_VISIBLE_DEVICES",
            "DP_CUDA_INFER",
            "DP_TRITON_INFER",
            "DP_COMPILE_INFER",
            "DP_AMP_INFER",
            "DP_TF32_INFER",
            "NVIDIA_TF32_OVERRIDE",
            "OMP_NUM_THREADS",
        )
    },
    torch=torch.__version__,
    argv=sys.argv,
)
(out / "source-receipt.json").write_text(json.dumps(receipt, indent=2))
sys.argv = [str(a.worker.resolve()), *a.args]
runpy.run_path(sys.argv[0], run_name="__main__")
