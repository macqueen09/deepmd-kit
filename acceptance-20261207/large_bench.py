# SPDX-License-Identifier: LGPL-3.0-or-later
"""Large-input supplement; unchanged endpoint/protocol from the primary matrix."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from deepmd.calculator import DP

lab, out = Path(os.environ["CSR_LAB"]), Path(os.environ["CSR_OUT"])
grade = sys.argv[1]
warm = int(sys.argv[2]) if len(sys.argv) > 2 else 100
samples = int(sys.argv[3]) if len(sys.argv) > 3 else 500
selection = sys.argv[4] if len(sys.argv) > 4 else "all"
control = grade in ("dpa4", "dpa45")
archive = (
    lab / "artifacts" / f"{grade}.pt2"
    if control
    else lab / "artifacts" / grade / "model.pt2"
)
export = (
    {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "preset": grade}
    if control
    else json.loads((archive.parent / "export.json").read_text())
)
assert hashlib.sha256(archive.read_bytes()).hexdigest() == export["sha256"]
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def run_case(repeat, elements):
    n = 8 * repeat**3
    key = f"n{n}-e{elements}"
    directory = out / key
    directory.mkdir(exist_ok=False)
    atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat((repeat,) * 3)
    atoms.positions += np.random.default_rng(6139 + n).normal(
        0, 0.02, atoms.positions.shape
    )
    types = np.arange(n) % elements
    atoms.set_chemical_symbols(np.array(["C", "O", "Si"])[types].tolist())
    np.savez_compressed(
        directory / "inputs.npz",
        positions=atoms.positions,
        cell=np.array(atoms.cell),
        type_index=types,
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    entry = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    calc = DP(
        model=str(archive),
        freeze=False,
        neighbor_graph_method="vesin",
        neighbor_skin=1.0,
    )
    evaluator = calc.dp.deep_eval

    def evaluate():
        calc.calculate(atoms, properties=["energy", "forces", "virial", "stress"])

    start = time.perf_counter()
    evaluate()
    torch.cuda.synchronize()
    first_ms = 1000 * (time.perf_counter() - start)
    first_peak = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
    runner, build = evaluator._pt2_runner, evaluator._build_eval_graph
    packed, dispatch, raw = [], [], []

    def inspect_runner(*values):
        packed.append(
            tuple(
                x.detach().cpu().clone() if isinstance(x, torch.Tensor) else x
                for x in values
            )
        )
        result = runner(*values)
        raw.append(
            {k: v.detach().cpu().clone() for k, v in result.items() if v is not None}
        )
        return result

    def inspect_build(*args, **kwargs):
        graph = build(*args, **kwargs)
        dispatch.append(
            {
                "with_source_csr": kwargs.get("with_source_csr", True),
                "canonical": kwargs.get("canonical", False),
                "source_order_len": graph.source_order.numel(),
                "source_row_ptr_len": graph.source_row_ptr.numel(),
                "edges": int(graph.destination_row_ptr[-1]),
                "edge_dtype": str(graph.edge_vec.dtype),
                "edge_device": str(graph.edge_vec.device),
            }
        )
        return graph

    evaluator._pt2_runner, evaluator._build_eval_graph = inspect_runner, inspect_build
    outputs = {}
    for i in range(3):
        evaluate()
        for k in ("energy", "forces", "virial", "stress"):
            outputs[f"{i}/{k}"] = np.array(calc.results[k], copy=True)
    evaluator._pt2_runner, evaluator._build_eval_graph = runner, build
    expected = (
        2
        if os.environ["CSR_ARM"] == "candidate" and not control
        else dispatch[0]["edges"]
    )
    assert all(d["source_order_len"] == expected for d in dispatch), dispatch
    assert evaluator.metadata["canonical_requires_source_csr"] is control
    if not control:
        assert evaluator.metadata["canonical_requires_reciprocal"] is True
    assert evaluator.metadata["has_message_passing"] is True
    torch.save({"inputs": packed, "outputs": raw}, directory / "boundary.pt")
    for _ in range(warm):
        evaluate()
    torch.cuda.synchronize()
    before = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        evaluate()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    steady = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
    np.savez_compressed(directory / "outputs.npz", **outputs)
    result = {
        "grade": grade,
        "preset": export["preset"],
        "natoms": n,
        "elements": elements,
        "composition": {
            s: int(np.count_nonzero(types == i))
            for i, s in enumerate(("C", "O", "Si")[:elements])
        },
        "model_sha256": export["sha256"],
        "entry_allocated_bytes": entry,
        "first_call_ms": first_ms,
        "first_peak": first_peak,
        "full_peak": [max(x, y) for x, y in zip(before, steady)],
        "steady_peak": steady,
        "p50_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90)),
        "times_ms": times,
        "force_absmax": float(np.max(np.abs(outputs["0/forces"]))),
        "dispatch": dispatch,
        "warm": warm,
        "samples": samples,
        "metadata": evaluator.metadata,
        "trained": False,
        "endpoint": "Complete ASE E/F/V/stress frame, skin=1.0 cache reuse, graph prep and D2H, synchronized per call",
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                "grade": grade,
                "case": key,
                "p50_ms": result["p50_ms"],
                "source_order": expected,
            }
        ),
        flush=True,
    )
    return {
        k: v for k, v in result.items() if k not in ("times_ms", "metadata", "dispatch")
    }


rows = []
assert grade in ("mini-duo", "neo-duo", "air-duo")
for repeat in (16,) if grade == "mini-duo" else (10,):
    for elements in (1, 2, 3):
        if control and elements != 1:
            continue
        if selection != "all" and selection != f"n{8 * repeat**3}-e{elements}":
            continue
        rows.append(run_case(repeat, elements))
        gc.collect()
        torch.cuda.empty_cache()
(out / "result.json").write_text(json.dumps(rows, indent=2))
