# SPDX-License-Identifier: LGPL-3.0-or-later
"""Diagnostic only: alternate the actual three changed modules in one process.

Both arms share the frozen runner, the real cached Vesin search and the allocator.
All graph preparation still runs. This is NOT an independent-process benchmark.
The search is NOT replaced: cached CUDA searches can still permute edge order.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from deepmd.calculator import DP

lab = Path(os.environ["CSR_LAB"])
out = Path(os.environ["CSR_OUT"])
grade = sys.argv[1]
selection = sys.argv[2] if len(sys.argv) > 2 else "all"
quartets = int(sys.argv[3]) if len(sys.argv) > 3 else 12
samples = int(sys.argv[4]) if len(sys.argv) > 4 else 50
assert grade in ("dpa4", "dpa45", "air-duo")
control = grade in ("dpa4", "dpa45")
names = [
    "deepmd.pt_expt.utils.canonical_graph",
    "deepmd.pt_expt.utils.vesin_graph_builder",
    "deepmd.pt_expt.infer.deep_eval",
]
candidate = {name: importlib.import_module(name) for name in names}
base = {}
for name in names:
    path = lab / "master" / Path(*name.split(".")).with_suffix(".py")
    alias = name + "_csr_self_review_base"
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    base[name] = module
base[names[1]].canonical_graph_from_pairs = base[names[0]].canonical_graph_from_pairs
versions = {"base": base, "candidate": candidate}
hashes = {
    arm: {
        name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for name, module in modules.items()
    }
    for arm, modules in versions.items()
}


def select(arm, evaluator):
    for name, module in versions[arm].items():
        sys.modules[name] = module
        parent, attribute = name.rsplit(".", 1)
        setattr(sys.modules[parent], attribute, module)
    evaluator.__class__ = versions[arm][names[2]].DeepEval


torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
rows = []
for repeat in (2, 5, 8):
    for elements in (1,) if control else (1, 2, 3):
        natoms = 8 * repeat**3
        case = f"n{natoms}-e{elements}"
        if selection == "small" and natoms != 64:
            continue
        if selection not in ("all", "small") and selection != case:
            continue
        atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat((repeat,) * 3)
        atoms.positions += np.random.default_rng(6139 + natoms).normal(
            0, 0.02, atoms.positions.shape
        )
        atoms.set_chemical_symbols(
            np.array(["C", "O", "Si"])[np.arange(natoms) % elements].tolist()
        )
        # Initialization uses the candidate, then the exact class/module source is switched.
        for name, module in candidate.items():
            sys.modules[name] = module
            parent, attribute = name.rsplit(".", 1)
            setattr(sys.modules[parent], attribute, module)
        archive = (
            lab / "artifacts" / f"{grade}.pt2"
            if control
            else lab / "artifacts" / grade / "model.pt2"
        )
        calc = DP(
            model=str(archive),
            freeze=False,
            neighbor_graph_method="vesin",
            neighbor_skin=1.0,
        )
        evaluator = calc.dp.deep_eval
        assert evaluator.metadata["has_message_passing"]
        assert evaluator.metadata["canonical_requires_source_csr"] is control

        def evaluate(calc=calc, atoms=atoms):
            calc.calculate(atoms, properties=["energy", "forces", "virial", "stress"])

        # Keep the same live neighbor-list object; do not assume a fixed order.
        evaluate()
        runner = evaluator._pt2_runner
        captures = {}
        outputs = {}
        for arm in ("base", "candidate"):
            select(arm, evaluator)

            def capture(*values, arm=arm, captures=captures, runner=runner):
                captures[arm] = [
                    v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                    for v in values
                ]
                return runner(*values)

            evaluator._pt2_runner = capture
            evaluate()
            outputs[arm] = {
                k: np.array(calc.results[k], copy=True)
                for k in ("energy", "forces", "virial", "stress")
            }
        evaluator._pt2_runner = runner
        assert len(captures["base"]) == len(captures["candidate"])
        packed_equal = all(
            torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
            for a, b in zip(captures["base"], captures["candidate"])
        )
        assert captures["base"][7].numel() > 2  # actual complete source CSR
        assert captures["candidate"][7].numel() == (
            captures["base"][7].numel() if control else 2
        )
        assert all(
            np.all(np.isfinite(value))
            for values in outputs.values()
            for value in values.values()
        )
        for key in outputs["base"]:
            np.testing.assert_allclose(
                outputs["candidate"][key], outputs["base"][key], rtol=1e-4, atol=1e-5
            )
        blocks = []
        for arm in ("base", "candidate"):
            select(arm, evaluator)
            for _ in range(100):
                evaluate()
        torch.cuda.synchronize()
        for quartet in range(quartets):
            order = (
                ("base", "candidate", "candidate", "base")
                if quartet % 2 == 0
                else ("candidate", "base", "base", "candidate")
            )
            for arm in order:
                select(arm, evaluator)
                for _ in range(5):
                    evaluate()
                torch.cuda.synchronize()
                times = []
                for _ in range(samples):
                    start = time.perf_counter()
                    evaluate()
                    torch.cuda.synchronize()
                    times.append(1000 * (time.perf_counter() - start))
                blocks.append(
                    {
                        "quartet": quartet,
                        "arm": arm,
                        "p50_ms": float(np.median(times)),
                        "times_ms": times,
                    }
                )
        changes = []
        for q in range(quartets):
            a = np.mean(
                [
                    b["p50_ms"]
                    for b in blocks
                    if b["quartet"] == q and b["arm"] == "base"
                ]
            )
            b = np.mean(
                [
                    b["p50_ms"]
                    for b in blocks
                    if b["quartet"] == q and b["arm"] == "candidate"
                ]
            )
            changes.append(100 * (1 - b / a))
        row = {
            "grade": grade,
            "natoms": natoms,
            "elements": elements,
            "packed_equal": packed_equal,
            "outputs_bitwise_equal": all(
                np.array_equal(outputs["base"][k], outputs["candidate"][k])
                for k in outputs["base"]
            ),
            "outputs_tolerance_pass": True,
            "source_order_len": captures["base"][7].numel(),
            "candidate_source_order_len": captures["candidate"][7].numel(),
            "base_ms": float(
                np.median([b["p50_ms"] for b in blocks if b["arm"] == "base"])
            ),
            "candidate_ms": float(
                np.median([b["p50_ms"] for b in blocks if b["arm"] == "candidate"])
            ),
            "paired_median_reduction_pct": float(np.median(changes)),
            "quartet_changes_pct": changes,
            "blocks": blocks,
        }
        rows.append(row)
        (out / f"{case}.json").write_text(json.dumps(row, indent=2))
        print(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("blocks", "quartet_changes_pct")
                }
            ),
            flush=True,
        )
        select("candidate", evaluator)
        del calc, evaluator, runner
(out / "result.json").write_text(
    json.dumps({"diagnostic": True, "source_sha256": hashes, "rows": rows}, indent=2)
)
