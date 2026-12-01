"""Nine compositions/sizes, one frozen preset per isolated process arm."""

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ase.build import bulk
from deepmd.calculator import DP

lab = Path(os.environ["CSR_LAB"])
out = Path(os.environ["CSR_OUT"])
grade = sys.argv[1]
warm = int(sys.argv[2]) if len(sys.argv) > 2 else 100
samples = int(sys.argv[3]) if len(sys.argv) > 3 else 500
selection = sys.argv[4] if len(sys.argv) > 4 else "all"
archive = lab / "artifacts" / grade / "model.pt2"
export = json.loads((archive.parent / "export.json").read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == export["sha256"]
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
summary = []
for repeat in (2, 5, 8):
    for elements in (1, 2, 3):
        natoms = 8 * repeat**3
        key = f"n{natoms}-e{elements}"
        if selection != "all" and key != selection:
            continue
        directory = out / key
        directory.mkdir(exist_ok=False)
        atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat((repeat,) * 3)
        atoms.positions += np.random.default_rng(6139 + natoms).normal(
            0, 0.02, atoms.positions.shape
        )
        type_index = np.arange(natoms) % elements
        atoms.set_chemical_symbols(np.array(["C", "O", "Si"])[type_index].tolist())
        composition = {
            symbol: atoms.get_chemical_symbols().count(symbol)
            for symbol in ("C", "O", "Si")
            if symbol in atoms.get_chemical_symbols()
        }
        np.savez_compressed(
            directory / "inputs.npz",
            positions=atoms.positions,
            cell=np.array(atoms.cell),
            type_index=type_index,
            numbers=atoms.numbers,
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        entry_allocated = torch.cuda.memory_allocated()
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
        first_peak = [
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
        ]
        packed = []
        input_devices = []
        dispatch = []
        raw_results = []
        runner = evaluator._pt2_runner
        build = evaluator._build_eval_graph

        def inspect_runner(*values):
            packed.append(
                tuple(
                    x.detach().cpu().clone() if isinstance(x, torch.Tensor) else x
                    for x in values
                )
            )
            input_devices.append(
                [str(x.device) if isinstance(x, torch.Tensor) else None for x in values]
            )
            result = runner(*values)
            raw_results.append(
                {
                    k: v.detach().cpu().clone()
                    for k, v in result.items()
                    if v is not None
                }
            )
            return result

        def inspect_builder(*args, **kwargs):
            graph = build(*args, **kwargs)
            dispatch.append(
                dict(
                    with_source_csr=kwargs.get("with_source_csr", True),
                    canonical=kwargs.get("canonical", False),
                    graph_type=type(graph).__name__,
                    source_order_len=graph.source_order.numel(),
                    source_row_ptr_len=graph.source_row_ptr.numel(),
                    edges=int(graph.destination_row_ptr[-1]),
                    edge_dtype=str(graph.edge_vec.dtype),
                    edge_device=str(graph.edge_vec.device),
                    method=evaluator._neighbor_graph_method,
                )
            )
            return graph

        evaluator._pt2_runner = inspect_runner
        evaluator._build_eval_graph = inspect_builder
        outputs = {}
        for probe in range(3):
            evaluate()
            for name in ("energy", "forces", "virial", "stress"):
                outputs[f"{probe}/{name}"] = np.array(calc.results[name], copy=True)
        evaluator._pt2_runner = runner
        evaluator._build_eval_graph = build
        torch.save(
            {"inputs": packed, "outputs": raw_results, "input_devices": input_devices},
            directory / "boundary.pt",
        )
        # No instrumentation, host captures or output saving in the timed window.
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
        record = dict(
            grade=grade,
            preset=export["preset"],
            natoms=natoms,
            elements=elements,
            composition=composition,
            model_sha256=export["sha256"],
            input_sha256=hashlib.sha256(
                (directory / "inputs.npz").read_bytes()
            ).hexdigest(),
            entry_allocated_bytes=entry_allocated,
            canonical_requires_source_csr=evaluator.metadata.get(
                "canonical_requires_source_csr"
            ),
            has_message_passing=evaluator.metadata.get("has_message_passing"),
            dispatch=dispatch,
            first_call_ms=first_ms,
            first_peak=first_peak,
            full_peak=[max(a, b) for a, b in zip(before, steady)],
            steady_peak=steady,
            p50_ms=float(np.median(times)),
            p90_ms=float(np.percentile(times, 90)),
            mean_ms=float(np.mean(times)),
            times_ms=times,
            warm=warm,
            samples=samples,
            force_absmax=float(np.max(np.abs(outputs["0/forces"]))),
            endpoint="One frame, full ASE calculate E/F/V/stress including graph prep and D2H, skin=1.0 with cache reuse, CUDA synchronize per call",
            trained=False,
        )
        (directory / "result.json").write_text(json.dumps(record, indent=2))
        summary.append(
            {k: v for k, v in record.items() if k not in ("times_ms", "dispatch")}
        )
        print(
            json.dumps(
                {
                    "grade": grade,
                    "case": key,
                    "p50_ms": record["p50_ms"],
                    "dispatch": dispatch[0],
                }
            ),
            flush=True,
        )
        calc = evaluator = runner = build = packed = raw_results = outputs = None
        gc.collect()
        torch.cuda.empty_cache()
(out / "result.json").write_text(json.dumps(summary, indent=2))
(out / "process-memory.json").write_text(
    json.dumps(
        dict(
            full_peak=[max(row["full_peak"][i] for row in summary) for i in (0, 1)],
            note="Maximum over all nine per-configuration load/first-call/warmup/timing windows; each configuration creates a fresh evaluator, within one isolated process.",
        ),
        indent=2,
    )
)
