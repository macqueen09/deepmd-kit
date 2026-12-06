# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real DPA4/DPA4.5 deployment controls, including current charge/spin inputs."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from deepmd.infer import DeepPot
from deepmd.pt_expt.model.get_model import get_model
from deepmd.pt_expt.utils.serialization import deserialize_to_file
from deepmd.utils.model_preset import expand_model_preset

lab, out = Path(os.environ["CSR_LAB"]), Path(os.environ["CSR_OUT"])
mode, kind = sys.argv[1:3]
archive = lab / "artifacts" / f"{kind}.pt2"
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
if mode == "export":
    assert not archive.exists()
    preset = "dpa4.5-nano-v20261111" if kind == "dpa45" else "dpa4-nano-v20260911"
    config = expand_model_preset(
        {
            "preset": preset,
            "type_map": ["C"],
            "descriptor": {
                "precision": "float32",
                "seed": 17,
                "use_amp": False,
                "sel": 320,
            },
            "fitting_net": {"precision": "float32", "seed": 17},
        }
    )
    torch.manual_seed(17)
    model = get_model(config).cuda().eval()
    generator = torch.Generator(device="cpu").manual_seed(29)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.numel() and not bool((parameter != 0).any()):
                parameter.copy_(
                    0.02
                    * torch.randn(parameter.shape, generator=generator).to(parameter)
                )
    data = {"model": model.serialize()}
    deserialize_to_file(str(archive), data, lower_kind="auto", with_comm=False)
    torch.save(data, lab / "artifacts" / f"{kind}.serialized.pt")
    (lab / "artifacts" / f"{kind}-config.json").write_text(json.dumps(config, indent=2))
    with zipfile.ZipFile(archive) as package:
        name = next(n for n in package.namelist() if n.endswith("extra/metadata.json"))
        metadata = json.loads(package.read(name))
    assert metadata["canonical_requires_source_csr"] is True
    (out / "result.json").write_text(
        json.dumps(
            {
                "kind": kind,
                "metadata": metadata,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )
else:
    dp = DeepPot(
        str(archive),
        auto_batch_size=False,
        neighbor_graph_method="vesin",
        neighbor_skin=1.0,
    )
    evaluator = dp.deep_eval
    assert evaluator.metadata["canonical_requires_source_csr"] is True
    runner = evaluator._pt2_runner
    packed = []

    def inspect(*values):
        assert values[6].numel() == int(values[1].sum()) + 1
        assert values[7].numel() == int(values[5][-1])
        packed.append(
            {
                "nodes": int(values[1].sum()),
                "edges": int(values[5][-1]),
                "source_order": values[7].numel(),
            }
        )
        return runner(*values)

    evaluator._pt2_runner = inspect
    outputs = {}
    for seed in (7, 23):
        atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat((2,) * 3)
        atoms.positions += np.random.default_rng(seed).normal(
            0, 0.02, atoms.positions.shape
        )
        for nf in (1, 2):
            coord = np.tile(atoms.positions[None], (nf, 1, 1))
            for periodic in (False, True):
                cell = (
                    np.tile(np.asarray(atoms.cell).reshape(1, 9), (nf, 1))
                    if periodic
                    else None
                )
                for condition in (
                    ((0.0, 1.0), (1.0, 2.0)) if kind == "dpa45" else ((0.0, 1.0),)
                ):
                    for request, atomic in enumerate((False, True, False)):
                        kw = (
                            {"charge_spin": np.tile([condition], (nf, 1))}
                            if kind == "dpa45"
                            else {}
                        )
                        values = dp.eval(
                            coord, cell, np.zeros(64, dtype=int), atomic=atomic, **kw
                        )
                        assert np.max(np.abs(values[1])) > 0
                        for index, value in enumerate(values):
                            assert np.isfinite(value).all()
                            outputs[
                                f"seed{seed}-nf{nf}-pbc{periodic}-condition{condition}-request{request}-out{index}"
                            ] = value
    np.savez_compressed(out / "outputs.npz", **outputs)
    (out / "result.json").write_text(
        json.dumps(
            {
                "kind": kind,
                "requests": len(packed),
                "packing": packed,
                "model_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )
print(json.dumps({"mode": mode, "kind": kind}), flush=True)
