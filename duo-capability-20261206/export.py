# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export exact current presets on clean master; no measured-arm mutation."""

import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import torch
from deepmd.pt_expt.entrypoints.compress import compress_model
from deepmd.pt_expt.model.get_model import get_model
from deepmd.utils.model_preset import expand_model_preset, get_model_preset

lab = Path(os.environ["CSR_LAB"])
grade = sys.argv[1]
directory = lab / "artifacts" / grade
directory.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.manual_seed(6139)
preset = f"dpa4c-{grade}-v20261111"
config = expand_model_preset(
    {
        "preset": preset,
        "type_map": ["C", "O", "Si"],
        "descriptor": {"seed": 6139},
        "fitting_net": {"seed": 6139},
    }
)
official = get_model_preset(preset)
for region in ("descriptor", "fitting_net"):
    for key, value in official[region].items():
        assert config[region][key] == value, (region, key)
model = get_model(config).cuda().eval()
generator = torch.Generator(device="cpu").manual_seed(6139)
redrawn = []
with torch.no_grad():
    for name, parameter in model.named_parameters():
        if parameter.numel() and not bool((parameter != 0).any()):
            parameter.copy_(
                0.02 * torch.randn(parameter.shape, generator=generator).to(parameter)
            )
            redrawn.append(name)
(directory / "config.json").write_text(json.dumps(config, indent=2))
torch.save(
    {"model": model.serialize(), "model_def_script": config},
    directory / "uncompressed.pt",
)
start = time.perf_counter()
archive = directory / "model.pt2"
compress_model(model, str(archive), model_def_script=config, with_comm=False)
with zipfile.ZipFile(archive) as package:
    name = next(n for n in package.namelist() if n.endswith("extra/metadata.json"))
    metadata = json.loads(package.read(name))
assert metadata["lower_input_kind"] == "dpa_canonical", metadata
assert metadata["canonical_requires_source_csr"] is False, metadata
assert metadata["has_message_passing"] is grade.endswith("-duo"), metadata
report = {
    "preset": preset,
    "config": config,
    "metadata": metadata,
    "seconds": time.perf_counter() - start,
    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "uncompressed_sha256": hashlib.sha256(
        (directory / "uncompressed.pt").read_bytes()
    ).hexdigest(),
    "zero_parameters_redrawn": redrawn,
    "trained": False,
    "note": "Seeded nonzero architecture/deployment/performance fixture, not a pretrained physical-accuracy model.",
}
(directory / "export.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
