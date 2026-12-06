# PR6139: capability-based source CSR for short-range DPA4C Duo

This is compact review evidence, separate from the implementation diff. Models,
raw graph captures, build caches and machine monitoring logs are not included.

## Scope

The Python `.pt2` evaluator omits source CSR only when the canonical export
explicitly declares `canonical_requires_source_csr=false`, the current request
does not ask for per-atom virials, and the existing short-range safeguards hold.
Message passing and reciprocal edges do not imply that source CSR is required.
Reciprocal-edge validation still executes. Required/missing capabilities and
long-range topologies keep complete CSR. DPA4/DPA4.5 graph evaluators keep their
real CSR contract. No native arithmetic, export contract, precision or training
code changes are part of this PR.

These are Python/ASE frame measurements, not LAMMPS MD measurements. Kokkos
already makes a capability/request-aware CSR decision. No LAMMPS speedup is
claimed for this Python patch.

## Reproduction protocol

Use the revisions and environment reported with the tables. Build the matching
upstream native library once and use the identical library for every arm.
Export one archive per preset once on master; all arms share that exact file.
The four presets are `dpa4c-{mini,neo,air,plus}-duo-v20261111` with type map
`[C,O,Si]` and seed6139. Preserve all architecture settings. Entirely zero
trainable tensors are redrawn using CPU generator6139 and `0.02*randn`, making
forces nontrivial. These fixtures are untrained deployment models, not evidence
of physical prediction accuracy. Configs and archive hashes accompany results.

Inputs: periodic diamond, lattice3.567Angstrom, repeats2/5/8, N64/1000/4096.
Perturb positions by Gaussian sigma0.02 using NumPy seed6139+N. Types cycle
C/O/Si over one/two/three elements:

| N | one element | two elements | three elements |
|---:|---|---|---|
|64|C64|C32 O32|C22 O21 Si21|
|1000|C1000|C500 O500|C334 O333 Si333|
|4096|C4096|C2048 O2048|C1366 O1365 Si1365|

For each preset run three fresh-process triads in orders master/previous/PR,
PR/previous/master, previous/master/PR. Each process covers nine configurations,
each with a fresh evaluator and an identical model/input across arms.
100warmups,500individually CUDA-synchronized calls per configuration. Endpoint:
complete ASE E/F/virial/stress including graph preparation and D2H, skin1.0 with
real search/cache reuse. Captures/hooks are outside timed windows. Record
absolute P50/P90, all paired changes and their variation, not only averages.

Memory: PyTorch allocated/reserved, not total device memory. First peak includes
loading and first call. Full window includes checks/warmup/timing; steady resets
after warmup. Each configuration creates a new evaluator inside the process.

Original gates: E/atom1e-6,forceRMSE1e-5,forceMax1e-4,virial/atom1e-5,stress1e-6;
all public arrays additionally satisfy atol1e-5+rtol1e-4*abs(BASE). Correlated
self-repeat comparisons and fixed-input replays are not independent trials.
Earlier trained-Nano search-order failures remain historical evidence and are
not converted to passes by these fixtures.

Example (paths are yours, verify actual GPU/NUMA mapping):

```bash
export CSR_LAB=/absolute/path/to/lab
export CUDA_VISIBLE_DEVICES=1
export DP_CUDA_INFER=2 DP_TRITON_INFER=2 DP_COMPILE_INFER=0
export DP_AMP_INFER=0 DP_TF32_INFER=0 NVIDIA_TF32_OVERRIDE=0 DP_ACT_INFER=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_MODULE_LOADING=LAZY PYTHONHASHSEED=0
nvidia-smi

python run.py --source "$CSR_LAB/master" --native /path/to/deepmd/lib/libdeepmd_op_pt.so \
  --lab "$CSR_LAB" --out "$CSR_LAB/export-mini-duo" --arm master export.py mini-duo
python run.py --source "$CSR_LAB/master" --native /path/to/deepmd/lib/libdeepmd_op_pt.so \
  --lab "$CSR_LAB" --out "$CSR_LAB/base-mini-duo-r0" --arm master bench.py mini-duo 100 500
python run.py --source "$CSR_LAB/candidate" --native /path/to/deepmd/lib/libdeepmd_op_pt.so \
  --lab "$CSR_LAB" --out "$CSR_LAB/pr-mini-duo-r0" --arm candidate bench.py mini-duo 100 500
```

Also run the `previous` control and the other triad orders/presets. The launcher
does not police GPU users: check continuous idleness and monitor same-card peers
throughout; retain and repeat contaminated whole triads. Do not terminate peers.
The reported performance preflight also waits for temperature<=60C and GPU
utilization<=5%, then checks continuous compute-process idleness for6seconds.
Allow native builds and exports to finish before timing. Use new output tags;
scripts refuse to overwrite existing experiment directories.

For the additional full-CSR DPA4/DPA4.5 controls, export each model with
`compatibility.py export dpa4` / `compatibility.py export dpa45` through the same
launcher on master. Evaluate both arms with `compatibility.py eval KIND`, then
benchmark `bench.py KIND 100 500`; it covers the same three atom counts with
one element and asserts complete CSR. DPA4.5 deployment checks also cover
neutral singlets and charge1/multiplicity2, PBC/non-PBC and one/two frames.

The implementation's frozen request-sequence pytest covers single/two-block
ordinary/native-spin models, PBC/non-PBC and optional/required/missing CSR
capability. It checks actual fused dispatch and compares each ordered input to
the same runner with full CSR, including restoration of atomic virials.

For the diagnostic source crossover, place the baseline checkout at
`$CSR_LAB/master` and run `family_crossover.py dpa4 all 24 50`,
`family_crossover.py dpa45 all 24 50`, or `family_crossover.py air-duo small 24 50`
through the launcher with `--source "$CSR_LAB/candidate"`. This switches the
actual three Python modules and evaluator class outside timed blocks, sharing
the frozen runner, live search and allocator. It is a different experimental
design, not a replacement for independent-process comparisons. All six
DPA4/DPA4.5 configurations were included, not only the initially negative ones.

## Final validation (2026-12-07)

Implementation head `bede3a66ea4ecf7d33a9cc648364e42ad9071961` merges upstream
`5840254757afa6627599b76c3214e1e3ec5d4f37`. The merged previous implementation
is publicly available at ancestor `a7f0f1bcdf9286b2084074bb21d63a30d156cbf6`;
the measured local control `b167771c8f7898502b39e7ba5d359093d8083a6f`
has an identical Git tree. An earlier candidate commit used by the main matrix
also has exactly the final head's tree; the final head was independently
rechecked after making the merge commit message conventional.

- Matching freshly built native library: Torch2.11, 196 GPU tests passed,
  no skips, plus3 subtests; Torch2.10, 178 GPU tests passed, no skips.
- CPU collection:137 passed,59 CUDA skips,plus3 subtests; separate
  checkpoint/backend interoperability:79 passed,4 conditional skips,plus65
  subtests, including actual legacy-PT versus PT-expt DPA4 E/F/V comparisons.
- New tests run against the previous implementation fail exactly the four
  intended ordinary/native-spin Duo optional-CSR cases;20 controls pass.
- DPA4/DPA4.5 deployment comparisons:264/264 public arrays meet their original
  tolerances across48 and96 respective paired-arm requests. This is not a
  claim of bitwise equality across independent neighbor-list constructions.
- All972 captured Duo boundary inputs reproduce the recorded public outputs
  and match the same runner with reconstructed full CSR bit for bit. These
  are correlated replays, not972 independent process experiments.
- Repository-wide Ruff and formatting pass; portable public launcher smoke
  tests execute both source versions using the shared matching native library.

Hardware:RTX5090, driver595.91.07, CUDA12.8; PyTorch2.11.0+cu128, NumPy2.2.5,
ASE3.29.0, Vesin/vesin-torch0.6.1, Triton3.6.0. Performance used GPU1,
NUMA1/CPU32 and one host/BLAS thread. Package, model and native checksums are
included in `results.json.gz`. See `TABLES.md` for every signed comparison,
including the retained small-system anomalies and full-CSR control negatives.
