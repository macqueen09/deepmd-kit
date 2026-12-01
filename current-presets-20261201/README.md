# PR #6139: current-preset matrix and native-spin follow-up

This folder is **review evidence, not part of the implementation diff**. It supplements rather than replaces the trained-model evidence in the parent directory. Local monitoring logs, compiled models, datasets and intermediate capture files are intentionally excluded.

## Scope and versions

- Clean upstream master: `a569fcaf06c5330936d08a1dcbc7732ef6b67133`.
- Implementation tested: `038c6e49` (the production Python files are identical to the earlier `397d54ed` matrix run; the subsequent changes strengthen the GPU test only).
- Exactly three changed production Python modules: `deepmd.pt_expt.infer.deep_eval`, `deepmd.pt_expt.utils.canonical_graph`, `deepmd.pt_expt.utils.vesin_graph_builder`. Both arms use the same master-built native library; no native operator, arithmetic, model weight, or precision change is part of this PR.
- RTX 5090, driver 595.91.07, Python 3.11.12, PyTorch 2.11.0+cu128, Triton 3.6.0, NumPy 2.2.5, ASE 3.29.0, Vesin 0.6.2 / vesin-torch 0.6.1. One host physical core local to the GPU; one intra/inter-op/BLAS thread. No GPU clock/power modifications. Same-card peer monitoring at 0.5 s; contaminated runs are excluded, retained locally, and repeated under new names.

The nine **v20261111** presets are Nano, Mini, Neo, Air, Plus and Mini/Neo/Air/Plus-Duo. Each uses one common three-type frozen archive for all compositions. These are seeded, nontrivial **untrained deployment fixtures**, not pretrained physical-accuracy models. `export.py` preserves all official architecture settings, supplies type map `[C,O,Si]` and seed 6139, and redraws wholly zero-initialized trainable tensors with `0.02 * randn` using CPU generator seed 6139 to avoid vacuous zero-response tests. The generated configs, zero-tensor names and archive hashes are recorded in `results.json.gz`.

## Inputs, endpoint and qualification

Periodic diamond, lattice constant 3.567 Å, repeats 2/5/8 along each axis: **64/1000/4096 atoms**. Add Gaussian displacement with sigma 0.02 Å, NumPy seed `6139 + natoms`. Types cycle through C/O/Si; these synthetic mixtures exercise deployment interfaces, not equilibrium chemistry.

| N | One element | Two elements | Three elements |
|---:|---|---|---|
| 64 | C64 | C32 O32 | C22 O21 Si21 |
| 1000 | C1000 | C500 O500 | C334 O333 Si333 |
| 4096 | C4096 | C2048 O2048 | C1366 O1365 Si1365 |

Each clean-process matrix pair uses the **same frozen archive and atom/cell arrays**. Three pairs per preset, order AB/BA/AB, nine cases per process. New evaluator per case. Actual dispatch is direct canonical Vesin, `neighbor_skin=1.0`; normal search/cache refresh still runs. Single-block candidate calls use length-two placeholders; all Duo calls keep full CSR. No metadata is changed to force dispatch.

The endpoint is one complete ASE `calculate(energy, forces, virial, stress)`, including graph preparation, model execution and host output conversion. Strict FP32 frozen model/edge geometry, FP64 input coordinates, TF32/AMP disabled. Time the uninstrumented first call, capture three numerical/ABI samples outside timing, run 100 warmups, then collect 500 individually CUDA-synchronized wall-clock calls. Report per-process P50, per-configuration paired median percentage, all three pairs and their range. Frame latency is not kernel-only latency or full MD throughput.

Memory uses PyTorch allocator bytes, not NVML totals. **Full window** starts before loading each evaluator and includes its first call, checks, warmup and steady sampling; **steady window** resets allocator peaks immediately before the 500 samples. Reserved is separate. Loading can dominate the full peak for small inputs, so an unchanged full peak and a reduced steady peak are not contradictory.

Unchanged numerical gates: energy/atom `1e-6 eV`, force RMSE `1e-5 eV/Å`, force max `1e-4 eV/Å`, virial/atom `1e-5 eV`, stress max `1e-6 eV/Å^3`, plus elementwise `atol=1e-5, rtol=1e-4` for every public array. Timing and numerical qualification are separate. Correlated all-pairs comparisons and fixed-input replay are not counted as independent physical-accuracy trials. The historical trained-Nano independent-search failures remain in the parent evidence and are **not** converted into passes by this study.

## Full-CSR timing diagnosis

The initial fresh-process data and the extra three reverse-order pairs are retained, including the small negative Duo results. Their six-pair bootstrap was exploratory: only six pairs, possible temporal correlation, and the initial/follow-up phases had different idle-quiescence protocols. A/A process variability alone does not excuse a negative result.

`interleaved_control.py` is an additional **same-process source-crossover diagnostic**, not a replacement for the fresh-process matrix. It loads the unmodified three changed modules from both worktrees, switches all three plus the evaluator class **outside** timed blocks, and shares the existing frozen runner, allocator and live Vesin search. Every measured call still runs the complete ASE endpoint and all graph preparation; no search output, capability flag, graph tensor or kernel result is substituted. A cached CUDA search can still change edge order, so input arrays match while packed ordering need not. Full CSR is checked in both arms.

For each of all 36 Duo configurations: warm both arms, then 24 quartets, alternating **ABBA / BAAB**. Each of four blocks has five warmups and 50 synchronized calls. A quartet change uses the mean of its two BASE block medians versus the mean of its two candidate block medians; the reported value is the median of 24 quartet changes. Block medians and all per-configuration signs/ranges are retained. Bootstrap intervals resample whole quartets and are descriptive, not a proof of zero overhead or a universal no-regression guarantee. This tightly interleaved control distinguishes code effects from long, separate-process timing drift; it does not identify a unique physical cause for every earlier fluctuation. No small apparent Duo speedup is claimed as an optimization benefit.

## Reproduction

Install the same dependencies and build the upstream native operator once. Create `LAB/base` at the exact master above and `LAB/candidate` at the PR head; use one unchanged `libdeepmd_op_pt.so` for both arms. `run.py` removes editable-import redirection, verifies all three modules come from the selected source, and records source/library/worker hashes. It does **not** schedule or police GPU users: check GPU idleness and record peer processes, utilization, clocks and temperature before/during every run. Use unique output directories; the scripts refuse to overwrite runs/artifacts.

```bash
export LAB=/absolute/path/to/reproduction
export EVIDENCE=/absolute/path/to/this/folder
export NATIVE=/absolute/path/to/master-built/deepmd/lib/libdeepmd_op_pt.so
export CUDA_VISIBLE_DEVICES=1
export DP_CUDA_INFER=2 DP_TRITON_INFER=2 DP_COMPILE_INFER=0
export DP_AMP_INFER=0 DP_TF32_INFER=0 NVIDIA_TF32_OVERRIDE=0
export DP_ACT_INFER=0 DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
nvidia-smi

# Example for one preset; repeat for all nine names listed above.
python "$EVIDENCE/run.py" --source "$LAB/base" --native "$NATIVE" \
  --lab "$LAB" --out "$LAB/export-neo" "$EVIDENCE/export.py" neo

# Repeat process pairs in AB / BA / AB order, each with a new output directory.
python "$EVIDENCE/run.py" --source "$LAB/base" --native "$NATIVE" \
  --lab "$LAB" --out "$LAB/base-neo-r0" "$EVIDENCE/bench.py" neo 100 500 all
python "$EVIDENCE/run.py" --source "$LAB/candidate" --native "$NATIVE" \
  --lab "$LAB" --out "$LAB/pr-neo-r0" "$EVIDENCE/bench.py" neo 100 500 all

# Controlled full-CSR diagnostic; repeat for all four Duo names.
python "$EVIDENCE/run.py" --source "$LAB/candidate" --native "$NATIVE" \
  --lab "$LAB" --out "$LAB/crossover-neo-duo" \
  "$EVIDENCE/interleaved_control.py" neo-duo all 24 50

# Real frozen/native-spin regression, including ordinary → atomic → ordinary.
pytest -q source/tests/pt_expt/infer/test_request_source_csr_native_spin_cuda.py
```

For the reported experiment, the launch commands also used `numactl --physcpubind=32 --membind=1` for GPU1. Check your own topology; do not copy that CPU index blindly. Allow CUDA export/builds to finish. Comparing independently re-exported archives would add an uncontrolled variable: export each fixture once on BASE and reuse its exact file in both arms.
