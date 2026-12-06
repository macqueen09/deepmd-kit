# #6139 acceptance follow-up: multi-frame coverage and larger inputs

Final source: `05a10e951972596b21ee68869085d02354c9f053`, based on
master `5840254757afa6627599b76c3214e1e3ec5d4f37`.
The only code change since `bede3a66` is one test file (15 insertions,4 deletions); all three
production modules are byte-identical. The earlier 36-configuration Duo
measurements remain valid for the unchanged implementation, not new timings.

## Additional regression coverage

The real frozen ordinary/native-spin, single/Duo request-sequence test now
includes one and two frames, with different geometry and moments in frame2.
For each PBC/non-PBC and optional/required/missing-capability case it checks
actual fused dispatch, reciprocal validation and the same-runner full-CSR
reference. The optional source-order sequence is 2->12->2 for one frame,
2->24->2 for two. Full atomic virials and nonzero magnetic forces are checked.

- 48 request-sequence tests pass on the candidate. Against the previous
  production implementation, exactly the eight intended Duo cases fail and
  the other40 controls pass. The negative control is not a failing candidate.
- Final-head Torch2.11:220 passed,0 skipped,+3 subtests.
- Final-head Torch2.10:202 passed,0 skipped,using its matching native build.
- CUDA-hidden CPU:137 passed,83 CUDA skips,+3 subtests.
- Repository-wide Ruff/format and diff checks pass. No production change
  or model/precision/training change was added in this follow-up.

`VALIDATION.json` records revisions, production/native/worker hashes and JUnit
counts (JUnit includes subtests in its total). These are local results, not
upstream CUDA CI.

## Audit of existing measurements

`INDEPENDENT_AUDIT.json` rereads the original process receipts, raw500 timing
samples/configuration, input arrays and all captured public snapshots. It
verifies model/input/native identity and that the final production files
match the measured ones, and recomputes the signed timing changes. All1944
snapshot cross-combinations pass the unchanged aggregate/elementwise gates.
These are correlated checks on existing data, not1944 new experiments.

## Larger-input supplement

Inspired by the size-stratified campaign in
[PR #6199](https://github.com/deepmodeling/deepmd-kit/pull/6199), the completed
supplement covers Mini-Duo N32768 with1/2/3 elements and three process pairs.
Plus-Duo N4096 is already in the primary matrix and is not a new measurement.
Optional Neo/Air-Duo N8000 cases remain pending an exclusive GPU window: a
same-card peer appeared during the first Neo baseline process, whose monitoring
status is CONTROL_FAIL. That run is retained but excluded from performance
claims; no peer was terminated. These extra cases do not replace the complete
36 configurations explicitly requested by the reviewer. Exact
compositions, absolute timing variation and allocator peaks are in
`LARGE_TABLES.md` and `large-results.json.gz`.

The reference PR concerns DPA4.5 PT-expt AOTI/native kernels and LAMMPS/Kokkos
NVT, not this evaluator. We borrow its size/paired-reporting methodology,
not its hardware-specific numbers or an inferred acceptance threshold.
This supplement remains Python/ASE, not LAMMPS step throughput. The explicit
#6139 review asks for36 affected Duo configurations, not #6199's126 cases.

Protocol is unchanged from `../duo-capability-20261206/README.md`: shared exact
seeded nonzero untrained archives, diamond3.567A with sigma0.02 perturbation,
C/O/Si cycling, strict original FP32 settings, one host thread,100warmups and
500 individually synchronized full ASE E/F/virial/stress calls/configuration.
Use three alternating fresh-process master/candidate pairs per model/size;
each process covers its three compositions with a fresh evaluator each.
Retain full/steady/first allocated/reserved peaks, numerical failures and
negative pairs. GPU preflight requires<=60C,<=5% utilization and6seconds
without compute peers; monitor same-card peers throughout. No clocks changed.

To reproduce, use the old portable launcher and shared exports, e.g.:

```bash
python ../duo-capability-20261206/run.py --source "$CSR_LAB/master" \
  --native /path/to/deepmd/lib/libdeepmd_op_pt.so --lab "$CSR_LAB" \
  --out "$CSR_LAB/large-mini-base-r0" --arm master large_bench.py mini-duo 100 500
```

Repeat with the candidate and rotated orders. The worker also supports the
pending Neo/Air extension when an exclusive GPU window is available. Environment flags
and GPU/NUMA checks are as described in the parent methodology. Existing output
tags are never overwritten. All prior evidence, negative timings, anomalous
pairs and trained-Nano failures remain untouched.

The performance matrix is ordinary energy models; actual native-spin output
tests do not constitute a full native-spin preset performance matrix. Kokkos
already has capability/request-aware CSR selection, so this Python alignment
does not claim a new LAMMPS kernel speedup. Maintainer re-review and actual
upstream CUDA execution remain separate from local qualification.
