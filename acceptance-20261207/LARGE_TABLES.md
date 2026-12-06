# Supplemental Mini-Duo N32768 results

Master58402547 vs candidate05a10e95. Three alternating fresh-process pairs;100warmups/500 synchronized complete ASE calls per configuration. Positive means faster. Percentages are paired medians, not ratios of displayed medians.

|Elements (composition)|Master ms|PR ms|Paired time decrease % [range]|Full allocated MiB base -> PR|Steady allocated MiB base -> PR|Full reserved MiB base -> PR|
|---|---:|---:|---|---|---|---|
|1 ({'C': 32768})|17.855200|16.697557|6.4446 [6.3724, 6.5600]|678.300 -> 638.550|678.300 -> 638.550|748.000 -> 686.000|
|2 ({'C': 16384, 'O': 16384})|18.084423|16.910093|6.4566 [6.4356, 6.5325]|678.300 -> 638.550|678.300 -> 638.550|748.000 -> 686.000|
|3 ({'C': 10923, 'O': 10923, 'Si': 10922})|18.124720|16.950580|6.4510 [6.3697, 6.5405]|678.300 -> 638.550|678.300 -> 638.550|748.000 -> 686.000|

All9 configuration-level pairs meet the unchanged numerical gates; all81 captured-snapshot cross-combinations pass. These are3 independent process pairs covering3 compositions, not81 independent experiments. Physical edges=5,177,344; the candidate uses two-entry source CSR, master keeps full CSR.

Full-window and steady allocated decrease678.300 ->638.550MiB (39.750MiB;5.8602%); reserved748 ->686MiB (62MiB;8.2888%). Model/geometry precision, exact archive, native library, weights and inputs match. Geometry/search inputs remain FP64 and retained model edge vectors FP32, as in the primary protocol.

No accepted run had a sampled compute peer. The first Neo-Duo N8000 baseline attempt detected a same-card peer and was excluded with CONTROL_FAIL; its raw result/receipt are retained locally. Optional Neo/Air N8000 six configurations are not claimed as completed. Plus-Duo N4096 remains in the primary matrix. No LAMMPS speedup is claimed.
