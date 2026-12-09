# Consolidated Qubit & Depth Scaling Study (N=15 Seeds)

| Model | Qubits | Depth $r$ | $p$ | SIGMA-QGD $\Delta E$ | Adam $\Delta E$ | Wilcoxon $p$ | Cohen's $d$ | Direction |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TFIM | 6 | 3 | 18 | 0.0098 ± 0.0151 | 0.0259 ± 0.0375 | 0.03534 | -0.380 | SIGMA better |
| TFIM | 8 | 3 | 24 | 0.0059 ± 0.0024 | 0.0399 ± 0.0498 | 0.000854 | -0.650 | SIGMA better |
| TFIM | 10 | 3 | 30 | 0.0079 ± 0.0022 | 0.0598 ± 0.0882 | 0.000122 | -0.570 | SIGMA better |
| TFIM | 12 | 3 | 36 | 0.0107 ± 0.0008 | 0.1895 ± 0.0946 | 6.1e-05 | -1.831 | SIGMA better |
| XXZ | 6 | 3 | 18 | 0.9071 ± 0.1561 | 1.1458 ± 0.5905 | 0.01807 | -0.412 | SIGMA better |
| XXZ | 8 | 3 | 24 | 1.4795 ± 0.8511 | 1.3977 ± 0.6466 | 0.03534 | 0.126 | Baseline better |
| XXZ | 10 | 3 | 30 | 1.4246 ± 0.7059 | 1.8370 ± 0.7925 | 0.006714 | -0.476 | SIGMA better |
| XXZ | 12 | 3 | 36 | 2.0440 ± 0.8044 | 2.4385 ± 0.8916 | 0.107 | -0.375 | SIGMA better |
| XXZ (Depth) | 12 | 6 | 72 | 1.5218 ± 0.8004 | 1.9855 ± 0.7711 | --- | --- | Expressivity check |
