"""
Merge chunked shot-noise per-seed detail CSVs (e.g., p1/p2/p3) into one
canonical `shot_noise_detail_{tag}.csv` and `shot_noise_results_{tag}.csv`.

Usage:
    python scripts/merge_shot_noise.py \
        --inputs sigma_data/shot_noise_results/shot_noise_detail_shot_noise_xxz_12q_p*.csv \
        --out-dir sigma_data/shot_noise_results \
        --tag shot_noise_xxz_12q \
        --n-qubits 12
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sigma_qgd.experiments.shot_noise import merge_shot_noise_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge chunked shot-noise detail CSVs.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input CSV paths or glob patterns")
    parser.add_argument("--out-dir", default="sigma_data/shot_noise_results")
    parser.add_argument("--tag", default="shot_noise_xxz_12q")
    parser.add_argument("--n-qubits", type=int, default=12)
    args = parser.parse_args()

    resolved = []
    for pat in args.inputs:
        matches = sorted(glob.glob(pat))
        resolved.extend(matches if matches else [pat])
    merge_shot_noise_chunks(resolved, args.out_dir, args.tag, n_qubits=args.n_qubits)


if __name__ == "__main__":
    main()
