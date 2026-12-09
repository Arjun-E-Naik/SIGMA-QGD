"""
Unified script to execute benchmark experiment stages sequentially.
Excludes smoke test configs and skips completed lr_sweep configs by default.
"""

import argparse
import os
import subprocess
import sys


STAGE_PREFIXES = {
    "lr_sweep": ("lr_sweep_",),
    "sensitivity": ("sensitivity_",),
    "benchmark": ("benchmark_",),
    "diagnostics": ("diagnostics_",),
    "ablation": ("ablation_",),
    "scaling": ("scaling_",),
    "shot_noise": ("shot_noise_",),
    "cma_sigma": ("cma_sigma_",),
    "revision": ("rev_",),
}


def main():
    parser = argparse.ArgumentParser(description="Run SIGMA-QGD experiment configs sequentially.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", *STAGE_PREFIXES.keys()],
        help="Run only a specific experiment stage (default: all non-LR production configs).",
    )
    parser.add_argument(
        "--include-lr",
        action="store_true",
        help="Include lr_sweep configs when --stage all is used.",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    if args.stage == "revision":
        bundle_script = os.path.join(project_root, "scripts", "run_revision_bundle.py")
        ret = subprocess.run([sys.executable, bundle_script])
        sys.exit(ret.returncode)

    config_dir = os.path.join(project_root, "configs")
    driver_script = os.path.join(project_root, "scripts", "run_experiment.py")

    all_files = sorted(
        f for f in os.listdir(config_dir)
        if (f.endswith(".yaml") or f.endswith(".yml")) and "_test" not in f and not f.startswith("rev_")
    )

    if args.stage == "all":
        selected = [
            f for f in all_files
            if args.include_lr or not f.startswith("lr_sweep_")
        ]
    else:
        prefixes = STAGE_PREFIXES[args.stage]
        selected = [f for f in all_files if f.startswith(prefixes)]

    if not selected:
        print(f"No matching configuration files found in {config_dir}")
        sys.exit(1)

    print(f"Found {len(selected)} experiment configuration(s) to execute.")

    for fname in selected:
        cfg_path = os.path.join(config_dir, fname)
        print(f"\n[Running] {fname}")
        cmd = [sys.executable, driver_script, "--config", cfg_path]
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f"[Error] Configuration failed with exit code {ret.returncode}: {cfg_path}")
            sys.exit(ret.returncode)

    print("\nAll selected experiments completed successfully.")


if __name__ == "__main__":
    main()
