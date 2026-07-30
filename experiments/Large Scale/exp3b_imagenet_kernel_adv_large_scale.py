from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from experiments.exp3b_imagenet_kernel_adv import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-scale Exp3b on ImageNet validation images")
    parser.add_argument("--data-root", type=str, default="./data/imagenet/val")
    parser.add_argument("--robust-checkpoint", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--doses-fit", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.04])
    parser.add_argument("--doses-eval", type=float, nargs="+", default=[0.0, 0.02, 0.04, 0.06, 0.08, 0.1])
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4],
    )
    parser.add_argument("--kernel-type", type=str, default="rbf")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument(
        "--out-csv",
        type=str,
        default="results/tables/exp3b_imagenet_kernel_large_scale.csv",
    )
    args = parser.parse_args()

    df = run_experiment(
        data_root=args.data_root,
        robust_checkpoint=args.robust_checkpoint,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        doses_fit=args.doses_fit,
        doses_eval=args.doses_eval,
        lambdas=args.lambdas,
        kernel_type=args.kernel_type,
        gamma=args.gamma,
    )
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    summary = (
        df.groupby(["target_model", "target_group", "dose_epsilon", "lambda"], as_index=False)[
            ["convex_pier", "kernel_pier", "pier_drop"]
        ]
        .mean()
        .sort_values(["target_group", "target_model", "dose_epsilon", "lambda"])
    )
    print(summary.head(40))
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
