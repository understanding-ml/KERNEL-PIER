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

from experiments.exp3a1_bert_lambda_overfit_audit import run_bert_lambda_overfit_audit


SST2_VALIDATION_SIZE = 872


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-scale Exp3a1 on the complete SST-2 validation split")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=SST2_VALIDATION_SIZE)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--kernel-type", type=str, default="rbf")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--monotonic-tol", type=float, default=1e-4)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[3.0, 1.0, 3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5],
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="results/tables/exp3a1_bert_lambda_overfit_large_scale.csv",
    )
    args = parser.parse_args()

    if args.max_samples > SST2_VALIDATION_SIZE:
        raise ValueError(
            f"SST-2 validation contains {SST2_VALIDATION_SIZE} rows. "
            "Using 5000 rows would require the training split and would not be a held-out comparison."
        )

    df = run_bert_lambda_overfit_audit(
        theta=args.theta,
        lambdas=args.lambdas,
        max_samples=args.max_samples,
        data_seed=args.data_seed,
        kernel_type=args.kernel_type,
        gamma=args.gamma,
        monotonic_tol=args.monotonic_tol,
    )
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    summary = (
        df.groupby("target_model", as_index=False)
        .agg(
            convex_pier=("convex_pier", "mean"),
            best_kernel_eval=("kernel_pier_eval", "min"),
            mean_overfit_gap=("overfit_gap", "mean"),
            eval_rise_count=("eval_rise_count", "max"),
        )
    )
    print(summary)
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
