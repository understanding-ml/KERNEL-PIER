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

from experiments.exp3a_bert_kernel_audit import run_bert_kernel_audit


SST2_VALIDATION_SIZE = 872


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-scale Exp3a on the complete SST-2 validation split")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=SST2_VALIDATION_SIZE)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--kernel-type", type=str, default="rbf")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4],
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="results/tables/exp3a_bert_kernel_large_scale.csv",
    )
    args = parser.parse_args()

    if args.max_samples > SST2_VALIDATION_SIZE:
        raise ValueError(
            f"SST-2 validation contains {SST2_VALIDATION_SIZE} rows. "
            "Using 5000 rows would require the training split and would not be a held-out comparison."
        )

    df = run_bert_kernel_audit(
        theta=args.theta,
        lambdas=args.lambdas,
        max_samples=args.max_samples,
        data_seed=args.data_seed,
        kernel_type=args.kernel_type,
        gamma=args.gamma,
    )
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(
        df.groupby(["target_model", "target_group", "lambda"], as_index=False)[
            ["convex_pier", "kernel_pier", "pier_drop"]
        ].mean()
    )
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
