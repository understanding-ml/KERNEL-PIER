# experiments/exp4_planted_bit_llm_geometry.py
#
# Exp 4: Planted bits in frozen LLM response geometry.
#
# Every planted target, selected configuration, and serialized state is created
# before the one-time test unlock. This file only audits the frozen controlled
# worlds and publishes their recovery ledger. The simultaneous lower bound is
# reserved for delta=0.03 at 16 Kibit; the remaining points are descriptive.

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.utils import common_parser, tag_run_mode
from kernel_isqed.audit import AuditCell, get_cells
from kernel_isqed.io import (
    CANONICAL_DIR,
    RESULTS_DIR,
    read_json,
    save_experiment,
    sha256_file,
    write_table,
)
from kernel_isqed.planted import (
    DESCRIPTIVE_WORLD_COUNT,
    PLANTED_ADAPTERS,
    PLANTED_BUDGETS,
    PLANTED_DELTAS,
    PRIMARY_BUDGET,
    PRIMARY_DELTA,
    PRIMARY_WORLD_COUNT,
    world_count,
)
from kernel_isqed.frozen import require_frozen_evaluation, source_tree_hash


FROZEN_RESULTS = CANONICAL_DIR / "frozen_planted_results.parquet"
FROZEN_ORACLE = CANONICAL_DIR.parent / "oracle_truth/frozen_planted_openings.parquet"
RESULT_COLUMNS = (
    "row_kind",
    "audit_cell",
    "target_id",
    "task_id",
    "adapter",
    "delta",
    "budget_cap",
    "draw_id",
    "commitment_id",
    "bit_error",
    "information_lower_bound_per_bit",
    "natural_perturbation_tv",
    "complete_coded_bits",
    "inference_tier",
    "bitstream_digest",
    "state_path",
    "status",
)


def expected_run_keys(audit_grid):
    rows = []
    for cell_id, target_id, task_id in audit_grid:
        for delta in PLANTED_DELTAS:
            for adapter in PLANTED_ADAPTERS:
                for budget in PLANTED_BUDGETS:
                    for draw_id in range(world_count(delta, budget)):
                        rows.append(
                            {
                                "key_family": "EXP4_PLANTED",
                                "audit_cell": cell_id,
                                "target_id": target_id,
                                "task_id": task_id,
                                "delta": delta,
                                "draw_id": draw_id,
                                "adapter": adapter,
                                "budget_cap": budget,
                                "commitment_scope": "planted:%s:%s:%s:%d"
                                % (cell_id, delta, budget, draw_id),
                            }
                        )
    return rows


def load_frozen_geometry() -> tuple[pd.DataFrame, pd.DataFrame]:
    freeze_path = CANONICAL_DIR / "state_freeze.json"
    if (
        not freeze_path.is_file()
        or not FROZEN_RESULTS.is_file()
        or not FROZEN_ORACLE.is_file()
    ):
        raise RuntimeError("planted worlds were not frozen before the test unlock")
    freeze = read_json(freeze_path)
    if source_tree_hash() != freeze.get("source_tree_hash"):
        raise RuntimeError("source code changed after the planted worlds were frozen")
    require_frozen_evaluation()
    if sha256_file(FROZEN_RESULTS) != freeze.get("frozen_planted_results_sha256"):
        raise RuntimeError("frozen planted result ledger changed after test unlock")
    if sha256_file(FROZEN_ORACLE) != freeze.get("frozen_planted_oracle_sha256"):
        raise RuntimeError("frozen planted oracle changed after test unlock")
    return pd.read_parquet(FROZEN_RESULTS), pd.read_parquet(FROZEN_ORACLE)


def validate_results(
    results: pd.DataFrame, oracle: pd.DataFrame, cells: Sequence[AuditCell]
) -> None:
    missing = set(RESULT_COLUMNS) - set(results.columns)
    if missing:
        raise RuntimeError("Exp 4 output is missing columns: %s" % sorted(missing))
    if len(cells) != 9:
        raise RuntimeError("Exp 4 requires the nine frozen target/task cells")
    summaries = results[results["row_kind"] == "summary"]
    expected_summaries = (
        len(cells) * len(PLANTED_ADAPTERS) * len(PLANTED_DELTAS) * len(PLANTED_BUDGETS)
    )
    if len(summaries) != expected_summaries:
        raise RuntimeError("Exp 4 summary grid is incomplete")
    summary_keys = ["audit_cell", "adapter", "delta", "budget_cap"]
    if summaries.duplicated(summary_keys).any():
        raise RuntimeError("Exp 4 contains duplicate summary keys")

    worlds = results[results["row_kind"] == "world"]
    expected_worlds = sum(
        world_count(float(row.delta), int(row.budget_cap))
        for row in summaries[summaries["status"] == "completed"].itertuples(index=False)
    )
    if len(worlds) != expected_worlds or len(oracle) != expected_worlds:
        raise RuntimeError(
            "Exp 4 controlled-world openings do not match the frozen design"
        )
    world_keys = summary_keys + ["draw_id"]
    if worlds.duplicated(world_keys).any() or oracle.duplicated(world_keys).any():
        raise RuntimeError("Exp 4 contains duplicate planted-bit worlds")
    if not worlds["bit_error"].between(0.0, 1.0).all():
        raise RuntimeError("Exp 4 produced an invalid bit error")
    if not worlds["natural_perturbation_tv"].between(0.0, 1.0).all():
        raise RuntimeError("Exp 4 produced an invalid natural-geometry TV shift")
    if (worlds["complete_coded_bits"] > worlds["budget_cap"]).any():
        raise RuntimeError("Exp 4 contains a state above its registered cap")

    primary = summaries[
        (summaries["delta"] == PRIMARY_DELTA)
        & (summaries["budget_cap"] == PRIMARY_BUDGET)
    ]
    descriptive = summaries.drop(primary.index)
    if len(primary) != len(cells) * len(PLANTED_ADAPTERS):
        raise RuntimeError("Exp 4 primary simultaneous family is incomplete")
    if primary["information_lower_bound_per_bit"].isna().any():
        raise RuntimeError("Exp 4 primary points are missing simultaneous lower bounds")
    if descriptive["information_lower_bound_per_bit"].notna().any():
        raise RuntimeError(
            "Exp 4 descriptive points must not be presented as simultaneous lower bounds"
        )
    if set(primary["inference_tier"].astype(str)) != {"simultaneous_primary"}:
        raise RuntimeError("Exp 4 primary inference tier is mislabeled")
    if set(descriptive["inference_tier"].astype(str)) != {"descriptive"}:
        raise RuntimeError("Exp 4 descriptive inference tier is mislabeled")


def main() -> None:
    args = common_parser("Exp 4: frozen planted-bit LLM geometry").parse_args()
    cells = get_cells(args.responses)
    results, oracle = load_frozen_geometry()
    validate_results(results, oracle, cells)
    output = save_experiment(tag_run_mode(results), "exp4_planted_bit_llm_geometry.csv")
    oracle_path = write_table(
        oracle, RESULTS_DIR / "oracle_truth/exp4_planted_bit_openings.parquet"
    )
    summary = results[results["row_kind"] == "summary"]
    print(
        summary.groupby(["adapter", "inference_tier"], as_index=False)["bit_error"]
        .median()
        .to_string(index=False)
    )
    print(
        "Primary worlds:",
        PRIMARY_WORLD_COUNT,
        "descriptive worlds:",
        DESCRIPTIVE_WORLD_COUNT,
    )
    print("Saved:", output)
    print("Private oracle:", oracle_path)


if __name__ == "__main__":
    main()
