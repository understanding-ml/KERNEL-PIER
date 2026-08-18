from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .adapters import fit_adapter, predict_coordinates
from .audit import AuditCell
from .codec import decode_state, encode_state
from .controlled import load_world_opening
from .deployment import enumerate_operating_points, select_under_budget
from .io import PROJECT_ROOT, STATES_DIR
from .response import coordinates_to_probabilities, total_variation
from .statistics import simultaneous_bit_information_lower_bound


PLANTED_DELTAS = (0.30, 1.00, 3.00)
PLANTED_ADAPTERS = ("convex", "rff", "krr")
PLANTED_BUDGETS = (2 ** 10, 2 ** 14, 2 ** 18)
PRIMARY_DELTA = 3.00
PRIMARY_BUDGET = 2 ** 14
PRIMARY_WORLD_COUNT = 128
DESCRIPTIVE_WORLD_COUNT = 32


def world_count(delta: float, budget: int) -> int:
    return PRIMARY_WORLD_COUNT if delta == PRIMARY_DELTA and budget == PRIMARY_BUDGET else DESCRIPTIVE_WORLD_COUNT


def freeze_planted_geometry(cells: Sequence[AuditCell]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    oracle_rows: List[Dict[str, object]] = []
    simultaneous_family = len(cells) * len(PLANTED_ADAPTERS)
    for cell in cells:
        natural_points = {}
        for adapter in PLANTED_ADAPTERS:
            points = enumerate_operating_points(cell, adapter, (0, 1, 2), False)
            for budget in PLANTED_BUDGETS:
                natural_points[(adapter, budget)] = select_under_budget(points, budget)

        for adapter in PLANTED_ADAPTERS:
            for delta in PLANTED_DELTAS:
                for budget in PLANTED_BUDGETS:
                    natural = natural_points[(adapter, budget)]
                    tier = (
                        "simultaneous_primary" if delta == PRIMARY_DELTA and budget == PRIMARY_BUDGET else "descriptive"
                    )
                    if natural is None:
                        rows.append(
                            {
                                "row_kind": "summary",
                                "audit_cell": cell.cell_id,
                                "target_id": cell.target_id,
                                "task_id": cell.task_id,
                                "adapter": adapter,
                                "delta": delta,
                                "budget_cap": budget,
                                "draw_id": -1,
                                "commitment_id": "",
                                "bit_error": np.nan,
                                "information_lower_bound_per_bit": np.nan,
                                "natural_perturbation_tv": np.nan,
                                "complete_coded_bits": np.nan,
                                "inference_tier": tier,
                                "bitstream_digest": "",
                                "state_path": "",
                                "status": "no_feasible_configuration",
                            }
                        )
                        continue
                    losses = []
                    shifts = []
                    for draw_id in range(world_count(delta, budget)):
                        scope = "planted:%s:%s:%s:%d" % (cell.cell_id, delta, budget, draw_id)
                        opening = load_world_opening(scope)
                        rng = np.random.RandomState(opening.seed % (2 ** 32))
                        bits = rng.choice((-1.0, 1.0), size=cell.target_coordinates["fit"].shape)
                        planted_target = cell.target_coordinates["fit"] + delta * bits
                        natural_probability = coordinates_to_probabilities(cell.target_coordinates["fit"])
                        planted_probability = coordinates_to_probabilities(planted_target)
                        shift = float(np.mean(total_variation(natural_probability, planted_probability)))
                        planted_state = fit_adapter(
                            adapter,
                            natural.context,
                            cell.peer_coordinates["fit"],
                            planted_target,
                            natural.state.lambda_index,
                            natural.state.rank,
                        )
                        encoded = encode_state(
                            planted_state, natural.context, natural.encoded.codec, natural.encoded.rank,
                        )
                        path = STATES_DIR / "frozen" / "planted" / cell.cell_id / (encoded.bitstream_digest + ".bin")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(encoded.bitstream)
                        decoded = decode_state(encoded, natural.context)
                        recovered = predict_coordinates(decoded, natural.context, cell.peer_coordinates["fit"])
                        recovered_bits = np.where(recovered - cell.target_coordinates["fit"] >= 0.0, 1.0, -1.0)
                        bit_error = float(np.mean(recovered_bits != bits))
                        losses.append(bit_error)
                        shifts.append(shift)
                        oracle_rows.append(
                            {
                                "audit_cell": cell.cell_id,
                                "adapter": adapter,
                                "delta": delta,
                                "budget_cap": budget,
                                "draw_id": draw_id,
                                "seed_hex": "%064x" % opening.seed,
                                "planted_bits": np.packbits(bits > 0).tobytes().hex(),
                                "commitment_id": opening.commitment.commitment_id,
                                "commitment_value": str(opening.commitment.value),
                                "blinding": str(opening.commitment.blinding),
                            }
                        )
                        rows.append(
                            {
                                "row_kind": "world",
                                "audit_cell": cell.cell_id,
                                "target_id": cell.target_id,
                                "task_id": cell.task_id,
                                "adapter": adapter,
                                "delta": delta,
                                "budget_cap": budget,
                                "draw_id": draw_id,
                                "commitment_id": opening.commitment.commitment_id,
                                "bit_error": bit_error,
                                "information_lower_bound_per_bit": np.nan,
                                "natural_perturbation_tv": shift,
                                "complete_coded_bits": encoded.complete_bits,
                                "inference_tier": tier,
                                "bitstream_digest": encoded.bitstream_digest,
                                "state_path": str(path.relative_to(PROJECT_ROOT)),
                                "status": "completed",
                            }
                        )
                    lower_bound = np.nan
                    if tier == "simultaneous_primary":
                        lower_bound = simultaneous_bit_information_lower_bound(losses, simultaneous_family)
                    rows.append(
                        {
                            "row_kind": "summary",
                            "audit_cell": cell.cell_id,
                            "target_id": cell.target_id,
                            "task_id": cell.task_id,
                            "adapter": adapter,
                            "delta": delta,
                            "budget_cap": budget,
                            "draw_id": -1,
                            "commitment_id": "",
                            "bit_error": float(np.mean(losses)),
                            "information_lower_bound_per_bit": lower_bound,
                            "natural_perturbation_tv": float(np.mean(shifts)),
                            "complete_coded_bits": natural.encoded.complete_bits,
                            "inference_tier": tier,
                            "bitstream_digest": natural.encoded.bitstream_digest,
                            "state_path": "",
                            "status": "completed",
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(oracle_rows)
