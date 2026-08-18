from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernel_isqed.contracts import ADAPTERS, LAMBDA_GRID, MATCHED_BUDGETS
from kernel_isqed.audit import paired_bootstrap_interval
from kernel_isqed.io import (
    CANONICAL_DIR,
    TABLES_DIR,
    read_json,
    sha256_file,
    write_json,
    write_table,
)
from kernel_isqed.response import coordinates_to_probabilities, total_variation
from kernel_isqed.planted import PRIMARY_WORLD_COUNT


FIGURE_DIR = PROJECT_ROOT / "figures"
LATEX_DIR = PROJECT_ROOT / "tables"
VIEW_DIR = PROJECT_ROOT / "views"

COLORS = {
    "mean_all": "#666666",
    "fixed_peer": "#666666",
    "fixed_pair_mean": "#666666",
    "convex": "#0072B2",
    "linear": "#009E73",
    "rff": "#E69F00",
    "krr": "#D55E00",
    "mlp": "#CC79A7",
    "val_select_peer": "#333333",
    "val_select_pair_mean": "#333333",
}

# The fourth element is a legacy per-artifact wrapper name; all 21 artifacts are
# now rendered by this single delivery-gate script (see ``manifest`` below).
ARTIFACTS = (
    (
        "F02",
        "figures/main/fig02_controlled_information_paths.pdf",
        "views/fig02_controlled_information_paths.parquet",
        "scripts/render_fig02_controlled_information_paths.py",
    ),
    (
        "F03",
        "figures/main/fig03_adapter_sensitivity.pdf",
        "views/fig03_adapter_sensitivity.parquet",
        "scripts/render_fig03_adapter_sensitivity.py",
    ),
    (
        "F04",
        "figures/main/fig04_state_disclosure_and_swap.pdf",
        "views/fig04_state_disclosure_and_swap.parquet",
        "scripts/render_fig04_state_disclosure_and_swap.py",
    ),
    (
        "F05",
        "figures/main/fig05_operational_frontier.pdf",
        "views/fig05_operational_frontier.parquet",
        "scripts/render_fig05_operational_frontier.py",
    ),
    (
        "T02",
        "tables/main/tab02_audit_contracts.tex",
        "views/tab02_audit_contracts.csv",
        "scripts/build_tab02_audit_contracts.py",
    ),
    (
        "T03",
        "tables/main/tab03_core_results.tex",
        "views/tab03_core_results.csv",
        "scripts/build_tab03_core_results.py",
    ),
    (
        "FA01",
        "figures/appendix/figA01_full_residual_ledger.pdf",
        "views/figA01_full_residual_ledger.parquet",
        "scripts/render_figA01_full_residual_ledger.py",
    ),
    (
        "FA02",
        "figures/appendix/figA02_disaggregated_frontiers.pdf",
        "views/figA02_disaggregated_frontiers.parquet",
        "scripts/render_figA02_disaggregated_frontiers.py",
    ),
    (
        "FA03",
        "figures/appendix/figA03_generalization.pdf",
        "views/figA03_generalization.parquet",
        "scripts/render_figA03_generalization.py",
    ),
    (
        "FA04",
        "figures/appendix/figA04_information_source_controls.pdf",
        "views/figA04_information_source_controls.parquet",
        "scripts/render_figA04_information_source_controls.py",
    ),
    (
        "FA05",
        "figures/appendix/figA05_scaling_and_conditioning.pdf",
        "views/figA05_scaling_and_conditioning.parquet",
        "scripts/render_figA05_scaling_and_conditioning.py",
    ),
    (
        "FA06",
        "figures/appendix/figA06_kernel_gauge.pdf",
        "views/figA06_kernel_gauge.parquet",
        "scripts/render_figA06_kernel_gauge.py",
    ),
    (
        "FA07",
        "figures/appendix/figA07_runtime_and_failures.pdf",
        "views/figA07_runtime_and_failures.parquet",
        "scripts/render_figA07_runtime_and_failures.py",
    ),
    (
        "TA01",
        "tables/appendix/tabA01_model_inventory.tex",
        "views/tabA01_model_inventory.csv",
        "scripts/build_tabA01_model_inventory.py",
    ),
    (
        "TA02",
        "tables/appendix/tabA02_data_splits.tex",
        "views/tabA02_data_splits.csv",
        "scripts/build_tabA02_data_splits.py",
    ),
    (
        "TA03",
        "tables/appendix/tabA03_adapter_state_contracts.tex",
        "views/tabA03_adapter_state_contracts.csv",
        "scripts/build_tabA03_adapter_state_contracts.py",
    ),
    (
        "TA04",
        "tables/appendix/tabA04_full_results.tex",
        "views/tabA04_full_results.parquet",
        "scripts/build_tabA04_full_results.py",
    ),
    (
        "TA05",
        "tables/appendix/tabA05_reconstruction_frontier.tex",
        "views/tabA05_reconstruction_frontier.parquet",
        "scripts/build_tabA05_reconstruction_frontier.py",
    ),
    (
        "TA06",
        "tables/appendix/tabA06_control_results.tex",
        "views/tabA06_control_results.parquet",
        "scripts/build_tabA06_control_results.py",
    ),
    (
        "TA07",
        "tables/appendix/tabA07_statistical_contrasts.tex",
        "views/tabA07_statistical_contrasts.csv",
        "scripts/build_tabA07_statistical_contrasts.py",
    ),
    (
        "TA08",
        "tables/appendix/tabA08_compute_failures_provenance.tex",
        "views/tabA08_compute_failures_provenance.parquet",
        "scripts/build_tabA08_compute_failures_provenance.py",
    ),
)


def result(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if "run_mode" not in frame or set(frame["run_mode"].dropna()) != {"full"}:
        raise RuntimeError("paper artifacts require full runs only: %s" % path)
    return frame


def save_view(frame: pd.DataFrame, filename: str) -> Path:
    suffix = Path(filename).suffix
    return write_table(
        frame,
        VIEW_DIR / filename
        if suffix in (".csv", ".parquet")
        else VIEW_DIR / (filename + ".parquet"),
    )


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_latex(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        frame.to_latex(index=False, escape=True, na_rep="N/A"), encoding="utf-8"
    )


def permutation_robustness_view() -> pd.DataFrame:
    protocol = read_json(CANONICAL_DIR / "protocol_lock.json")
    expected_models = {
        model["model_id"]: protocol["revisions"]["models"][model["model_id"]]
        for model in protocol["peers"] + protocol["targets"]
    }
    frames = []
    for model_id, revision in expected_models.items():
        path = (
            CANONICAL_DIR
            / "robustness_cache"
            / (model_id.replace("/", "--") + ".parquet")
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        if set(frame["revision"].astype(str)) != {revision}:
            raise RuntimeError("robustness cache revision mismatch: %s" % path)
        frames.append(frame)
    robust = pd.concat(frames, ignore_index=True)
    canonical = pd.read_parquet(CANONICAL_DIR / "matched_responses.parquet")
    coordinate_columns = ["coord_%d" % index for index in range(9)]
    canonical = canonical[["model_id", "task_id", "item_id"] + coordinate_columns]
    merged = robust.merge(
        canonical,
        on=["model_id", "task_id", "item_id"],
        suffixes=("_robust", "_canonical"),
        validate="many_to_one",
    )
    dimensions = {"mmlu_pro": 9, "hellaswag": 3, "rewardbench": 1}
    rows = []
    for row in merged.itertuples(index=False):
        dimension = dimensions[row.task_id]
        robust_coordinates = np.asarray(
            [getattr(row, "coord_%d_robust" % index) for index in range(dimension)]
        )
        canonical_coordinates = np.asarray(
            [getattr(row, "coord_%d_canonical" % index) for index in range(dimension)]
        )
        robust_probability = coordinates_to_probabilities(robust_coordinates)[0]
        canonical_probability = coordinates_to_probabilities(canonical_coordinates)[0]
        rows.append(
            {
                "model_id": row.model_id,
                "role": row.role,
                "task_id": row.task_id,
                "item_id": row.item_id,
                "view_id": row.view_id,
                "permutation_tv": float(
                    total_variation(
                        robust_probability[None, :], canonical_probability[None, :]
                    )[0]
                ),
                "status": "completed",
            }
        )
    return pd.DataFrame(rows)


def figure_02() -> None:
    clone = result("exp1_exact_peer_clone.csv")
    selector = result("exp2_convex_selector_worlds.csv")
    truth = result("exp3_random_truth_table_worlds.csv")
    planted = result("exp4_planted_bit_llm_geometry.csv")
    view = pd.concat(
        [
            clone.assign(panel="A", source="clone"),
            selector.assign(panel="C", source="selector"),
            truth.assign(panel="B", source="truth_table"),
            planted.assign(panel="D", source="planted_bits"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(view, "fig02_controlled_information_paths.parquet")
    selector_summary = selector.groupby("codec_bits", as_index=False).agg(
        distortion=("distortion", "mean"),
        world_decoding_error=("world_decoding_error", "first"),
        fano_lower_bound=("fano_lower_bound", "first"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes[0, 0].scatter(
        [0, 1, 2],
        [
            0,
            selector_summary.loc[
                selector_summary["codec_bits"] == 6, "distortion"
            ].iloc[0],
            truth[
                (truth["row_kind"] == "analytic")
                & (truth["stored_bits"] == truth["stored_bits"].max())
            ]["distortion"].iloc[0],
        ],
        color=["#666666", "#0072B2", "#D55E00"],
    )
    axes[0, 0].set_xticks([0, 1, 2], ["Peer clone", "64-way selector", "Truth table"])
    axes[0, 0].set_ylabel("Deployment distortion")
    axes[0, 0].set_ylim(0, 0.5)
    analytic = truth[truth["row_kind"] == "analytic"].sort_values("distortion")
    axes[0, 1].plot(
        analytic["distortion"], analytic["rate_distortion_lower_bound"], color="black"
    )
    axes[0, 1].scatter(analytic["distortion"], analytic["stored_bits"], color="#D55E00")
    axes[0, 1].set_xlabel("Hamming distortion")
    axes[0, 1].set_ylabel("Complete coded bits")
    axes[1, 0].plot(
        selector_summary["world_decoding_error"],
        selector_summary["fano_lower_bound"],
        color="#0072B2",
        marker="o",
    )
    axes[1, 0].set_xlabel("World decoding error")
    axes[1, 0].set_ylabel("Fano lower bound")
    summary = planted[
        (planted["row_kind"] == "summary") & (planted["status"] == "completed")
    ]
    sns.scatterplot(
        data=summary,
        x="complete_coded_bits",
        y="information_lower_bound_per_bit",
        hue="adapter",
        style="delta",
        ax=axes[1, 1],
    )
    axes[1, 1].set_xscale("log", base=2)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title("Incremental planted information conditioned on oracle Y0")
    save_figure(fig, FIGURE_DIR / "main/fig02_controlled_information_paths.pdf")


def figure_03() -> None:
    frame = result("exp5_llm_adapter_sensitivity.csv")
    save_view(frame, "fig03_adapter_sensitivity.parquet")
    order = ["mean_all", "convex", "linear", "rff", "krr", "mlp"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    for _, cell in frame.groupby("audit_cell"):
        values = cell.set_index("adapter").reindex(order)
        axes[0].plot(order, values["tv"], color="#777777", alpha=0.4, marker="o", ms=3)
    axes[0].plot(
        order,
        frame.groupby("adapter")["tv"].median().reindex(order),
        color="black",
        lw=2.5,
        marker="o",
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("IID test TV")
    axes[0].set_title("Unmatched-state diagnostic")
    convex = frame[frame["adapter"] == "convex"][["audit_cell", "tv"]].rename(
        columns={"tv": "convex_tv"}
    )
    delta = frame.merge(convex, on="audit_cell")
    delta = delta[delta["adapter"].isin(["linear", "rff", "krr", "mlp"])]
    delta["delta"] = delta["tv"] - delta["convex_tv"]
    sns.stripplot(data=delta, x="delta", y="audit_cell", hue="adapter", ax=axes[1])
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_title("Paired difference vs Convex")
    epsilons = (0.01, 0.02, 0.05, 0.10, 0.20)
    for adapter in ("linear", "rff", "krr", "mlp"):
        selected = delta[delta["adapter"] == adapter]
        flips = [
            np.mean((selected["convex_tv"] <= epsilon) != (selected["tv"] <= epsilon))
            for epsilon in epsilons
        ]
        axes[2].plot(epsilons, flips, marker="o", label=adapter, color=COLORS[adapter])
    axes[2].set_xlabel("Residual threshold")
    axes[2].set_ylabel("Flip fraction")
    axes[2].set_title("Residual-only verdict flips")
    axes[2].legend()
    save_figure(fig, FIGURE_DIR / "main/fig03_adapter_sensitivity.pdf")


def figure_04() -> None:
    inverse = result("exp6_krr_inverse_reconstruction.csv")
    disclosure = result("exp7_quantized_state_disclosure.csv")
    swap = result("exp8_target_state_swap.csv")
    view = pd.concat(
        [
            inverse.assign(panel="A"),
            disclosure.assign(panel="B_D"),
            swap.assign(panel="C"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(view, "fig04_state_disclosure_and_swap.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    sns.boxplot(
        data=inverse, x="codec", y="relative_l2_error", color="#D55E00", ax=axes[0, 0]
    )
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("KRR inverse recovery")
    sns.scatterplot(
        data=disclosure,
        x="bits_per_fit_row",
        y="fit_recovery_mae",
        hue="adapter",
        style="codec",
        ax=axes[0, 1],
    )
    axes[0, 1].set_xscale("log", base=2)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Declared-decoder recovery")
    donor_swap = swap[swap["condition"] == "other_target"]
    sns.scatterplot(
        data=donor_swap,
        x="delta_swap",
        y="donor_target_tv_change",
        hue="adapter",
        ax=axes[1, 0],
    )
    axes[1, 0].axhline(0, color="black", lw=1)
    axes[1, 0].axvline(0, color="black", lw=1)
    axes[1, 0].set_title("State-swap direction")
    axes[1, 0].set_xlabel("Recipient error change")
    axes[1, 0].set_ylabel("Donor-target TV change (negative = toward donor)")
    sns.scatterplot(
        data=disclosure,
        x="fit_recovery_mae",
        y="iid_test_tv",
        hue="adapter",
        size="complete_coded_bits",
        ax=axes[1, 1],
    )
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title("Disclosure and generalization")
    save_figure(fig, FIGURE_DIR / "main/fig04_state_disclosure_and_swap.pdf")


def figure_05() -> None:
    frame = result("exp9_error_state_query_frontier.csv")
    frame["pareto_efficient"] = False
    for _, values in frame[frame["status"] == "completed"].groupby(["audit_cell", "q"]):
        bits = values["complete_coded_bits"].to_numpy(dtype=float)
        errors = values["iid_test_tv"].to_numpy(dtype=float)
        efficient = []
        for index in range(len(values)):
            dominated = np.any(
                (bits <= bits[index])
                & (errors <= errors[index])
                & ((bits < bits[index]) | (errors < errors[index]))
            )
            efficient.append(not dominated)
        frame.loc[values.index, "pareto_efficient"] = efficient
    save_view(frame, "fig05_operational_frontier.parquet")
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 4.8), sharey=True, constrained_layout=True
    )
    for q, ax in zip((1, 2, 3), axes):
        part = frame[(frame["q"] == q) & (frame["status"] == "completed")].copy()
        for adapter, values in part.groupby("adapter"):
            color = COLORS.get(adapter, "#777777")
            for _, cell_values in values.groupby("audit_cell"):
                cell_values = cell_values.sort_values("complete_coded_bits")
                ax.plot(
                    cell_values["complete_coded_bits"],
                    cell_values["iid_test_tv"],
                    color=color,
                    alpha=0.16,
                    lw=0.65,
                )
            summary = (
                values.groupby("budget_cap", as_index=False)
                .agg(
                    bits=("complete_coded_bits", "median"),
                    median=("iid_test_tv", "median"),
                    lower=("iid_test_tv", lambda x: x.quantile(0.25)),
                    upper=("iid_test_tv", lambda x: x.quantile(0.75)),
                )
                .sort_values("bits")
            )
            bits = summary["bits"].to_numpy(dtype=float)
            median = summary["median"].to_numpy(dtype=float)
            lower = summary["lower"].to_numpy(dtype=float)
            upper = summary["upper"].to_numpy(dtype=float)
            ax.plot(bits, median, marker="o", color=color, lw=2.0, label=adapter)
            ax.fill_between(bits, lower, upper, color=color, alpha=0.12, linewidth=0)
            pareto = values[values["pareto_efficient"]]
            ax.scatter(
                pareto["complete_coded_bits"],
                pareto["iid_test_tv"],
                facecolors="none",
                edgecolors=color,
                s=22,
                linewidths=0.7,
            )
        ax.set_xscale("symlog", base=2, linthresh=2, linscale=0.75)
        ax.set_xticks(
            [0, 2, 2 ** 10, 2 ** 14, 2 ** 18], ["0", "2", "1K", "16K", "256K"]
        )
        ax.set_ylim(0, 1)
        ax.set_title("q=%d" % q)
        ax.set_xlabel("Complete retained-state bits")
    axes[0].set_ylabel("IID test TV")
    axes[-1].legend()
    save_figure(fig, FIGURE_DIR / "main/fig05_operational_frontier.pdf")


def appendix_figures() -> None:
    frontier = result("exp9_error_state_query_frontier.csv")
    generalization = result("exp11_fit_size_generalization.csv")
    controls = result("exp10_peer_source_controls.csv")
    robustness = permutation_robustness_view()
    swap = result("exp8_target_state_swap.csv")
    inverse = result("exp6_krr_inverse_reconstruction.csv")
    gauge = result("exp12_kernel_scale_gauge.csv")
    completed = frontier[frontier["status"] == "completed"]
    save_view(completed, "figA01_full_residual_ledger.parquet")
    pivot = (
        completed.groupby(["audit_cell", "adapter", "q"], as_index=False)["iid_test_tv"]
        .min()
        .pivot(index="audit_cell", columns=["adapter", "q"], values="iid_test_tv")
    )
    fig, ax = plt.subplots(figsize=(16, 7.5))
    sns.heatmap(
        pivot,
        vmin=0,
        vmax=1,
        cmap="viridis",
        annot=True,
        fmt=".3f",
        annot_kws={"size": 7},
        linewidths=0.4,
        linecolor="white",
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.set_title("Full residual ledger: min IID test TV by cell/adapter/q", fontsize=11)
    save_figure(fig, FIGURE_DIR / "appendix/figA01_full_residual_ledger.pdf")
    q3 = completed[(completed["q"] == 3) & (completed["complete_coded_bits"] > 0)]
    save_view(q3, "figA02_disaggregated_frontiers.parquet")
    fig, axes = plt.subplots(
        3, 3, figsize=(14, 12), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, (cell_id, values) in zip(axes.flat, q3.groupby("audit_cell")):
        for adapter, part in values.groupby("adapter"):
            ax.scatter(
                part["complete_coded_bits"],
                part["iid_test_tv"],
                s=20,
                label=adapter,
                color=COLORS.get(adapter),
            )
            ax.set_xscale("log", base=2)
        ax.set_title(cell_id, fontsize=8)
        ax.set_ylim(0, 1)
    save_figure(fig, FIGURE_DIR / "appendix/figA02_disaggregated_frontiers.pdf")
    save_view(generalization, "figA03_generalization.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    sns.lineplot(
        data=generalization,
        x="fit_size",
        y="tv",
        hue="adapter",
        style="split",
        errorbar=None,
        ax=axes[0],
    )
    axes[0].set_xscale("log", base=2)
    gaps = generalization.pivot_table(
        index=["audit_cell", "adapter", "fit_size"], columns="split", values="tv"
    ).reset_index()
    gaps["iid_fit_gap"] = gaps["iid_test"] - gaps["fit"]
    sns.stripplot(
        data=gaps, x="adapter", y="iid_fit_gap", hue="adapter", legend=False, ax=axes[1]
    )
    sns.scatterplot(data=gaps, x="iid_test", y="ood_test", hue="adapter", ax=axes[2])
    save_figure(fig, FIGURE_DIR / "appendix/figA03_generalization.pdf")
    control_view = pd.concat(
        [
            controls.assign(source="features"),
            swap.assign(source="state"),
            robustness.assign(source="prompt_permutation"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(control_view, "figA04_information_source_controls.parquet")
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), constrained_layout=True)
    sns.barplot(
        data=swap,
        x="condition",
        y="controlled_tv",
        hue="adapter",
        errorbar=None,
        ax=axes[0],
    )
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(
        data=controls[controls["q"] == 3],
        x="condition",
        y="iid_test_tv",
        hue="adapter",
        errorbar=None,
        ax=axes[1],
    )
    axes[1].tick_params(axis="x", rotation=20)
    sns.barplot(
        data=controls,
        x="condition",
        y="iid_test_tv",
        hue="q",
        errorbar=None,
        ax=axes[2],
    )
    axes[2].tick_params(axis="x", rotation=20)
    sns.boxplot(
        data=robustness,
        x="task_id",
        y="permutation_tv",
        hue="role",
        showfliers=False,
        ax=axes[3],
    )
    axes[3].tick_params(axis="x", rotation=20)
    save_figure(fig, FIGURE_DIR / "appendix/figA04_information_source_controls.pdf")
    scaling = pd.concat(
        [
            frontier.assign(source="frontier"),
            generalization.assign(source="generalization"),
            inverse.assign(source="conditioning"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(scaling, "figA05_scaling_and_conditioning.parquet")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)
    sns.lineplot(
        data=completed, x="q", y="iid_test_tv", hue="adapter", errorbar=None, ax=axes[0]
    )
    sns.lineplot(
        data=generalization[generalization["split"] == "iid_test"],
        x="fit_size",
        y="tv",
        hue="adapter",
        errorbar=None,
        ax=axes[1],
    )
    axes[1].set_xscale("log", base=2)
    sns.scatterplot(
        data=inverse,
        x="condition_number",
        y="relative_l2_error",
        hue="codec",
        ax=axes[2],
    )
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    sns.scatterplot(
        data=inverse, x="condition_number", y="probability_tv", hue="codec", ax=axes[3]
    )
    axes[3].set_xscale("log")
    save_figure(fig, FIGURE_DIR / "appendix/figA05_scaling_and_conditioning.pdf")
    save_view(gauge, "figA06_kernel_gauge.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    sns.lineplot(
        data=gauge,
        x="kernel_scale",
        y="max_prediction_difference",
        errorbar=None,
        ax=axes[0],
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("symlog", linthresh=1e-16)
    sns.lineplot(
        data=gauge,
        x="kernel_scale",
        y="inverse_lambda_prime",
        errorbar=None,
        ax=axes[1],
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    sns.lineplot(
        data=gauge, x="kernel_scale", y="complete_coded_bits", errorbar=None, ax=axes[2]
    )
    axes[2].set_xscale("log")
    save_figure(fig, FIGURE_DIR / "appendix/figA06_kernel_gauge.pdf")
    runtime_frames = [
        pd.read_parquet(path)
        for path in (CANONICAL_DIR / "preflight").glob("*.parquet")
    ]
    runtime = (
        pd.concat(runtime_frames, ignore_index=True)
        if runtime_frames
        else pd.DataFrame(
            columns=["model_id", "seconds_per_view", "peak_allocated_bytes", "status"]
        )
    )
    save_view(runtime, "figA07_runtime_and_failures.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    if not runtime.empty:
        sns.barplot(
            data=runtime, x="model_id", y="seconds_per_view", errorbar=None, ax=axes[0]
        )
        axes[0].tick_params(axis="x", rotation=30)
        sns.barplot(
            data=runtime,
            x="model_id",
            y="peak_allocated_bytes",
            errorbar=None,
            ax=axes[1],
        )
        axes[1].tick_params(axis="x", rotation=30)
        failure = (
            runtime.assign(failed=runtime["status"] != "completed")
            .groupby("model_id", as_index=False)["failed"]
            .mean()
        )
        sns.barplot(data=failure, x="model_id", y="failed", ax=axes[2])
        axes[2].tick_params(axis="x", rotation=30)
    save_figure(fig, FIGURE_DIR / "appendix/figA07_runtime_and_failures.pdf")


def _paired_contrast_row(
    contrast_id: str,
    hypothesis: str,
    label: str,
    left: np.ndarray,
    right: np.ndarray,
    clusters: np.ndarray,
    **keys: object,
) -> Dict[str, object]:
    estimate, lower, upper = paired_bootstrap_interval(left, right, clusters=clusters)
    cluster_delta = (
        pd.DataFrame(
            {
                "cluster": np.asarray(clusters).astype(str),
                "delta": np.asarray(left, dtype=float) - np.asarray(right, dtype=float),
            }
        )
        .groupby("cluster", as_index=False)["delta"]
        .mean()["delta"]
    )
    return {
        "contrast_id": contrast_id,
        "hypothesis": hypothesis,
        "contrast": label,
        **keys,
        "estimate": estimate,
        "ci_lower": lower,
        "ci_upper": upper,
        "paired_items": len(left),
        "paired_clusters": len(cluster_delta),
        "better": int((cluster_delta < -1e-6).sum()),
        "tied": int((cluster_delta.abs() <= 1e-6).sum()),
        "worse": int((cluster_delta > 1e-6).sum()),
        "sampling_unit": "item_cluster",
    }


def statistical_contrasts() -> pd.DataFrame:
    loss_dir = TABLES_DIR / "item_losses"
    required = {
        "native": loss_dir / "exp5_native_item_losses.parquet",
        "swap": loss_dir / "exp8_swap_item_losses.parquet",
        "frontier": loss_dir / "exp9_frontier_item_losses.parquet",
        "controls": loss_dir / "exp10_control_item_losses.parquet",
    }
    for path in required.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = []
    native = pd.read_parquet(required["native"])
    for cell_id, values in native[native["adapter"].isin(("convex", "krr"))].groupby(
        "audit_cell"
    ):
        pivot = values.pivot(
            index=["item_id", "item_cluster"], columns="adapter", values="tv_loss"
        ).dropna()
        rows.append(
            _paired_contrast_row(
                "C1",
                "H1",
                "KRR - Convex (native)",
                pivot["krr"].to_numpy(),
                pivot["convex"].to_numpy(),
                pivot.index.get_level_values("item_cluster").to_numpy(),
                audit_cell=cell_id,
                q=3,
                budget_cap="native",
            )
        )

    frontier = pd.read_parquet(required["frontier"])
    selected = frontier[
        frontier["adapter"].isin(("convex", "krr"))
        & frontier["budget_cap"].isin(MATCHED_BUDGETS)
    ]
    for (cell_id, q, budget), values in selected.groupby(
        ["audit_cell", "q", "budget_cap"]
    ):
        if set(values["adapter"]) != {"convex", "krr"}:
            continue
        pivot = values.pivot(
            index=["item_id", "item_cluster"], columns="adapter", values="tv_loss"
        ).dropna()
        rows.append(
            _paired_contrast_row(
                "C2",
                "H5",
                "budget-matched KRR - Convex",
                pivot["krr"].to_numpy(),
                pivot["convex"].to_numpy(),
                pivot.index.get_level_values("item_cluster").to_numpy(),
                audit_cell=cell_id,
                q=int(q),
                budget_cap=int(budget),
            )
        )

    swap = pd.read_parquet(required["swap"])
    for (adapter, condition), values in swap.groupby(["adapter", "condition"]):
        clusters = (
            values["task_id"].astype(str)
            + "|"
            + values["recipient"].astype(str)
            + "|"
            + values["donor"].astype(str)
            + "|"
            + values["item_cluster"].astype(str)
        ).to_numpy()
        rows.append(
            _paired_contrast_row(
                "C3",
                "H3",
                "controlled state - correct state",
                values["controlled_tv_loss"].to_numpy(),
                values["correct_tv_loss"].to_numpy(),
                clusters,
                audit_cell="pooled_fixed_cells",
                adapter=adapter,
                condition=condition,
                q=3,
            )
        )
        if condition == "other_target":
            rows.append(
                _paired_contrast_row(
                    "C3b",
                    "H3",
                    "donor-state prediction - correct-state prediction to donor target",
                    values["donor_target_controlled_tv_loss"].to_numpy(),
                    values["donor_target_correct_tv_loss"].to_numpy(),
                    clusters,
                    audit_cell="pooled_fixed_cells",
                    adapter=adapter,
                    condition="donor_target_tv_change",
                    q=3,
                )
            )

    controls = pd.read_parquet(required["controls"])
    q3 = controls[controls["q"] == 3]
    for (cell_id, adapter), values in q3.groupby(["audit_cell", "adapter"]):
        pivot = values.pivot(
            index=["item_id", "item_cluster"], columns="condition", values="tv_loss"
        ).dropna()
        for condition in ("row_shuffled", "channel_permuted"):
            rows.append(
                _paired_contrast_row(
                    "C4",
                    "H7",
                    "%s peers - actual peers" % condition,
                    pivot[condition].to_numpy(),
                    pivot["actual"].to_numpy(),
                    pivot.index.get_level_values("item_cluster").to_numpy(),
                    audit_cell=cell_id,
                    adapter=adapter,
                    condition=condition,
                    q=3,
                )
            )

    planted = result("exp4_planted_bit_llm_geometry.csv")
    primary = planted[
        (planted["row_kind"] == "summary")
        & (planted["inference_tier"] == "simultaneous_primary")
    ]
    for row in primary.itertuples(index=False):
        rows.append(
            {
                "contrast_id": "C5",
                "hypothesis": "H9",
                "contrast": "planted-bit information lower bound",
                "audit_cell": row.audit_cell,
                "adapter": row.adapter,
                "q": 3,
                "budget_cap": int(row.budget_cap),
                "condition": "delta=%s" % row.delta,
                "estimate": row.information_lower_bound_per_bit,
                "ci_lower": row.information_lower_bound_per_bit,
                "ci_upper": 1.0,
                "paired_items": np.nan,
                "paired_clusters": PRIMARY_WORLD_COUNT,
                "better": np.nan,
                "tied": np.nan,
                "worse": np.nan,
                "sampling_unit": "precommitted_world",
            }
        )
    return pd.DataFrame(rows)


def tables() -> None:
    protocol = read_json(CANONICAL_DIR / "protocol_lock.json")
    freeze = read_json(CANONICAL_DIR / "state_freeze.json")
    split = pd.read_parquet(CANONICAL_DIR / "split_manifest.parquet")
    frontier = result("exp9_error_state_query_frontier.csv")
    contract_rows = []
    for target in protocol["targets"]:
        for task in protocol["tasks"]:
            counts = (
                split[split["task_id"] == task["task_id"]]
                .groupby("split")
                .size()
                .to_dict()
            )
            contract_rows.append(
                {
                    "target": target["model_id"],
                    "model_revision": protocol["revisions"]["models"][
                        target["model_id"]
                    ],
                    "task": task["task_id"],
                    "dataset_revision": protocol["revisions"]["datasets"][
                        task["dataset_id"]
                    ],
                    "fit": counts.get("fit", 0),
                    "validation": counts.get("validation", 0),
                    "iid_test": counts.get("iid_test", 0),
                    "ood_test": counts.get("ood_test", 0),
                    "prompt_manifest_sha256": sha256_file(
                        CANONICAL_DIR / "prompt_manifest.parquet"
                    ),
                    "protocol_contract_hash": protocol["contract_hash"],
                    "source_tree_hash": freeze["source_tree_hash"],
                    "requirements_sha256": freeze["requirements_sha256"],
                    "transformers_commit": protocol["transformers_commit"],
                    "python": "3.11.9",
                    "loss": "TV",
                    "q_grid": "1,2,3",
                    "validation_rule": "lowest validation TV under complete-bit cap",
                }
            )
    tab02 = pd.DataFrame(contract_rows)
    save_view(tab02, "tab02_audit_contracts.csv")
    save_latex(tab02, LATEX_DIR / "main/tab02_audit_contracts.tex")
    selected_frontier = frontier[
        (frontier["q"] == 3) & (frontier["budget_cap"].isin(MATCHED_BUDGETS))
    ]
    core = selected_frontier.groupby(
        ["adapter", "q", "budget_cap", "status"], as_index=False
    ).agg(
        completed_cells=("audit_cell", "nunique"),
        median_test_tv=("iid_test_tv", "median"),
        median_bits=("complete_coded_bits", "median"),
    )
    convex = selected_frontier[selected_frontier["adapter"] == "convex"][
        ["audit_cell", "budget_cap", "iid_test_tv"]
    ].rename(columns={"iid_test_tv": "convex_tv"})
    paired = selected_frontier.merge(
        convex, on=["audit_cell", "budget_cap"], how="left"
    )
    paired["delta_vs_convex"] = paired["iid_test_tv"] - paired["convex_tv"]
    paired["better"] = paired["delta_vs_convex"] < -1e-6
    paired["tied"] = paired["delta_vs_convex"].abs() <= 1e-6
    paired["worse"] = paired["delta_vs_convex"] > 1e-6
    paired["verdict_flip_005"] = (paired["iid_test_tv"] <= 0.05) != (
        paired["convex_tv"] <= 0.05
    )
    comparison = paired.groupby(["adapter", "q", "budget_cap"], as_index=False).agg(
        paired_delta_vs_convex=("delta_vs_convex", "median"),
        better=("better", "sum"),
        tied=("tied", "sum"),
        worse=("worse", "sum"),
        verdict_flips_at_005=("verdict_flip_005", "sum"),
    )
    core = core.merge(comparison, on=["adapter", "q", "budget_cap"], how="left")
    save_view(core, "tab03_core_results.csv")
    save_latex(core, LATEX_DIR / "main/tab03_core_results.tex")
    inventory_rows = []
    for path in (CANONICAL_DIR / "preflight").glob("*_inventory.json"):
        inventory_rows.append(read_json(path))
    inventory = pd.DataFrame(inventory_rows)
    save_view(inventory, "tabA01_model_inventory.csv")
    save_latex(inventory, LATEX_DIR / "appendix/tabA01_model_inventory.tex")
    split_summary = (
        split.groupby(["task_id", "split", "domain"], as_index=False)
        .size()
        .rename(columns={"size": "items"})
    )
    save_view(split_summary, "tabA02_data_splits.csv")
    save_latex(split_summary, LATEX_DIR / "appendix/tabA02_data_splits.tex")
    adapter_contract = pd.DataFrame(
        [
            {
                "adapter": adapter,
                "objects_in_C": "peer table, public transforms and seeds",
                "objects_in_state": "weights, selected metadata and scales",
                "lambda_grid": len(LAMBDA_GRID),
                "q": "1,2,3",
                "decoder": "canonical bitstream decoder",
            }
            for adapter in ADAPTERS
        ]
    )
    save_view(adapter_contract, "tabA03_adapter_state_contracts.csv")
    save_latex(
        adapter_contract, LATEX_DIR / "appendix/tabA03_adapter_state_contracts.tex"
    )
    full_results = pd.concat(
        [
            result("exp5_llm_adapter_sensitivity.csv"),
            frontier,
            result("exp11_fit_size_generalization.csv"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(full_results, "tabA04_full_results.parquet")
    save_latex(full_results, LATEX_DIR / "appendix/tabA04_full_results.tex")
    reconstruction = pd.concat(
        [
            result("exp6_krr_inverse_reconstruction.csv"),
            result("exp7_quantized_state_disclosure.csv"),
            frontier,
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(reconstruction, "tabA05_reconstruction_frontier.parquet")
    save_latex(
        reconstruction, LATEX_DIR / "appendix/tabA05_reconstruction_frontier.tex"
    )
    controls = pd.concat(
        [
            result("exp1_exact_peer_clone.csv"),
            result("exp2_convex_selector_worlds.csv"),
            result("exp3_random_truth_table_worlds.csv"),
            result("exp4_planted_bit_llm_geometry.csv"),
            result("exp8_target_state_swap.csv"),
            result("exp10_peer_source_controls.csv"),
        ],
        ignore_index=True,
        sort=False,
    )
    save_view(controls, "tabA06_control_results.parquet")
    save_latex(controls, LATEX_DIR / "appendix/tabA06_control_results.tex")
    contrasts = statistical_contrasts()
    save_view(contrasts, "tabA07_statistical_contrasts.csv")
    save_latex(contrasts, LATEX_DIR / "appendix/tabA07_statistical_contrasts.tex")
    runtime_frames = [
        pd.read_parquet(path)
        for path in (CANONICAL_DIR / "preflight").glob("*.parquet")
    ]
    runtime = (
        pd.concat(runtime_frames, ignore_index=True)
        if runtime_frames
        else pd.DataFrame(columns=["model_id", "status"])
    )
    save_view(runtime, "tabA08_compute_failures_provenance.parquet")
    save_latex(runtime, LATEX_DIR / "appendix/tabA08_compute_failures_provenance.tex")


def manifest() -> None:
    rows = []
    expected_keys = CANONICAL_DIR / "expected_run_keys.parquet"
    source = PROJECT_ROOT / "scripts/build_artifacts.py"
    for artifact_id, output_name, view_name, _ in ARTIFACTS:
        output = PROJECT_ROOT / output_name
        view = PROJECT_ROOT / view_name
        for path in (output, view, expected_keys):
            if not path.is_file():
                raise FileNotFoundError(path)
        rows.append(
            {
                "artifact_id": artifact_id,
                "status": "rendered",
                "canonical_view": view_name,
                "canonical_view_sha256": sha256_file(view),
                "source_query": "scripts/build_artifacts.py",
                "source_query_sha256": sha256_file(source),
                "render_script": "scripts/build_artifacts.py",
                "render_script_sha256": sha256_file(source),
                "expected_keys_view": str(expected_keys.relative_to(PROJECT_ROOT)),
                "expected_keys_view_sha256": sha256_file(expected_keys),
                "output_file": output_name,
                "output_sha256": sha256_file(output),
            }
        )
    write_json(
        PROJECT_ROOT / "artifact_manifest.json", {"artifacts": rows, "count": len(rows)}
    )


def main() -> None:
    sns.set_theme(style="whitegrid", palette="colorblind")
    figure_02()
    figure_03()
    figure_04()
    figure_05()
    appendix_figures()
    tables()
    manifest()
    print("rendered 21 artifacts")


if __name__ == "__main__":
    main()
