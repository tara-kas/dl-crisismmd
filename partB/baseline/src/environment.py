"""Aggregate nonoverlapping experiment blocks and calculate operational-emissions scenarios."""

import csv
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from energy import Run, dump, load
from prepare import RESULTS
from model import MODELS

TABLE = RESULTS / "tables"
FIG = RESULTS / "figures"
NAMES = {"text": "Text only", "image": "Image only", "fusion": "Fusion", "weighted": "Weighted fusion"}


def completed():
    rows = [load(p) for p in sorted((RESULTS / "ledger").glob("*.json"))]
    unfinished = [r["run_id"] for r in rows if r["status"] in ("running", "registered")]
    if unfinished:
        raise ValueError(
            f"Open ledger entries must finish or be reconstructed from their sample CSVs: {unfinished}"
        )
    return rows


def model_table(rows):
    r = pd.read_csv(TABLE / "model_summary.csv").set_index("model")
    result = []
    for m in MODELS:
        trials = [
            d
            for d in rows
            if d["stage"] == "final_training"
            and d["model"] == m
            and d["status"] in ("completed", "early-stopped")
        ]
        kwh = np.mean([p["energy_kwh"] for p in trials])
        carbon = np.mean([p["emissions_kg"] for p in trials])
        f1 = r.loc[m, "macro_f1_mean"]
        result.append(
            dict(
                model=m,
                seeds=len(trials),
                test_macro_f1=f1,
                mean_train_kwh=kwh,
                mean_train_kgco2e=carbon,
                f1_per_kwh=f1 / kwh,
                f1_per_kgco2e=f1 / carbon,
                total_training_kwh=sum(p["energy_kwh"] for p in trials),
            )
        )
    return pd.DataFrame(result).set_index("model")


def draw_figure(table):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    y = np.arange(4)
    names = [NAMES[m] for m in MODELS]
    for ax, key, mult, xlabel, color in [
        (axs[0], "mean_train_kwh", 1000, "Mean Wh per training run", "#217678"),
        (axs[1], "test_macro_f1", 1, "Mean test macro-F1", "#47669a"),
    ]:
        vals = table.loc[list(MODELS), key].to_numpy() * mult
        ax.barh(y, vals, color=color, height=0.55)
        ax.set_yticks(y, names if ax is axs[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, max(vals) * 1.30)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.025, i, f"{v:.3f}", va="center")
    fig.suptitle("Training energy and classification performance", weight="bold")
    fig.savefig(FIG / "energy_performance.png", dpi=165)
    plt.close(fig)


def first_fixed_energy(row):
    total = 0.0
    last = 0.0
    with (RESULTS / "ledger" / (row["run_id"] + ".csv")).open() as f:
        for sample in csv.DictReader(f):
            if sample["phase"] != "fixed":
                break
            t = float(sample["elapsed_s"])
            if sample["estimated_ac_w"]:
                total += (t - last) * float(sample["estimated_ac_w"]) / 3600000.0
            last = t
    return min(total, row["fixed_kwh"])


def scale_terms(row):
    # A fixed-size smoke test is identical in all scenarios. Model setup also encodes rows.
    if row["planned_type"] == "debug":
        return 0.0, 0.0
    measured_variable = row["variable_kwh"]
    mixed = first_fixed_energy(row) if row["stage"] in ("final_training", "evaluation") else 0.0
    return measured_variable, mixed


def main():
    rows = completed()
    if any(r.get("energy_kwh") is None for r in rows):
        raise ValueError(
            "Use a documented power profile for environmental accounting; unprofiled replications support metrics only"
        )
    m = model_table(rows)
    with Run(RESULTS, "artefacts", "final", "energy-analysis-figure", model="all", cache_used=True):
        draw_figure(m)
    rows = completed()
    intensity = rows[0]["carbon_intensity_g_per_kwh"]
    if any(r["carbon_intensity_g_per_kwh"] != intensity for r in rows):
        raise ValueError("Aggregate different grid factors per device")
    total = sum(r["energy_kwh"] for r in rows)
    lo = sum(r["energy_low_kwh"] for r in rows)
    hi = sum(r["energy_high_kwh"] for r in rows)
    emissions = sum(r["emissions_kg"] for r in rows)
    cols = [
        "run_id",
        "part",
        "task",
        "registered_utc",
        "start_utc",
        "end_utc",
        "stage",
        "planned_type",
        "run_type",
        "purpose",
        "status",
        "model",
        "seed",
        "device",
        "cpu",
        "gpu",
        "gpu_count_monitored",
        "ram_gib",
        "examples",
        "fraction",
        "batch_size",
        "epochs",
        "selected_epoch",
        "trainable_parameters",
        "runtime_s",
        "energy_method",
        "gpu_board_kwh",
        "energy_kwh",
        "energy_low_kwh",
        "energy_high_kwh",
        "carbon_intensity_g_per_kwh",
        "carbon_source",
        "emissions_kg",
        "validation_macro_f1",
        "test_macro_f1",
        "cache_used",
        "rerun_reason",
        "error",
    ]
    log = pd.DataFrame(rows).reindex(columns=cols)
    log.to_csv(TABLE / "experiment_log.csv", index=False)
    m.to_csv(TABLE / "model_energy.csv")
    stages = log.groupby("stage", sort=False).agg(
        runs=("run_id", "size"),
        seconds=("runtime_s", "sum"),
        kwh=("energy_kwh", "sum"),
        kgco2e=("emissions_kg", "sum"),
        kwh_low=("energy_low_kwh", "sum"),
        kwh_high=("energy_high_kwh", "sum"),
    )
    stages["share"] = stages.kwh / total
    stages.to_csv(TABLE / "energy_by_stage.csv")
    by_model = log.groupby(["stage", "model"], dropna=False).agg(
        runs=("run_id", "size"),
        seconds=("runtime_s", "sum"),
        kwh=("energy_kwh", "sum"),
        kgco2e=("emissions_kg", "sum"),
    )
    by_model.to_csv(TABLE / "energy_by_stage_and_model.csv")
    terms = [scale_terms(r) for r in rows]
    variable = sum(v for v, mix in terms)
    mixed = sum(mix for v, mix in terms)
    central_variable = variable + mixed * 0.5
    scenarios = []
    for scale in [1, 10, 100]:
        central = total + (scale - 1) * central_variable
        elo = ehi = 0.0
        for row, (v, mix) in zip(rows, terms):
            if row["energy_kwh"] <= 0:
                continue
            elo += row["energy_low_kwh"] * (1 + (scale - 1) * v / row["energy_kwh"])
            ehi += row["energy_high_kwh"] * (1 + (scale - 1) * (v + mix) / row["energy_kwh"])
        scenarios.append(
            dict(
                scale=scale,
                formal_training_runs=12,
                training_pairs=6126 * scale,
                all_pairs=8079 * scale,
                kwh=central,
                kwh_low=elo,
                kwh_high=ehi,
                kgco2e=central * intensity / 1000,
                kgco2e_low=elo * intensity / 1000,
                kgco2e_high=ehi * intensity / 1000,
            )
        )
    pd.DataFrame(scenarios).to_csv(TABLE / "scaling.csv", index=False)
    counts = Counter(r["run_type"] for r in rows)
    train = [r for r in rows if r["stage"] == "final_training"]
    train_debug = [r for r in rows if r["planned_type"] == "debug" or r["stage"] == "final_training"]
    failed_kwh = sum(r["energy_kwh"] for r in rows if r["run_type"] == "failed")
    training_kwh = sum(r["energy_kwh"] for r in train_debug)
    wasted = failed_kwh / training_kwh
    a, b = m.loc["fusion"], m.loc["weighted"]
    marginal = (b.mean_train_kgco2e - a.mean_train_kgco2e) / (b.test_macro_f1 - a.test_macro_f1)
    t_sec = sum(r["runtime_s"] for r in rows)
    epochs = sum(r.get("epochs", 0) for r in train)
    summary = dict(
        runs=len(rows),
        run_counts=dict(counts),
        runtime_s=t_sec,
        total_kwh=total,
        total_kgco2e=emissions,
        lower_kwh=lo,
        upper_kwh=hi,
        lower_kgco2e=lo * intensity / 1000,
        upper_kgco2e=hi * intensity / 1000,
        carbon_g_per_kwh=intensity,
        gpu_board_kwh=sum(r["gpu_board_kwh"] or 0 for r in rows),
        variable_kwh=central_variable,
        fixed_kwh=total - central_variable,
        mixed_setup_kwh=mixed,
        wasted_compute_ratio=wasted,
        all_failed_kwh=failed_kwh,
        training_denominator_kwh=training_kwh,
        failed_training_runs=sum(r["run_type"] == "failed" for r in train_debug),
        actual_final_epochs=epochs,
        maximum_final_epochs=240,
        marginal_kg_per_f1=marginal,
        scenarios=scenarios,
    )
    dump(RESULTS / "environment_summary.json", summary)
    stages_friendly = {
        "development": "Development and feature cache",
        "final_training": "Final training",
        "evaluation": "Final test evaluation",
        "artefacts": "Verification and artefacts",
    }
    stage_text = [
        "| Stage | Runs | Runtime (s) | Energy (Wh) | Emissions (g CO₂e) | Share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, v in stages.iterrows():
        stage_text.append(
            f"| {stages_friendly.get(n, n)} | {int(v.runs)} | {v.seconds:.2f} | {1000 * v.kwh:.4f} | {1000 * v.kgco2e:.4f} | {v.share:.1%} |"
        )
    stage_text.append(
        f"| **Total** | **{len(rows)}** | **{t_sec:.2f}** | **{1000 * total:.4f}** | **{1000 * emissions:.4f}** | **100%** |"
    )
    scenario_text = [
        "| Data size | Formal runs | Energy (kWh) | Operational kg CO₂e | Energy sensitivity (kWh) |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in scenarios:
        scenario_text.append(
            f"| {v['scale']}× | 12 | {v['kwh']:.5f} | {v['kgco2e']:.6f} | {v['kwh_low']:.5f}–{v['kwh_high']:.5f} |"
        )
    largest = stages.kwh.idxmax()
    precision_failure = any(
        r["purpose"] == "clean-directory-cli-check" and r["run_type"] == "failed" for r in rows
    )
    reflection = (
        "The first release check expected CPU raw-image and GPU-cached probabilities to agree at the same tight tolerance. A two-batch diagnostic isolated GPU TF32 feature extraction as the source. The corrected check validates each path against its corresponding precision reference. The same cached checkpoint reproduced all 955 GPU labels on CPU. [Precision diagnostic](encoder_precision.json) · [Release check](cli_verification.json)"
        if precision_failure
        else "All exploratory activity is included in the run ledger."
    )
    doc = f"""# Environmental Impact of Model Development

## Boundary and method

This is the Part B contribution to the group footprint. It covers data checks, one group-generated ResNet18 feature cache, small development runs, training, evaluation, verification and computational artefact production. Source-data transfer and integrity checking during acquisition, the machine's manufacture, monitor power, editing prose and idle time between commands are excluded. The subsequent independent hash check is included. The timed blocks start after interpreter imports and end before lightweight file transfer and final packaging.

The UK workstation contained one GeForce RTX 5080, a Ryzen 9 9950X and 32 GB of installed memory. The version 1.0 tracker integrated GPU board-power readings at nominal 0.25-second intervals, including phase boundaries. Short blocks may have only boundary readings. CPU package energy counters were unavailable to this user. We estimated CPU power as 20 W plus 150 W times sampled host CPU utilisation, allowed 6 W for RAM and 18 W for other components, and assumed 90% power-supply efficiency and PUE 1.0. These assumptions estimate AC electricity at the workstation. All low and high coefficients are recorded in the [power profile](../energy_uk_5080.json). The reported range shows how the energy estimate changes across those coefficients. The location-based UK 2026 reporting factor is **{intensity:.2f} g CO₂e/kWh**, an annual factor based on the 2025 grid. [UK government methodology, Table 5](https://assets.publishing.service.gov.uk/media/6a2940543b15d05a7ce3202e/2026-GHG-conversion-factors-methodology-report.pdf#page=35) · [AMD CPU specification](https://www.amd.com/en/partner/articles/ryzen-9000-series-processors.html)

## Computational activity

The ledger contains **{counts["debug"]} debug, {counts["exploratory"]} exploratory, {counts["final"]} final and {counts["failed"]} failed** logical runs. Final entries distinguish 12 formal trainings, final evaluation and artefact production. Formal training completed **{epochs} epochs** across the four configurations. Each of the three random seeds had its own checkpoint and evaluation. Reported elapsed time sums registered nonoverlapping blocks, excluding gaps between processes.

## Energy and emissions results

Part B used an estimated **{total:.6f} kWh** (sensitivity **{lo:.6f}–{hi:.6f} kWh**) and produced **{emissions:.6f} kg CO₂e** (**{lo * intensity / 1000:.6f}–{hi * intensity / 1000:.6f} kg CO₂e**). GPU board readings account for {summary["gpu_board_kwh"] * 1000:.4f} Wh. The remainder reflects estimated CPU, memory, other components and conversion losses. **{stages_friendly[largest]}** was the largest stage ({stages.loc[largest, "share"]:.1%}). The [run ledger](tables/experiment_log.csv) and [stage/model table](tables/energy_by_stage_and_model.csv) preserve the disaggregation.

{chr(10).join(stage_text)}

## Relationship with model performance

Mean ordinary fusion used **{a.mean_train_kwh * 1000:.4f} Wh** per training run for test macro-F1 **{a.test_macro_f1:.4f}**. Weighted fusion used **{b.mean_train_kwh * 1000:.4f} Wh** for **{b.test_macro_f1:.4f}**. This corresponds to a marginal change of **{marginal * 10:.5f} g CO₂e per additional 0.01 macro-F1**. The [model table](tables/model_energy.csv) contains F1/kWh, F1/kg CO₂e and absolute training totals. Its denominator is the mean cost of one training run. Shared extraction and evaluation appear separately in the stage table. For these very short operations, power sampling and system-power assumptions matter when interpreting small differences.

![Mean training electricity per run and mean test macro-F1 across three seeds](figures/energy_performance.png)

## Scaling analysis

We held hardware, batch size, three seeds, four configurations and their observed epoch counts constant. Image extraction, per-example training, prediction generation and row-wise verification grow with dataset size. Fixed-size debugging, loading weights, checkpoint setup and simple plotting stay fixed. The initial training and evaluation blocks include both setup and data encoding, so we assigned half their measured energy to data-dependent work and varied that share from zero to one in the sensitivity range. At 1× this allocates **{(total - central_variable) * 1000:.4f} Wh fixed** and **{central_variable * 1000:.4f} Wh data-dependent**. The 10× and 100× rows are extrapolations. Adding seeds, configurations or epochs would increase those parts again.

{chr(10).join(scenario_text)}

## Mitigation and reflection

Using one cache for the 8,079 images enabled reuse across the image and fusion configurations. Four 256-example checks exercised checkpoint reloads and predictions. Early stopping used {epochs} of a possible 240 formal training epochs. The coursework wasted-compute ratio was **{wasted:.1%}**. Its numerator is electricity for all failed runs plus zero unreported exploratory training. The denominator is all logged training including debug. The ledger records {summary["failed_training_runs"]} formal training failures. {reflection}
"""
    (RESULTS / "ENVIRONMENT.md").write_text(doc, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
