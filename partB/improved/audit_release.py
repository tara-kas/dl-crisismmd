"""Recompute metrics from the exported predictions and account for the entire extra study."""

import argparse
import csv
import hashlib
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from study import atomic_csv


def inspect(path, reference, labels):
    matrix = [[0] * len(labels) for _ in labels]
    with path.open(encoding="utf-8") as stream:
        for r, official in zip(csv.DictReader(stream), reference, strict=True):
            if (r["tweet_id"], r["image_id"], r["true"]) != (official["tweet_id"], official["image_id"], official["label"]):
                raise ValueError(f"Row pairing mismatch at {path}")
            prob = [float(r["p_" + l]) for l in labels]
            if min(prob) < 0 or not all(math.isfinite(v) for v in prob) or abs(sum(prob)-1) > 1e-5:
                raise ValueError(f"Invalid probabilities at {path}")
            j = max(range(len(labels)), key=prob.__getitem__)
            assert labels[j] == r["predicted"]
            matrix[labels.index(r["true"])][j] += 1
    supports = [sum(row) for row in matrix]
    scores = [2 * matrix[i][i] / (supports[i] + sum(row[i] for row in matrix)) for i in range(len(labels))]
    return matrix, sum(scores)/len(scores), sum(n*f for n,f in zip(supports,scores))/sum(supports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    base, root = args.base.resolve(), args.root.resolve()
    os.chdir(base)
    sys.path.insert(0, str(base / "src"))
    from energy import Run, dump, load
    from prepare import MANIFEST, LABELS
    final = root / "final_test"
    groups = {"B1":"text", "B2":"image", "B3":"fusion", "B4":"weighted"}
    with Run(root / "audit", "artefacts", "verification", "release-predictions-and-lock", device="cpu",
             model="all four", examples=998+955, cache_used=True):
        data = load(MANIFEST)
        lock = load(final / "locked_checkpoints.json")
        with (root/"suite"/"by_seed.csv").open() as f:
            val = {(r["rule"], int(r["seed"])):r for r in csv.DictReader(f)}
        for group, name in groups.items():
            for seed in range(3):
                tag = f"{group}-s{seed}"
                assert hashlib.sha256((root/"suite"/"models"/(tag+".pt")).read_bytes()).hexdigest() == lock["checkpoints"][tag]
                _, mf, wf = inspect(root / "suite" / "predictions" / (tag+".csv"), data["dev"], LABELS)
                assert abs(mf-float(val[group,seed]["macro_f1"]))<1e-12 and abs(wf-float(val[group,seed]["weighted_f1"]))<1e-12
                d = final / "runs" / f"{name}-s{seed}"
                m, mf, wf = inspect(d / "test_predictions.csv", data["test"], LABELS)
                report = load(d / "test.json")
                assert m == report["confusion_counts"] and abs(report["macro_f1"]-mf)<1e-12 and abs(report["weighted_f1"]-wf)<1e-12
        selection = load(final / "selection.json")
        assert selection["checkpoint_sha256"] == lock["checkpoints"]["B4-s2"]
        freeze = datetime.fromisoformat(lock["locked_utc"])
        for p in root.glob("*/ledger/*.json"):
            r = load(p)
            if r["purpose"].startswith("weights-"):
                assert datetime.fromisoformat(r["end_utc"]) < freeze
            if r["purpose"].startswith("evaluate-"):
                assert datetime.fromisoformat(r["start_utc"]) >= freeze
        summary = dict(models=12, validation_predictions_checked=12*998,
                       test_predictions_checked=12*955, classes=LABELS, test_pair_count=955,
                       means_verified_from_predictions=True, all_training_preceded_test_lock=True,
                       checkpoint_sha256=selection["checkpoint_sha256"], selected_model="suite/models/B4-s2.pt")
    ledgers = [(p,load(p)) for p in sorted(root.glob('*/ledger/*.json'))]
    assert len({r["run_id"] for p,r in ledgers}) == len(ledgers)
    rows = []
    by_stage = defaultdict(list)
    for p,r in ledgers:
        assert r["status"] in ("completed","early-stopped")
        assert r["energy_kwh"] is not None and r["energy_kwh"] > 0 and not r["telemetry_error"]
        assert r["gpu_count_monitored"] == 1 and p.with_suffix(".csv").is_file()
        stage = p.parents[1].name
        rows.append(dict(study_stage=stage, **{k:r.get(k) for k in (
             "run_id","purpose","run_type","model","seed","examples","epochs","status","runtime_s",
             "validation_macro_f1","test_macro_f1","energy_kwh","gpu_board_kwh","energy_low_kwh",
             "energy_high_kwh","emissions_kg","start_utc","end_utc")}))
        by_stage[stage].append(r)
    atomic_csv(root/"experiment_log.csv", sorted(rows,key=lambda r:r["start_utc"]))
    old=load(base/"results"/"environment_summary.json")
    total=sum(r["energy_kwh"] for p,r in ledgers)
    emissions=sum(r["emissions_kg"] for p,r in ledgers)
    fits=sum(r["purpose"].startswith("weights-") for p,r in ledgers)
    dump(root/"energy_summary.json",dict(extra_metered_blocks=len(rows), extra_fits=fits,
          original_kwh=old["total_kwh"], incremental_kwh=total, combined_kwh=old["total_kwh"]+total,
          incremental_low_kwh=sum(r["energy_low_kwh"] for p,r in ledgers),
          incremental_high_kwh=sum(r["energy_high_kwh"] for p,r in ledgers),
          measured_gpu_board_kwh=sum(r["gpu_board_kwh"] for p,r in ledgers),
          incremental_emissions_kg=emissions, combined_emissions_kg=old["total_kgco2e"]+emissions,
          carbon_g_per_kwh=old["carbon_g_per_kwh"],
          by_stage={s:{"blocks":len(v),"kwh":sum(r["energy_kwh"] for r in v)} for s,v in by_stage.items()},
          method="Same UK workstation and power profile as original Part B. GPU board power sampled; system AC and emissions estimated. Includes controls, unsuccessful candidates and final evaluation."))
    dump(root/"verification.json",summary)
    print("Audited",summary["validation_predictions_checked"],"validation rows and",summary["test_predictions_checked"],
          "test rows;",fits,"training runs,",len(rows),"metered blocks. Extra kWh:",total)


if __name__ == "__main__":
    main()
