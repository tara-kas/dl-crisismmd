"""Audit returned CodeCarbon totals against each actual fit before publication."""
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {"B1": "Text only", "B2": "Image only", "B3": "Fusion", "B4": "Weighted fusion"}


def write(tables, name, rows):
    path = tables / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def publish():
    root=HERE.parent/"runs"/"codecarbon"
    measured=json.loads((root/"complete.json").read_text())
    expected=json.loads((HERE/"expected.json").read_text())
    samples=measured["records"]
    assert len(samples)==len(expected)==12
    assert {s["key"] for s in samples}==set(expected)
    assert len({s["raw"]["run_id"] for s in samples})==12
    assert measured["warmup"]["checked"] and measured["warmup"]["key"]=="warmup"
    combined=[]
    raw_rows=[]
    for r in sorted(samples,key=lambda x:x["key"]):
        key=r["key"]
        ref=expected[key]
        assert ref==r["reference"] and r["checked"] and r["stage"]=="training_and_validation"
        assert r["examples"]==6126 and r["epochs"]==ref["epochs"] and r["best_epoch"]==ref["best_epoch"]
        assert math.isclose(r["validation_macro_f1"],ref["validation_macro_f1"],abs_tol=1e-12)
        actual=root/key/r["attempt"]
        with (actual / "emissions.csv").open(encoding="utf-8-sig", newline="") as stream:
            raw, = csv.DictReader(stream)
        assert raw==r["raw"] and "5080" in raw["gpu_model"] and raw["codecarbon_version"]==r["codecarbon"]
        assert raw["country_iso_code"]=="GBR" and raw["tracking_mode"]=="machine"
        assert r["interval_s"]==.1 and r["sample_boundaries"]>=2
        ledger=json.loads((actual/"ledger"/(r["training_run_id"]+".json")).read_text())
        assert ledger["seed"]==ref["seed"] and ledger["model"]==ref["model"]
        assert ledger["status"] in ("early-stopped","completed") and not ledger["telemetry_error"]
        cpu,gpu,ram=[float(raw[k])*1000 for k in ["cpu_energy","gpu_energy","ram_energy"]]
        wh=1000*float(raw["energy_consumed"])
        grams=1000*float(raw["emissions"])
        duration=float(raw["duration"])
        assert 0<min(cpu,gpu,ram,wh,grams,duration)
        assert math.isclose(wh,cpu+gpu+ram,rel_tol=1e-6,abs_tol=1e-8)
        assert math.isclose(grams,wh*130.96/1000,rel_tol=1e-6,abs_tol=1e-9)
        assert 0.5<duration/r["fit_elapsed_s"]<2.5
        raw_rows.append(raw)
        combined.append(dict(model=key[:2],seed=ref["seed"],fit_pairs=r["examples"],validation_pairs=998,
            epochs=r["epochs"],best_epoch=r["best_epoch"],batch_size=r["batch_size"],
            duration_s=duration,cpu_Wh=cpu,gpu_Wh=gpu,ram_Wh=ram,energy_Wh=wh,
            emissions_gCO2e=grams,UK_gCO2e_per_kWh=r["carbon_g_per_kwh"],
            validation_macro_f1=r["validation_macro_f1"],released_test_macro_f1=ref["macro_f1"],
            exact_checkpoint_match=True,codecarbon_version=r["codecarbon"],interval_s=r["interval_s"],
            measurement_boundaries=r["sample_boundaries"],run_id=raw["run_id"],
            original_meter_gpu_Wh=r["nvml_reference_kwh"]*1000))
    by_group=[]
    for group in NAMES:
        group_runs=[r for r in combined if r["model"]==group]
        assert [r["seed"] for r in group_runs]==[0,1,2]
        agg=dict(model=group,name=NAMES[group],seeds=3)
        for k in ("energy_Wh","emissions_gCO2e","cpu_Wh","gpu_Wh","ram_Wh","duration_s","released_test_macro_f1"):
            v=[r[k] for r in group_runs]
            agg[k+"_mean"]=statistics.mean(v)
            agg[k+"_sd"]=statistics.stdev(v)
        agg["three_fit_total_Wh"]=sum(r["energy_Wh"] for r in group_runs)
        agg["three_fit_emissions_gCO2e"]=sum(r["emissions_gCO2e"] for r in group_runs)
        by_group.append(agg)
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    write(tables, "codecarbon_raw.csv", raw_rows)
    write(tables, "codecarbon_by_seed.csv", combined)
    write(tables, "codecarbon_summary.csv", by_group)
    print("12 verified fits over 4 models. CodeCarbon component sums, carbon factor and checkpoint identities verified.")
    print("Total Wh",sum(a["energy_Wh"] for a in combined),"gCO2e",sum(a["emissions_gCO2e"] for a in combined))
    print("Per-fit Wh",[(a["model"],a["energy_Wh_mean"]) for a in by_group])


if __name__=="__main__":
    publish()
