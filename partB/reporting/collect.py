"""Recompute meeting statistics from released predictions and recorded energy ledgers."""
import csv
import hashlib
import io
import json
import statistics as st
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

PART = Path(__file__).resolve().parents[1]
OLD = PART / "baseline"
NEW = PART / "runs" / "improved"
AUDIT = PART / "runs" / "audit"
TARGET = PART / "runs" / "report"
DATA = TARGET / "data"
FIG = TARGET / "figures"
LABELS = ["affected_individuals", "infrastructure_and_utility_damage",
          "rescue_volunteering_or_donation_effort", "other_relevant_information", "not_humanitarian"]
DISPLAY = ["Affected people", "Infrastructure", "Rescue or aid", "Other relevant", "Non-humanitarian"]
GROUPS = {"B1": "text", "B2": "image", "B3": "fusion", "B4": "weighted"}
NAMES = {"B1": "Text only", "B2": "Image only", "B3": "Fusion", "B4": "Weighted fusion"}
REV = "10a5626ba112ab9c50369c473a2062bcf205d708"
CASES = {
    "910794444089282560_0": "A dog rescued after the Mexico earthquake",
    "905221184819781632_1": "A family with a newborn rescued after Harvey",
    "912042097963929600_0": "Historic churches hit by the Mexico earthquake",
    "904568770982764545_0": "Harvey flood victims face displaced alligators",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    path = DATA / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics_path(group, seed):
    paths = {"B1": NEW / "suite/runs/text_training_text_svd",
             "B3": NEW / "lexical_results/runs/plain_training_text_svd",
             "B4": NEW / "lexical_results/runs/training_text_svd"}
    if group == "B2":
        return OLD / "results/runs" / f"image-s{seed}" / "metrics.json"
    return paths[group] / f"s{seed}" / "metrics.json"


def get_splits():
    arc = AUDIT / "crisismmd_datasplit_agreed_label.zip"
    assert sha(arc) == "32f2203bbf0545057be2c6d5c95636cfb5032aef58d0f57e04c5dfac246843ff"
    counts, keys = [], {}
    with ZipFile(arc) as z:
        for split, n in [("train", 6126), ("dev", 998), ("test", 955)]:
            name = f"crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_{split}.tsv"
            stream = io.StringIO(z.read(name).decode("utf-8-sig"), newline="")
            rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
            count = Counter(row["label"] for row in rows)
            assert len(rows) == n and set(count) == set(LABELS)
            keys[split] = rows
            for label, desc in zip(LABELS, DISPLAY):
                counts.append(dict(split=split, label=label, display=desc, pairs=count[label],
                                   fraction=count[label]/n, total_pairs=n,
                                   inverse_frequency_weight=n/(5*count[label]) if split == "train" else ""))
    write("class_distribution.csv", counts)
    return keys


def energy_records():
    sources = {
        "Original study": sorted((OLD / "results/ledger").glob("*.json")),
        "Model improvements": sorted(NEW.glob("*/ledger/*.json")),
        "Data audit": sorted((AUDIT / "ledger").glob("*.json")),
    }
    history, totals = [], []
    fields = ["run_id", "start_utc", "stage", "run_type", "purpose", "status", "model", "seed",
              "examples", "epochs", "runtime_s", "gpu_board_kwh", "energy_kwh", "energy_low_kwh",
              "energy_high_kwh", "carbon_intensity_g_per_kwh", "emissions_kg"]
    for scope, files in sources.items():
        rows = [json.loads(p.read_text()) for p in files]
        history += [dict(phase=scope, **{k:r.get(k) for k in fields}) for r in rows]
        for r in rows:
            assert abs(r["emissions_kg"] - r["energy_kwh"] * 130.96 / 1000) < 1e-12
        totals.append(dict(phase=scope, records=len(rows), runtime_s=sum(r["runtime_s"] for r in rows),
                           system_Wh=sum(r["energy_kwh"] for r in rows)*1000,
                           low_Wh=sum(r["energy_low_kwh"] for r in rows)*1000,
                           high_Wh=sum(r["energy_high_kwh"] for r in rows)*1000,
                           emissions_gCO2e=sum(r["emissions_kg"] for r in rows)*1000))
    ledger = {r["run_id"]:r for r in history}
    assert len(history) == len(ledger)
    write("historical_meter_log.csv", history)
    write("historical_meter_totals.csv",totals)
    return ledger


def selected_predictions(official, ledger, selection):
    results, classes, matrices, examples = [], [], [], {}
    reference = {(r["model"],int(r["seed"])):r for r in read(NEW/"final_test/by_seed.csv")}
    validation = {(r["rule"],int(r["seed"])):r for r in read(NEW/"suite/by_seed.csv")}
    hashes = {(r["model"],int(r["seed"])):r for r in read(NEW/"suite/checkpoint_hashes.csv")}
    y = [r["label"] for r in official["test"]]
    ids = [(r["tweet_id"],r["image_id"]) for r in official["test"]]
    for group, model in GROUPS.items():
        median = sorted(range(3), key=lambda s:float(validation[group,s]["macro_f1"]))[1]
        assert median == selection["median_validation_seeds"][model]
        for seed in range(3):
            key = (group,seed)
            root = NEW / "final_test/runs" / f"{model}-s{seed}"
            saved = json.loads((root/"test.json").read_text())
            predictions = read(root/"test_predictions.csv")
            assert [(r["tweet_id"], r["image_id"]) for r in predictions]==ids
            assert [r["true"] for r in predictions]==y
            pred = [r["predicted"] for r in predictions]
            probs = np.array([[float(r["p_"+label]) for label in LABELS] for r in predictions])
            assert np.allclose(probs.sum(1),1,rtol=1e-6) and np.all(probs>=0) and np.all(probs<=1)
            assert [LABELS[i] for i in probs.argmax(1)]==pred
            cm = confusion_matrix(y,pred,labels=LABELS)
            assert cm.tolist()==saved["confusion_counts"]
            metrics = dict(macro_f1=f1_score(y,pred,labels=LABELS,average="macro"),
                           weighted_f1=f1_score(y,pred,labels=LABELS,average="weighted"),
                           accuracy=accuracy_score(y,pred))
            for name,v in metrics.items():
                assert abs(v-float(reference[key]["updated_"+name]))<1e-12
            precision,recall,f1,support = precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
            log = json.loads(metrics_path(group,seed).read_text())
            training = ledger[log["run_id"]]
            assert training["examples"]==6126 and training["epochs"]==log["epochs"]
            assert sha(NEW/"suite/models"/hashes[key]["file"])==hashes[key]["sha256"]
            row = dict(model=group, name=NAMES[group], seed=seed, test_pairs=len(pred),
                       val_macro_f1=float(validation[key]["macro_f1"]), **metrics,
                       affected_f1=f1[0], affected_support=int(support[0]),
                       affected_tp=int(cm[0,0]), affected_fn=int(support[0]-cm[0,0]),
                       affected_fp=int(cm[:,0].sum()-cm[0,0]), matrix_seed=(seed==median),
                       best_epoch=log["best_epoch"], epochs=log["epochs"], trainable=log["trainable_parameters"],
                       training_s=training["runtime_s"], training_system_Wh=training["energy_kwh"]*1000,
                       training_emissions_gCO2e=training["emissions_kg"]*1000,
                       training_run_id=log["run_id"])
            results.append(row)
            for j, label in enumerate(LABELS):
                classes.append(dict(model=group,seed=seed,label=label,precision=precision[j],recall=recall[j],
                                    f1=f1[j],support=support[j],tp=cm[j,j],fp=cm[:,j].sum()-cm[j,j]))
                if seed==median:
                    matrices.append(dict(model=group,seed=seed,true_label=label,
                                         **dict(zip(LABELS,cm[j])),support=support[j]))
            if group in ("B3","B4") and seed==selection["paired_error_analysis_seed"]:
                examples[group]={r["image_id"]:r for r in predictions if r["image_id"] in CASES}
    write("test_by_seed.csv",results)
    write("per_class_by_seed.csv",classes)
    write("confusion_counts.csv",matrices)
    agg = []
    release = {r["model"]:r for r in read(NEW/"final_test/comparison.csv")}
    for group in GROUPS:
        seeds = [r for r in results if r["model"]==group]
        record = dict(model=group,name=NAMES[group],seeds=len(seeds),test_pairs=955)
        for field in ("macro_f1","weighted_f1","accuracy","affected_f1","val_macro_f1","training_s",
                      "training_system_Wh","training_emissions_gCO2e"):
            x = [float(r[field]) for r in seeds]
            record[field+"_mean"]=st.mean(x)
            record[field+"_sd"]=st.stdev(x)
            if field in ("macro_f1","weighted_f1","accuracy","affected_f1"):
                assert abs(record[field+"_mean"]-float(release[group]["updated_"+field]))<1e-12
                assert abs(record[field+"_sd"]-float(release[group]["updated_"+field+"_sd"]))<1e-12
        agg.append(record)
    write("test_summary.csv",agg)
    stats=[]
    for group in GROUPS:
        for label in LABELS:
            runs = [r for r in classes if r["model"]==group and r["label"]==label]
            result = dict(model=group,label=label,support=runs[0]["support"])
            for k in ("precision","recall","f1"):
                vals=[float(r[k]) for r in runs]
                result[k+"_mean"],result[k+"_sd"]=st.mean(vals),st.stdev(vals)
            stats.append(result)
    write("per_class_summary.csv",stats)
    return examples


def prepare_cases(examples, seed):
    by_id = {}
    with (OLD/"data/annotations/test.tsv").open(newline="",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f,delimiter="\t",quoting=csv.QUOTE_NONE):
            by_id[row["image_id"]] = row
    hashes = json.loads((OLD/"data/qcri_hashes.json").read_text())
    rows = []
    for key, caption in CASES.items():
        source=by_id[key]
        path=source["image"].removeprefix("./")
        image=OLD/"data"/path
        assert sha(image)==hashes[path]
        gold = examples["B3"][key]["true"]
        affected = LABELS[0]
        detected = tuple(examples[g][key]["predicted"] == affected for g in ("B3", "B4"))
        outcomes = {
            (False, False): "Missed by both models" if gold == affected else "No false alarm",
            (False, True): "Recovered case" if gold == affected else "New false alarm",
            (True, False): "New missed case" if gold == affected else "Corrected false alarm",
            (True, True): "Detected by both models" if gold == affected else "False alarm in both",
        }
        item=dict(image_id=key,seed=seed,case=outcomes[detected],caption=caption,
            tweet_text=source["tweet_text"],true_label=examples["B3"][key]["true"],
            source_image=f"https://huggingface.co/datasets/QCRI/CrisisMMD/blob/{REV}/{path}")
        for group in ("B3","B4"):
            r=examples[group][key]
            item[group+"_predicted"]=r["predicted"]
            item[group+"_top_probability"]=float(r["p_"+r["predicted"]])
            for label in LABELS:
                item[group+"_p_"+label]=float(r["p_"+label])
        rows.append(item)
    write("paired_cases.csv",rows)


if __name__=="__main__":
    DATA.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    selection = json.loads((NEW / "final_test/selection.json").read_text())
    ledger = energy_records()
    examples = selected_predictions(get_splits(), ledger, selection)
    prepare_cases(examples, selection["paired_error_analysis_seed"])
    print(f"Verified 12 checkpoints, 11,460 test predictions, 4 paired examples and {len(ledger)} ledger entries.")
