"""Repeat only the twelve released fits, each with its own CodeCarbon record."""
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "baseline"
STUDY = ROOT.parent / "runs" / "improved"
OUT = ROOT.parent / "runs" / "codecarbon"
REF = json.loads((ROOT / "expected.json").read_text())
LEX = STUDY / "lexical_results/lexical_init.pt"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PARTB_ENERGY_PROFILE"] = str(BASE / "energy_uk_5080.json")
os.environ["PARTB_RESULTS"] = str(OUT)
os.chdir(BASE)
sys.path[:0] = [str(BASE / "src"), str(ROOT.parent / "improved")]

from codecarbon import OfflineEmissionsTracker, OutputMethod, __version__ as cc_version
from energy import dump, load
import torch
import train
from weight_trainer import fit

INTERVAL = 0.10
INTENSITY = 130.96
RULES = {"B1":"text_training_text_svd","B3":"plain_training_text_svd","B4":"training_text_svd"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources():
    if cc_version != "3.3.3" or not torch.cuda.is_available() or "5080" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This measurement requires CodeCarbon 3.3.3 and the designated RTX 5080")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected a single visible GPU")
    inputs = {BASE/"data/pairs.json": REF["B4-s2"]["manifest_sha256"],
              BASE/"data/resnet18_v1.pt":"1bfb9a0d2f1aa62f9b147959e0ca553b88af5b98c9f03c7e98a55868504fada3",
              LEX:"57e4e9067c0b2cc7b0ac63559f0b7bd1c18bf994d2b9c4c56278a52641535f70"}
    for run, ref in REF.items():
        inputs[STUDY/"suite/models"/(run+".pt")]=ref["sha256"]
    for path,expected in inputs.items():
        if digest(path)!=expected:
            raise RuntimeError(f"Released input differs from the meeting data: {path.name}")
    if load(BASE / "energy_uk_5080.json")["carbon_g_per_kwh"]!=INTENSITY:
        raise ValueError("The historical UK factor has changed")
    print("Checked data, cache, lexical initialization and 12 released checkpoints",flush=True)


def run_fit(group,seed,attempt):
    train.RESULTS=attempt
    if group=="warmup":
        result=train.train_one("weighted",0,"cuda",smoke=True)
        return result,attempt/"smoke/weighted-s0/model.pt"
    if group=="B2":
        result=train.train_one("image",seed,"cuda")
        return result,attempt/"runs"/f"image-s{seed}"/"model.pt"
    rule=RULES[group]
    powers=[1.0 if group=="B4" else 0.0]*5
    result=fit(attempt, rule, powers, seed, "cuda", lexical_init=LEX)
    return result,attempt/"runs"/rule/f"s{seed}"/"model.pt"


def verify_state(key,result,path):
    ref=REF[key]
    for k in ("epochs","best_epoch","manifest_sha256","initial_state_sha256"):
        if result[k]!=ref[k]:
            raise ValueError(f"{key}: mismatch in {k}")
    if [r["batch_order_sha256"] for r in result["history"]]!=ref["batch_order"]:
        raise ValueError(f"{key}: batch ordering changed")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    released=torch.load(STUDY/"suite/models"/f"{key}.pt",map_location="cpu",weights_only=True)
    if not math.isclose(saved["validation_macro_f1"],ref["validation_macro_f1"],rel_tol=0,abs_tol=1e-12):
        raise ValueError(f"{key}: validation macro F1 changed")
    if any(saved[k]!=released[k] for k in ("config","labels","vocab","seed","model","manifest_sha256")):
        raise ValueError(f"{key}: incompatible checkpoint metadata")
    if saved["state_dict"].keys()!=released["state_dict"].keys() or not all(
            torch.equal(tensor,released["state_dict"][k]) for k,tensor in saved["state_dict"].items()):
        raise ValueError(f"{key}: model weights differ from the released checkpoint")


def parse_meter(attempt,tracker):
    with (attempt/"emissions.csv").open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=1:
        raise RuntimeError("Expected one final CodeCarbon row for this fit")
    raw=rows[0]
    if raw["run_id"]!=str(tracker.run_id) or raw["country_iso_code"]!="GBR" or "5080" not in raw["gpu_model"]:
        raise RuntimeError("Wrong run, location or GPU in CodeCarbon output")
    if raw["codecarbon_version"]!=cc_version or raw["tracking_mode"]!="machine":
        raise RuntimeError("Unexpected CodeCarbon version or tracking scope")
    fields=("duration","energy_consumed","gpu_energy","cpu_energy","ram_energy","emissions")
    v={name:float(raw[name]) for name in fields}
    if not all(math.isfinite(x) and x>0 for x in v.values()):
        raise ValueError(f"Incomplete readings {v}")
    if not math.isclose(v["energy_consumed"],sum(v[k] for k in ("gpu_energy","cpu_energy","ram_energy")),rel_tol=1e-6,abs_tol=1e-11):
        raise ValueError("The energy components do not add up")
    if not math.isclose(v["emissions"],v["energy_consumed"]*INTENSITY/1000,rel_tol=1e-6,abs_tol=1e-12):
        raise ValueError("Inconsistent carbon factor")
    return raw


def measure(group,seed):
    warmup=group=="warmup"
    key="warmup" if warmup else f"{group}-s{seed}"
    target=OUT/key
    marker=target/"done.json"
    if marker.is_file():
        rec=load(marker)
        if rec["reference"]!=REF.get(key) or not rec["checked"] or not (target/rec["attempt"]/"emissions.csv").is_file():
            raise RuntimeError(f"Prior result failed validation: {key}")
        return rec
    attempt=target/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir(parents=True)
    record=dict(key=key,attempt=attempt.name,reference=REF.get(key),checked=False,interval_s=INTERVAL,
                carbon_g_per_kwh=INTENSITY,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                codecarbon=cc_version,stage="debug" if warmup else "training_and_validation")
    status=attempt/"record.json"
    dump(status,record)
    try:
        tracker=OfflineEmissionsTracker(
            project_name="CrisisMMD-"+key, country_iso_code="GBR",
            force_carbon_intensity_g_co2e_kwh=INTENSITY, tracking_mode="machine",
            gpu_ids=[0], pue=1.0, measure_power_secs=INTERVAL, api_call_interval=-1,
            output_dir=str(attempt),output_file="emissions.csv",output_methods=[OutputMethod.CSV],
            log_level="warning")
        torch.cuda.synchronize()
        tracker.start()
        started=time.monotonic()
        try:
            result,path=run_fit(group,seed,attempt)
        finally:
            torch.cuda.synchronize()
            record["fit_elapsed_s"]=time.monotonic()-started
            tracker.stop()
        raw=parse_meter(attempt,tracker)
        record["sample_boundaries"]=getattr(tracker,"_measure_occurrence",None)
        record["meter_hardware"]=[str(h) for h in getattr(tracker,"_hardware",[])]
        record["raw"]=raw
        log=load(attempt/"ledger"/(result["run_id"]+".json"))
        if not log.get("gpu_board_kwh") or log.get("telemetry_error"):
            raise RuntimeError("No independent GPU power record")
        record.update(training_run_id=log["run_id"],nvml_reference_kwh=log["gpu_board_kwh"],
                      epochs=result["epochs"],best_epoch=result["best_epoch"],
                      validation_macro_f1=log["validation_macro_f1"],batch_size=log["batch_size"],
                      examples=log["examples"])
        if not warmup:
            verify_state(key,result,path)
        record["checked"]=True
        dump(status,record)
        dump(marker,record)
        print(f"{key} checked, {float(raw['duration']):.3f} s, {float(raw['energy_consumed'])*1000:.5f} Wh",flush=True)
        return record
    except BaseException as exc:
        record["error"]=f"{type(exc).__name__}: {exc}"
        dump(status,record)
        raise


def main():
    check_sources()
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/"warmup/done.json").exists():
        measure("warmup",0)
    records=[]
    for seed in (0,1,2):
        for group in ("B1","B2","B3","B4"):
            records.append(measure(group,seed))
    if len({r["raw"]["run_id"] for r in records})!=12:
        raise AssertionError("Duplicate measurements")
    dump(OUT/"complete.json",{"records":records,"warmup":load(OUT/"warmup/done.json")})
    print("COMPLETE 12/12",flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
