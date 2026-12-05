# energy / emissions tracking for every run (environmental impact guidance, sections 2-5)
# wrap ONE logically distinct run in track_run(); it appends one row to partA/experiments/tara/experiment_log.csv
#
#   with track_run("feat", part="A", task="both", stage="feature_extraction",
#                  run_type="final", model="resnet18-frozen") as run:
#       ...do the work...
#       run["n_examples"] = 18000          # fill outcomes in as you get them
#
# if the block raises, the row is still written with run_type="failed" (or status "interrupted" on Ctrl-C)

import csv
import platform
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from codecarbon.core import powermetrics, resource_tracker
import codecarbon
from codecarbon import OfflineEmissionsTracker

# Apple Silicon: codecarbon 3.3.3 always picks its cpu_load estimate (CPU% x 85 W default) before
# trying powermetrics, so real M1 CPU+GPU power is never read. If passwordless `sudo powermetrics`
# is set up, skip that estimate so codecarbon measures via powermetrics instead.
# Relies on codecarbon internals: re-check if the pinned version changes.
#if powermetrics.is_powermetrics_available():
#    resource_tracker.ResourceTracker._setup_cpu_load_fast = lambda self, model: False

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "partA" / "experiments" / "tara"
LOG = LOG_DIR / "experiment_log.csv"
COUNTRY = "GBR"     # UK laptops -> CodeCarbon's UK annual-average grid intensity

STAGES = {"development", "feature_extraction", "final_training", "evaluation", "partC", "artefacts"}
RUN_TYPES = {"debug", "exploratory", "final", "failed"}

FIELDS = [
    # identification / purpose
    "exp_id", "started_at", "part", "task", "stage", "run_type", "purpose",
    # configuration / data / training
    "model", "seed", "n_examples", "data_fraction", "epochs_completed", "best_epoch", "batch_size",
    # hardware
    "device", "cpu_model", "ram_gb", "os",
    # measurement
    "runtime_s", "energy_kwh", "cpu_energy_kwh", "gpu_energy_kwh", "ram_energy_kwh",
    "cpu_power_w", "gpu_power_w", "ram_power_w", "tracker_raw_energy_kwh",
    "carbon_intensity_g_per_kwh", "intensity_source", "emissions_kg", "measurement_method", "tracker_version",
    # outcome / reuse / reflection
    "val_macro_f1", "test_macro_f1", "status", "cache_used", "rerun_reason", "notes",
]


def new_exp_id(part, tag):
    """unique, filename-safe id, e.g. A-feat-20261202-213001"""
    return f"{part}-{tag}-{datetime.now():%Y%m%d-%H%M%S}"


@contextmanager
def track_run(tag, *, part, task, stage, run_type, model, **fields):
    assert stage in STAGES, f"stage must be one of {STAGES}"
    assert run_type in RUN_TYPES, f"run_type must be one of {RUN_TYPES}"
    LOG_DIR.mkdir(exist_ok=True)

    run = dict(fields, exp_id=new_exp_id(part, tag), part=part, task=task, stage=stage,
               run_type=run_type, model=model, started_at=datetime.now().isoformat(timespec="seconds"),
               status="completed")
    #tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY, project_name=run["exp_id"],
    #                                  output_dir=str(LOG_DIR), output_file="codecarbon_raw.csv",
    #                                  log_level="error", measure_power_secs=5)
    tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY,
        project_name=run["exp_id"],
        output_dir=str(LOG_DIR),
        output_file="codecarbon_raw.csv",
        log_level="error",
        measure_power_secs=5,
        force_mode_cpu_load=True
    )
    print(f"[tracking] start {run['exp_id']}")
    tracker.start()
    try:
        yield run
    except KeyboardInterrupt:
        run["status"] = "interrupted"
        raise
    except BaseException as e:
        run["run_type"], run["status"] = "failed", "failed"
        run["notes"] = f"{run.get('notes', '')} {type(e).__name__}: {e}".strip()
        raise
    finally:
        tracker.stop()
        d = tracker.final_emissions_data
        modes = ", ".join(f"{type(h).__name__}:{getattr(h, '_mode', None) or 'model'}"
                          for h in getattr(tracker, "_hardware", []))      # e.g. "RAM:model, CPU:cpu_load"
        estimated = "powermetrics" not in modes.lower() and "AppleSilicon" not in modes
        kg_per_kwh = d.emissions / d.energy_consumed if d.energy_consumed else 0.0

        if estimated:
            cpu_e, gpu_e, ram_e = d.cpu_energy, d.gpu_energy, d.ram_energy
            method = f"estimated ({modes}); cpu_load = CPU% x default TDP, Apple GPU not counted"
        else:
            # codecarbon 3.3.3 integrates power x (time since the last reading ENDED), and each powermetrics
            # reading blocks ~1.6 s, so roughly a third of the runtime goes uncounted.
            # Correct it: energy = mean measured power x full wall-clock runtime, per component.
            hours = d.duration / 3600
            cpu_e, gpu_e, ram_e = (w * hours / 1000 for w in (d.cpu_power, d.gpu_power, d.ram_power))
            method = (f"measured CPU+GPU power via powermetrics, RAM from power model ({modes}); "
                      "energy = mean sampled power x wall-clock runtime (corrects codecarbon gap)")
        energy = cpu_e + gpu_e + ram_e

        run.update(
            runtime_s=round(d.duration, 1),
            energy_kwh=energy, cpu_energy_kwh=cpu_e, gpu_energy_kwh=gpu_e, ram_energy_kwh=ram_e,
            cpu_power_w=round(d.cpu_power, 2), gpu_power_w=round(d.gpu_power, 2), ram_power_w=round(d.ram_power, 2),
            tracker_raw_energy_kwh=d.energy_consumed,
            carbon_intensity_g_per_kwh=round(kg_per_kwh * 1000, 1),
            intensity_source=f"CodeCarbon offline {COUNTRY} annual-average grid mix",
            emissions_kg=energy * kg_per_kwh,
            measurement_method=method,
            tracker_version=f"codecarbon {codecarbon.__version__}",
            cpu_model=d.cpu_model, ram_gb=d.ram_total_size, os=platform.platform(terse=True),
        )
        _append_row(run)
        print(f"[tracking] {run['exp_id']}: {run['status']}, {run['runtime_s']} s, "
              f"{energy:.6f} kWh, {run['emissions_kg']:.6f} kgCO2e -> {LOG.relative_to(ROOT)}")


def _append_row(run):
    """append one row; if FIELDS gained columns since the log was started, rewrite old rows to the new header"""
    rows, rewrite = [], not LOG.exists()
    if LOG.exists():
        with open(LOG, newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames != FIELDS:
                rows, rewrite = list(r), True
    if rewrite:
        with open(LOG, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with open(LOG, "a", newline="") as f:
        csv.DictWriter(f, FIELDS, extrasaction="ignore").writerow(run)
