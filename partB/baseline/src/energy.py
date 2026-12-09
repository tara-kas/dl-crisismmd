"""Per-run registration, GPU board power sampling and documented system-energy estimates."""

import csv
import ctypes
import json
import os
import platform
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psutil


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class NvidiaPower:
    def __init__(self):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(
            0, ctypes.byref(self.handle)
        ):
            raise OSError("NVIDIA telemetry unavailable")
        name = ctypes.create_string_buffer(96)
        self.lib.nvmlDeviceGetName(self.handle, name, 96)
        self.name = name.value.decode()

    def watts(self):
        output = ctypes.c_uint()
        if self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(output)):
            raise OSError("GPU power query failed")
        return output.value / 1000


def cpu_counters():
    t = psutil.cpu_times()
    busy = t.user + t.system + getattr(t, "nice", 0) + getattr(t, "irq", 0) + getattr(t, "softirq", 0)
    return busy, busy + t.idle + getattr(t, "iowait", 0) + getattr(t, "steal", 0)


def system_cpu():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


class Run:
    def __init__(self, results, stage, kind, name, **meta):
        self.root = Path(results) / "ledger"
        self.root.mkdir(parents=True, exist_ok=True)
        self.id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + name
            + "-"
            + uuid.uuid4().hex[:6]
        )
        self.path = self.root / (self.id + ".json")
        self.meta = dict(
            run_id=self.id,
            part="B",
            task="humanitarian 5-class",
            stage=stage,
            run_type=kind,
            planned_type=kind,
            purpose=name,
            status="registered",
            cpu=system_cpu(),
            ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
            os=platform.platform(),
            seed=None,
            model=None,
            examples=0,
            fraction=None,
            batch_size=None,
            epochs=0,
            validation_macro_f1=None,
            test_macro_f1=None,
            cache_used=False,
            rerun_reason=None,
            registered_utc=now(),
        )
        self.meta.update(meta)
        profile = os.environ.get("PARTB_ENERGY_PROFILE")
        self.profile = load(profile) if profile else None
        self.meta["power_profile"] = self.profile
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.part = "fixed"
        self.wh = dict(gpu=0.0, central=0.0, low=0.0, high=0.0, fixed=0.0, variable=0.0)
        self.seconds = dict(fixed=0.0, variable=0.0)
        dump(self.path, self.meta)

    def __enter__(self):
        try:
            self.gpu = NvidiaPower()
        except (OSError, AttributeError):
            self.gpu = None
        self.meta["gpu"] = self.gpu.name if self.gpu else None
        self.meta["gpu_count_monitored"] = int(self.gpu is not None)
        self.meta["start_utc"] = now()
        self.meta["status"] = "running"
        dump(self.path, self.meta)
        self.raw = self.path.with_suffix(".csv").open("w", newline="")
        self.writer = csv.writer(self.raw)
        self.writer.writerow(
            ["elapsed_s", "phase", "gpu_board_w", "system_cpu_fraction", "estimated_ac_w"]
        )
        self.start = self.last = time.monotonic()
        self.last_cpu = cpu_counters()
        self.prev_gpu = self.gpu.watts() if self.gpu else None
        self.writer.writerow([0, self.part, self.prev_gpu, "", ""])
        self.raw.flush()
        self.error = None
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        return self

    def loop(self):
        try:
            while not self.stop.wait(0.25):
                with self.lock:
                    self.sample()
        except Exception as exc:
            self.error = str(exc)

    def sample(self):
        t = time.monotonic()
        dt = t - self.last
        cpu = cpu_counters()
        busy_delta, total_delta = (v - old for v, old in zip(cpu, self.last_cpu))
        util = min(1.0, max(0.0, busy_delta / total_delta)) if total_delta > 0 else 0.0
        current = self.gpu.watts() if self.gpu else None
        gpu_w = (
            (current + self.prev_gpu) / 2 if current is not None and self.prev_gpu is not None else 0.0
        )
        self.seconds[self.part] += dt
        self.wh["gpu"] += gpu_w * dt / 3600
        watts = None
        if self.profile:
            for k in ("central", "low", "high"):
                p = self.profile[k]
                total = (
                    (
                        p["cpu_idle_w"]
                        + p["cpu_dynamic_w"] * util
                        + p["ram_w"]
                        + p["other_w"]
                        + p["gpu_multiplier"] * gpu_w
                    )
                    * p["pue"]
                    / p["psu_efficiency"]
                )
                self.wh[k] += total * dt / 3600
                if k == "central":
                    watts = total
                    self.wh[self.part] += total * dt / 3600
        self.writer.writerow(
            [
                round(t - self.start, 6),
                self.part,
                current,
                round(util, 6),
                None if watts is None else round(watts, 4),
            ]
        )
        self.raw.flush()
        self.prev_gpu, self.last_cpu, self.last = current, cpu, t

    def phase(self, name):
        if name not in ("fixed", "variable"):
            raise ValueError(name)
        with self.lock:
            self.sample()
            self.part = name

    def __exit__(self, typ, exc, tb):
        self.stop.set()
        self.worker.join()
        try:
            with self.lock:
                self.sample()
        finally:
            self.raw.close()
        self.meta.update(
            end_utc=now(),
            runtime_s=self.last - self.start,
            fixed_s=self.seconds["fixed"],
            variable_s=self.seconds["variable"],
            gpu_board_kwh=self.wh["gpu"] / 1000 if self.gpu else None,
            energy_method="sampled GPU board + estimated system AC"
            if self.profile
            else "no system power profile",
            telemetry_error=self.error,
        )
        for k, out in [
            ("central", "energy_kwh"),
            ("low", "energy_low_kwh"),
            ("high", "energy_high_kwh"),
            ("fixed", "fixed_kwh"),
            ("variable", "variable_kwh"),
        ]:
            self.meta[out] = self.wh[k] / 1000 if self.profile else None
        if self.profile:
            i = self.profile["carbon_g_per_kwh"]
            self.meta.update(
                carbon_intensity_g_per_kwh=i,
                carbon_source=self.profile["carbon_source"],
                emissions_kg=self.meta["energy_kwh"] * i / 1000,
            )
        if exc is not None or self.error:
            self.meta.update(
                run_type="failed",
                status="interrupted" if typ is KeyboardInterrupt else "failed",
                error=str(exc) if exc is not None else self.error,
            )
        elif self.meta["status"] == "running":
            self.meta["status"] = "completed"
        dump(self.path, self.meta)
        if self.error and exc is None:
            raise RuntimeError(self.error)
        return False
