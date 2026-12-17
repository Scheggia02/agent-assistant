"""Linux Ryzen and Radeon temperature guard for temporary benchmark servers."""

from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import monotonic, sleep

CPU_LIMIT = 90
COOL_CPU = 65
COOL_GPU = 60
COOL_SECONDS = 5
WAIT_LIMIT = 180
SAMPLE_SECONDS = 0.2


class ThermalStop(RuntimeError):
    pass


def sensor(driver, label):
    for name in Path("/sys/class/hwmon").glob("hwmon*/name"):
        if name.read_text().strip() == driver:
            for path in name.parent.glob("temp*_label"):
                if path.read_text().strip() == label:
                    return path.with_name(path.name.replace("_label", "_input"))
    raise ThermalStop(f"Missing {driver} {label} sensor")


def read(path):
    value = int(path.read_text()) / 1000
    if not 0 < value < 150:
        raise ValueError(f"Invalid temperature {value} from {path}")
    return value


class Temperatures:
    def __init__(self):
        self.cpu = sensor("k10temp", "Tctl")
        self.gpu = sensor("amdgpu", "edge")
        self.samples = []

    def sample(self):
        try:
            cpu, gpu = read(self.cpu), read(self.gpu)
        except (OSError, ValueError) as error:
            raise ThermalStop(f"Temperature sensor failed: {error}") from error
        self.samples.append((cpu, gpu))
        if cpu >= CPU_LIMIT:
            raise ThermalStop(f"CPU reached {cpu:.1f}°C (limit {CPU_LIMIT}°C)")
        return cpu, gpu

    def cool(self):
        print(f"Waiting for CPU ≤ {COOL_CPU}°C and GPU ≤ {COOL_GPU}°C ...", flush=True)
        start = monotonic()
        stable = None
        while monotonic() - start < WAIT_LIMIT:
            cpu, gpu = self.sample()
            if cpu > COOL_CPU or gpu > COOL_GPU:
                stable = None
            else:
                if stable is None:
                    stable = monotonic()
                if monotonic() - stable >= COOL_SECONDS:
                    self.samples.clear()
                    return
            sleep(1)
        raise ThermalStop("Cooldown timed out")

    @contextmanager
    def guard(self, process):
        done = Event()
        failures = []

        def watch():
            while not done.wait(SAMPLE_SECONDS):
                try:
                    self.sample()
                except ThermalStop as error:
                    failures.append(error)
                    process.terminate()
                    return

        self.sample()
        worker = Thread(target=watch)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()
            if failures:
                raise failures[0]
            self.sample()

    def summary(self):
        result = {"samples": len(self.samples)}
        for name, values in zip(("cpu", "gpu"), zip(*self.samples), strict=False):
            result[name] = {
                "start": values[0],
                "avg": round(mean(values), 2),
                "peak": max(values),
            }
        return result
