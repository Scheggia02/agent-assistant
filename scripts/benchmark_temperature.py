"""Temperature monitoring for the Linux GPU and study benchmarks."""

from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import monotonic, sleep, time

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


LIGHT_REST_SECONDS = 5
LIGHT_PAUSE_CPU = 72
LIGHT_STOP_CPU = 90


class StudyMonitor:
    """Monitor Tctl without taking ownership of the user's Ollama server."""

    def __init__(self, *, light=False):
        self.rest_seconds = LIGHT_REST_SECONDS if light else 2
        self.pause_cpu = LIGHT_PAUSE_CPU if light else 80
        self.stop_cpu = LIGHT_STOP_CPU if light else CPU_LIMIT
        try:
            self.cpu = sensor("k10temp", "Tctl")
        except ThermalStop:
            self.cpu = None
        self.cooling = False
        self.error = None
        self.done = Event()

    def sample(self, log):
        cpu = read(self.cpu)
        log.write(f"{time():.3f},{cpu:.3f}\n")
        if cpu >= self.stop_cpu:
            raise ThermalStop(f"CPU reached {cpu:.1f}°C (limit {self.stop_cpu}°C)")
        if cpu >= self.pause_cpu:
            self.cooling = True
        elif cpu <= COOL_CPU:
            self.cooling = False

    def _watch(self, log):
        try:
            while not self.done.wait(SAMPLE_SECONDS):
                self.sample(log)
        except (ThermalStop, OSError, ValueError) as error:
            self.error = ThermalStop(str(error))
            self.done.set()

    @contextmanager
    def track(self, path):
        if self.cpu is None:
            print(
                "No Ryzen Tctl sensor. Only the fixed rest between questions is active."
            )
            yield
            return
        with path.open("a", encoding="utf-8", buffering=1) as log:
            if log.tell() == 0:
                log.write("unix_seconds,cpu_c\n")
            self.sample(log)
            worker = Thread(target=self._watch, args=(log,))
            worker.start()
            try:
                yield
            finally:
                self.done.set()
                worker.join()
            self.check()

    def check(self):
        if self.error:
            raise self.error

    def before_question(self, *, rest):
        if rest:
            self.done.wait(self.rest_seconds)
        self.check()
        if not self.cooling:
            return
        print(f"Cooling to {COOL_CPU}°C before the next question...", flush=True)
        deadline = monotonic() + WAIT_LIMIT
        while self.cooling:
            if monotonic() >= deadline:
                raise ThermalStop("Cooldown timed out")
            self.done.wait(SAMPLE_SECONDS)
            self.check()
