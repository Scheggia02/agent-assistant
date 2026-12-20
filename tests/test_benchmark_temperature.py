import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from scripts import benchmark_temperature as temp


class TemperatureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(temp, "sensor", side_effect=["cpu", "gpu"]))
        self.read = self.enterContext(patch.object(temp, "read"))
        self.temps = temp.Temperatures()

    def test_abort_during_blocked_request(self):
        self.read.side_effect = [55, 42, 90, 58]
        stopped = Event()
        process = Mock()
        process.terminate.side_effect = stopped.set
        with (
            self.assertRaisesRegex(temp.ThermalStop, "90.0"),
            self.temps.guard(process),
        ):
            self.assertTrue(stopped.wait(2))
            raise ConnectionError
        self.assertEqual(
            self.temps.summary()["cpu"], {"start": 55, "avg": 72.5, "peak": 90}
        )
        self.assertEqual(self.temps.summary()["gpu"]["peak"], 58)

    def test_sensor_loss_stops_server(self):
        self.read.side_effect = [55, 42, OSError("offline")]
        stopped = Event()
        process = Mock()
        process.terminate.side_effect = stopped.set
        with (
            self.assertRaisesRegex(temp.ThermalStop, "offline"),
            self.temps.guard(process),
        ):
            self.assertTrue(stopped.wait(2))

    def test_cooldown_excluded(self):
        self.read.side_effect = [70, 55, 60, 48]
        with patch.object(temp, "sleep"), patch.object(temp, "COOL_SECONDS", 0):
            self.temps.cool()
        self.assertFalse(self.temps.samples)

    def test_hot_start_prevents_work(self):
        self.read.side_effect = [92, 55]
        with self.assertRaises(temp.ThermalStop), self.temps.guard(Mock()):
            self.fail("Guard permitted a hot start")


class StudyMonitorTests(unittest.TestCase):
    def test_waits_until_cool_even_after_fixed_rest(self):
        with patch.object(temp, "sensor", return_value="cpu"):
            monitor = temp.StudyMonitor()
        log = StringIO()
        with (
            patch.object(temp, "read", side_effect=[79, 80, 74, 65]),
            patch.object(
                monitor.done, "wait", side_effect=lambda _: monitor.sample(log)
            ) as wait,
        ):
            monitor.sample(log)
            self.assertFalse(monitor.cooling)
            monitor.sample(log)
            monitor.before_question(rest=True)
            self.assertEqual([c.args[0] for c in wait.call_args_list], [2, 0.2])
            self.assertFalse(monitor.cooling)

    def test_logs_and_detects_limit_during_request(self):
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "temperatures.csv"
        with (
            patch.object(temp, "sensor", return_value="cpu"),
            patch.object(temp, "read", side_effect=[60, 80, 90]),
            patch.object(temp, "SAMPLE_SECONDS", 0.005),
        ):
            monitor = temp.StudyMonitor()
            with self.assertRaisesRegex(temp.ThermalStop, "90.0"), monitor.track(path):
                self.assertTrue(monitor.done.wait(2))
        lines = path.read_text().splitlines()
        self.assertEqual(
            [float(line.split(",")[1]) for line in lines[1:]], [60, 80, 90]
        )

    def test_fixed_rest_without_sensor(self):
        with patch.object(temp, "sensor", side_effect=temp.ThermalStop):
            monitor = temp.StudyMonitor()
        with patch.object(monitor.done, "wait") as wait, monitor.track(None):
            monitor.before_question(rest=True)
            wait.assert_called_once_with(2)

    def test_light_limits(self):
        with patch.object(temp, "sensor", return_value="cpu"):
            monitor = temp.StudyMonitor(light=True)
        with patch.object(monitor.done, "wait") as wait:
            monitor.before_question(rest=True)
            wait.assert_called_once_with(5)
        with patch.object(temp, "read", side_effect=[72, 65, 85]):
            log = StringIO()
            monitor.sample(log)
            self.assertTrue(monitor.cooling)
            monitor.sample(log)
            self.assertFalse(monitor.cooling)
            with self.assertRaises(temp.ThermalStop):
                monitor.sample(log)
