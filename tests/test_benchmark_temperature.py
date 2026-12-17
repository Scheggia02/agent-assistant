import unittest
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
