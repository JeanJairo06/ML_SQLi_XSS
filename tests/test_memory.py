
import unittest

from unittest.mock import mock_open, patch

from src.memory import (
    _linux_peak_rss_bytes,
    peak_rss_bytes,
    memory_statistics,
)


class TestMemory(unittest.TestCase):

    def test_windows_dispatch(self):

        with patch(
            "src.memory.sys.platform", "win32"
        ), patch(
            "src.memory._windows_peak_rss_bytes",
            return_value=1048576,
        ) as measure:

            self.assertEqual(
                peak_rss_bytes(), 1048576
            )

            measure.assert_called_once_with()

    def test_linux_dispatch(self):

        with patch(
            "src.memory.sys.platform", "linux"
        ), patch(
            "src.memory._linux_peak_rss_bytes",
            return_value=2097152,
        ) as measure:

            self.assertEqual(
                peak_rss_bytes(), 2097152
            )

            measure.assert_called_once_with()

    def test_unsupported_platform(self):

        with patch(
            "src.memory.sys.platform", "unsupported"
        ):
            with self.assertRaises(NotImplementedError):
                peak_rss_bytes()

    def test_invalid_memory(self):

        with patch(
            "src.memory.sys.platform", "win32"
        ):

            for value in (0, -1, None, True, 1.5):

                with self.subTest(value=value):

                    with patch(
                        "src.memory._windows_peak_rss_bytes",
                        return_value=value,
                    ):
                        with self.assertRaises(RuntimeError):
                            peak_rss_bytes()

    def test_memory_statistics(self):

        with patch(
            "src.memory.peak_rss_bytes",
            return_value=10485760,
        ):
            result = memory_statistics()

        self.assertEqual(
            result["peak_rss_bytes"], 10485760
        )

        self.assertEqual(
            result["peak_rss_mib"], 10.0
        )

        self.assertEqual(
            result["measurement"],
            "process_lifetime_peak_resident_memory",
        )

    def test_native_measurement(self):

        value = peak_rss_bytes()

        self.assertIs(type(value), int)
        self.assertGreater(value, 0)

    def test_peak_monotonicity(self):

        first = peak_rss_bytes()
        second = peak_rss_bytes()

        self.assertGreaterEqual(second, first)

    def test_linux_vmhwm_conversion(self):

        content = "VmRSS: 10000 kB\nVmHWM: 20480 kB\n"

        with patch(
            "builtins.open",
            mock_open(read_data=content),
        ):
            self.assertEqual(
                _linux_peak_rss_bytes(),
                20971520,
            )

    def test_linux_missing_vmhwm(self):

        with patch(
            "builtins.open",
            mock_open(read_data="VmRSS: 10000 kB\n"),
        ):
            with self.assertRaises(RuntimeError):
                _linux_peak_rss_bytes()

    def test_linux_invalid_vmhwm(self):

        with patch(
            "builtins.open",
            mock_open(read_data="VmHWM: 20480 MB\n"),
        ):
            with self.assertRaises(RuntimeError):
                _linux_peak_rss_bytes()
