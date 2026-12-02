"""Tests for the nvidia-smi row parser and the thermal zone reader of GpuMonitor."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from harness import telemetry
from harness.telemetry import GpuMonitor, _hottest_zone

KEYS = GpuMonitor.KEYS


def test_a_normal_row_gives_every_key_and_no_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monitor = GpuMonitor(tmp_path)

    row = monitor._parse_row("95, 40, [N/A], [N/A], 61.25, 43\n")

    assert row == {
        "gpu_util_pct": 95.0,
        "gpu_mem_util_pct": 40.0,
        "gpu_mem_used_mib": None,
        "gpu_mem_total_mib": None,
        "gpu_power_w": 61.25,
        "gpu_temp_c": 43.0,
    }
    assert capsys.readouterr().out == ""


def test_a_short_row_gives_none_for_the_missing_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monitor = GpuMonitor(tmp_path)

    row = monitor._parse_row("95, 40, 1024")

    assert tuple(row) == KEYS
    assert row["gpu_mem_used_mib"] == 1024.0
    assert row["gpu_mem_total_mib"] is None
    assert row["gpu_power_w"] is None
    assert row["gpu_temp_c"] is None
    out = capsys.readouterr().out
    assert "[telemetry] warning: nvidia-smi gave 3 columns, expected 6" in out


def test_a_long_row_drops_the_extra_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monitor = GpuMonitor(tmp_path)

    row = monitor._parse_row("95, 40, 1024, 2048, 61.25, 43, 7")

    assert row == dict(zip(KEYS, [95.0, 40.0, 1024.0, 2048.0, 61.25, 43.0], strict=True))
    assert "nvidia-smi gave 7 columns, expected 6" in capsys.readouterr().out


def test_the_monitor_warns_only_one_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monitor = GpuMonitor(tmp_path)

    monitor._parse_row("95, 40")
    monitor._parse_row("95, 40, 1024, 2048, 61.25, 43, 7")

    assert capsys.readouterr().out.count("warning") == 1


def _zone(root: Path, index: int, name: str, temp: str | None) -> None:
    zone = root / f"thermal_zone{index}"
    zone.mkdir(parents=True)
    (zone / "type").write_text(name + "\n")
    if temp is not None:
        (zone / "temp").write_text(temp + "\n")


def test_the_monitor_records_the_hottest_readable_zone(tmp_path: Path) -> None:
    root = tmp_path / "thermal"
    _zone(root, 0, "acpitz", "45800")
    _zone(root, 1, "gpu-thermal", "51250")
    _zone(root, 2, "hot-but-missing", None)
    _zone(root, 3, "bad-value", "not a number")
    monitor = GpuMonitor(tmp_path, thermal_dir=root)
    monitor.has_nvidia_smi = False

    row = monitor._sample_once()

    assert row["sys_temp_c"] == 51.2
    assert row["sys_temp_zone"] == "gpu-thermal"


def test_no_thermal_zone_gives_none_without_an_error(tmp_path: Path) -> None:
    monitor = GpuMonitor(tmp_path, thermal_dir=tmp_path / "missing")
    monitor.has_nvidia_smi = False

    row = monitor._sample_once()

    assert (row["sys_temp_c"], row["sys_temp_zone"]) == (None, None)
    assert _hottest_zone([("acpitz", tmp_path / "no-file")]) == (None, None)


def test_the_csv_keeps_the_old_columns_first_and_the_summary_has_temperatures(
    tmp_path: Path,
) -> None:
    monitor = GpuMonitor(tmp_path, thermal_dir=tmp_path / "missing")
    base = {"gpu_util_pct": 50.0, "gpu_mem_util_pct": 10.0, "gpu_mem_used_mib": None,
            "gpu_mem_total_mib": None, "gpu_power_w": 30.0}
    monitor.samples = [
        {"t": 1.0, **base, "gpu_temp_c": 40.0, "sys_temp_c": 44.0, "sys_temp_zone": "acpitz"},
        {"t": 2.0, **base, "gpu_temp_c": 50.0, "sys_temp_c": 60.0, "sys_temp_zone": "soc"},
    ]

    summary = monitor.stop()

    with open(tmp_path / "gpu_samples.csv", newline="") as f:
        header = next(csv.reader(f))
    assert header == [
        "gpu_mem_total_mib", "gpu_mem_used_mib", "gpu_mem_util_pct", "gpu_power_w",
        "gpu_util_pct", "t", "gpu_temp_c", "sys_temp_c", "sys_temp_zone",
    ]
    assert summary["gpu_power_avg_w"] == 30.0
    assert summary["gpu_temp_avg_c"] == 45.0
    assert summary["gpu_temp_peak_c"] == 50.0
    assert summary["sys_temp_avg_c"] == 52.0
    assert summary["sys_temp_peak_c"] == 60.0
    assert summary["sys_temp_peak_zone"] == "soc"


def test_the_monitor_records_the_busy_cpu_cores(tmp_path: Path, monkeypatch) -> None:
    stat = tmp_path / "stat"
    # user nice system idle iowait irq softirq steal: 1000 ticks in total, 200 of them busy.
    stat.write_text("cpu  100 0 100 700 100 0 0 0 0 0\ncpu0 1 2 3 4 5 6 7 8 9 10\n")
    monkeypatch.setattr(telemetry.os, "cpu_count", lambda: 20)
    monitor = GpuMonitor(tmp_path, thermal_dir=tmp_path / "missing", stat_file=stat)
    monitor.has_nvidia_smi = False

    # 1000 more ticks, 300 of them busy: 30% of 20 cores.
    stat.write_text("cpu  300 0 200 1300 200 0 0 0 0 0\n")
    assert monitor._sample_once()["cpu_busy_cores"] == 6.0
    # No new tick since the last sample, a bad file, and a missing file give None.
    assert monitor._sample_once()["cpu_busy_cores"] is None
    stat.write_text("cpu  not numbers\n")
    assert monitor._sample_once()["cpu_busy_cores"] is None
    assert telemetry._cpu_times(tmp_path / "no-file") is None


def test_the_summaries_and_the_csv_hold_the_busy_cpu_cores(tmp_path: Path) -> None:
    monitor = GpuMonitor(tmp_path, thermal_dir=tmp_path / "missing", stat_file=tmp_path / "missing")
    monitor.samples = [{"t": 1.0, "gpu_power_w": 30.0, "cpu_busy_cores": None},
                       {"t": 2.0, "gpu_power_w": 30.0, "cpu_busy_cores": 1.5},
                       {"t": 3.0, "gpu_power_w": 30.0, "cpu_busy_cores": 4.0}]
    window = telemetry._window_summary(monitor.samples, [], monitor.samples, 1.0, 3.0)
    assert (window["cpu_busy_cores_avg"], window["cpu_busy_cores_peak"]) == (2.75, 4.0)

    summary = monitor.stop()

    assert (summary["cpu_busy_cores_avg"], summary["cpu_busy_cores_peak"]) == (2.75, 4.0)
    with open(tmp_path / "gpu_samples.csv", newline="") as f:
        assert next(csv.reader(f)) == ["gpu_power_w", "t", "cpu_busy_cores"]
    assert telemetry._cpu_summary([{"t": 1.0}]) == {"cpu_busy_cores_avg": None, "cpu_busy_cores_peak": None}


def test_the_summary_holds_the_idle_baseline(tmp_path: Path) -> None:
    monitor = GpuMonitor(tmp_path, thermal_dir=tmp_path / "missing", stat_file=tmp_path / "missing")
    monitor.samples = [{"t": 1.0, "gpu_power_w": 30.0}]
    assert "idle" not in monitor.stop()  # no idle baseline: no block

    monitor.samples = [{"t": 50.0, "gpu_power_w": 30.0, "gpu_temp_c": 70.0, "cpu_busy_cores": 9.0}]
    monitor._idle_samples = [
        {"t": 10.0, "gpu_power_w": 10.0, "gpu_temp_c": 50.0, "sys_temp_c": 55.0, "sys_temp_zone": "acpitz", "cpu_busy_cores": 1.0},
        {"t": 40.0, "gpu_power_w": 12.0, "gpu_temp_c": 48.0, "sys_temp_c": 51.0, "sys_temp_zone": "acpitz", "cpu_busy_cores": 1.2},
    ]
    idle = monitor.stop()["idle"]
    # The idle block uses the idle samples only, not the run samples.
    assert (idle["num_samples"], idle["duration_s"], idle["gpu_power_avg_w"]) == (2, 30.0, 11.0)
    assert (idle["gpu_temp_avg_c"], idle["sys_temp_avg_c"], idle["sys_temp_peak_c"]) == (49.0, 53.0, 55.0)
    assert (idle["cpu_busy_cores_avg"], idle["cpu_busy_cores_peak"]) == (1.1, 1.2)

