#!/usr/bin/env python3
"""Zero-mock, zero-pragma CPU stdlib tests for atlas-nvml-joules."""
from __future__ import annotations

import contextlib
import ctypes
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atlas_nvml_joules import (
    CtypesNvmlBackend,
    NvmlJoulesLogger,
    NvmlSample,
    audit_window,
    cli,
    loads_json_strict,
    recompute_csv_trace,
    verify_csv_trace,
    write_trace_csv,
)


class _SyntheticNvmlLib:
    """In-process ctypes-compatible NVML C-API stub for deterministic CPU tests (zero mocks)."""

    def __init__(
        self,
        *,
        init_rc: int = 0,
        handle_rc: int = 0,
        read_rc: int = 0,
        energy_rc: int = 0,
        has_energy_fn: bool = True,
        base_power_mw: int = 120000,
        temp_c: int = 52,
    ) -> None:
        self.init_rc = init_rc
        self.handle_rc = handle_rc
        self.read_rc = read_rc
        self.energy_rc = energy_rc
        self.base_power_mw = base_power_mw
        self.temp_c = temp_c
        self.calls = 0
        self.shutdown_count = 0
        self.energy_mj = 1_000_000
        if has_energy_fn:
            self.nvmlDeviceGetTotalEnergyConsumption = self._get_total_energy

    def nvmlInit_v2(self) -> int:
        return self.init_rc

    def nvmlShutdown(self) -> int:
        self.shutdown_count += 1
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, idx: ctypes.c_uint, out_ptr: Any) -> int:
        if self.handle_rc != 0:
            return self.handle_rc
        out_ptr._obj.value = 100 + int(idx.value)
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid_bytes: bytes, out_ptr: Any) -> int:
        if self.handle_rc != 0:
            return self.handle_rc
        out_ptr._obj.value = 999
        return 0

    def nvmlDeviceGetPowerUsage(self, _handle: Any, out_ptr: Any) -> int:
        self.calls += 1
        if self.read_rc != 0:
            return self.read_rc
        # Realistic deterministic power ripple (+/- 6 W) around base_power_mw.
        delta = ((self.calls % 5) - 2) * 3000
        out_ptr._obj.value = max(1000, self.base_power_mw + delta)
        self.energy_mj += max(1000, self.base_power_mw + delta) // 20
        return 0

    def nvmlDeviceGetTemperature(self, _handle: Any, _sensor: Any, out_ptr: Any) -> int:
        out_ptr._obj.value = max(25, self.temp_c - min(self.calls, 2))
        return self.read_rc

    def nvmlDeviceGetMemoryInfo(self, _handle: Any, out_ptr: Any) -> int:
        mem = out_ptr._obj
        mem.total = 32 * 1024 * 1024 * 1024
        mem.used = 8 * 1024 * 1024 * 1024
        mem.free = mem.total - mem.used
        return self.read_rc

    def nvmlDeviceGetUtilizationRates(self, _handle: Any, out_ptr: Any) -> int:
        util = out_ptr._obj
        util.gpu = 88
        util.memory = 45
        return self.read_rc

    def _get_total_energy(self, _handle: Any, out_ptr: Any) -> int:
        if self.energy_rc != 0:
            return self.energy_rc
        out_ptr._obj.value = self.energy_mj
        return 0

    def nvmlDeviceGetName(self, _handle: Any, buf: Any, _length: int) -> int:
        buf.value = b"Synthetic-GPU-32GB"
        return 0

    def nvmlSystemGetDriverVersion(self, buf: Any, _length: int) -> int:
        buf.value = b"580.00.01"
        return 0


class TestCtypesNvmlBackend(unittest.TestCase):
    def test_open_index_uuid_info_energy_and_error_paths(self) -> None:
        lib_ok = _SyntheticNvmlLib()
        b_idx = CtypesNvmlBackend.open(device=0, loader=lambda _p: lib_ok)
        assert b_idx is not None
        info = b_idx.query_device_info()
        self.assertTrue(info["nvml_available"])
        self.assertTrue(info["gpu_uuid_redacted"])
        self.assertEqual(info["gpu_model"], "Synthetic-GPU-32GB")
        self.assertEqual(info["driver_version"], "580.00.01")
        self.assertTrue(info["energy_counter_supported"])
        sample = b_idx.read_sample()
        self.assertGreater(sample.power_w, 100.0)
        self.assertIsNotNone(sample.total_energy_j)
        b_idx.close()
        b_idx.close()  # idempotent
        self.assertEqual(lib_ok.shutdown_count, 1)

        # UUID selection and default device path
        lib_uuid = _SyntheticNvmlLib(has_energy_fn=False)
        b_uuid = CtypesNvmlBackend.open(device="GPU-00000000-0000-0000-0000-000000000000", loader=lambda _p: lib_uuid)
        assert b_uuid is not None
        self.assertIsNone(b_uuid.read_total_energy_j())
        b_uuid.close()

        lib_def = _SyntheticNvmlLib(energy_rc=3)
        b_def = CtypesNvmlBackend.open(device="", loader=lambda _p: lib_def)
        assert b_def is not None
        self.assertIsNone(b_def.read_total_energy_j())
        b_def.close()

        # Failure modes return None or raise cleanly.
        self.assertIsNone(CtypesNvmlBackend.open(lib_path="/nonexistent/libnvidia-ml.so.99"))
        self.assertIsNone(CtypesNvmlBackend.open(loader=lambda _p: _SyntheticNvmlLib(init_rc=1)))
        lib_bad_h = _SyntheticNvmlLib(handle_rc=2)
        self.assertIsNone(CtypesNvmlBackend.open(device="0", loader=lambda _p: lib_bad_h))
        self.assertEqual(lib_bad_h.shutdown_count, 1)

        b_err = CtypesNvmlBackend.open(device=0, loader=lambda _p: _SyntheticNvmlLib(read_rc=5))
        assert b_err is not None
        with self.assertRaises(RuntimeError):
            b_err.read_sample()
        b_err.close()


class TestLoggerVerifierAndCli(unittest.TestCase):
    def test_20hz_logger_idle_measure_cooldown_and_csv_roundtrip(self) -> None:
        tr_fn = sys.gettrace()
        if tr_fn is not None:
            threading.settrace(tr_fn)
        try:
            state = {"phase": "idle", "n": 0}

            def _sampler() -> tuple[float, float, float, float, float]:
                state["n"] += 1
                if state["phase"] == "idle":
                    w = 35.0 + (state["n"] % 3) * 0.4
                    temp = 40.0
                else:
                    w = 215.0 + ((state["n"] % 5) - 2) * 4.5
                    temp = 58.0 if state["n"] < 2 else 45.0
                return (w, temp, 4096.0, 92.0, 100.0 + state["n"] * 2.5)

            with tempfile.TemporaryDirectory(prefix="anj_log_") as td:
                root = Path(td)
                csv_p = root / "run.csv"
                sum_p = root / "run.json"

                with NvmlJoulesLogger(sample_hz=40.0, sample_fn=_sampler) as logger:
                    idle = logger.calibrate_idle(duration_s=0.18)
                    self.assertGreater(idle["cold_idle_w"], 30.0)
                    self.assertGreater(idle["sample_hz"], 15.0)

                    state["phase"] = "active"
                    with logger.measure(tokens=200, csv_path=csv_p, summary_path=sum_p) as run:
                        t_mark = time.perf_counter()
                        time.sleep(0.25)
                        live_j = logger.elapsed_net_joules_since(t_mark)
                        self.assertGreater(live_j, 0.0)

                    cd = logger.wait_for_cooldown(max_temp_c=50.0, max_wait_s=0.3, poll_s=0.02)
                    self.assertTrue(cd["cooled_ok"])

                self.assertTrue(csv_p.is_file())
                self.assertTrue(sum_p.is_file())
                self.assertGreater(run.summary["gross_joules"], run.summary["net_joules"])
                self.assertGreater(run.summary["net_joules"], 20.0)
                self.assertGreater(run.summary["net_j_per_tok"], 0.0)
                self.assertIsNotNone(run.summary["hw_counter_joules"])

                # Offline CSV verifier cross-checks raw CSV against JSON summary.
                vres = verify_csv_trace(csv_p, summary_path=sum_p, min_hz=15.0, min_cold_idle_s=0.1)
                self.assertTrue(vres.ok, vres.violations)
                self.assertEqual(vres.n_rows, len(run.trace_rows))
                self.assertIn("recomputed", vres.to_dict())

                # Tampering JSON summary breaks verification fail-closed.
                bad_sum = root / "bad_summary.json"
                tampered = json.loads(sum_p.read_text(encoding="utf-8"))
                tampered["net_joules"] = round(tampered["net_joules"] * 0.25, 4)
                tampered["net_j_per_tok"] = 0.0001
                bad_sum.write_text(json.dumps(tampered), encoding="utf-8")
                vres_bad = verify_csv_trace(csv_p, summary_path=bad_sum, min_hz=15.0)
                self.assertFalse(vres_bad.ok)
                self.assertTrue(any("SUMMARY_MISMATCH:net_joules" in v for v in vres_bad.violations))
                self.assertTrue(any("SUMMARY_MISMATCH:net_j_per_tok" in v for v in vres_bad.violations))
        finally:
            if tr_fn is not None:
                threading.settrace(None)

    def test_logger_edge_cases_and_error_accounting(self) -> None:
        tr_fn = sys.gettrace()
        if tr_fn is not None:
            threading.settrace(tr_fn)
        try:
            # Failing backend factory causes __enter__ to raise RuntimeError.
            with self.assertRaises(RuntimeError):
                with NvmlJoulesLogger(backend_factory=lambda: None):
                    pass

            # Empty/stopped logger returns safe zero stats and False for wait_for_post_sample.
            idle_logger = NvmlJoulesLogger(sample_fn=lambda: (50.0, 40.0, 100.0, 10.0))
            self.assertEqual(idle_logger.latest_temp_c(), 0.0)
            self.assertFalse(idle_logger.wait_for_post_sample(time.perf_counter(), timeout_s=0.02))
            empty_st = idle_logger.window_stats(10.0, 9.0, tokens=10)
            self.assertEqual(empty_st["n_samples"], 0)
            with self.assertRaises(RuntimeError):
                idle_logger._backend = None
                idle_logger._custom_sample_fn = None
                idle_logger._poll_once()

            # 4-tuple, NvmlSample, invalid sample, and polling exception counting.
            calls = {"c": 0}

            def _flaky_sampler() -> Any:
                calls["c"] += 1
                if calls["c"] == 1:
                    return (80.0, 42.0, 512.0, 20.0)
                if calls["c"] == 2:
                    raise RuntimeError("transient nvml fault")
                if calls["c"] == 3:
                    return "invalid-sample-shape"
                return NvmlSample(85.0 + calls["c"], 43.0, 512.0, 25.0)

            lg = NvmlJoulesLogger(sample_hz=50.0, sample_fn=_flaky_sampler)
            self.assertTrue(lg.start())
            time.sleep(0.12)
            # Exercise wait_for_post_sample timeout branch on far-future timestamp.
            self.assertFalse(lg.wait_for_post_sample(time.perf_counter() + 60.0, timeout_s=0.02))
            # Exercise window_stats boundary clamping (t0 before first sample, t1 after last sample).
            st_clamp = lg.window_stats(0.0, time.perf_counter() + 5.0, wait_post=False)
            self.assertGreaterEqual(st_clamp["nvml_errors"], 2)
            lg.stop()
        finally:
            if tr_fn is not None:
                threading.settrace(None)

    def test_verifier_failure_modes_and_strict_json(self) -> None:
        with self.assertRaises(ValueError):
            loads_json_strict('{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            loads_json_strict('{"a":NaN}')

        aud_fail = audit_window(
            {
                "sample_hz": 5.0,
                "cold_idle_s": 1.0,
                "nvml_errors": 2,
                "integral_rel_err": 0.5,
                "dt_jitter_cv": 0.0,
                "active_power_sd_w": 0.0,
                "net_joules": 50.0,
            },
            min_hz=15.0,
            min_cold_idle_s=3.0,
            active_compute=True,
            target_net_joules=100.0,
        )
        self.assertFalse(aud_fail["passed"])
        self.assertGreaterEqual(len(aud_fail["violations"]), 6)

        with tempfile.TemporaryDirectory(prefix="anj_ver_") as td:
            root = Path(td)
            self.assertFalse(verify_csv_trace(root / "missing.csv").ok)

            # Empty CSV, missing column, negative power, non-monotonic time, NaN, single row.
            for name, content in (
                ("empty.csv", ""),
                ("bad_hdr.csv", "t_rel_s,power_w\n0.0,100.0\n0.1,100.0\n"),
                ("neg_p.csv", "t_rel_s,power_w,temp_c,mem_used_mib\n0.0,-1.0,40,100\n0.1,10.0,40,100\n"),
                ("non_mono.csv", "t_rel_s,power_w,temp_c,mem_used_mib\n0.1,10.0,40,100\n0.1,12.0,40,100\n"),
                ("nan_p.csv", "t_rel_s,power_w,temp_c,mem_used_mib\n0.0,NaN,40,100\n0.1,12.0,40,100\n"),
                ("blank_p.csv", "t_rel_s,power_w,temp_c,mem_used_mib\n0.0,,40,100\n0.1,12.0,40,100\n"),
                ("one_row.csv", "t_rel_s,power_w,temp_c,mem_used_mib\n0.0,10.0,40,100\n"),
            ):
                p = root / name
                p.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    recompute_csv_trace(p)

            # Valid 2-row CSV with summary edge cases (missing summary, bad JSON, non-dict, missing fields).
            good_csv = write_trace_csv(
                root / "good.csv",
                [
                    {"t_rel_s": 0.0, "power_w": 100.0, "temp_c": 50.0, "mem_used_mib": 1000.0, "gpu_util_pct": 80.0},
                    {"t_rel_s": 0.04, "power_w": 120.0, "temp_c": 51.0, "mem_used_mib": 1000.0, "gpu_util_pct": 85.0},
                    {"t_rel_s": 0.095, "power_w": 110.0, "temp_c": 51.0, "mem_used_mib": 1000.0, "gpu_util_pct": 85.0},
                    {"t_rel_s": 0.14, "power_w": 130.0, "temp_c": 52.0, "mem_used_mib": 1000.0, "gpu_util_pct": 90.0},
                    {"t_rel_s": 0.20, "power_w": 115.0, "temp_c": 52.0, "mem_used_mib": 1000.0, "gpu_util_pct": 90.0},
                ],
            )
            self.assertFalse(verify_csv_trace(good_csv, summary_path=root / "absent.json").ok)
            bad_js = root / "dup.json"
            bad_js.write_text('{"wall_s":1,"wall_s":2}', encoding="utf-8")
            self.assertFalse(verify_csv_trace(good_csv, summary_path=bad_js).ok)
            arr_js = root / "arr.json"
            arr_js.write_text("[1,2]", encoding="utf-8")
            self.assertFalse(verify_csv_trace(good_csv, summary_path=arr_js).ok)
            empty_js = root / "empty.json"
            empty_js.write_text('{"tokens": 10}', encoding="utf-8")
            miss_res = verify_csv_trace(good_csv, summary_path=empty_js, min_hz=5.0)
            self.assertFalse(miss_res.ok)
            self.assertTrue(any("SUMMARY_MISSING_FIELD" in v for v in miss_res.violations))

            # Regression test: quoted JSON strings ("NaN"/"Infinity"), bools, and non-finite floats must fail closed.
            nan_audit = audit_window(
                {
                    "sample_hz": "NaN",
                    "cold_idle_s": "NaN",
                    "nvml_errors": True,
                    "integral_rel_err": "NaN",
                    "dt_jitter_cv": "NaN",
                    "active_power_sd_w": float("nan"),
                    "net_joules": "Infinity",
                },
                min_hz=15.0,
                min_cold_idle_s=1.0,
                active_compute=True,
                target_net_joules=10.0,
            )
            self.assertFalse(nan_audit["passed"])
            self.assertEqual(len(nan_audit["violations"]), 7)

            base_recomp = recompute_csv_trace(good_csv, cold_idle_w=30.0, tokens=10)
            for field_name, bad_val in (
                ("cold_idle_w", "NaN"),
                ("tokens", True),
                ("net_joules", "NaN"),
                ("gross_joules", "Infinity"),
                ("mean_power_w", True),
                ("net_j_per_tok", "NaN"),
                ("cold_idle_s", "NaN"),
                ("nvml_errors", "0"),
            ):
                bad_sum = dict(base_recomp)
                bad_sum["cold_idle_s"] = 3.0
                bad_sum["nvml_errors"] = 0
                bad_sum[field_name] = bad_val
                sp = root / f"bad_{field_name}.json"
                sp.write_text(json.dumps(bad_sum), encoding="utf-8")
                vres_q = verify_csv_trace(good_csv, summary_path=sp, min_hz=5.0)
                self.assertFalse(vres_q.ok, f"{field_name}={bad_val!r} should fail closed")

    def test_cli_info_record_and_verify(self) -> None:
        tr_fn = sys.gettrace()
        if tr_fn is not None:
            threading.settrace(tr_fn)
        try:
            with tempfile.TemporaryDirectory(prefix="anj_cli_") as td:
                root = Path(td)
                csv_p = root / "cli.csv"
                sum_p = root / "cli.json"

                def _make_backend() -> CtypesNvmlBackend:
                    b = CtypesNvmlBackend.open(device=0, loader=lambda _p: _SyntheticNvmlLib())
                    assert b is not None
                    return b

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_info = cli.main(["info"], backend_factory=_make_backend)
                self.assertEqual(rc_info, 0)
                self.assertTrue(json.loads(buf.getvalue())["gpu_uuid_redacted"])

                buf_no = io.StringIO()
                with contextlib.redirect_stdout(buf_no):
                    rc_no = cli.main(["info"], backend_factory=lambda: None)
                self.assertEqual(rc_no, 2)

                buf_nocmd = io.StringIO()
                with contextlib.redirect_stdout(buf_nocmd):
                    rc_nocmd = cli.main(["record", "--csv", str(csv_p)], backend_factory=_make_backend)
                self.assertEqual(rc_nocmd, 2)

                buf_nob = io.StringIO()
                with contextlib.redirect_stdout(buf_nob):
                    rc_nob = cli.main(
                        ["record", "--csv", str(csv_p), "--", sys.executable, "-c", "pass"],
                        backend_factory=lambda: None,
                    )
                self.assertEqual(rc_nob, 2)

                buf_rec = io.StringIO()
                with contextlib.redirect_stdout(buf_rec):
                    rc_rec = cli.main(
                        [
                            "record",
                            "--hz",
                            "40",
                            "--idle-s",
                            "0.12",
                            "--tokens",
                            "128",
                            "--csv",
                            str(csv_p),
                            "--summary",
                            str(sum_p),
                            "--",
                            sys.executable,
                            "-c",
                            "import time; time.sleep(0.22)",
                        ],
                        backend_factory=_make_backend,
                    )
                self.assertEqual(rc_rec, 0, buf_rec.getvalue())
                rec_out = json.loads(buf_rec.getvalue())
                self.assertEqual(rec_out["command_returncode"], 0)
                self.assertGreater(rec_out["gross_joules"], 0.0)

                buf_ver = io.StringIO()
                with contextlib.redirect_stdout(buf_ver):
                    rc_ver = cli.main(
                        ["verify", "--csv", str(csv_p), "--summary", str(sum_p), "--min-hz", "15"]
                    )
                self.assertEqual(rc_ver, 0, buf_ver.getvalue())
                self.assertTrue(json.loads(buf_ver.getvalue())["ok"])

                buf_vbad = io.StringIO()
                with contextlib.redirect_stdout(buf_vbad):
                    rc_vbad = cli.main(["verify", "--csv", str(root / "missing.csv")])
                self.assertEqual(rc_vbad, 2)
        finally:
            if tr_fn is not None:
                threading.settrace(None)


if __name__ == "__main__":
    unittest.main()
