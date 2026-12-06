"""20 Hz NVML GPU power, energy, and net-Joules-per-token logger (zero external dependencies)."""
from __future__ import annotations

import bisect
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from .nvml import CtypesNvmlBackend, NvmlSample

DEFAULT_SAMPLE_HZ = 20.0
TRACE_CSV_COLUMNS = ("t_rel_s", "power_w", "temp_c", "mem_used_mib", "gpu_util_pct")


def _coerce_sample(raw: NvmlSample | tuple[float, ...]) -> NvmlSample:
    if isinstance(raw, NvmlSample):
        return raw
    if isinstance(raw, tuple) and len(raw) == 4:
        return NvmlSample(
            power_w=float(raw[0]),
            temp_c=float(raw[1]),
            mem_used_mib=float(raw[2]),
            gpu_util_pct=float(raw[3]),
        )
    if isinstance(raw, tuple) and len(raw) == 5:
        return NvmlSample(
            power_w=float(raw[0]),
            temp_c=float(raw[1]),
            mem_used_mib=float(raw[2]),
            gpu_util_pct=float(raw[3]),
            total_energy_j=None if raw[4] is None else float(raw[4]),
        )
    raise ValueError("sample_fn must return NvmlSample or a 4/5-tuple")


def write_trace_csv(path: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Write boundary-inclusive NVML trace rows to a deterministic CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TRACE_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


@dataclass
class MeasurementHandle:
    """Mutable handle populated on exit from `NvmlJoulesLogger.measure(...)`."""

    tokens: int = 0
    summary: dict[str, Any] = field(default_factory=dict)
    trace_rows: list[dict[str, Any]] = field(default_factory=list)


class NvmlJoulesLogger:
    """Background 20 Hz NVML power/energy logger with cold-idle calibration and net J/tok."""

    def __init__(
        self,
        *,
        sample_hz: float = DEFAULT_SAMPLE_HZ,
        device: str | int | None = None,
        sample_fn: Callable[[], NvmlSample | tuple[float, ...]] | None = None,
        backend_factory: Callable[[], Any | None] | None = None,
    ) -> None:
        self.sample_hz = max(1.0, float(sample_hz))
        self._device = device
        self._custom_sample_fn = sample_fn
        self._backend_factory = backend_factory or (lambda: CtypesNvmlBackend.open(device=self._device))
        self._backend: Any | None = None
        self._samples: list[tuple[float, float, float, float, float, float | None]] = []
        self._ts: list[float] = []
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.active = False
        self.nvml_errors = 0
        self.cold_idle_w = 0.0
        self.cold_idle_s = 0.0
        self.cold_idle_temp_c = 0.0

    def _poll_once(self) -> NvmlSample:
        if self._custom_sample_fn is not None:
            return _coerce_sample(self._custom_sample_fn())
        if self._backend is None:
            raise RuntimeError("NVML backend is not open")
        return _coerce_sample(self._backend.read_sample())

    def _run_loop(self) -> None:
        dt = 1.0 / self.sample_hz
        while not self._stop_evt.is_set():
            ts = time.perf_counter()
            try:
                s = self._poll_once()
                with self._lock:
                    self._samples.append((ts, s.power_w, s.temp_c, s.mem_used_mib, s.gpu_util_pct, s.total_energy_j))
                    self._ts.append(ts)
            except Exception:
                with self._lock:
                    self.nvml_errors += 1
            self._stop_evt.wait(dt)

    def start(self) -> bool:
        """Open NVML (unless custom sample_fn is given) and start the background polling thread."""
        if self._custom_sample_fn is None:
            self._backend = self._backend_factory()
            if self._backend is None:
                self.active = False
                return False
        self._stop_evt.clear()
        ts = time.perf_counter()
        s = self._poll_once()
        with self._lock:
            self._samples.append((ts, s.power_w, s.temp_c, s.mem_used_mib, s.gpu_util_pct, s.total_energy_j))
            self._ts.append(ts)
        self.active = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop polling and cleanly shut down the NVML handle."""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self.active = False

    def __enter__(self) -> "NvmlJoulesLogger":
        if not self.start():
            raise RuntimeError("failed to initialize NVML backend (libnvidia-ml.so.1 unavailable)")
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def latest_temp_c(self) -> float:
        with self._lock:
            return float(self._samples[-1][2]) if self._samples else 0.0

    def calibrate_idle(self, duration_s: float = 3.0) -> dict[str, float]:
        """Measure cold-idle GPU baseline power (W) and temperature (C) over `duration_s`."""
        dur = max(0.05, float(duration_s))
        t0 = time.perf_counter()
        time.sleep(dur)
        t1 = time.perf_counter()
        st = self.window_stats(t0, t1, wait_post=True)
        self.cold_idle_w = float(st["mean_power_w"])
        self.cold_idle_s = float(st["wall_s"])
        self.cold_idle_temp_c = float(st["mean_temp_c"])
        return {
            "cold_idle_w": round(self.cold_idle_w, 3),
            "cold_idle_s": round(self.cold_idle_s, 4),
            "cold_idle_temp_c": round(self.cold_idle_temp_c, 2),
            "sample_hz": round(float(st["sample_hz"]), 3),
        }

    def wait_for_cooldown(self, max_temp_c: float, *, max_wait_s: float = 30.0, poll_s: float = 0.05) -> dict[str, Any]:
        """Wait until GPU temperature drops to or below `max_temp_c`, bounded by `max_wait_s`."""
        t0 = time.perf_counter()
        cur = self.latest_temp_c()
        while cur > max_temp_c and (time.perf_counter() - t0) < max_wait_s:
            time.sleep(poll_s)
            cur = self.latest_temp_c()
        return {
            "waited_s": round(time.perf_counter() - t0, 3),
            "final_temp_c": round(cur, 2),
            "target_max_temp_c": round(float(max_temp_c), 2),
            "cooled_ok": cur <= max_temp_c,
        }

    def wait_for_post_sample(self, t1: float, timeout_s: float = 0.25) -> bool:
        if not self.active:
            return False
        deadline = time.perf_counter() + max(0.01, float(timeout_s))
        while time.perf_counter() < deadline:
            with self._lock:
                if self._samples and self._samples[-1][0] >= t1:
                    return True
            time.sleep(0.01)
        return False

    def elapsed_net_joules_since(self, t0: float) -> float:
        """Return live net Joules above cold-idle baseline since `t0`."""
        st = self.window_stats(t0, time.perf_counter(), wait_post=False)
        return max(0.0, float(st["net_joules"]))

    def window_stats(
        self,
        t0: float,
        t1: float,
        *,
        tokens: int = 0,
        wait_post: bool = True,
    ) -> dict[str, Any]:
        """Integrate trapezoidal gross/net Joules and net J/tok over exact [t0, t1] window."""
        if wait_post and self.active:
            self.wait_for_post_sample(t1)
        with self._lock:
            pts = list(self._samples)
            ts_list = list(self._ts)
            err_cnt = int(self.nvml_errors)
        if len(pts) < 2 or t1 <= t0:
            return {
                "wall_s": 0.0,
                "tokens": int(tokens),
                "tok_per_s": 0.0,
                "cold_idle_w": round(self.cold_idle_w, 4),
                "cold_idle_s": round(self.cold_idle_s, 4),
                "gross_joules": 0.0,
                "net_joules": 0.0,
                "gross_j_per_tok": None,
                "net_j_per_tok": None,
                "hw_counter_joules": None,
                "mean_power_w": 0.0,
                "active_power_sd_w": 0.0,
                "mean_temp_c": 0.0,
                "start_temp_c": 0.0,
                "peak_vram_mib": 0.0,
                "n_samples": 0,
                "sample_hz": 0.0,
                "dt_jitter_cv": 0.0,
                "integral_rel_err": 0.0,
                "nvml_errors": err_cnt,
                "trace_rows": [],
            }

        def _interp(target_t: float) -> tuple[float, float, float, float, float | None]:
            if target_t <= ts_list[0]:
                p = pts[0]
                return p[1], p[2], p[3], p[4], p[5]
            if target_t >= ts_list[-1]:
                p = pts[-1]
                return p[1], p[2], p[3], p[4], p[5]
            idx = bisect.bisect_right(ts_list, target_t) - 1
            ta, wa, tempa, ma, ua, ea = pts[idx]
            tb, wb, tempb, mb, ub, eb = pts[idx + 1]
            frac = (target_t - ta) / max(1.0e-12, tb - ta)
            e_interp = (ea + frac * (eb - ea)) if (ea is not None and eb is not None) else None
            return (
                wa + frac * (wb - wa),
                tempa + frac * (tempb - tempa),
                ma + frac * (mb - ma),
                ua + frac * (ub - ua),
                e_interp,
            )

        w0, temp0, m0, u0, e0 = _interp(t0)
        w1, temp1, m1, u1, e1 = _interp(t1)
        lo_i = bisect.bisect_right(ts_list, t0)
        hi_i = bisect.bisect_left(ts_list, t1)
        interior = pts[lo_i:hi_i]
        win = [(t0, w0, temp0, m0, u0, e0), *interior, (t1, w1, temp1, m1, u1, e1)]

        gross_j = 0.0
        for i in range(len(win) - 1):
            gross_j += 0.5 * (win[i][1] + win[i + 1][1]) * (win[i + 1][0] - win[i][0])
        dur = max(1.0e-9, t1 - t0)
        mean_w = gross_j / dur
        net_j = gross_j - self.cold_idle_w * dur
        hw_j = round(e1 - e0, 4) if (e0 is not None and e1 is not None and e1 >= e0) else None

        dts = [interior[i][0] - interior[i - 1][0] for i in range(1, len(interior))]
        if len(dts) >= 2:
            mean_dt = sum(dts) / float(len(dts))
            dt_sd = math.sqrt(sum((d - mean_dt) ** 2 for d in dts) / float(len(dts) - 1))
            dt_cv = (dt_sd / mean_dt) if mean_dt > 0.0 else 0.0
        else:
            dt_cv = 0.0

        watts_in = [p[1] for p in interior] if len(interior) >= 2 else [p[1] for p in win]
        mu_w = sum(watts_in) / float(len(watts_in))
        pwr_sd = (
            math.sqrt(sum((w - mu_w) ** 2 for w in watts_in) / float(len(watts_in) - 1))
            if len(watts_in) >= 2
            else 0.0
        )
        integral_rel_err = abs(gross_j - mean_w * dur) / max(1.0e-12, gross_j)
        hz = float(len(interior)) / dur
        tok_n = int(tokens)
        gross_j_per_tok = round(gross_j / float(tok_n), 6) if tok_n > 0 else None
        net_j_per_tok = round(net_j / float(tok_n), 6) if tok_n > 0 else None
        tok_per_s = round(float(tok_n) / dur, 3) if tok_n > 0 else 0.0

        # Emit boundary-inclusive trace rows so offline CSV verification reproduces gross_joules exactly.
        trace_rows = [
            {
                "t_rel_s": round(p[0] - t0, 6),
                "power_w": round(p[1], 4),
                "temp_c": round(p[2], 2),
                "mem_used_mib": round(p[3], 2),
                "gpu_util_pct": round(p[4], 2),
            }
            for p in win
        ]
        return {
            "wall_s": round(dur, 4),
            "tokens": tok_n,
            "tok_per_s": tok_per_s,
            "cold_idle_w": round(self.cold_idle_w, 4),
            "cold_idle_s": round(self.cold_idle_s, 4),
            "gross_joules": round(gross_j, 4),
            "net_joules": round(net_j, 4),
            "gross_j_per_tok": gross_j_per_tok,
            "net_j_per_tok": net_j_per_tok,
            "hw_counter_joules": hw_j,
            "mean_power_w": round(mean_w, 3),
            "active_power_sd_w": round(pwr_sd, 4),
            "mean_temp_c": round(sum(p[2] for p in win) / float(len(win)), 2),
            "start_temp_c": round(temp0, 2),
            "peak_vram_mib": round(max(p[3] for p in win), 2),
            "n_samples": len(interior),
            "sample_hz": round(hz, 3),
            "dt_jitter_cv": round(dt_cv, 6),
            "integral_rel_err": round(integral_rel_err, 8),
            "nvml_errors": err_cnt,
            "trace_rows": trace_rows,
        }

    @contextmanager
    def measure(
        self,
        *,
        tokens: int = 0,
        csv_path: str | Path | None = None,
        summary_path: str | Path | None = None,
    ) -> Iterator[MeasurementHandle]:
        """Context manager measuring one workload window and optionally writing CSV + summary JSON."""
        handle = MeasurementHandle(tokens=int(tokens))
        t0 = time.perf_counter()
        try:
            yield handle
        finally:
            t1 = time.perf_counter()
            stats = self.window_stats(t0, t1, tokens=handle.tokens, wait_post=True)
            trace_rows = stats.pop("trace_rows")
            handle.trace_rows = trace_rows
            handle.summary = stats
            if csv_path is not None:
                write_trace_csv(csv_path, trace_rows)
            if summary_path is not None:
                sp = Path(summary_path)
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
