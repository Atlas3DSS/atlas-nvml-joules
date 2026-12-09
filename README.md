# atlas-nvml-joules

## What We Cannot Say

- **Event horizon (`certifies_zero_unknowns: false`):** Passing unit tests or `verify_csv_trace` (`ok: true`) does not certify absence of unmodeled NVIDIA driver bugs, OS timer stalls, sensor drift, or undiscovered failure modes.
- **No wall-plug or whole-system energy:** NVML reports driver-level GPU board power only (`nvmlDeviceGetPowerUsage`, `nvmlDeviceGetTotalEnergyConsumption`); host CPU, DRAM, PCIe host losses, external cooling, and PSU wall-plug draw are unmeasured.
- **No live-GPU traces or hardware calibration shipped:** This repo ships Python code and CPU-only unit tests using an in-process synthetic ctypes stub (`tests/test_nvml_joules.py`) — zero live-GPU logs, cross-driver NVML audits, or wall-meter reference data.
- **No sub-interval physical exactness or drift correction:** 20 Hz trapezoidal integration misses sub-interval transients and driver-internal averaging windows, and out-of-range endpoints clamp to the nearest sample (`atlas_nvml_joules/logger.py`). Cold-idle subtraction (`gross_joules - cold_idle_w * wall_s`) assumes a stationary idle baseline across thermal/clock/fan drift and can yield negative `net_joules`.
- **No provenance or input-veracity proof:** `verify_csv_trace` (`atlas_nvml_joules/verifier.py`) audits CSV schema, trapezoidal summary agreement, and simple heuristics (`min_hz`, `dt_jitter_cv`, `active_power_sd_w`). It does not verify `hw_counter_joules` (absent from CSV), physical hardware origin, or authenticity of reported `tokens` and `cold_idle_w`.
- **Single-GPU and Linux-default boundaries:** Each logger binds one GPU (first entry of `--device` or `CUDA_VISIBLE_DEVICES`, else index `0`), and the CLI defaults to `libnvidia-ml.so.1` (`atlas_nvml_joules/nvml.py`, `cli.py`). Multi-GPU aggregation and non-Linux live bindings are outside tested scope; UUID redaction covers `query_device_info()` output only, not caller argv/env.

## What We Can Falsify

- **Stdlib-only offline execution (`not yet falsified`):** Importing `atlas_nvml_joules`, running `python3 -I -B -m unittest discover -s tests -v`, and running `verify_csv_trace` / CLI `verify` use Python 3.10+ stdlib only (`pyproject.toml` `dependencies = []`). **Kill condition:** Any third-party `ModuleNotFoundError` in an isolated stdlib-only Python 3.10+ environment (`python3 -I`).
- **Logger-to-verifier trapezoidal conservation (`not yet falsified`):** For any `[t0, t1]` (`t1 > t0`) recorded by `NvmlJoulesLogger.measure(...)` meeting active-window thresholds (`nvml_errors == 0`, `sample_hz >= min_hz`, `dt_jitter_cv > 1e-4`, `active_power_sd_w >= min_power_sd_w`), `verify_csv_trace` reproduces `wall_s`, `gross_joules`, `net_joules`, `mean_power_w`, and (if `tokens > 0`) `gross_j_per_tok` and `net_j_per_tok` within `rel_tol = 1e-3` (abs slack `5e-3` energy/time/power, `1e-4` J/tok) and returns `ok=True`. **Kill condition:** Any qualifying `measure(...)` CSV + summary pair failing with `SUMMARY_MISMATCH` or `INTEGRAL_CONSERVATION_ERR`.
- **Fail-closed rejection of malformed or tampered artifacts (`not yet falsified`):** Under default flags, `verify_csv_trace` returns `ok=False` (CLI `verify` exits `2`) on missing/empty CSVs, missing required columns (`t_rel_s`, `power_w`, `temp_c`, `mem_used_mib`), `< 2` rows, negative `power_w`, non-monotonic `t_rel_s`, non-finite CSV/JSON values (including `NaN`/`Infinity` constants or strings), duplicate JSON keys, boolean numeric fields, `sample_hz < min_hz`, `dt_jitter_cv <= 1e-4`, `active_power_sd_w < min_power_sd_w`, `nvml_errors > 0`, or out-of-tolerance summary mismatches. **Kill condition:** Any such invalid input accepted with `ok=True` or CLI exit `0` under default flags.
- **UUID omission in `query_device_info()` (`not yet falsified`):** `CtypesNvmlBackend.query_device_info()` never calls `nvmlDeviceGetUUID`, omits raw `GPU-...` UUIDs, and emits `"gpu_uuid_redacted": true`. **Kill condition:** Any `query_device_info()` dict or CLI `info` JSON containing a raw GPU UUID or `"gpu_uuid_redacted"` != `true`.
- **Clean failure without NVML (`not yet falsified`):** When `libnvidia-ml.so.1` fails to load or `nvmlInit_v2()` / handle lookup returns non-zero, `CtypesNvmlBackend.open()` returns `None`, `NvmlJoulesLogger.start()` returns `False` (`__enter__` raises `RuntimeError`), and CLI `info` / `record` output JSON and exit `2`. **Kill condition:** An unhandled ctypes crash or exit `0` from `info` / `record` on NVML init failure.

## What We Cannot Falsify

Quarantined engineering, protocol, and governance choices carrying zero weight in formal or empirical verdicts:

- **Stdlib + direct `ctypes` implementation:** Avoiding `pynvml`, `nvidia-ml-py`, and `numpy` is a portability/maintenance choice, not a claim that external bindings are less accurate.
- **Default protocol thresholds:** 20 Hz polling (`DEFAULT_SAMPLE_HZ = 20.0`), 3.0 s idle calibration, cold-idle subtraction as the definition of net Joules, and default guards (`min_hz = 15.0`, `dt_jitter_cv > 1e-4`, `min_power_sd_w = 0.2` W, `rel_tol = 1e-3`) are caller-overridable conventions.
- **Public telemetry privacy convention:** Redacting GPU UUIDs in `query_device_info()` is a publication convention, not a formal security certification.
- **License and prior-art policy:** Releasing under the [MIT License](LICENSE) and welcoming counterexamples or prior-art pointers are human governance commitments.

## Overview

Zero-dependency 20 Hz NVIDIA NVML GPU power, energy, and net-Joules-per-token logger and CSV verifier.

Requires Python 3.10+ and the standard library only (`ctypes` binding directly to `libnvidia-ml.so.1`; no `pynvml`, `nvidia-ml-py`, or `numpy`).

## 5-Line Python Embed

```python
from atlas_nvml_joules import NvmlJoulesLogger

with NvmlJoulesLogger(sample_hz=20.0) as logger:
    logger.calibrate_idle(duration_s=3.0)
    with logger.measure(tokens=512, csv_path="run.csv", summary_path="run.json") as run:
        run_workload()
    print(run.summary["net_j_per_tok"], run.summary["net_joules"])
```

## 5-Line CLI Usage

```bash
python3 -m atlas_nvml_joules info
python3 -m atlas_nvml_joules record --idle-s 3.0 --tokens 512 \
  --csv run.csv --summary run.json -- python3 workload.py
python3 -m atlas_nvml_joules verify --csv run.csv --summary run.json
```

## Measurement Model and CSV Verification

- **Boundary-interpolated trapezoidal integration:** Samples GPU power (W), temperature (C), VRAM (MiB), utilization (%), and optional cumulative hardware energy (`nvmlDeviceGetTotalEnergyConsumption`) on a background 20 Hz timer. Window endpoints `[t0, t1]` are linearly interpolated between bracketing samples (or clamped to the nearest sample if outside the polled range) to evaluate the discrete trapezoidal `gross_joules` integral over `[t0, t1]`.
- **Cold-idle baseline subtraction:** `net_joules = gross_joules - cold_idle_w * wall_s`, with `net_j_per_tok = net_joules / tokens` and `gross_j_per_tok = gross_joules / tokens` when `tokens > 0`.
- **CSV trace schema:** `t_rel_s,power_w,temp_c,mem_used_mib,gpu_util_pct`.
- **Fail-closed offline CSV verifier:** `verify_csv_trace` recomputes trapezoidal gross/net Joules, net J/tok, sampling frequency, inter-sample jitter CV, and active power standard deviation directly from raw CSV rows. Under default thresholds, it rejects non-monotonic timestamps, negative power, `NaN`/`Infinity`, duplicate JSON keys, non-finite or wrong-typed summary fields, low sampling Hz (`< min_hz`), synthetic zero-jitter spacing (`dt_jitter_cv <= 1e-4`), flatline power during active compute (`active_power_sd_w < 0.2` W), nonzero `nvml_errors`, and summary-to-CSV mismatches beyond tolerance (internal consistency checks only; see `What We Cannot Say`).
- **Hardware privacy:** `query_device_info()` reports GPU model, driver version, and live metrics with raw GPU UUIDs redacted (`gpu_uuid_redacted: true`).

## Running Tests

```bash
python3 -I -B -m unittest discover -s tests -v
```

## Scope and Limitations

NVML reports board-level GPU power sampled by the NVIDIA driver; it does not measure host CPU, DRAM, or PSU wall-plug losses. Offline CSV verification and unit tests run on CPU without a GPU; live `record` and `info` commands require `libnvidia-ml.so.1` and an NVIDIA driver.

## License

Released under the [MIT License](LICENSE).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
