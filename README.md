# atlas-nvml-joules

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

- **Boundary-interpolated trapezoidal integration:** Samples GPU power (W), temperature (C), VRAM (MiB), utilization (%), and optional cumulative hardware energy (`nvmlDeviceGetTotalEnergyConsumption`) on a background 20 Hz timer. Window endpoints `[t0, t1]` are linearly interpolated so `gross_joules` integrates cleanly over exact workload duration.
- **Cold-idle baseline subtraction:** `net_joules = gross_joules - cold_idle_w * wall_s`, with `net_j_per_tok = net_joules / tokens` and `gross_j_per_tok = gross_joules / tokens` when `tokens > 0`.
- **CSV trace schema:** `t_rel_s,power_w,temp_c,mem_used_mib,gpu_util_pct`.
- **Fail-closed offline CSV verifier:** `verify_csv_trace` recomputes trapezoidal gross/net Joules, net J/tok, sampling frequency, inter-sample jitter CV, and active power standard deviation directly from raw CSV rows. It rejects non-monotonic timestamps, negative power, `NaN`/`Infinity`, duplicate JSON keys, low sampling Hz, synthetic zero-jitter spacing, flatline power during active compute, and summary-to-CSV mismatches.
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
