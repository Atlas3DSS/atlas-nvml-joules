"""Standalone CSV trace recomputation and telemetry conservation verifier (zero external deps)."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

REQUIRED_CSV_COLUMNS = ("t_rel_s", "power_w", "temp_c", "mem_used_mib")


def loads_json_strict(raw: str | bytes) -> Any:
    """Parse JSON while rejecting duplicate object keys and NaN/Infinity constants."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key rejected: {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {tok!r}")

    return json.loads(text, object_pairs_hook=_no_dups, parse_constant=_reject_const)


def _parse_finite(raw: str | None, label: str, row_idx: int) -> float:
    if raw is None or not raw.strip():
        raise ValueError(f"row {row_idx}: missing {label}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"row {row_idx}: non-finite {label}={raw!r}")
    return val


def _strict_finite_number(val: Any) -> float | None:
    """Accept only finite int/float (reject str such as 'NaN', bool, None, or non-finite float)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _strict_int(val: Any) -> int | None:
    """Accept only strict Python int (reject bool, float, str, None)."""
    return val if type(val) is int else None


@dataclass(frozen=True)
class CsvVerificationResult:
    """Structured outcome of recomputing and auditing an NVML CSV trace."""

    ok: bool
    n_rows: int
    recomputed: dict[str, Any]
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recompute_csv_trace(
    csv_path: str | Path,
    *,
    cold_idle_w: float = 0.0,
    tokens: int = 0,
) -> dict[str, Any]:
    """Recompute trapezoidal gross/net Joules, net J/tok, Hz, jitter CV, and power SD from raw CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV trace not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("CSV trace is empty or missing header")
        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"CSV trace missing required columns: {missing_cols}")

        pts: list[tuple[float, float, float, float]] = []
        for idx, row in enumerate(reader, start=1):
            t_s = _parse_finite(row.get("t_rel_s"), "t_rel_s", idx)
            p_w = _parse_finite(row.get("power_w"), "power_w", idx)
            temp_c = _parse_finite(row.get("temp_c"), "temp_c", idx)
            mem_mib = _parse_finite(row.get("mem_used_mib"), "mem_used_mib", idx)
            if p_w < 0.0:
                raise ValueError(f"row {idx}: negative power_w={p_w}")
            if pts and t_s <= pts[-1][0]:
                raise ValueError(f"row {idx}: non-monotonic timestamp {t_s} <= {pts[-1][0]}")
            pts.append((t_s, p_w, temp_c, mem_mib))

    if len(pts) < 2:
        raise ValueError("CSV trace requires at least 2 timestamped rows")

    gross_j = 0.0
    for i in range(len(pts) - 1):
        gross_j += 0.5 * (pts[i][1] + pts[i + 1][1]) * (pts[i + 1][0] - pts[i][0])

    wall_s = pts[-1][0] - pts[0][0]
    mean_w = gross_j / wall_s
    net_j = gross_j - float(cold_idle_w) * wall_s

    # Interior rows correspond to actual polled samples when endpoints are interpolated boundaries.
    interior = pts[1:-1] if len(pts) >= 4 else pts
    dts = [interior[i][0] - interior[i - 1][0] for i in range(1, len(interior))]
    if len(dts) >= 2:
        mean_dt = sum(dts) / float(len(dts))
        dt_sd = math.sqrt(sum((d - mean_dt) ** 2 for d in dts) / float(len(dts) - 1))
        dt_cv = (dt_sd / mean_dt) if mean_dt > 0.0 else 0.0
    else:
        dt_cv = 0.0

    watts = [p[1] for p in interior]
    mu_w = sum(watts) / float(len(watts))
    pwr_sd = (
        math.sqrt(sum((w - mu_w) ** 2 for w in watts) / float(len(watts) - 1))
        if len(watts) >= 2
        else 0.0
    )
    sample_hz = float(len(interior)) / wall_s
    integral_rel_err = abs(gross_j - mean_w * wall_s) / max(1.0e-12, gross_j)

    tok_n = int(tokens)
    gross_j_per_tok = round(gross_j / float(tok_n), 6) if tok_n > 0 else None
    net_j_per_tok = round(net_j / float(tok_n), 6) if tok_n > 0 else None
    tok_per_s = round(float(tok_n) / wall_s, 3) if tok_n > 0 else 0.0

    return {
        "n_rows": len(pts),
        "n_samples": len(interior),
        "wall_s": round(wall_s, 4),
        "tokens": tok_n,
        "tok_per_s": tok_per_s,
        "cold_idle_w": round(float(cold_idle_w), 4),
        "gross_joules": round(gross_j, 4),
        "net_joules": round(net_j, 4),
        "gross_j_per_tok": gross_j_per_tok,
        "net_j_per_tok": net_j_per_tok,
        "mean_power_w": round(mean_w, 3),
        "active_power_sd_w": round(pwr_sd, 4),
        "mean_temp_c": round(sum(p[2] for p in pts) / float(len(pts)), 2),
        "peak_vram_mib": round(max(p[3] for p in pts), 2),
        "sample_hz": round(sample_hz, 3),
        "dt_jitter_cv": round(dt_cv, 6),
        "integral_rel_err": round(integral_rel_err, 8),
    }


def audit_window(
    stats: dict[str, Any],
    *,
    min_hz: float = 15.0,
    min_cold_idle_s: float = 0.0,
    active_compute: bool = True,
    min_power_sd_w: float = 0.2,
    require_nonzero_jitter: bool = True,
    target_net_joules: float | None = None,
    target_rel_tol: float = 0.01,
) -> dict[str, Any]:
    """Check NVML telemetry conservation and anti-synthetic-trace invariants."""
    violations: list[str] = []

    hz = _strict_finite_number(stats.get("sample_hz", 0.0))
    if hz is None:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:sample_hz:{stats.get('sample_hz')!r}")
    elif hz < min_hz:
        violations.append(f"SAMPLE_HZ_LOW:{hz}")

    idle_s = _strict_finite_number(stats.get("cold_idle_s", 0.0))
    if idle_s is None:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:cold_idle_s:{stats.get('cold_idle_s')!r}")
    elif min_cold_idle_s > 0.0 and idle_s < min_cold_idle_s:
        violations.append(f"COLD_IDLE_SHORT:{idle_s}")

    nvml_err = _strict_int(stats.get("nvml_errors", 0))
    if nvml_err is None or nvml_err < 0:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:nvml_errors:{stats.get('nvml_errors')!r}")
    elif nvml_err > 0:
        violations.append(f"NVML_ERRORS:{nvml_err}")

    int_err = _strict_finite_number(stats.get("integral_rel_err", 1.0))
    if int_err is None:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:integral_rel_err:{stats.get('integral_rel_err')!r}")
    elif int_err > 1.0e-3:
        violations.append(f"INTEGRAL_CONSERVATION_ERR:{int_err}")

    dt_cv = _strict_finite_number(stats.get("dt_jitter_cv", 0.0))
    if dt_cv is None:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:dt_jitter_cv:{stats.get('dt_jitter_cv')!r}")
    elif require_nonzero_jitter and dt_cv <= 1.0e-4:
        violations.append(f"SYNTHETIC_ZERO_JITTER:{dt_cv}")

    pwr_sd = _strict_finite_number(stats.get("active_power_sd_w", 0.0))
    if pwr_sd is None:
        violations.append(f"NON_FINITE_OR_BAD_TYPE:active_power_sd_w:{stats.get('active_power_sd_w')!r}")
    elif active_compute and pwr_sd < min_power_sd_w:
        violations.append(f"FLATLINE_POWER_SD:{pwr_sd}")

    rel_e: float | None = None
    if target_net_joules is not None and target_net_joules > 0.0:
        net_j = _strict_finite_number(stats.get("net_joules", 0.0))
        if net_j is None:
            violations.append(f"NON_FINITE_OR_BAD_TYPE:net_joules:{stats.get('net_joules')!r}")
        else:
            rel_e = abs(net_j - float(target_net_joules)) / float(target_net_joules)
            if rel_e > target_rel_tol:
                violations.append(f"TARGET_ENERGY_MISMATCH:{rel_e:.4f}")
    return {
        "passed": len(violations) == 0,
        "status": "TELEMETRY_AUDIT_OK" if not violations else "TELEMETRY_AUDIT_VIOLATION",
        "target_energy_rel_err": round(rel_e, 6) if rel_e is not None else None,
        "violations": violations,
    }


def verify_csv_trace(
    csv_path: str | Path,
    *,
    summary_path: str | Path | None = None,
    cold_idle_w: float | None = None,
    tokens: int | None = None,
    min_hz: float = 15.0,
    min_cold_idle_s: float = 0.0,
    active_compute: bool = True,
    min_power_sd_w: float = 0.2,
    require_nonzero_jitter: bool = True,
    rel_tol: float = 1.0e-3,
) -> CsvVerificationResult:
    """Independently verify a raw NVML CSV trace and optionally cross-check a JSON summary."""
    summary: dict[str, Any] | None = None
    if summary_path is not None:
        sp = Path(summary_path)
        if not sp.is_file():
            return CsvVerificationResult(ok=False, n_rows=0, recomputed={}, violations=(f"MISSING_SUMMARY:{sp}",))
        try:
            summary = loads_json_strict(sp.read_bytes())
        except Exception as exc:
            return CsvVerificationResult(ok=False, n_rows=0, recomputed={}, violations=(f"BAD_SUMMARY_JSON:{exc}",))
        if not isinstance(summary, dict):
            return CsvVerificationResult(ok=False, n_rows=0, recomputed={}, violations=("SUMMARY_NOT_OBJECT",))

    raw_idle = (
        cold_idle_w
        if cold_idle_w is not None
        else (summary.get("cold_idle_w", 0.0) if summary is not None else 0.0)
    )
    eff_idle = _strict_finite_number(raw_idle)
    if eff_idle is None or eff_idle < 0.0:
        return CsvVerificationResult(
            ok=False,
            n_rows=0,
            recomputed={},
            violations=(f"SUMMARY_BAD_NUMBER:cold_idle_w:{raw_idle!r}",),
        )

    raw_tokens = (
        tokens
        if tokens is not None
        else (summary.get("tokens", 0) if summary is not None else 0)
    )
    eff_tokens = _strict_int(raw_tokens)
    if eff_tokens is None or eff_tokens < 0:
        return CsvVerificationResult(
            ok=False,
            n_rows=0,
            recomputed={},
            violations=(f"SUMMARY_BAD_NUMBER:tokens:{raw_tokens!r}",),
        )

    try:
        recomp = recompute_csv_trace(csv_path, cold_idle_w=eff_idle, tokens=eff_tokens)
    except Exception as exc:
        return CsvVerificationResult(ok=False, n_rows=0, recomputed={}, violations=(f"CSV_PARSE_ERROR:{exc}",))

    audit_input = dict(recomp)
    if summary is not None:
        audit_input["cold_idle_s"] = summary.get("cold_idle_s", 0.0)
        audit_input["nvml_errors"] = summary.get("nvml_errors", 0)
    aud = audit_window(
        audit_input,
        min_hz=min_hz,
        min_cold_idle_s=min_cold_idle_s,
        active_compute=active_compute,
        min_power_sd_w=min_power_sd_w,
        require_nonzero_jitter=require_nonzero_jitter,
    )
    violations = list(aud["violations"])

    if summary is not None:
        for field_name in ("wall_s", "gross_joules", "net_joules", "mean_power_w"):
            if field_name not in summary:
                violations.append(f"SUMMARY_MISSING_FIELD:{field_name}")
                continue
            s_val = _strict_finite_number(summary[field_name])
            if s_val is None:
                violations.append(f"SUMMARY_BAD_NUMBER:{field_name}:{summary[field_name]!r}")
                continue
            r_val = float(recomp[field_name])
            denom = max(1.0e-6, abs(r_val))
            if abs(s_val - r_val) / denom > rel_tol and abs(s_val - r_val) > 5.0e-3:
                violations.append(f"SUMMARY_MISMATCH:{field_name}:summary={s_val}:recomputed={r_val}")
        if eff_tokens > 0:
            for tok_field in ("gross_j_per_tok", "net_j_per_tok"):
                raw_s = summary.get(tok_field)
                r_val = recomp.get(tok_field)
                if raw_s is None or r_val is None:
                    violations.append(f"SUMMARY_MISSING_FIELD:{tok_field}")
                else:
                    s_val = _strict_finite_number(raw_s)
                    if s_val is None:
                        violations.append(f"SUMMARY_BAD_NUMBER:{tok_field}:{raw_s!r}")
                        continue
                    denom = max(1.0e-6, abs(float(r_val)))
                    if abs(s_val - float(r_val)) / denom > rel_tol and abs(s_val - float(r_val)) > 1.0e-4:
                        violations.append(f"SUMMARY_MISMATCH:{tok_field}:summary={s_val}:recomputed={r_val}")

    return CsvVerificationResult(
        ok=len(violations) == 0,
        n_rows=int(recomp["n_rows"]),
        recomputed=recomp,
        violations=tuple(violations),
    )
