"""Zero-dependency 20 Hz NVML power, energy, and net-Joules-per-token logger and CSV verifier."""
from __future__ import annotations

from .logger import (
    DEFAULT_SAMPLE_HZ,
    TRACE_CSV_COLUMNS,
    MeasurementHandle,
    NvmlJoulesLogger,
    write_trace_csv,
)
from .nvml import CtypesNvmlBackend, NvmlSample
from .verifier import (
    CsvVerificationResult,
    audit_window,
    loads_json_strict,
    recompute_csv_trace,
    verify_csv_trace,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SAMPLE_HZ",
    "TRACE_CSV_COLUMNS",
    "CsvVerificationResult",
    "CtypesNvmlBackend",
    "MeasurementHandle",
    "NvmlJoulesLogger",
    "NvmlSample",
    "__version__",
    "audit_window",
    "loads_json_strict",
    "recompute_csv_trace",
    "verify_csv_trace",
    "write_trace_csv",
]
