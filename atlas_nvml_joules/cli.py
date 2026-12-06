"""Command-line interface for atlas-nvml-joules (zero external dependencies)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Sequence

from .logger import DEFAULT_SAMPLE_HZ, NvmlJoulesLogger
from .nvml import CtypesNvmlBackend
from .verifier import verify_csv_trace


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas-nvml-joules",
        description="Zero-dependency 20 Hz NVML power, energy, and net-Joules-per-token logger and CSV verifier.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Query scrubbed NVML GPU status (UUID redacted).")
    p_info.add_argument("--device", default=None, help="GPU index or UUID (defaults to CUDA_VISIBLE_DEVICES or 0)")

    p_rec = sub.add_parser("record", help="Record 20 Hz NVML power/energy around a workload command.")
    p_rec.add_argument("--device", default=None, help="GPU index or UUID (defaults to CUDA_VISIBLE_DEVICES or 0)")
    p_rec.add_argument("--hz", type=float, default=DEFAULT_SAMPLE_HZ, help="Target polling frequency in Hz (default 20)")
    p_rec.add_argument("--idle-s", type=float, default=3.0, help="Cold-idle calibration seconds before command (0 to skip)")
    p_rec.add_argument("--tokens", type=int, default=0, help="Output token count for net/gross J/tok")
    p_rec.add_argument("--csv", type=Path, required=True, help="Output CSV trace path")
    p_rec.add_argument("--summary", type=Path, default=None, help="Optional output JSON summary path")
    p_rec.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")

    p_ver = sub.add_parser("verify", help="Recompute and verify an NVML CSV trace and optional summary JSON.")
    p_ver.add_argument("--csv", type=Path, required=True, help="Input CSV trace path")
    p_ver.add_argument("--summary", type=Path, default=None, help="Optional summary JSON to cross-check")
    p_ver.add_argument("--cold-idle-w", type=float, default=None, help="Override idle power baseline in Watts")
    p_ver.add_argument("--tokens", type=int, default=None, help="Override token count for J/tok recomputation")
    p_ver.add_argument("--min-hz", type=float, default=15.0, help="Minimum required polling frequency in Hz")
    p_ver.add_argument("--min-cold-idle-s", type=float, default=0.0, help="Minimum required idle calibration seconds")
    p_ver.add_argument("--allow-flatline", action="store_true", help="Disable active-compute power SD guard")
    p_ver.add_argument("--allow-zero-jitter", action="store_true", help="Disable synthetic zero-jitter dt CV guard")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    backend_factory: Callable[[], Any | None] | None = None,
) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "info":
        factory = backend_factory or (lambda: CtypesNvmlBackend.open(device=args.device))
        backend = factory()
        if backend is None:
            print(json.dumps({"nvml_available": False, "error": "libnvidia-ml.so.1 unavailable"}, sort_keys=True))
            return 2
        try:
            print(json.dumps(backend.query_device_info(), indent=2, sort_keys=True))
        finally:
            backend.close()
        return 0

    if args.command == "record":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print(json.dumps({"error": "record requires a command after --"}, sort_keys=True))
            return 2
        factory = backend_factory or (lambda: CtypesNvmlBackend.open(device=args.device))
        logger = NvmlJoulesLogger(sample_hz=args.hz, device=args.device, backend_factory=factory)
        if not logger.start():
            print(json.dumps({"nvml_available": False, "error": "failed to start NVML backend"}, sort_keys=True))
            return 2
        try:
            if args.idle_s > 0.0:
                logger.calibrate_idle(duration_s=args.idle_s)
            with logger.measure(tokens=args.tokens, csv_path=args.csv, summary_path=args.summary) as run:
                proc = subprocess.run(cmd, check=False)
            out = dict(run.summary)
            out["command_returncode"] = int(proc.returncode)
            print(json.dumps(out, indent=2, sort_keys=True))
            return int(proc.returncode)
        finally:
            logger.stop()

    res = verify_csv_trace(
        args.csv,
        summary_path=args.summary,
        cold_idle_w=args.cold_idle_w,
        tokens=args.tokens,
        min_hz=args.min_hz,
        min_cold_idle_s=args.min_cold_idle_s,
        active_compute=not args.allow_flatline,
        require_nonzero_jitter=not args.allow_zero_jitter,
    )
    print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    return 0 if res.ok else 2


if __name__ == "__main__":
    sys.exit(main())
