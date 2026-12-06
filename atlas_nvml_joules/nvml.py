"""Zero-dependency ctypes bindings to libnvidia-ml.so.1 with GPU UUID redaction."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from typing import Any, Callable


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


@dataclass(frozen=True)
class NvmlSample:
    """Single instantaneous GPU telemetry reading."""

    power_w: float
    temp_c: float
    mem_used_mib: float
    gpu_util_pct: float
    total_energy_j: float | None = None


class CtypesNvmlBackend:
    """Direct ctypes reader over NVIDIA NVML without pynvml or nvidia-ml-py."""

    def __init__(self, lib: Any, handle: ctypes.c_void_p) -> None:
        self._lib = lib
        self._handle = handle
        self._closed = False

    @classmethod
    def open(
        cls,
        *,
        device: str | int | None = None,
        lib_path: str = "libnvidia-ml.so.1",
        loader: Callable[[str], Any] = ctypes.CDLL,
    ) -> "CtypesNvmlBackend | None":
        """Open an NVML device handle using `device` or `CUDA_VISIBLE_DEVICES` (index or UUID)."""
        try:
            lib = loader(lib_path)
            if int(lib.nvmlInit_v2()) != 0:
                return None
            if device is None:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            else:
                vis = str(device).split(",")[0].strip()

            handle = ctypes.c_void_p()
            if vis.startswith("GPU-"):
                rc = int(lib.nvmlDeviceGetHandleByUUID(vis.encode("utf-8"), ctypes.byref(handle)))
            elif vis.isdigit():
                rc = int(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(int(vis)), ctypes.byref(handle)))
            else:
                rc = int(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(0), ctypes.byref(handle)))
            if rc != 0:
                lib.nvmlShutdown()
                return None
            return cls(lib, handle)
        except Exception:
            return None

    def read_total_energy_j(self) -> float | None:
        """Read cumulative GPU energy counter in Joules if supported by driver/hardware."""
        fn = getattr(self._lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if fn is None:
            return None
        energy_mj = ctypes.c_ulonglong(0)
        rc = int(fn(self._handle, ctypes.byref(energy_mj)))
        if rc != 0:
            return None
        return float(energy_mj.value) / 1000.0

    def read_sample(self) -> NvmlSample:
        """Read instantaneous (power_w, temp_c, mem_used_mib, gpu_util_pct, optional total_energy_j)."""
        pwr_mw = ctypes.c_uint(0)
        temp_c = ctypes.c_uint(0)
        mem = _NvmlMemory()
        util = _NvmlUtilization()
        rc1 = int(self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr_mw)))
        rc2 = int(self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(temp_c)))
        rc3 = int(self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)))
        rc4 = int(self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)))
        if rc1 != 0 or rc2 != 0 or rc3 != 0 or rc4 != 0:
            raise RuntimeError(f"NVML read failure rc=({rc1},{rc2},{rc3},{rc4})")
        return NvmlSample(
            power_w=float(pwr_mw.value) / 1000.0,
            temp_c=float(temp_c.value),
            mem_used_mib=float(mem.used) / (1024.0 * 1024.0),
            gpu_util_pct=float(util.gpu),
            total_energy_j=self.read_total_energy_j(),
        )

    def query_device_info(self) -> dict[str, Any]:
        """Return scrubbed GPU metadata with raw device UUID redacted for safe public logs."""
        name_buf = ctypes.create_string_buffer(96)
        drv_buf = ctypes.create_string_buffer(80)
        mem = _NvmlMemory()
        self._lib.nvmlDeviceGetName(self._handle, name_buf, 96)
        self._lib.nvmlSystemGetDriverVersion(drv_buf, 80)
        self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
        sample = self.read_sample()
        return {
            "nvml_available": True,
            "gpu_model": name_buf.value.decode("utf-8", errors="replace"),
            "gpu_uuid_redacted": True,
            "driver_version": drv_buf.value.decode("utf-8", errors="replace"),
            "vram_total_mib": round(float(mem.total) / (1024.0 * 1024.0), 2),
            "vram_used_mib": round(sample.mem_used_mib, 2),
            "temp_c": round(sample.temp_c, 2),
            "power_w": round(sample.power_w, 3),
            "gpu_util_pct": round(sample.gpu_util_pct, 2),
            "energy_counter_supported": sample.total_energy_j is not None,
        }

    def close(self) -> None:
        if not self._closed:
            self._lib.nvmlShutdown()
            self._closed = True
