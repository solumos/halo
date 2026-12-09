"""Host and accelerator facts. Kernel predicates read compute capability; the FLOPS table is keyed by SKU name, because
peaks differ within one architecture."""

import contextlib
import functools
import logging
import math
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass

import torch

from halo.env import uses_numa_affinity

logger = logging.getLogger(__name__)

# v2's unified hierarchy at the root, v1's cpu controller under cpu/.
_CGROUP_ROOT = "/sys/fs/cgroup"
# One `<id>:<controllers>:<path>` line per hierarchy (v2's has no controllers).
_PROC_SELF_CGROUP = "/proc/self/cgroup"


_TORCH_CUDA_IS_AVAILABLE = torch.cuda.is_available
_TORCH_GET_DEVICE_CAPABILITY = torch.cuda.get_device_capability
_device_capability_cache: dict[int, tuple[int, int]] = {}


def _device_capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    if (
        torch.cuda.is_available is not _TORCH_CUDA_IS_AVAILABLE
        or torch.cuda.get_device_capability is not _TORCH_GET_DEVICE_CAPABILITY
    ):
        return torch.cuda.get_device_capability()
    dev = torch.cuda.current_device()
    cap = _device_capability_cache.get(dev)
    if cap is None:
        cap = torch.cuda.get_device_capability(dev)
        _device_capability_cache[dev] = cap
    return cap


def current_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


@functools.cache
def device_sm_count(device_index: int) -> int:
    """SM count for CUDA device ``device_index``, cached for persistent kernel grid sizing."""
    return max(1, int(torch.cuda.get_device_properties(device_index).multi_processor_count))


def device_total_bytes(device: str) -> int | None:
    """Total memory of a ``cuda:N`` device (``N`` as this process numbers its visible devices), None for any other
    device or without CUDA."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.device(device)).total_memory


def is_blackwell_gpu() -> bool:
    """Data-center Blackwell (SM100+), the FA4 architecture; open-ended so a later SM keeps FA4."""
    cap = _device_capability()
    return cap is not None and cap[0] >= 10


def is_hopper_gpu() -> bool:
    """Hopper (SM90), the FA3 architecture."""
    cap = _device_capability()
    return cap is not None and cap[0] == 9


def supports_flash_attention() -> bool:
    """Ampere (SM80) or newer, the floor of every FlashAttention build."""
    cap = _device_capability()
    return cap is not None and cap[0] >= 8


def supports_grouped_mm() -> bool:
    """SM90+ compute capability. A failing read propagates: the answer picks the expert weight layout, and a rank
    answering differently from its peers would hang the expert all-gather."""
    cap = _device_capability()
    if cap is None:
        return False
    major, minor = cap
    return (major * 10 + minor) >= 90


@dataclass(frozen=True)
class GpuPeak:
    """One GPU's dense Tensor-Core peaks by precision and its name aliases; an alias matches when every token of it is
    a whole token of the reported name, and the most specific wins."""

    aliases: tuple[str, ...]
    flops: dict[str, float]


# Dense Tensor Core peaks in FLOP/s (no structured sparsity). FP8: Hopper+; FP4: Blackwell only.
GPU_PEAK_FLOPS = {
    "H100_SXM": GpuPeak(
        aliases=("H100",),
        flops={"bf16": 989.5e12, "fp16": 989.5e12, "fp8": 1979.0e12, "tf32": 494.7e12, "fp32": 67.0e12},
    ),
    "H100_PCIE": GpuPeak(
        aliases=("H100 PCIE", "H100 PCI-E"),
        flops={"bf16": 756.5e12, "fp16": 756.5e12, "fp8": 1513.0e12, "tf32": 378.0e12, "fp32": 51.0e12},
    ),
    "H100_NVL": GpuPeak(
        aliases=("H100 NVL",),
        flops={"bf16": 835.5e12, "fp16": 835.5e12, "fp8": 1670.5e12, "tf32": 417.5e12, "fp32": 60.0e12},
    ),
    "H200": GpuPeak(
        aliases=("H200",),
        flops={"bf16": 989.5e12, "fp16": 989.5e12, "fp8": 1979.0e12, "tf32": 494.7e12, "fp32": 67.0e12},
    ),
    "B200": GpuPeak(
        aliases=("B200",),
        flops={
            "bf16": 2250.0e12,
            "fp16": 2250.0e12,
            "fp8": 4500.0e12,
            "fp4": 9000.0e12,
            "tf32": 1125.0e12,
            "fp32": 75.0e12,
        },
    ),
    "GB200": GpuPeak(
        aliases=("GB200",),
        flops={
            "bf16": 2500.0e12,
            "fp16": 2500.0e12,
            "fp8": 5000.0e12,
            "fp4": 10000.0e12,
            "tf32": 1250.0e12,
            "fp32": 80.0e12,
        },
    ),
    "B300": GpuPeak(  # bf16 as NVIDIA's HGX B300 row; fp4 keeps the B200's 4x where that row gives 6x dense
        aliases=("B300",),
        flops={
            "bf16": 2250.0e12,
            "fp16": 2250.0e12,
            "fp8": 4500.0e12,
            "fp4": 9000.0e12,
            "tf32": 1125.0e12,
            "fp32": 75.0e12,
        },
    ),
    "A100": GpuPeak(  # same compute for SXM4 and PCIe
        aliases=("A100",),
        flops={"bf16": 312.0e12, "fp16": 312.0e12, "tf32": 156.0e12, "fp32": 19.5e12},
    ),
    "A6000": GpuPeak(
        aliases=("A6000",),
        flops={"bf16": 154.8e12, "fp16": 154.8e12, "tf32": 77.4e12, "fp32": 38.7e12},
    ),
    "A10": GpuPeak(  # not the A10G, which reports its own name and has no NVIDIA spec page
        aliases=("A10",),
        flops={"bf16": 125.0e12, "fp16": 125.0e12, "tf32": 62.5e12, "fp32": 31.2e12},
    ),
    "L4": GpuPeak(
        aliases=("L4",),
        flops={"bf16": 121.0e12, "fp16": 121.0e12, "tf32": 60.0e12, "fp32": 30.3e12},
    ),
    "L40S": GpuPeak(
        aliases=("L40S",),
        flops={"bf16": 366.5e12, "fp16": 366.5e12, "tf32": 183.0e12, "fp32": 91.6e12},
    ),
}
PEAK_KEY_BY_DTYPE = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_ORIG_CUDA_MEMORY_ALLOCATED = torch.cuda.memory_allocated
_ORIG_CUDA_MEMORY_RESERVED = torch.cuda.memory_reserved
_ORIG_CUDA_MAX_MEMORY_ALLOCATED = torch.cuda.max_memory_allocated
_ORIG_CUDA_MAX_MEMORY_RESERVED = torch.cuda.max_memory_reserved
_ORIG_CUDA_IS_CAPTURING = torch.cuda.is_current_stream_capturing
_capture_scope_tls = threading.local()


def _name_tokens(name_upper: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[A-Z0-9]+", name_upper))


def _classify_gpu_name(gpu_name_upper: str) -> str | None:
    """Most specific alias first (``H100 PCIE`` before ``H100``). Tokens compare whole, so ``A100`` does not claim an
    ``RTX A1000`` nor ``L4`` an ``L40``."""
    reported = set(_name_tokens(gpu_name_upper))
    candidates = sorted(
        ((key, _name_tokens(alias)) for key, entry in GPU_PEAK_FLOPS.items() for alias in entry.aliases),
        key=lambda candidate: (len(candidate[1]), sum(len(token) for token in candidate[1])),
        reverse=True,
    )
    return next((key for key, tokens in candidates if reported.issuperset(tokens)), None)


def detect_gpu_model() -> str | None:
    if not torch.cuda.is_available():
        return None

    try:
        result = _classify_gpu_name(torch.cuda.get_device_name(0).upper())
        if result is not None:
            return result
        # nvidia-smi exposes vGPU / MIG names torch does not.
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return _classify_gpu_name(proc.stdout.strip().upper()) if proc.returncode == 0 else None
    except Exception:
        logger.debug("GPU model detection failed", exc_info=True)
        return None


def get_gpu_peak_flops(gpu_model: str, precision: str) -> float | None:
    entry = GPU_PEAK_FLOPS.get(gpu_model)
    return entry.flops.get(precision) if entry is not None else None


def _fp32_compute_precision() -> str:
    """``float32_matmul_precision`` routes fp32 matmuls to Tensor Cores (``high`` → TF32, ``medium`` → bf16), whose
    higher peak an ``"fp32"`` key would report MFU above."""
    precision = torch.get_float32_matmul_precision()
    if precision == "medium":
        return "bf16"
    if precision == "high" or torch.backends.cuda.matmul.allow_tf32:
        return "tf32"
    return "fp32"


def peak_precision_key(dtype: torch.dtype | None) -> str | None:
    if dtype == torch.float32:
        return _fp32_compute_precision()
    return PEAK_KEY_BY_DTYPE.get(dtype)


def available_host_ram_bytes() -> int | None:
    """``MemAvailable`` in bytes, or ``None`` where it cannot be read (non-Linux)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def nearest_existing_path(path: str) -> str:
    """``path`` resolved, or its nearest existing ancestor, whose volume a directory yet to be created lands on."""
    target = os.path.realpath(path)
    while not os.path.exists(target):
        target = os.path.dirname(target)
    return target


def free_disk_bytes(path: str) -> int:
    """Free bytes on the volume ``path`` lands on, whether or not it exists yet."""
    return shutil.disk_usage(nearest_existing_path(path)).free


def _read_cgroup_file(path: str) -> str | None:
    """``path`` stripped, or ``None`` where unreadable (other cgroup version, a level the mount hides, no cgroup)."""
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _own_cgroup_dirs() -> list[str]:
    """The directories of this process's cgroup and every ancestor up to the mount, in v2's unified hierarchy and
    v1's cpu controller. A level the mount does not show reads as no quota, so the walk still reaches the mount's
    root: v1 Docker mounts the container's own cgroup there, which ``/proc/self/cgroup`` names by its host path."""
    dirs = []
    for line in (_read_cgroup_file(_PROC_SELF_CGROUP) or "").splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        mount = os.path.join(_CGROUP_ROOT, "cpu") if controllers else _CGROUP_ROOT
        parts = [part for part in path.split("/") if part]
        dirs += [os.path.join(mount, *parts[:depth]) for depth in range(len(parts) + 1)]
    return dirs


def _cpu_quota_at(directory: str) -> int | None:
    """CPUs the cgroup at ``directory`` allows, rounded up, or ``None``: v2's ``cpu.max`` (``"<quota> <period>"``,
    ``max`` when unlimited), else v1's ``cpu.cfs_quota_us`` (``-1`` when unlimited) over ``cpu.cfs_period_us``."""
    cpu_max = _read_cgroup_file(os.path.join(directory, "cpu.max"))
    if cpu_max is not None:
        quota, period = cpu_max.split()
    else:
        quota = _read_cgroup_file(os.path.join(directory, "cpu.cfs_quota_us"))
        period = _read_cgroup_file(os.path.join(directory, "cpu.cfs_period_us"))
    if quota is None or period is None or quota == "max" or int(quota) < 0:
        return None
    return math.ceil(int(quota) / int(period))


def _cgroup_cpu_quota() -> int | None:
    """The tightest quota on this process's cgroup and its ancestors, since a parent's quota (a Kubernetes pod, a
    systemd slice) binds every cgroup below it."""
    quotas = (_cpu_quota_at(directory) for directory in _own_cgroup_dirs())
    return min((quota for quota in quotas if quota is not None), default=None)


def available_cpu_count() -> int:
    """Affinity set (a container cpuset, a NUMA binding), else the host count, capped by the cgroup quotas
    (``docker --cpus``, a Kubernetes CPU limit, a systemd ``CPUQuota``), which affinity does not show."""
    count = max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = _cgroup_cpu_quota()
    return count if quota is None else min(count, quota)


def _parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_str, hi_str = token.split("-", 1)
            cpus.update(range(int(lo_str), int(hi_str) + 1))
        else:
            cpus.add(int(token))
    return cpus


def apply_numa_affinity(device_index: int) -> bool:
    """Bind this process to the host CPUs on CUDA ``device_index``'s PCIe NUMA node (intersected with the inherited
    affinity mask) when ``HALO_NUMA_AFFINITY=1`` and the inherited mask spans multiple nodes. Idempotent."""
    if (
        not uses_numa_affinity()
        or not hasattr(os, "sched_getaffinity")
        or not hasattr(os, "sched_setaffinity")
        or not torch.cuda.is_available()
    ):
        return False
    try:
        props = torch.cuda.get_device_properties(device_index)
    except Exception:
        return False
    domain = getattr(props, "pci_domain_id", None)
    bus = getattr(props, "pci_bus_id", None)
    device = getattr(props, "pci_device_id", None)
    if (
        not isinstance(domain, int)
        or not isinstance(bus, int)
        or not isinstance(device, int)
        or domain < 0
        or bus < 0
        or device < 0
    ):
        return False
    bdf = f"{domain:04x}:{bus:02x}:{device:02x}.0"
    node_str = _read_cgroup_file(f"/sys/bus/pci/devices/{bdf}/numa_node")
    if node_str is None:
        return False
    try:
        node = int(node_str)
    except ValueError:
        return False
    if node < 0:
        return False
    cpulist_str = _read_cgroup_file(f"/sys/devices/system/node/node{node}/cpulist")
    if not cpulist_str:
        return False
    try:
        node_cpus = _parse_cpu_list(cpulist_str)
        inherited = os.sched_getaffinity(0)
    except (OSError, ValueError):
        return False
    target = node_cpus & inherited
    if len(target) < 2 or target == inherited:
        return False
    try:
        os.sched_setaffinity(0, target)
    except OSError:
        return False
    return True


def is_cuda_memory_stats_monkeypatched() -> bool:
    """True when a test replaced any of PyTorch's CUDA memory-watermark query functions."""
    return (
        torch.cuda.memory_allocated is not _ORIG_CUDA_MEMORY_ALLOCATED
        or torch.cuda.memory_reserved is not _ORIG_CUDA_MEMORY_RESERVED
        or torch.cuda.max_memory_allocated is not _ORIG_CUDA_MAX_MEMORY_ALLOCATED
        or torch.cuda.max_memory_reserved is not _ORIG_CUDA_MAX_MEMORY_RESERVED
    )


def read_cuda_memory_watermarks(
    device: torch.device | int,
    *,
    monkeypatched: bool | None = None,
    need_reserved: bool = True,
    need_peak_alloc: bool = True,
    need_peak_reserved: bool = False,
) -> tuple[int, int, int, int]:
    """Read ``(allocated, reserved, peak_allocated, peak_reserved)`` in one C++ allocator query when unpatched."""
    patched = is_cuda_memory_stats_monkeypatched() if monkeypatched is None else monkeypatched
    if (
        not patched
        and torch.cuda.is_initialized()
        and (isinstance(device, int) or getattr(device, "type", None) == "cuda")
    ):
        raw_stats_fn = getattr(torch._C, "_cuda_memoryStats", None)
        if raw_stats_fn is not None:
            dev_idx = (
                device
                if isinstance(device, int)
                else (device.index if device.index is not None else torch.cuda.current_device())
            )
            try:
                stats = raw_stats_fn(dev_idx)
                alloc_all = stats["allocated_bytes"]["all"]
                res_all = stats["reserved_bytes"]["all"]
                return (
                    int(alloc_all["current"]),
                    int(res_all["current"]),
                    int(alloc_all["peak"]),
                    int(res_all["peak"]),
                )
            except (KeyError, TypeError):
                pass
    return (
        torch.cuda.memory_allocated(device),
        torch.cuda.memory_reserved(device) if need_reserved else 0,
        torch.cuda.max_memory_allocated(device) if need_peak_alloc else 0,
        torch.cuda.max_memory_reserved(device) if need_peak_reserved else 0,
    )


def is_cuda_stream_capturing() -> bool:
    """True when the current CUDA stream is capturing, reusing the active per-layer thread-local snapshot when
    ``torch.cuda.is_current_stream_capturing`` is unpatched."""
    cur_fn = torch.cuda.is_current_stream_capturing
    if cur_fn is _ORIG_CUDA_IS_CAPTURING and not torch.compiler.is_compiling():
        cached = getattr(_capture_scope_tls, "capturing", None)
        if cached is not None:
            return cached
    return cur_fn()


def begin_cuda_capture_scope(is_cuda: bool) -> bool:
    """Snapshot ``torch.cuda.is_current_stream_capturing()`` once per decoder layer pass. Returns True iff this call
    owns the snapshot and must pass True to :func:`end_cuda_capture_scope`."""
    if not is_cuda or torch.compiler.is_compiling():
        return False
    if torch.cuda.is_current_stream_capturing is not _ORIG_CUDA_IS_CAPTURING:
        return False
    if getattr(_capture_scope_tls, "capturing", None) is not None:
        return False
    _capture_scope_tls.capturing = _ORIG_CUDA_IS_CAPTURING()
    return True


def end_cuda_capture_scope(owned: bool) -> None:
    """Release the thread-local capture snapshot owned by :func:`begin_cuda_capture_scope`."""
    if owned:
        _capture_scope_tls.capturing = None


_replay_pause_lock = threading.Lock()
_replay_pause_count = 0


@contextlib.contextmanager
def pause_recompute_replay():
    """Temporarily suppress Pass-1 recompute-replay allocations during memory-probe or re-baselining steps."""
    global _replay_pause_count
    with _replay_pause_lock:
        _replay_pause_count += 1
    try:
        yield
    finally:
        with _replay_pause_lock:
            _replay_pause_count = max(0, _replay_pause_count - 1)


def is_recompute_replay_paused() -> bool:
    """Whether Pass-1 recompute-replay allocations are temporarily suppressed."""
    return _replay_pause_count > 0
