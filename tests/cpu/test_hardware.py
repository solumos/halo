#!/usr/bin/env python
"""``device_total_bytes``, which the lazy loaders' size check compares a rank's share with: a CUDA device's total
memory, never its free memory, at the index this process gives it; None off CUDA."""

from types import SimpleNamespace

import pytest
import torch

from halo import hardware


@pytest.fixture
def fake_cuda(monkeypatch) -> list[int]:
    """Two visible devices of 80 and 140 GiB, 1 GiB free on each; records the indices asked for."""
    asked: list[int] = []
    totals = {0: 80 * 2**30, 1: 140 * 2**30}

    def properties(device):
        asked.append(torch.device(device).index)
        return SimpleNamespace(total_memory=totals[torch.device(device).index])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**30, totals[torch.device(device).index]))
    return asked


def test_a_cuda_device_reports_its_total_memory_not_its_free_memory(fake_cuda):
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30


def test_the_index_is_the_one_this_process_sees(fake_cuda, monkeypatch):
    """Under ``CUDA_VISIBLE_DEVICES`` remapping ``cuda:1`` is this process's second visible device, physical 5 here."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30
    assert fake_cuda == [1]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_device_off_cuda_has_no_total(fake_cuda, device):
    assert hardware.device_total_bytes(device) is None
    assert not fake_cuda


def test_no_cuda_has_no_total(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.device_total_bytes("cuda:0") is None
    assert not fake_cuda


def test_apply_numa_affinity_binds_intersected_node_cpus_and_respects_guards(monkeypatch):
    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=0x1B, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props)
    sysfs = {
        "/sys/bus/pci/devices/0000:1b:00.0/numa_node": "1",
        "/sys/devices/system/node/node1/cpulist": "4-7,12-15",
    }
    monkeypatch.setattr(hardware, "_read_cgroup_file", lambda path: sysfs.get(path))
    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    bound: list[set[int]] = []
    monkeypatch.setattr(hardware.os, "sched_setaffinity", lambda pid, cpus: bound.append(set(cpus)), raising=False)

    monkeypatch.delenv("HALO_NUMA_AFFINITY", raising=False)
    assert hardware.apply_numa_affinity(0) is True
    assert bound == [{4, 5, 6, 7, 12, 13, 14, 15}]

    # Already bound to the target node -> no-op.
    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda pid: {4, 5, 6, 7}, raising=False)
    assert hardware.apply_numa_affinity(0) is False
    assert len(bound) == 1

    # Explicit opt-out via HALO_NUMA_AFFINITY=0 -> no-op.
    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    monkeypatch.setenv("HALO_NUMA_AFFINITY", "0")
    assert hardware.apply_numa_affinity(0) is False
    assert len(bound) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
