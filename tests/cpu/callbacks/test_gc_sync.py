#!/usr/bin/env python
"""SynchronizedGCCallback freezes long-lived objects, runs gen-1 collection on step cadence, and restores GC."""

from __future__ import annotations

import gc

import pytest

from halo.callbacks.gc_sync import SynchronizedGCCallback


def test_synchronized_gc_callback_lifecycle_and_cadence(monkeypatch):
    events: list[tuple] = []
    monkeypatch.setattr(gc, "collect", lambda gen=2: events.append(("collect", gen)) or 0)
    monkeypatch.setattr(gc, "freeze", lambda: events.append(("freeze",)))
    monkeypatch.setattr(gc, "unfreeze", lambda: events.append(("unfreeze",)))
    monkeypatch.setattr(gc, "disable", lambda: events.append(("disable",)))
    monkeypatch.setattr(gc, "enable", lambda: events.append(("enable",)))
    monkeypatch.setattr(gc, "isenabled", lambda: True)

    cb = SynchronizedGCCallback(collect_interval=3)
    cb.on_train_begin(None, None, None)
    assert events == [("collect", 2), ("freeze",), ("disable",)]

    for _ in range(6):
        cb.on_step_end(None, None, None)
    assert events.count(("collect", 1)) == 2

    cb.on_train_end(None, None, None)
    assert events[-2:] == [("unfreeze",), ("enable",)]

    # Idempotent restore does not double-unfreeze.
    cb.restore()
    assert events.count(("unfreeze",)) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
