"""Lockstep cyclic GC for multi-rank training: freezes long-lived objects before step 1 and collects gen-1 on a
rank-uniform step cadence so an unsynchronized CPython GC pause on one rank cannot stall peers at NCCL/DeepEP barriers."""

from __future__ import annotations

import gc

from transformers import TrainerCallback

_DEFAULT_COLLECT_INTERVAL = 50


class SynchronizedGCCallback(TrainerCallback):
    """Freeze long-lived Python objects at training start and run cyclic GC in lockstep every ``collect_interval``
    steps, restoring Python's prior GC state on exit."""

    def __init__(self, collect_interval: int = _DEFAULT_COLLECT_INTERVAL) -> None:
        self._collect_interval = max(1, int(collect_interval))
        self._active = False
        self._was_enabled = False
        self._steps = 0

    def on_train_begin(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        if self._active:
            return
        self._was_enabled = gc.isenabled()
        self._steps = 0
        gc.collect()
        gc.freeze()
        gc.disable()
        self._active = True

    def on_step_end(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        if not self._active:
            return
        self._steps += 1
        if self._steps % self._collect_interval == 0:
            gc.collect(1)

    def on_train_end(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        self.restore()

    def restore(self) -> None:
        """Unfreeze objects and restore automatic cyclic GC if it was enabled before training."""
        if not self._active:
            return
        self._active = False
        gc.unfreeze()
        if self._was_enabled:
            gc.enable()
