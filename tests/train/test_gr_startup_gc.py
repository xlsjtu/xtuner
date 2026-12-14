import gc
import json
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from torch import nn

from xtuner.v1.module.residual.gated_residual import GatedResidualBlock
from xtuner.v1.train import trainer as trainer_module
from xtuner.v1.train.trainer import Trainer


def _trainer(*, enabled: bool = True, route: bool | None = True, step: int = 1) -> SimpleNamespace:
    model = nn.Module()
    if route is not None:
        # Exercise real module identification without initializing weights or a compiler.
        block = GatedResidualBlock.__new__(GatedResidualBlock)
        nn.Module.__init__(block)
        block.compile_route = route
        model.add_module("gr", block)
    return SimpleNamespace(_engine=SimpleNamespace(model=model), _gr_startup_gc_enabled=enabled, rank=0, cur_step=step)


class TestGRStartupGC:
    @pytest.mark.parametrize(
        "enabled,automatic,route,expected",
        [
            (False, False, True, 0),
            (True, True, True, 0),
            (True, False, None, 0),
            (True, False, False, 0),
            (True, False, True, 1),
        ],
    )
    def test_conditions(self, enabled: bool, automatic: bool, route: bool | None, expected: int) -> None:
        subject = _trainer(enabled=enabled, route=route)
        with (
            patch.object(gc, "isenabled", return_value=automatic),
            patch.object(gc, "collect", return_value=7) as collect,
            patch.object(trainer_module, "DEVICE_MODULE", SimpleNamespace(memory_allocated=lambda: 123)),
            patch.object(trainer_module, "logger") as logger,
        ):
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == expected
            record = json.loads(logger.info.call_args.args[0].removeprefix("GR_STARTUP_GC "))
            assert record["collected"] == bool(expected)
            assert record["step"] == 1

    @pytest.mark.parametrize("first_step", [1, 37, 50])
    def test_once_per_instance_and_periodic_collection(self, first_step: int) -> None:
        subject = _trainer(step=first_step)
        with (
            patch.object(gc, "isenabled", return_value=False),
            patch.object(gc, "collect", return_value=0) as collect,
            patch.object(trainer_module, "DEVICE_MODULE", SimpleNamespace(memory_allocated=lambda: 0)),
            patch.object(trainer_module, "logger") as logger,
        ):
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == 1
            subject.cur_step = first_step + 1
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == 1
            subject.cur_step = 100
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == 2
            assert logger.info.call_count == 1
            Trainer._collect_update_garbage(_trainer(step=101))
            assert collect.call_count == 3

    def test_disabled_preserves_periodic_collection(self) -> None:
        subject = _trainer(enabled=False, step=50)
        with patch.object(gc, "collect") as collect, patch.object(trainer_module, "logger"):
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == 1
            subject.cur_step = 100
            Trainer._collect_update_garbage(subject)
            assert collect.call_count == 2

    def test_real_collection_releases_cycle_but_keeps_live_model(self) -> None:
        class Cycle:
            pass

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            subject = _trainer()
            model_ref = weakref.ref(subject._engine.model)
            cycle = Cycle()
            cycle.link = cycle
            cycle_ref = weakref.ref(cycle)
            del cycle
            assert cycle_ref() is not None
            with (
                patch.object(trainer_module, "DEVICE_MODULE", SimpleNamespace(memory_allocated=lambda: 0)),
                patch.object(trainer_module, "logger", Mock()),
            ):
                Trainer._collect_update_garbage(subject)
            assert cycle_ref() is None
            assert model_ref() is subject._engine.model
            assert not gc.isenabled()
        finally:
            if was_enabled:
                gc.enable()
