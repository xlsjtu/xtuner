"""Startup provenance stays immutable and failures do not start training."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("distributed_helper", [False, True])
def test_repeated_resume_at_same_step_retains_each_git_record(tmp_path, monkeypatch, distributed_helper):
    import xtuner.v1.train.trainer as module

    calls = []

    def git_info(staged, unstaged):
        value = f"revision-{len(calls)}"
        staged.write_text(value)
        unstaged.write_text(value)
        calls.append(value)
        return value

    monkeypatch.setattr(module, "record_git_info", git_info)
    monkeypatch.setattr(module, "get_rank", lambda: 0)
    monkeypatch.setattr(module.dist, "barrier", lambda: None)
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *a, **kw: None)
    trainer = object.__new__(module.Trainer)
    filename = trainer._META_PATH
    for index in range(3):
        if distributed_helper:
            meta = trainer._init_xtuner_meta(tmp_path, auto_resume=index > 0)
        else:
            meta = module.XTunerMeta.build(tmp_path, filename, resume=index > 0)
        (tmp_path / filename).write_text(meta.model_dump_json())
    histories = meta.latest_exp.history
    assert [entry["begin"] for entry in histories] == [0, 0, 0]
    paths = [Path(entry["git_info"]["staged"]) for entry in histories]
    assert len(set(paths)) == 3
    assert [path.read_text() for path in paths] == calls
    assert [entry["git_info"]["commit"] for entry in histories] == calls


@pytest.mark.parametrize("snapshot_fails,close_fails", [(False, False), (True, False), (True, True)])
def test_cli_snapshot_precedes_fit_and_closes_resources_on_failure(tmp_path, monkeypatch, snapshot_fails, close_fails):
    import xtuner.v1.train.cli.sft as cli

    events = []

    def close():
        events.append("close")
        if close_fails:
            raise OSError("close failed")

    tracker = SimpleNamespace(close=close)

    def fit():
        events.append("fit")
        tracker.close()

    trainer = SimpleNamespace(
        rank=0, exp_dir=tmp_path, _resolved_training_config=lambda: {}, _exp_tracker=tracker, fit=fit
    )
    monkeypatch.setattr(cli, "monkey_patch_hf_modules_cache", lambda: None)
    monkeypatch.setattr(cli.Trainer, "from_config", lambda _: trainer)
    monkeypatch.setattr(cli.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cli.dist, "broadcast_object_list", lambda *a, **kw: events.append("broadcast"))
    monkeypatch.setattr(cli.dist, "destroy_process_group", lambda: events.append("destroy"))

    def snapshot(*a, **kw):
        events.append("snapshot")
        if snapshot_fails:
            raise OSError("snapshot storage unavailable")

    monkeypatch.setattr(cli, "record_experiment", snapshot)
    arguments = SimpleNamespace(to_trainer_config=lambda: object())
    if snapshot_fails:
        with pytest.raises((RuntimeError, OSError), match="snapshot failed|close failed"):
            cli.main(arguments=arguments)
        assert events == ["snapshot", "broadcast", "close", "destroy"]
    else:
        cli.main(arguments=arguments)
        assert events == ["snapshot", "broadcast", "fit", "close", "destroy"]
