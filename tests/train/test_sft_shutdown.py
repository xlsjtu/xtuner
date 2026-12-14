from types import SimpleNamespace

import pytest

from xtuner.v1.train.cli import sft


class TestTrainingShutdown:
    @pytest.mark.parametrize("fail_at", [None, "construct", "fit"])
    def test_compiler_reset_precedes_process_group_destruction(self, monkeypatch, fail_at: str | None) -> None:
        events: list[str] = []

        def fit() -> None:
            events.append("fit")
            if fail_at == "fit":
                raise RuntimeError("training failed")

        def construct(config: object) -> SimpleNamespace:
            events.append("construct")
            if fail_at == "construct":
                raise RuntimeError("training failed")
            return SimpleNamespace(
                fit=fit,
                rank=0,
                exp_dir=None,
                _resolved_training_config=lambda: {},
                _exp_tracker=SimpleNamespace(close=lambda: None),
            )

        monkeypatch.setattr(sft.torch._dynamo.config, "use_recursive_dict_tags_for_guards", True)
        monkeypatch.setattr(sft, "monkey_patch_hf_modules_cache", lambda: None)
        monkeypatch.setattr(sft, "record_experiment", lambda *args, **kwargs: None)
        monkeypatch.setattr(sft.Trainer, "from_config", construct)
        monkeypatch.setattr(sft.torch.compiler, "reset", lambda: events.append("reset"))
        monkeypatch.setattr(sft.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(sft.dist, "broadcast_object_list", lambda *args, **kwargs: None)
        monkeypatch.setattr(sft.dist, "destroy_process_group", lambda: events.append("destroy"))
        arguments = SimpleNamespace(to_trainer_config=lambda: object())
        if fail_at:
            with pytest.raises(RuntimeError, match="training failed"):
                sft.main(arguments=arguments)
        else:
            sft.main(arguments=arguments)
        assert events[-2:] == ["reset", "destroy"]

    @pytest.mark.parametrize(
        ("torch_version", "python_version", "expected"),
        [
            ("2.9.1+cu128", (3, 12), False),
            ("2.9.0", (3, 13), False),
            ("2.9.1", (3, 11), True),
            ("2.10.0", (3, 12), True),
        ],
    )
    def test_recursive_dict_watchers_disabled_before_trainer_construction(
        self, monkeypatch, torch_version: str, python_version: tuple[int, int], expected: bool
    ) -> None:
        config = SimpleNamespace(use_recursive_dict_tags_for_guards=True)
        monkeypatch.setattr(sft, "sys", SimpleNamespace(version_info=python_version))
        monkeypatch.setattr(
            sft, "torch",
            SimpleNamespace(
                __version__=torch_version,
                _dynamo=SimpleNamespace(config=config),
                compiler=SimpleNamespace(reset=lambda: None),
            ),
        )
        monkeypatch.setattr(sft, "monkey_patch_hf_modules_cache", lambda: None)
        monkeypatch.setattr(sft, "record_experiment", lambda *args, **kwargs: None)
        monkeypatch.setattr(sft.torch.compiler, "reset", lambda: None)
        monkeypatch.setattr(sft.dist, "is_initialized", lambda: False)

        def construct(trainer_config: object) -> SimpleNamespace:
            assert config.use_recursive_dict_tags_for_guards is expected
            return SimpleNamespace(
                fit=lambda: None,
                rank=0,
                exp_dir=None,
                _resolved_training_config=lambda: {},
                _exp_tracker=SimpleNamespace(close=lambda: None),
            )

        monkeypatch.setattr(sft.Trainer, "from_config", construct)
        sft.main(arguments=SimpleNamespace(to_trainer_config=lambda: object()))
