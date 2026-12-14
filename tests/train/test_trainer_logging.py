"""Native scalar tracking includes model-provided diagnostic losses."""

from collections import defaultdict
from types import SimpleNamespace


def test_model_extra_metrics_reach_native_tracker(monkeypatch):
    import xtuner.v1.train.trainer as trainer_module

    trainer = object.__new__(trainer_module.Trainer)
    trainer._cur_epoch, trainer._cur_step, trainer._total_step = 1, 7, 20
    trainer._train_time = 14.0
    trainer._lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    trainer.logger = SimpleNamespace(info=lambda _: None)
    rows = []
    trainer._exp_tracker = SimpleNamespace(add_scalars=lambda **kwargs: rows.append(kwargs))
    monkeypatch.setattr(
        trainer_module,
        "DEVICE_MODULE",
        SimpleNamespace(
            max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0, reset_peak_memory_stats=lambda: None
        ),
    )
    reads = []

    def extra_metrics():
        reads.append(True)
        return {"ce_loss": 1.25, "z_loss": 0.02, "gate_entropy": 0.5}

    step_info = {
        "logs_info": {"global_loss": 1.27},
        "total_loss": 1.27,
        "extra_info": SimpleNamespace(get=extra_metrics),
        "efficient_attn_ratio": 1.0,
        "img_efficient_attn_ratio": 0.0,
    }
    performance = defaultdict(float, local_step_consumed_img_tokens=None, eta_hms="00:00:26")
    trainer._log_step(step_info, performance, grad_norm=2.0, data_time=0.1, step_time=2.0)
    assert len(reads) == 1
    assert len(rows) == 1 and rows[0]["global_step"] == 7
    scalars = rows[0]["tag_scalar_dict"]
    assert scalars["loss/ce_loss"] == 1.25
    assert scalars["loss/z_loss"] == 0.02
    assert scalars["loss/gate_entropy"] == 0.5
    assert scalars["loss/global_loss"] == scalars["loss/local_loss"] == 1.27
    assert "extra_info" in step_info  # Logging does not mutate the engine's result.
