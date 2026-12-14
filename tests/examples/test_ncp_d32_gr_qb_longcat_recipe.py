"""Check the formal recipe and native launch boundary without starting GPU jobs."""

import json
import os
import runpy
import subprocess
from pathlib import Path

import pytest

from examples.v1.vanilla_d32.data import DATA_IDENTITY


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "examples/v1/ncp_d32_gr_qb_longcat"


@pytest.fixture
def config_env(tmp_path, monkeypatch):
    (tmp_path / "ready.json").write_text(
        json.dumps(
            {"identity": DATA_IDENTITY, "total_steps": 16465, "splits": {"validation_450M": {"tokens": 450076344}}}
        )
    )
    for key, value in {
        "DATA_DIR": str(tmp_path),
        "WORK_DIR": str(tmp_path / "work"),
        "TOKENIZER_PATH": str(tmp_path / "tokenizer"),
        "TOKENIZER_PROVENANCE": str(tmp_path / "provenance.json"),
        "WORLD_SIZE": "256",
        "WANDB_PROJECT": "recipe-test",
    }.items():
        monkeypatch.setenv(key, value)
    for key in (
        "TOTAL_STEP",
        "INTRA_LAYER_MICRO_BATCH",
        "NCP_GR_HSDP_SIZE",
        "NCP_GR_PACK_LM_HEAD",
        "NCP_GR_COMPILE_ROUTE",
        "EVAL_INTERVAL",
        "CHECKPOINT_INTERVAL",
        "AUTO_RESUME",
        "RESUME_CHECKPOINT",
    ):
        monkeypatch.delenv(key, raising=False)


def test_formal_training_contract_and_base_isolation(config_env):
    result = runpy.run_path(str(RECIPE / "config.py"))
    trainer, contract = result["trainer"], result["run_contract"]
    model, fsdp, ngram = trainer.model_cfg, trainer.fsdp_cfg, trainer.model_cfg.longcat_ngram
    assert (model.concept_encoder_layers, model.concept_predictor_layers, model.concept_decoder_layers) == (8, 16, 8)
    assert model.router.scoring_func == "sigmoid" and model.router.bias_update_method == "quantile"
    assert model.concept_main_stream_vq and model.concept_pack_lm_head and model.embed_reshard_after_forward
    assert trainer.global_batch_size == 2048 and trainer.intra_layer_micro_batch == 2
    assert fsdp.hsdp_sharding_size == 32 and not fsdp.reshard_after_forward
    assert fsdp.gradient_accumulation_no_sync and fsdp.recompute_ratio == 0
    assert trainer.loss_cfg.chunk_size == 8192 and trainer.loss_cfg.chunk_inplace_backward
    assert model.lm_loss_cfg == trainer.loss_cfg
    assert trainer.total_step == 16465 and trainer.evaluation_cfg.interval == 1000
    assert trainer.checkpoint_interval == 1000 and trainer.checkpoint_maxkeep == 2
    assert not trainer.async_checkpoint
    assert ngram.table_parameter_budget == 15_056_021_248
    assert ngram.table_lr_multiplier == 5 and ngram.table_weight_decay == 0
    assert ngram.table_grad_clip_mode == "separate"
    assert contract["table_parameters"] == 15_056_019_264
    assert contract["total_parameters"] == 30_268_919_360
    assert contract["layer_groups_per_rank"] == 4
    base = runpy.run_path(str(ROOT / "examples/v1/ncp_d32_gr/longcat_config.py"))["trainer"]
    assert base.checkpoint_maxkeep == 3 and base.model_cfg.longcat_ngram.table_parameter_budget == 15_208_574_720


def test_short_run_and_resume_controls(config_env, monkeypatch):
    monkeypatch.setenv("TOTAL_STEP", "12")
    monkeypatch.setenv("EVAL_INTERVAL", "0")
    monkeypatch.setenv("AUTO_RESUME", "1")
    trainer = runpy.run_path(str(RECIPE / "config.py"))["trainer"]
    assert trainer.total_step == 12 and trainer.evaluation_cfg is None and trainer.auto_resume
    assert trainer.checkpoint_interval == 1000 and trainer.checkpoint_maxkeep == 2


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("WORLD_SIZE", "128", "WORLD_SIZE=256"),
        ("INTRA_LAYER_MICRO_BATCH", "1", "INTRA_LAYER_MICRO_BATCH=2"),
        ("NCP_GR_HSDP_SIZE", "64", "NCP_GR_HSDP_SIZE=32"),
        ("NCP_GR_PACK_LM_HEAD", "0", "NCP_GR_PACK_LM_HEAD=1"),
        ("CHECKPOINT_INTERVAL", "0", "CHECKPOINT_INTERVAL must be positive"),
    ],
)
def test_rejects_conflicting_profile(config_env, monkeypatch, key, value, message):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=message):
        runpy.run_path(str(RECIPE / "config.py"))


@pytest.fixture
def launch_env(tmp_path):
    binary = tmp_path / "env/bin"
    binary.mkdir(parents=True)
    for name in ("rjob", "torchrun"):
        executable = binary / name
        executable.write_text(
            "#!/usr/bin/env python3\nimport json, os, sys\nfrom pathlib import Path\n"
            'keys = ["USER", "LOGNAME", "NODE_RANK", "NODE_COUNT", "PROC_PER_NODE", "PYTHONPATH", "XTUNER_DETERMINISTIC"]\n'
            'Path(os.environ["LAUNCH_CAPTURE"]).write_text(json.dumps({"args":sys.argv[1:],'
            '"env":{k:os.environ.get(k) for k in keys}}))\n'
        )
        executable.chmod(0o755)
    return {
        "PATH": f"{binary}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "TRAIN_ENV": str(binary.parent),
        "LAUNCH_CAPTURE": str(tmp_path / "capture.json"),
        "JOB_NAME": "ncp-formal-preview",
        "WORK_DIR": str(tmp_path / "shared output"),
        "XTUNER_SUBMIT_UID": str(os.getuid()),
        "XTUNER_SUBMIT_USERNAME": "recipe-user",
        "DIRECT_POOL_NNODES": "32",
        "DIRECT_POOL_GPUS_PER_NODE": "8",
        "DIRECT_POOL_NODE_RANK": "1",
        "DIRECT_POOL_RUN_ID": "test-run",
        "MASTER_ADDR": "worker-0",
        "MASTER_PORT": "29501",
        "WANDB_API_KEY": "must-not-be-forwarded",
    }


def launch(script, env, *args):
    return subprocess.run(["bash", str(RECIPE / script), *args], env=env, capture_output=True, text=True)


def captured(env):
    return json.loads(Path(env["LAUNCH_CAPTURE"]).read_text())


@pytest.mark.parametrize("preview", [None, "false"])
def test_holder_submission_and_explicit_overrides(launch_env, preview):
    if preview is not None:
        launch_env["DRY_RUN"] = preview
    launch("rjob.sh", launch_env, "-e", "TOTAL_STEP=12").check_returncode()
    args = captured(launch_env)["args"]
    assert f"--dry-run={preview or 'true'}" in args
    for value in ["-P=32", "--gpu=8", "--cpu=96", "--private-machine=no", "--restart-policy=never"]:
        assert value in args
    assert args[-3:] == ["--", "bash", str(RECIPE / "entrypoint.sh")]
    assert args[args.index("TOTAL_STEP=12") - 1] == "-e"
    assert "WANDB_MODE=offline" in args and "AUTO_RESUME=1" in args
    assert "must-not-be-forwarded" not in str(args) and not any("WANDB_API_KEY" in arg for arg in args)


def test_worker_uses_holder_coordinates_identity_and_local_config(launch_env):
    launch("entrypoint.sh", launch_env).check_returncode()
    record = captured(launch_env)
    for value in [
        "--nnodes=32",
        "--nproc-per-node=8",
        "--node-rank=1",
        "--master-addr=worker-0",
        "--master-port=29501",
    ]:
        assert value in record["args"]
    assert record["args"][-3:] == ["-m", "examples.v1.ncp_d32_gr.gr_worker", f"--config={RECIPE / 'config.py'}"]
    assert record["env"]["USER"] == record["env"]["LOGNAME"] == "recipe-user"
    assert record["env"]["PYTHONPATH"] == str(ROOT) and record["env"]["XTUNER_DETERMINISTIC"] == "true"
    assert (Path(launch_env["WORK_DIR"]) / "node-logs/node-1-test-run.log").exists()


@pytest.mark.parametrize("key,value", [("WORK_DIR", "relative/output"), ("NUM_NODES", "16"), ("DRY_RUN", "yes")])
def test_invalid_submission_cannot_reach_rjob(launch_env, key, value):
    launch_env[key] = value
    assert launch("rjob.sh", launch_env).returncode == 2
    assert not Path(launch_env["LAUNCH_CAPTURE"]).exists()


def test_worker_preview_never_reaches_torchrun(launch_env):
    launch_env["DRY_RUN"] = "true"
    assert launch("entrypoint.sh", launch_env).returncode == 2
    assert not Path(launch_env["LAUNCH_CAPTURE"]).exists()
