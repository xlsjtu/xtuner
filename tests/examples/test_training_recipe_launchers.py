"""Exercise launch commands without submitting jobs or starting training."""

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
RECIPES = ("ncp_d32", "vanilla_d32", "scaling_ladder", "qwen35_48l", "vanilla_d16")
OUTPUT_ROOTS = {"ncp_d32": Path("/mnt/shared-storage-user/linzhouhan/jyhuang/runs")}


@pytest.fixture
def launch_env(tmp_path):
    # Capture the real command boundary instead of adding preview code to launchers.
    executable = tmp_path / "bin"
    executable.mkdir()
    for name in ("rjob", "torchrun"):
        command = executable / name
        command.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            'keys = ("WORLD_SIZE", "PYTHONPATH", "XTUNER_USE_NATIVE_RMSNORM", "AUTO_RESUME", "QUACK_COMPILE_WORKERS", "WORK_DIR", "TOKENIZER_PATH", "TOKENIZER_PROVENANCE", "DATA_DIR", "WANDB_PROJECT")\n'
            'record = {"args": sys.argv[1:], "cwd": os.getcwd(), '
            '"env": {key: os.environ.get(key) for key in keys}}\n'
            'Path(os.environ["LAUNCH_CAPTURE"]).write_text(json.dumps(record))\n'
            'sys.exit(int(os.environ.get("COMMAND_EXIT", "0")))\n'
        )
        command.chmod(0o755)
    return {
        "PATH": f"{executable}:{os.environ['PATH']}",
        "LAUNCH_CAPTURE": str(tmp_path / "capture.json"),
        "DATA_DIR": "/data/input records",
        "TOKENIZER_PATH": "/models/tokenizer",
        "TOKENIZER_PROVENANCE": "/data/tokenizer identity.json",
        "WORK_DIR": "/runs/example run",
        "WANDB_PROJECT": "example-project",
        "WANDB_MODE": "offline",
        "WANDB_API_KEY": "must-not-be-forwarded",
        "PROC_PER_NODE": "8",
        "NODE_COUNT": "2",
        "NODE_RANK": "1",
        "MASTER_ADDR": "worker-0",
        "MASTER_PORT": "29123",
        "JOB_NAME": "recipe-preview",
        "NAMESPACE": "example-namespace",
        "CHARGED_GROUP": "example-group",
        "NUM_NODES": "2",
        "CPUS_PER_NODE": "64",
        "MEMORY_MIB": "524288",
    }


def launch(recipe, script, env, *args):
    return subprocess.run(
        ["bash", str(ROOT / "examples/v1" / recipe / script), *args],
        env=env,
        capture_output=True,
        text=True,
    )


def captured(env):
    return json.loads(Path(env["LAUNCH_CAPTURE"]).read_text())


def forwarded(args):
    result = {}
    for index, value in enumerate(args):
        if value == "-e":
            key, item = args[index + 1].split("=", 1)
            result[key] = item
        elif value.startswith("--env="):
            key, item = value.removeprefix("--env=").split("=", 1)
            result[key] = item
    return result


@pytest.mark.parametrize("recipe", RECIPES)
def test_entrypoint_preserves_distributed_coordinates_and_runtime(recipe, launch_env):
    launch(recipe, "entrypoint.sh", launch_env).check_returncode()
    record = captured(launch_env)
    args = record["args"]
    for value in (
        "--nnodes=2",
        "--nproc-per-node=8",
        "--node-rank=1",
        "--master-addr=worker-0",
        "--master-port=29123",
    ):
        assert value in args
    assert args[-3:] == ["-m", "xtuner.v1.train.cli.sft", f"--config={ROOT / 'examples/v1' / recipe / 'config.py'}"]
    assert record["cwd"] == str(ROOT)
    assert record["env"]["WORLD_SIZE"] == "16"
    assert record["env"]["PYTHONPATH"] == str(ROOT)
    assert record["env"]["XTUNER_USE_NATIVE_RMSNORM"] == ("1" if recipe in ("qwen35_48l", "vanilla_d16") else "0")


@pytest.mark.parametrize("recipe", RECIPES)
def test_direct_one_node_defaults_and_config_override(recipe, launch_env):
    for key in ("NODE_COUNT", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT"):
        del launch_env[key]
    custom = "/configs/custom experiment.py"
    launch(recipe, "entrypoint.sh", launch_env, custom).check_returncode()
    record = captured(launch_env)
    assert "--nnodes=1" in record["args"] and "--node-rank=0" in record["args"]
    assert "--master-addr=127.0.0.1" in record["args"] and "--master-port=29500" in record["args"]
    assert record["args"][-1] == f"--config={custom}"
    assert record["env"]["WORLD_SIZE"] == "8"


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("missing", ["MASTER_ADDR", "NODE_RANK"])
def test_entrypoint_rejects_missing_multinode_coordinate(recipe, missing, launch_env):
    del launch_env[missing]
    result = launch(recipe, "entrypoint.sh", launch_env)
    assert result.returncode != 0 and missing in result.stderr
    assert not Path(launch_env["LAUNCH_CAPTURE"]).exists()


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("preview", ["1", "true"])
def test_old_entrypoint_preview_cannot_start_training(recipe, preview, launch_env):
    launch_env["DRY_RUN"] = preview
    result = launch(recipe, "entrypoint.sh", launch_env)
    assert result.returncode == 2 and "DRY_RUN=true" in result.stderr
    assert not Path(launch_env["LAUNCH_CAPTURE"]).exists()


@pytest.mark.parametrize("recipe", RECIPES)
def test_rjob_preserves_public_inputs_and_uses_native_preview(recipe, launch_env):
    launch_env.update(DRY_RUN="true", MODEL="submitter-only", GLOBAL_BATCH_SIZE="128")
    mount = "--mount=example:/data/input records"
    overrides = ["-e", "AUTO_RESUME=1", "-e", "MASTER_PORT=29123"]
    for key in ("DATA_DIR", "TOKENIZER_PATH", "TOKENIZER_PROVENANCE", "WANDB_PROJECT"):
        overrides.extend(["-e", f"{key}={launch_env[key]}"])
    if recipe == "scaling_ladder":
        overrides.extend(["-e", "MODEL=ncp32_h1024", "-e", "COMPUTE_BUDGET=7e19"])
    launch(recipe, "rjob.sh", launch_env, mount, *overrides).check_returncode()
    args = captured(launch_env)["args"]
    assert args[0] == "submit"
    assert "--dry-run=true" in args and mount in args
    assert "--host-network=true" in args and "--use-file-store=False" in args
    assert "--namespace=example-namespace" in args and "--charged-group=example-group" in args
    assert "-P=2" in args and "--gpu=8" in args and "--cpu=64" in args and "--memory=524288" in args
    assert args[-3:] == ["--", "bash", str(ROOT / "examples/v1" / recipe / "entrypoint.sh")]
    assert "--image=registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20261105_76e7051" in args
    selected = forwarded(args)
    assert selected["DISTRIBUTED_JOB"] == "true" and selected["NODE_COUNT"] == "2"
    for key in ("WORK_DIR", "TOKENIZER_PATH", "TOKENIZER_PROVENANCE", "PROC_PER_NODE"):
        assert selected[key] == launch_env[key]
    assert selected["DATA_DIR"] == launch_env["DATA_DIR"]
    assert "WANDB_API_KEY" not in selected and "DRY_RUN" not in selected
    assert "must-not-be-forwarded" not in str(args)
    assert selected["WANDB_PROJECT"] == launch_env["WANDB_PROJECT"]
    if recipe == "scaling_ladder":
        assert selected["MODEL"] == "ncp32_h1024" and selected["COMPUTE_BUDGET"] == "7e19"
    else:
        assert "MODEL" not in selected
    assert "GLOBAL_BATCH_SIZE" not in selected
    assert selected["AUTO_RESUME"] == "1" and selected["MASTER_PORT"] == "29123"


@pytest.mark.parametrize("recipe", RECIPES)
def test_explicit_overrides_preserve_values_without_copying_submitter_environment(recipe, launch_env):
    launch(recipe, "rjob.sh", launch_env).check_returncode()
    args = captured(launch_env)["args"]
    selected = forwarded(args)
    assert "--dry-run=false" in args
    for key in ("INTRA_LAYER_MICRO_BATCH", "QUACK_COMPILE_WORKERS", "PYTORCH_ALLOC_CONF"):
        assert key not in selected
    launch_env.update(
        QUACK_COMPILE_WORKERS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True value=* literal=$(never-run)",
        AUTO_RESUME="",
        INTRA_LAYER_MICRO_BATCH="2",
    )
    launch(recipe, "rjob.sh", launch_env).check_returncode()
    selected = forwarded(captured(launch_env)["args"])
    keys = ("QUACK_COMPILE_WORKERS", "PYTORCH_ALLOC_CONF", "AUTO_RESUME", "INTRA_LAYER_MICRO_BATCH")
    assert not any(key in selected for key in keys)
    overrides = [f"--env={key}={launch_env[key]}" for key in keys]
    launch(recipe, "rjob.sh", launch_env, *overrides).check_returncode()
    selected = forwarded(captured(launch_env)["args"])
    for key in keys:
        assert selected[key] == launch_env[key]
    # Direct launches still inherit runtime and config overrides normally.
    launch(recipe, "entrypoint.sh", launch_env).check_returncode()
    direct_env = captured(launch_env)["env"]
    assert direct_env["QUACK_COMPILE_WORKERS"] == "1" and direct_env["AUTO_RESUME"] == ""


@pytest.mark.parametrize("recipe", RECIPES)
def test_entrypoint_propagates_launcher_failure(recipe, launch_env):
    launch_env["COMMAND_EXIT"] = "17"
    assert launch(recipe, "entrypoint.sh", launch_env).returncode == 17


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("script", ["entrypoint.sh", "rjob.sh"])
def test_empty_work_dir_uses_named_run_directory(recipe, script, launch_env):
    launch_env["WORK_DIR"] = ""
    launch(recipe, script, launch_env).check_returncode()
    record = captured(launch_env)
    values = record["env"] if script == "entrypoint.sh" else forwarded(record["args"])
    output_root = OUTPUT_ROOTS.get(recipe, ROOT / "work_dirs")
    assert values["WORK_DIR"] == str(output_root / recipe / "recipe-preview")


@pytest.mark.parametrize("recipe", RECIPES)
def test_examples_have_editable_defaults_without_external_setup(recipe, launch_env):
    env = {key: launch_env[key] for key in ("PATH", "LAUNCH_CAPTURE")}
    env["DRY_RUN"] = "true"
    launch(recipe, "rjob.sh", env).check_returncode()
    args = captured(env)["args"]
    selected = forwarded(args)
    name = "vanilla-d16-pretrain" if recipe == "vanilla_d16" else recipe.replace("_", "-")
    assert f"--name={name}" in args
    shared = recipe in ("vanilla_d16", "ncp_d32")
    assert f"--namespace={'ailab-llmshare' if shared else 'ailab-llmarchitecture'}" in args
    assert f"--charged-group={'llmshare_gpu' if shared else 'llmarchitecture_gpu'}" in args
    nodes = {"vanilla_d32": 32, "ncp_d32": 16, "qwen35_48l": 4, "vanilla_d16": 4}.get(recipe, 1)
    assert f"-P={nodes}" in args
    assert "--gpu=8" in args and "--dry-run=true" in args
    assert selected["WORK_DIR"] == str(OUTPUT_ROOTS.get(recipe, ROOT / "work_dirs") / recipe / name)
    assert set(selected) == {"DISTRIBUTED_JOB", "NODE_COUNT", "PROC_PER_NODE", "WORK_DIR"}
    del env["DRY_RUN"]
    launch(recipe, "entrypoint.sh", env).check_returncode()
    worker = captured(env)
    assert worker["env"]["WORLD_SIZE"] == "8"
    assert worker["env"]["WORK_DIR"] == selected["WORK_DIR"]
    assert worker["env"]["TOKENIZER_PATH"] == (
        "/mnt/shared-storage-gpfs2/plm-gpfs/public_data_model/data/dolma3_mix-150B-1025/"
        "megatron_qwen35_8192/tokenizer/Qwen3.5-0.8B-Base"
    )
    provenance = Path(worker["env"]["TOKENIZER_PROVENANCE"]).resolve()
    assert provenance == ROOT / "examples/v1/scaling_ladder/tokenizer_provenance.json"
    assert provenance.is_file()
    public_data = "/mnt/shared-storage-user/linzhouhan/public_data"
    expected_data = f"{public_data}/olmo-500B-qwen35-tokenized"
    if recipe in ("vanilla_d32", "ncp_d32"):
        expected_data = f"{public_data}/A_rebalanced_276B/tokenized/a276-indexed-selected-v3"
    assert worker["env"]["DATA_DIR"] == expected_data
    mounts = [value.removeprefix("--mount=") for value in args if value.startswith("--mount=")]
    expected_mounts = [
        "gpfs://gpfs1/llmrazor-share:/mnt/shared-storage-user/llmrazor-share",
        "gpfs://gpfs1/linzhouhan:/mnt/shared-storage-user/linzhouhan",
        "gpfs://gpfs2/plm-gpfs:/mnt/shared-storage-gpfs2/plm-gpfs",
    ]
    assert mounts == (expected_mounts[1:] if shared else expected_mounts)
    for key in ("DATA_DIR", "TOKENIZER_PATH"):
        path = Path(worker["env"][key])
        assert any(Path(mount.rsplit(":", 1)[1]) in path.parents for mount in mounts)
    assert worker["env"]["WANDB_PROJECT"] == "NCP-MoE"


@pytest.mark.parametrize(
    ("variant", "longcat", "override", "expected"),
    [("ncp", "0", None, "0"), ("ncp", "0", "1", "1"), ("ncp", "1", None, "1"), ("meta", "0", None, "1")],
)
def test_qwen35_48l_rmsnorm_route(
    launch_env: dict, variant: str, longcat: str, override: str | None, expected: str
) -> None:
    launch_env.update(VARIANT=variant, LONGCAT=longcat)
    if override is not None:
        launch_env["XTUNER_USE_NATIVE_RMSNORM"] = override
    launch("qwen35_48l", "entrypoint.sh", launch_env).check_returncode()
    assert captured(launch_env)["env"]["XTUNER_USE_NATIVE_RMSNORM"] == expected
