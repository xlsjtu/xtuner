"""Experiment records preserve executed code and never overwrite prior
attempts."""

import importlib.util
import json
import subprocess
import tarfile
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "experiment_artifacts", Path(__file__).parents[2] / "xtuner/v1/utils/experiment_artifacts.py"
)
assert spec is not None and spec.loader is not None
artifacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifacts)


def test_metadata_redacts_credentials_without_hiding_training_token_counts():
    source = {
        "WANDB_API_KEY": "never-record-this-value",
        "tokenizer_path": "/data/tokenizer",
        "num_tokens": 8192,
        "nested": [{"access_token": "secret-value", "weight_decay": 0.1}],
        "url": "https://host/file?signature=hidden&version=2",
    }
    saved = artifacts.sanitize_metadata(source)
    assert saved["WANDB_API_KEY"] == "<redacted>"
    assert saved["nested"][0]["access_token"] == "<redacted>"
    assert "hidden" not in saved["url"]
    assert saved["tokenizer_path"] == "/data/tokenizer"
    assert saved["num_tokens"] == 8192
    assert source["WANDB_API_KEY"] == "never-record-this-value"


def test_snapshot_preserves_dirty_source_launch_config_and_attempt_history(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    (repo / "model.py").write_text("width = 16\n")
    (repo / ".gitignore").write_text(".local/\n*.bak\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "initial")
    (repo / "model.py").write_text("width = 32\n")
    recipe = repo / "recipe"
    recipe.mkdir()
    config = recipe / "config.py"
    config.write_text("model_width = 32\n")
    (recipe / "entrypoint.sh").write_text("#!/bin/sh\nexec torchrun -m xtuner.v1.train.cli.sft\n")
    (repo / ".local").mkdir()
    (repo / ".local" / "private").write_text("private-data-not-for-the-archive")
    payload = {"model_cfg": {"width": 32, "subclass_option": True}, "optim_cfg": {"momentum_type": "ema"}}
    environment = {"WORLD_SIZE": "8", "WANDB_API_KEY": "private-key-for-this-test"}
    kwargs = dict(
        source_root=repo,
        config_path=config,
        environment=environment,
        argv=["torchrun", "--secret", "private-key-for-this-test"],
    )
    first = artifacts.record_experiment(tmp_path / "experiment", payload, **kwargs)
    second = artifacts.record_experiment(tmp_path / "experiment", payload, **kwargs)
    assert first != second
    assert json.loads((first / "resolved_config.json").read_text()) == payload
    assert "width = 32" in (first / "unstaged.diff").read_text()
    assert json.loads((first / "git.json").read_text())["commit"]
    assert (first / "launch/config.py").read_bytes() == config.read_bytes()
    assert (first / "launch/entrypoint.sh").is_file()
    with tarfile.open(first / "source.tar.gz") as archive:
        assert archive.extractfile("model.py").read() == b"width = 32\n"
        assert archive.extractfile("recipe/config.py").read() == config.read_bytes()
        assert not any(".local" in name for name in archive.getnames())
    assert "private-key-for-this-test" not in (first / "environment.json").read_text()
    assert "private-key-for-this-test" not in (first / "invocation.json").read_text()


def test_snapshot_withholds_secret_patch_and_external_symlink(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    source = repo / "config.py"
    source.write_text("width = 32\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            "initial",
        ],
        check=True,
        capture_output=True,
    )
    source.write_text('WANDB_API_KEY = "sensitive-literal-value"\n')
    outside = tmp_path / "outside.py"
    outside.write_text("external-private-content")
    (repo / "linked.py").symlink_to(outside)
    subprocess.run(["git", "-C", str(repo), "add", "linked.py"], check=True, capture_output=True)
    saved = artifacts.record_experiment(tmp_path / "experiment", {}, source_root=repo, environment={})
    assert "withheld" in (saved / "unstaged.diff").read_text().lower()
    with tarfile.open(saved / "source.tar.gz") as archive:
        assert "config.py" not in archive.getnames()
        assert "linked.py" not in archive.getnames()
    assert {"config.py", "linked.py"}.issubset(json.loads((saved / "git.json").read_text())["excluded_files"])


def test_snapshot_withholds_unquoted_shell_credentials_and_redacts_argv(tmp_path):
    repo = tmp_path / "repo"
    recipe = repo / "recipe"
    recipe.mkdir(parents=True)
    (repo / "xtuner").mkdir()
    (repo / "xtuner/model.py").write_text("width = 32\n")
    config = recipe / "config.py"
    config.write_text("width = 32\n")
    (recipe / "entrypoint.sh").write_text("#!/bin/sh\nexport WANDB_API_KEY=synthetic-shell-credential\n")
    (recipe / "rjob.sh").write_text("#!/bin/sh\nexport API_TOKEN=$API_TOKEN\n")
    saved = artifacts.record_experiment(
        tmp_path / "experiment",
        {},
        source_root=repo,
        config_path=config,
        environment={},
        argv=["train", "--api-key", "synthetic-argument-credential", "--token=synthetic-token", "--steps", "42"],
    )
    invocation = json.loads((saved / "invocation.json").read_text())
    assert invocation["argv"] == ["train", "--api-key", "<redacted>", "--token=<redacted>", "--steps", "42"]
    with tarfile.open(saved / "source.tar.gz") as archive:
        assert "recipe/entrypoint.sh" not in archive.getnames()
        assert "recipe/rjob.sh" in archive.getnames()
    assert not (saved / "launch/entrypoint.sh").exists()
    assert "recipe/entrypoint.sh" in json.loads((saved / "git.json").read_text())["excluded_files"]
    for prefix in ("+export ", "+", "-"):
        assert "withheld" in artifacts.redact_git_patch(prefix + "WANDB_API_KEY=synthetic-shell-credential\n").lower()


def test_snapshot_works_without_git_executable(tmp_path, monkeypatch):
    repo = tmp_path / "installed-package"
    (repo / "xtuner").mkdir(parents=True)
    (repo / "xtuner/model.py").write_text("width = 32\n")

    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(artifacts.subprocess, "run", missing_git)
    saved = artifacts.record_experiment(tmp_path / "experiment", {}, source_root=repo, environment={}, argv=[])
    assert json.loads((saved / "git.json").read_text())["commit"] is None
    with tarfile.open(saved / "source.tar.gz") as archive:
        assert archive.extractfile("xtuner/model.py").read() == b"width = 32\n"


def test_url_userinfo_is_redacted_in_metadata_and_source():
    for url in ("https://synthetic-token@host.example/repo", "https://user:synthetic-token@host.example/repo"):
        assert artifacts.sanitize_metadata({"remote": url}) == {"remote": "<redacted>"}
        assert "withheld" in artifacts.redact_git_patch("+origin=" + url + "\n").lower()


def test_runtime_records_installed_versions_without_loading_sdks(tmp_path, monkeypatch):
    import builtins

    repo = tmp_path / "repo"
    (repo / "xtuner").mkdir(parents=True)
    (repo / "xtuner/model.py").write_text("width = 32\n")
    expected = {
        "torch": "2.9.0",
        "transformers": "5.14.1",
        "tokenizers": "0.22.2",
        "sonic-moe": "0.1.2.post1",
        "quack-kernels": "0.4.1",
        "wandb": None,
    }

    def version(package):
        value = expected[package]
        if value is None:
            raise artifacts.importlib_metadata.PackageNotFoundError(package)
        return value

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "transformers", "tokenizers", "sonic_moe", "quack", "wandb"}
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(artifacts.importlib_metadata, "version", version)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    output = artifacts.record_experiment(tmp_path / "experiment", {}, source_root=repo, environment={}, argv=[])
    runtime = json.loads((output / "runtime.json").read_text())
    assert runtime["packages"] == expected
    assert runtime["python"] and runtime["executable"]
