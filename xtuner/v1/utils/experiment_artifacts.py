"""Portable, immutable experiment records without credentials or runtime
data."""

import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4


_SECRET_KEY = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|access[_-]?key|secret|password|passwd|credentials?|"
    r"authorization|webhook|cookie|token)(?:$|[_-])",
    re.IGNORECASE,
)
_SECRET_LITERAL = re.compile(
    r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|"
    r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,})|"
    r"https?://[^\s/@]+@|"
    r"(?i:(?:api[_-]?key|access[_-]?token|secret|password|webhook)[\w-]*"
    r"[\"']?\s*[:=]\s*[\"'][^\"'\n]{8,}[\"'])"
)
_PRIVATE_PARTS = {".git", ".local", ".aws", ".ssh", ".codex", ".agents", "secrets", "credentials"}

_SHELL_ASSIGNMENT = re.compile(r"(?:^|[;\s])[+-]?(?:export[ \t]+)?(?P<key>[A-Za-z_]\w*)=(?P<value>[^\s;#(){}]+)")


def _contains_sensitive_content(text: str) -> bool:
    if _SECRET_LITERAL.search(text):
        return True
    for match in _SHELL_ASSIGNMENT.finditer(text):
        value = match["value"]
        if _SECRET_KEY.search(match["key"]) and len(value) >= 8 and not value.startswith(("$", "`", '"$', "'$")):
            return True
    return False


def _sanitize_argv(argv: list[str]) -> list[str]:
    result = []
    redact_next = False
    for argument in argv:
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        option, separator, _ = argument.partition("=")
        if option.startswith("-") and _SECRET_KEY.search(option.lstrip("-")):
            result.append(option + "=<redacted>" if separator else option)
            redact_next = not separator
        else:
            result.append(sanitize_metadata(argument))
    return result


def sanitize_metadata(value: Any) -> Any:
    """Redact credentials from JSON-compatible config or environment metadata.

    Args:
        value (Any): Nested mapping, sequence or scalar metadata.

    Returns:
        Any: A JSON-compatible copy with sensitive values redacted.
    """
    if isinstance(value, Mapping):
        return {
            str(key): "<redacted>" if _SECRET_KEY.search(str(key)) else sanitize_metadata(item)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        if _contains_sensitive_content(value):
            return "<redacted>"
        if value.startswith(("http://", "https://")):
            parts = urlsplit(value)
            query = [
                (key, "<redacted>" if _SECRET_KEY.search(key) or key.lower() in {"sig", "signature"} else item)
                for key, item in parse_qsl(parts.query, keep_blank_values=True)
            ]
            return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
    return value


def redact_git_patch(patch: str) -> str:
    """Withhold a patch containing credentials instead of saving a partial
    patch.

    Args:
        patch (str): Git diff contents.

    Returns:
        str: The original patch or an explicit omission notice.
    """
    secrets = [value for key, value in os.environ.items() if _SECRET_KEY.search(key) and len(value) >= 8]
    if _contains_sensitive_content(patch) or any(secret in patch for secret in secrets):
        return "Patch withheld because it contains credential-like content.\n"
    return patch


def record_experiment(
    experiment_dir: Path,
    config: Mapping[str, Any],
    *,
    source_root: Path,
    config_path: Path | None = None,
    launch_files: tuple[Path, ...] = (),
    environment: Mapping[str, str] | None = None,
    argv: list[str] | None = None,
) -> Path:
    """Save one immutable launch record and the actual tracked source files.

    The source archive includes Git-tracked files and explicitly selected launch/config
    files. Stage intended new source files before running an experiment. Git status lists
    other untracked paths without reading their contents; git.json lists excluded files.

    Args:
        experiment_dir (Path): Experiment directory containing logs and checkpoints.
        config (Mapping[str, Any]): Fully resolved trainer configuration.
        source_root (Path): Source checkout used by the current process.
        config_path (Path | None): Executed configuration file, if any.
        launch_files (tuple[Path, ...]): Launch scripts explicitly used by this recipe.
        environment (Mapping[str, str] | None): Environment to redact and record; defaults to this process.
        argv (list[str] | None): Invocation arguments; defaults to this process.

    Returns:
        Path: A new artifacts directory; existing attempts are never overwritten.
    """
    source_root = source_root.resolve()
    environment = dict(os.environ if environment is None else environment)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid4().hex[:8]
    output = experiment_dir / "artifacts" / attempt
    output.mkdir(parents=True, exist_ok=False)
    secrets = [value for key, value in environment.items() if _SECRET_KEY.search(key) and len(value) >= 8]

    def safe_content(data: bytes) -> bool:
        text = data.decode("utf-8", errors="replace")
        return not _contains_sensitive_content(text) and not any(secret in text for secret in secrets)

    def write_json(name: str, payload: Any) -> None:
        text = json.dumps(sanitize_metadata(payload), indent=2, ensure_ascii=False)
        for secret in secrets:
            text = text.replace(secret, "<redacted>")
        (output / name).write_text(text + "\n")

    def git(*args: str) -> subprocess.CompletedProcess[bytes]:
        command = ["git", "-C", str(source_root), *args]
        try:
            return subprocess.run(command, capture_output=True, check=False)
        except FileNotFoundError:
            return subprocess.CompletedProcess(command, returncode=127, stdout=b"", stderr=b"git is unavailable")

    write_json("resolved_config.json", config)
    write_json("environment.json", environment)
    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "tokenizers", "sonic-moe", "quack-kernels", "wandb"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    write_json("runtime.json", {"python": sys.version, "executable": sys.executable, "packages": versions})
    write_json(
        "invocation.json",
        {
            "argv": _sanitize_argv(sys.argv if argv is None else argv),
            "cwd": str(Path.cwd()),
            "hostname": socket.gethostname(),
            "python": sys.executable,
        },
    )
    revision = git("rev-parse", "HEAD")
    metadata: dict[str, Any] = {"source_root": str(source_root), "commit": None, "excluded_files": []}
    paths: set[Path] = set()
    if revision.returncode == 0:
        metadata.update(
            commit=revision.stdout.decode().strip(),
            branch=git("branch", "--show-current").stdout.decode().strip(),
            status=git("status", "--short").stdout.decode(),
            remotes=git("remote", "-v").stdout.decode(),
            submodules=git("submodule", "status").stdout.decode(),
        )
        paths.update(source_root / os.fsdecode(name) for name in git("ls-files", "-z").stdout.split(b"\0") if name)
        for name, args in (("staged.diff", ("diff", "--cached", "--binary")), ("unstaged.diff", ("diff", "--binary"))):
            patch = git(*args).stdout
            if safe_content(patch):
                (output / name).write_bytes(patch)
            else:
                metadata.setdefault("withheld_patches", []).append(name)
                (output / name).write_text("Patch withheld because it contains credential-like content.\n")
    else:
        # Installed packages have no Git index. Preserve their Python sources.
        paths.update((source_root / "xtuner").rglob("*.py"))
    if config_path is not None:
        paths.add(config_path.resolve())
        launch_files = (*launch_files, *config_path.resolve().parent.glob("*.sh"))
    paths.update(path.resolve() for path in launch_files)
    hashes = {}
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for path in sorted(paths):
            relative = path.relative_to(source_root) if path.is_relative_to(source_root) else None
            name = str(relative) if relative is not None else "launch/" + path.name
            if (
                path.is_symlink()
                or not path.is_file()
                or any(part in _PRIVATE_PARTS for part in path.parts)
                or path.name.startswith(".env")
                or ".bak" in path.name
            ):
                metadata["excluded_files"].append(name)
                continue
            data = path.read_bytes()
            if not safe_content(data):
                metadata["excluded_files"].append(name)
                continue
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), path.stat().st_mode & 0o777
            archive.addfile(info, io.BytesIO(data))
            hashes[name] = hashlib.sha256(data).hexdigest()
            if path == (config_path.resolve() if config_path is not None else None) or path in launch_files:
                destination = output / "launch" / path.name
                if destination.exists() and destination.read_bytes() != data:
                    raise ValueError(f"Launch files have duplicate names: {path.name}")
                destination.parent.mkdir(exist_ok=True)
                destination.write_bytes(data)
    write_json("git.json", metadata)
    write_json("source_manifest.json", hashes)
    return output
