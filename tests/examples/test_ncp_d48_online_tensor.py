import hashlib
import importlib.util
import math
import os
import runpy
import subprocess
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.model.base import ModelOutputs


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "examples/v1/ncp_d48_gr_ngram"


@pytest.fixture
def tensor_module():
    path = RECIPE / "expanded_tensor.py"
    spec = importlib.util.spec_from_file_location("_d48_test_expanded_tensor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_item(padding, boundaries, context_length=8192):
    input_ids = torch.arange(context_length, dtype=torch.int64).unsqueeze(0)
    labels = input_ids.clone()
    if padding:
        labels[0, -padding:] = -100
    position_ids = torch.arange(context_length, dtype=torch.int64).unsqueeze(0)
    return {
        "seq_ctx": SequenceContext(
            input_ids=input_ids,
            cu_seq_lens_q=torch.tensor(boundaries, dtype=torch.int32),
            cu_seq_lens_k=torch.tensor(boundaries, dtype=torch.int32),
            max_length_q=max(boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)),
            max_length_k=max(boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)),
            position_ids=position_ids,
            num_padding=padding,
            device="cpu",
        ),
        "shifted_labels": labels,
    }


def test_tensor_roundtrip_preserves_tokens_boundaries_and_padding(tensor_module):
    original = [
        make_item(0, [0, 8192]),
        make_item(4, [0, 4096, 8192]),
        make_item(2048, [0, 1024, 4096, 6144, 8192]),
    ]
    boundary_width = max(item["seq_ctx"].cu_seq_lens_q.numel() for item in original)
    payload = tensor_module.pack_batch(original, boundary_width)
    restored = tensor_module.unpack_batch(payload, len(original), boundary_width)
    for actual, expected in zip(restored, original, strict=True):
        ctx, expected_ctx = actual["seq_ctx"], expected["seq_ctx"]
        assert torch.equal(ctx.input_ids, expected_ctx.input_ids)
        assert torch.equal(actual["shifted_labels"], expected["shifted_labels"])
        assert torch.equal(ctx.position_ids, expected_ctx.position_ids)
        assert torch.equal(ctx.cu_seq_lens_q, expected_ctx.cu_seq_lens_q)
        assert torch.equal(ctx.cu_seq_lens_k, expected_ctx.cu_seq_lens_k)
        assert ctx.cu_seq_lens_q.dtype == ctx.cu_seq_lens_k.dtype == torch.int32
        assert ctx.num_padding == expected_ctx.num_padding
        assert ctx.max_length_q == expected_ctx.max_length_q
        assert ctx.max_length_k == expected_ctx.max_length_k
        assert ctx.valid_sequence_length == 8192 - expected_ctx.num_padding


def test_tensor_roundtrip_supports_configured_context_length(tensor_module):
    original = [
        make_item(64, [0, 1024, 4096], context_length=4096),
        make_item(128, [0, 512, 1536, 4096], context_length=4096),
    ]
    boundary_width = max(item["seq_ctx"].cu_seq_lens_q.numel() for item in original)
    payload = tensor_module.pack_batch(original, boundary_width, context_length=4096)
    restored = tensor_module.unpack_batch(payload, len(original), boundary_width, context_length=4096)
    for actual, expected in zip(restored, original, strict=True):
        ctx, expected_ctx = actual["seq_ctx"], expected["seq_ctx"]
        assert torch.equal(ctx.input_ids, expected_ctx.input_ids)
        assert torch.equal(actual["shifted_labels"], expected["shifted_labels"])
        assert torch.equal(ctx.position_ids, expected_ctx.position_ids)
        assert torch.equal(ctx.cu_seq_lens_q, expected_ctx.cu_seq_lens_q)
        assert torch.equal(ctx.cu_seq_lens_k, expected_ctx.cu_seq_lens_k)
        assert ctx.valid_sequence_length == 4096 - expected_ctx.num_padding


def test_tensor_payload_rejects_invalid_geometry(tensor_module):
    item = make_item(0, [0, 8192])
    payload = tensor_module.pack_batch([item], 2)
    with pytest.raises(ValueError, match="payload geometry"):
        tensor_module.unpack_batch(payload, 2, 2)
    item["seq_ctx"].position_ids = None
    with pytest.raises(ValueError, match="position_ids"):
        tensor_module.pack_batch([item], 2)


@pytest.mark.parametrize("sequence_length", [None, 4096])
@pytest.mark.parametrize("intra_layer_micro_batch", [8, 4, 2])
def test_production_config_preserves_formal_checkpoint_and_resume(
    monkeypatch, tmp_path, sequence_length, intra_layer_micro_batch
):
    expected_length = sequence_length or 8192
    external = tmp_path / "external_data"
    external.mkdir()
    (external / "reader.py").write_text(f"PACK_LENGTH = {expected_length}\n")
    config = external / "config.py"
    config.write_text(
        "from xtuner.v1.datasets.config import BaseDataloaderConfig\n"
        "from .reader import PACK_LENGTH\n"
        "class OfflineOBFDConfig(BaseDataloaderConfig):\n"
        "    manifest_path: str\n"
        "    context_length: int = PACK_LENGTH\n"
        "    def build(self, *args, **kwargs):\n"
        "        raise NotImplementedError('Data reading is outside this recipe test')\n"
    )
    monkeypatch.setenv("DATALOADER_CONFIG", str(config))
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    monkeypatch.setenv("TOKENIZER_PATH", str(tmp_path))
    monkeypatch.setenv("WORLD_SIZE", "256")
    monkeypatch.setenv("AUTO_RESUME", "1")
    monkeypatch.setenv("OPTIMIZER", "muon")
    for key in (
        "SMOKE_TEST",
        "GLOBAL_BATCH_SIZE",
        "INTRA_LAYER_MICRO_BATCH",
        "TOTAL_STEP",
        "TRAIN_TOKENS",
        "SEQUENCE_LENGTH",
    ):
        monkeypatch.delenv(key, raising=False)
    if sequence_length is not None:
        monkeypatch.setenv("SEQUENCE_LENGTH", str(sequence_length))
    monkeypatch.setenv("INTRA_LAYER_MICRO_BATCH", str(intra_layer_micro_batch))
    result = runpy.run_path(str(RECIPE / "production_config.py"))
    trainer, contract = result["trainer"], result["run_contract"]
    horizon = math.ceil(100_000_000_000 / (2048 * expected_length))
    assert trainer.global_batch_size == 2048
    assert trainer.intra_layer_micro_batch == intra_layer_micro_batch
    assert contract["global_tokens"] == 2048 * expected_length
    assert contract["tokens_per_gpu"] == 8 * expected_length
    assert contract["grad_accumulation_steps"] == 8 // intra_layer_micro_batch
    assert trainer.dataloader_cfg.context_length == expected_length
    assert contract["recomputed_layers"] == 44
    assert trainer.checkpoint_interval == 1000 and trainer.checkpoint_steps == (horizon,)
    assert trainer.auto_resume is True
    assert trainer.optimizer_metrics_cfg is None and trainer.internal_metrics_cfg is None
    assert trainer.model_cfg.log_per_layer_maxvio is False


def _run_online_launcher(tmp_path, overrides):
    capture = tmp_path / "rjob-args"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_rjob = fake_bin / "rjob"
    fake_rjob.write_text('#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$CAPTURE_FILE"\n')
    fake_rjob.chmod(0o755)
    env = os.environ.copy()
    for name in (
        "D48_CONFIG_PATH",
        "DATALOADER_CONFIG",
        "DATA_ROOT",
        "DATA_RECIPE",
        "DATA_PREP",
        "INDEX_ROOT",
        "OFFLINE_DATA_MANIFEST",
        "D48_ONLINE_LANES",
        "D48_ONLINE_LOGICAL_DP",
        "OPTIMIZER",
        "INTRA_LAYER_MICRO_BATCH",
        "SEQUENCE_LENGTH",
        "NUM_NODES",
        "PROC_PER_NODE",
    ):
        env.pop(name, None)
    env.update(
        PATH=f"{fake_bin}:{env['PATH']}",
        CAPTURE_FILE=str(capture),
        JOB_NAME="d48-online-test",
        WORK_DIR=str(tmp_path),
        DRY_RUN="true",
        NAMESPACE="ailab-llmarchitecture",
        CHARGED_GROUP="llmarchitecture_gpu_pool",
        **overrides,
    )
    subprocess.run(["bash", str(RECIPE / "rjob_online.sh")], env=env, check=True, capture_output=True)
    args = capture.read_text().splitlines()
    assert args[0] == "submit"
    assert "--dry-run=true" in args
    submitted = {}
    for index, arg in enumerate(args):
        if arg == "-e":
            name, value = args[index + 1].split("=", 1)
            submitted[name] = value
    return submitted


def test_online_launcher_uses_online_defaults(tmp_path):
    submitted = _run_online_launcher(tmp_path, {})
    assert submitted["D48_CONFIG_PATH"] == str(RECIPE / "production_config.py")
    assert submitted["DATALOADER_CONFIG"] == str(RECIPE / "online_config.py")
    assert submitted["OFFLINE_DATA_MANIFEST"].endswith("/ncp-d48-j20-08/manifest.json")
    assert submitted["OPTIMIZER"] == "muon"
    assert submitted["INTRA_LAYER_MICRO_BATCH"] == "8"
    assert submitted["D48_ONLINE_LANES"] == "8"
    assert submitted["D48_ONLINE_LOGICAL_DP"] == "32"
    assert submitted["SEQUENCE_LENGTH"] == "8192"


def test_online_launcher_derives_logical_dp_for_16_gpus(tmp_path):
    submitted = _run_online_launcher(tmp_path, {"NUM_NODES": "2", "PROC_PER_NODE": "8"})
    assert submitted["D48_ONLINE_LOGICAL_DP"] == "2"


def test_online_launcher_preserves_user_overrides(tmp_path):
    submitted = _run_online_launcher(
        tmp_path,
        {
            "DATALOADER_CONFIG": str(tmp_path / "custom_online.py"),
            "OFFLINE_DATA_MANIFEST": str(tmp_path / "custom_manifest.json"),
            "DATA_PREP": str(tmp_path / "prepared"),
            "OPTIMIZER": "adamw",
            "INTRA_LAYER_MICRO_BATCH": "4",
            "D48_ONLINE_LANES": "4",
            "D48_ONLINE_LOGICAL_DP": "16",
            "SEQUENCE_LENGTH": "4096",
        },
    )
    assert submitted["DATALOADER_CONFIG"] == str(tmp_path / "custom_online.py")
    assert submitted["OFFLINE_DATA_MANIFEST"] == str(tmp_path / "custom_manifest.json")
    assert submitted["DATA_PREP"] == str(tmp_path / "prepared")
    assert submitted["INDEX_ROOT"] == str(tmp_path / "prepared/index")
    assert submitted["OPTIMIZER"] == "adamw"
    assert submitted["INTRA_LAYER_MICRO_BATCH"] == "4"
    assert submitted["D48_ONLINE_LANES"] == "4"
    assert submitted["D48_ONLINE_LOGICAL_DP"] == "16"
    assert submitted["SEQUENCE_LENGTH"] == "4096"


class _GAOutput(ModelOutputs):
    def free_nongrad_feature(self) -> None:
        pass


class _GAModel:
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.microbatch_sizes = []
        self.full_batch_sizes = []
        self.sync_events = []

    def pre_micro_batch_forward(self, batches):
        self.full_batch_sizes.append(len(batches))
        return {}

    def post_micro_batch_forward(self, _outputs):
        return {}

    def set_requires_gradient_sync(self, enabled):
        self.sync_events.append(enabled)

    def set_reshard_after_backward(self, _enabled):
        pass

    def __call__(self, *, seq_ctx, loss_ctx):
        contexts = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]
        self.microbatch_sizes.append(len(contexts))
        losses = [(self.weight * ctx.input_ids.float().mean()).square() for ctx in contexts]
        return _GAOutput(loss=torch.stack(losses).sum())


class _GAData:
    def __init__(self, packs_per_batch):
        self.packs_per_batch = packs_per_batch
        self.consumer = SimpleNamespace(identity="d48-ga-functional-v1", iterator=None)
        self.runtime_receipt = {"workers": 0}
        self.train_state = None
        self.steps = 0
        self.last_batch_sources = []

    def __iter__(self):
        while self.steps < 2:
            items = []
            for index in range(self.packs_per_batch):
                item = make_item(0, [0, 8], context_length=8)
                value = self.steps * self.packs_per_batch + index + 1
                item["seq_ctx"].input_ids.fill_(value)
                item["shifted_labels"].fill_(value)
                items.append(item)
            self.last_batch_sources = [f"{self.steps}/{index}" for index in range(self.packs_per_batch)]
            self.steps += 1
            yield items

    def get_state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = state["steps"]

    def close(self):
        pass


def _ga_engine(intra_layer_micro_batch):
    engine = object.__new__(TrainEngine)
    engine.fsdp_cfg = SimpleNamespace(gradient_accumulation_no_sync=True)
    engine.intra_layer_micro_batch = intra_layer_micro_batch
    engine._count = 0
    engine.model = _GAModel()
    engine._maybe_precompute_float8_dynamic_scale_for_fsdp = lambda: None
    return engine


def _online_ga_worker(rank, root):
    root = Path(root)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo'}", rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        from examples.v1.ncp_d48_gr_ngram import dependencies

        dependencies.activate = lambda: None
        os.environ.update(INDEX_ROOT=str(root), D48_ONLINE_LANES="2", D48_ONLINE_LOGICAL_DP="1")
        spec = importlib.util.spec_from_file_location("_d48_ga_online_config", RECIPE / "online_config.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manifest = {"tokenizer_provenance": {"backend_sha256": hashlib.sha256(b"audited").hexdigest()}}
        module.prepare_data.verify_manifest = lambda *args, **kwargs: manifest
        module.data.build_loader = lambda _manifest, _tokenizer, **kwargs: _GAData(kwargs["packs_per_batch"])
        config = module.OfflineOBFDConfig(manifest_path="unused", context_length=8)

        def make_tokenizer(eos=248044, backend="audited"):
            return SimpleNamespace(
                name_or_path="fixture",
                eos_token_id=eos,
                pad_token_id=248044,
                backend_tokenizer=SimpleNamespace(to_str=lambda: backend),
            )

        mesh = SimpleNamespace(size=lambda: 2)

        def make_loader(tokenizer):
            return config.build(
                tokenizer, mesh, global_batch_size=8, micro_batch_size=4, seed=1234, total_step=2
            )

        with pytest.raises(RuntimeError, match="EOS/pad 248044"):
            make_loader(make_tokenizer(eos=0))
        with pytest.raises(RuntimeError, match="backend differs"):
            make_loader(make_tokenizer(backend="wrong"))

        reference_loss = reference_grad = None
        for ga in (1, 2, 4):
            loader = make_loader(make_tokenizer())
            if rank == 0:
                assert loader.base.reader_dp_width == 2
            engine = _ga_engine(4 // ga)
            iterator = iter(loader)
            batch = next(iterator)
            engine_input = [{"seq_ctx": item["seq_ctx"], "loss_ctx": None} for item in batch]
            with patch("xtuner.v1.engine.train_engine.DEVICE", torch.device("cpu")):
                result = engine.train_step(engine_input)
            assert engine.model.full_batch_sizes == [4]
            assert engine.model.microbatch_sizes == [4 // ga] * ga
            assert engine.model.sync_events == ([] if ga == 1 else [False, True, True])
            if reference_loss is None:
                reference_loss = result["total_loss"]
                reference_grad = engine.model.weight.grad.detach().clone()
            else:
                assert result["total_loss"] == pytest.approx(reference_loss)
                torch.testing.assert_close(engine.model.weight.grad, reference_grad)

            checkpoint = root / f"ga{ga}"
            loader.save_checkpoint(checkpoint)
            expected = next(iterator)
            expected_sources = loader.last_batch_sources
            restored = make_loader(make_tokenizer())
            restored.load_checkpoint(checkpoint)
            actual = next(iter(restored))
            assert restored.last_batch_sources == expected_sources
            for restored_item, expected_item in zip(actual, expected, strict=True):
                torch.testing.assert_close(restored_item["seq_ctx"].input_ids, expected_item["seq_ctx"].input_ids)
                torch.testing.assert_close(restored_item["seq_ctx"].position_ids, expected_item["seq_ctx"].position_ids)
                torch.testing.assert_close(restored_item["shifted_labels"], expected_item["shifted_labels"])
            loader.close()
            restored.close()
    finally:
        dist.destroy_process_group()


def test_online_ga2_ga4_match_ga1_and_resume(tmp_path):
    mp.spawn(_online_ga_worker, args=(str(tmp_path),), nprocs=2, join=True)


def _broken_pack_worker(rank, root):
    from examples.v1.ncp_d48_gr_ngram.expanded_tensor import ExpandedTensorDataloader

    class BrokenBase:
        packs_per_batch = 2
        consumer = SimpleNamespace(identity="broken-pack")
        runtime_receipt = {}
        last_batch_sources = ["first", "second"]

        def __iter__(self):
            valid = make_item(0, [0, 8], context_length=8)
            broken = make_item(0, [0, 8], context_length=8)
            broken["seq_ctx"].position_ids = None
            yield [valid, broken]

    dist.init_process_group(
        "gloo", init_method=f"file://{root}/gloo", rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    try:
        loader = ExpandedTensorDataloader(
            lambda _mesh: BrokenBase(), sp=1, logical_dp=1, lanes=2, gas=1, context_length=8
        )
        with pytest.raises(RuntimeError, match="position_ids"):
            next(iter(loader))
    finally:
        dist.destroy_process_group()


def test_tensor_pack_failure_reaches_both_ranks(tmp_path):
    mp.start_processes(_broken_pack_worker, args=(str(tmp_path),), nprocs=2, join=True, start_method="fork")


def test_online_launcher_shell_syntax():
    subprocess.run(["bash", "-n", str(RECIPE / "rjob_online.sh")], check=True)
    subprocess.run(["bash", "-n", str(RECIPE / "entrypoint.sh")], check=True)
