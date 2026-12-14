"""Real MMIDIDX reader and full online loss/attention context round trip."""

import json

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.interntrain.offline_control import OfflineControlDataloader, fingerprint, write_packs


def item(offset=0):
    ctx = SequenceContext(
        input_ids=torch.tensor([[10 + offset, 11, 12, 13, 20, 21, 248319, 248319]]),
        cu_seq_lens_q=torch.tensor([0, 4, 6, 8], dtype=torch.int32),
        cu_seq_lens_k=torch.tensor([0, 4, 6, 8], dtype=torch.int32),
        max_length_q=4,
        max_length_k=4,
        num_padding=2,
    )
    # Prompt masks, an inter-window target and a masked padding tail coexist.
    return dict(seq_ctx=ctx, shifted_labels=torch.tensor([[-100, 12, 13, 19, 21, -100, -100, -100]]))


def test_roundtrip_once_shifted_labels_boundaries_and_repeated_resume(tmp_path):
    batches = [[item(0), item(1)], [item(2)], [item(3), item(4)]]
    root = tmp_path / "capture"
    write_packs(root, batches, identity="fixture-v1")
    loader = OfflineControlDataloader(root)
    live = iter(loader)
    assert [fingerprint(x) for x in next(live)] == [fingerprint(x) for x in batches[0]]
    state = loader.get_state_dict()
    restored = OfflineControlDataloader(root)
    restored.load_state_dict(state)
    first = next(iter(restored))
    assert fingerprint(first[0]) == fingerprint(batches[1][0])
    twice = OfflineControlDataloader(root)
    twice.load_state_dict(restored.get_state_dict())
    assert [[fingerprint(x) for x in batch] for batch in twice] == [[fingerprint(x) for x in batches[2]]]
    native = loader.dataset[0]
    assert native["labels"][1] == 11  # Native labels intentionally differ from the supervised sidecar.
    assert native["input_ids"] == batches[0][0]["seq_ctx"].input_ids[0].tolist()


def test_member_corruption_is_rejected(tmp_path):
    root = tmp_path / "capture"
    write_packs(root, [[item()]], identity="fixture-v1")
    (root / "labels.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="member mismatch"):
        OfflineControlDataloader(root)


@pytest.mark.parametrize(
    "schema,positions",
    [("paired-native-indexed-v1", False), ("paired-native-indexed-v1", True), ("paired-native-indexed-v2", False)],
)
def test_unsupported_or_missing_position_contract_rejected_at_construction(tmp_path, schema, positions):
    root = tmp_path / "capture"
    write_packs(root, [[item()]], identity="fixture")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema"] = schema
    if not positions:
        del manifest["files"]["positions.bin"]
        (root / "positions.bin").unlink()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="v1 is unsupported" if schema.endswith("v1") else "exact position IDs"):
        OfflineControlDataloader(root)
