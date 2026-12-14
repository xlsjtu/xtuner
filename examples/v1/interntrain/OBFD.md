# InternTrain online OBFD and lazy text replay

`HNativeDataloaderConfig` tokenizes raw input online. OBFD reorders native chunks
within a bounded window before native rendering and weighted sampling; it does
not train from offline token files. Add these switches to an existing runnable
model recipe rather than maintaining separate full/lazy experiment configs:

```python
import os
from examples.v1.interntrain.obfd_config import build_dataloader

trainer.dataloader_cfg = build_dataloader(
    source_root=os.environ["H_IT_NATIVE"],
    config_path=os.environ["H_IT_PLAN"],
    sequence_parallel_size=trainer.sp_size,
    packing=os.environ.get("IT_PACKING", "obfd"),
    text_replay_encoding=os.environ.get("IT_TEXT_ENCODING", "full"),
)
```

Launch the model recipe through the normal XTuner Trainer entry point on a
compute allocation. Set `IT_PACKING=native_pad` or `obfd`, and independently set
`IT_TEXT_ENCODING=full` or `lazy`. Use the same raw plan, initial model, optimizer,
LR, RNG and topology, with a fresh output directory per arm. `packing="native"`
keeps its existing cut/drop default; `native_pad` preserves complete tokenizer
chunks and is the padding baseline. No default packing behavior changes here.

Install the optional `obfd` extra (`ninja`) and provide a C++17 compiler and
Python headers. The CPU-only extension can be compiled before training; compute
nodes need neither a CUDA compiler nor Internet access for this extension.

## Implementation boundaries

- `obfd_packer.py`: XTuner-owned online windowing, bin assignment and recovery.
- `lazy_text_replay.py`: lazy **text** replay; messages retain full rendering.
- `vendor/obfd/`: third-party C++ core, license and pinned `upstream.json`.

The counting-bucket / segment-tree OBFD core is unmodified. Equal-length chunks
keep incoming order; equal-capacity ties use the upstream LIFO rule. Each source
in each rank/worker has its own candidate window, bounded by token/chunk budgets.
One window may exceed its token budget by at most one context. This does not
reproduce Megatron's global offline permutation. Multiple active sources and
workers multiply live memory; the budget is not a global memory bound.

The last incomplete bin of a non-final window is carried into the next window
instead of being padded immediately. It is packed together with the next fresh
window, and is padded only if it remains incomplete when the source reaches EOF.
Other bins can still contain padding, and chunks that do not fit the carried
capacity provide no filling benefit. Carrying adds at most one packed context to
live packing state; it does not increase `context_length` or alter long-document
chunking.

Native tokenization, document EOS, supervision, chunk boundaries and shifted
labels remain authoritative. OBFD preserves every accepted chunk, pads each bin,
and does not apply a second causal shift. Padding must be a contiguous suffix
with ignored labels and an independent attention segment; SequenceContext masks
exclude it from token statistics, including QB histograms and bias updates.
Legacy/offline caches and multimodal chunks are unsupported by OBFD.

Within a window, consumed cursors store a window-start tokenizer anchor,
shared-anchor chunk position, next bin and fresh tokens/labels hash, plus the
carried input bin when present. At a window boundary they instead store the next
read anchor and at most one packed context of carried tokens/labels. Restore
verifies both fresh and carried data; speculative producer prefetch is not
consumed progress. Source, settings, topology, implementation and kernel changes
reject incompatible cursors.

## Checkpoint version boundary

Identity includes loader configuration and reader source hashes. Pre-PR
checkpoints cannot resume on this implementation, even with native/full defaults.
Resume an existing run with its **exact original training commit**, plan,
tokenizer and topology; start a fresh run to use the new implementation. There
is no validated identity/cursor migration. Never rewrite saved identities to
bypass their checks. Unchanged runtime defaults do not promise cross-version
checkpoint compatibility.

## Lazy text replay

`text_replay_encoding="lazy"` admits only the audited tokenizer and splits text
at verified safe BPE boundaries, preserving tokens, supervision ranges,
cross-window targets and one document EOS. A 64K OBFD packing budget alone does
not bound an upstream full-record BPE call. The 32K character target is not a
hard limit: unseparated text can require a large encoding piece.

Lazy text cursors keep a safe character anchor, offset within the piece, global
token position, raw/supervision identity and window hash. Restore rebuilds that
window rather than the full prefix. Declared full token count is checked at EOF;
raw identity, tokenizer, supervision bounds and resumed-window hashes are checked
earlier. Both text and messages reject an upstream `lumia_window` key collision
before encoding or yielding. Old full-encoding cursors are not silently migrated.

## Validation and experiment archives

Regression tests cover native C++ parity, token/label/EOS preservation, consumed
checkpoint recovery with workers and DP/SP, actual packer-to-SequenceContext-to-QB
statistics, and full/lazy text/messages cursor collision rejection. Run the
InternTrain tests on a compute allocation with the pinned native source and model
tokenizer assets; the optional upstream reference binary is needed for C++ parity.

One [parameterized loader configuration](obfd_config.py) is shared by the
packing/full-lazy variants; retain the existing model recipe for model, optimizer
and LR settings. The historical complete training recipe remains in the archive.

The small [comparison summary](obfd-evidence/comparison-summary.json) and
[lazy validation summary](obfd-evidence/lazy-validation.json) retain the measured
scope and links to source receipts. The following table is **historical, before
the padding-to-QB mask fix**, and is not acceptance of the current head. Values
are tokens/second/GPU, steps 21–100 on DP8:

| Arm | Including pad | Excluding pad | Supervised |
| --- | ---: | ---: | ---: |
| A native pad | 7,135.23 | 6,432.45 | 6,389.70 |
| B OBFD | 6,859.91 | 6,797.61 | 6,757.82 |
| A′ native pad | 7,116.01 | 6,415.12 | 6,372.49 |

Raw results, CSV, plots, full configuration and source receipts remain in the
[versioned experiment archive](https://github.com/DeepLink-org/xtuner-ncp/pull/220#issuecomment-7126403796).
No post-fix ABA was requested; current acceptance is the padding/QB correctness
regression and latest-head CI. Historical curves are not presented as final
post-fix results. One A/A repeat is not an error bound or a training-quality
equivalence test.
