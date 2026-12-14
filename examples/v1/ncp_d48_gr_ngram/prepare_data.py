"""Prepare a metadata manifest and optional shared byte indexes; never write the corpus."""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.v1.ncp_d48_gr_ngram.dependencies import PACKAGE, activate, sha256


SCHEMA = "ncp-d48-j20-manifest-v1"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def make_manifest(data_root, recipe, tokenizer_path):
    root = Path(data_root).resolve(strict=True)
    recipe = Path(recipe).resolve(strict=True)
    weights = json.loads(recipe.read_text())["train"]
    if not weights or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError("Recipe must contain positive finite source weights")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
        raise ValueError("Recipe weights must sum to one")
    sources = {name: [] for name in weights}
    empty_files = 0
    for path in root.glob("len=*/root=*/cat=*/quality=*/*.jsonl"):
        match = re.search(r"/cat=([^/]+)/quality=q([1-5])/", str(path))
        if not match:
            raise ValueError(f"Unrecognized corpus path: {path}")
        name = f"{match[1]}_Q{match[2]}"
        if name in sources:
            stat = path.stat()
            if stat.st_size == 0:
                empty_files += 1
                continue
            sources[name].append(dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    if any(not files for files in sources.values()):
        raise ValueError(f"Missing recipe sources: {[k for k, v in sources.items() if not v]}")
    # Stable shuffle across length buckets, shared across ranks and resumptions.
    ordered = [
        dict(
            name=name,
            weight=weights[name],
            files=sorted(
                files,
                key=lambda f: hashlib.sha256(("1234:" + str(Path(f["path"]).relative_to(root))).encode()).hexdigest(),
            ),
        )
        for name, files in sorted(sources.items())
    ]
    token_file = Path(tokenizer_path) / "tokenizer.json"
    provenance = Path(__file__).parent.parent / "scaling_ladder/tokenizer_provenance.json"
    return dict(
        schema=SCHEMA,
        empty_files_skipped=empty_files,
        data_root=str(root),
        recipe=str(recipe),
        recipe_sha256=sha256(recipe),
        tokenizer_sha256=sha256(token_file),
        tokenizer_provenance=json.loads(provenance.read_text()),
        eos_token_id=248044,
        sources=ordered,
    )


def verify_manifest(path, tokenizer_path, index_root, require_ready=False):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != SCHEMA or manifest.get("eos_token_id") != 248044:
        raise ValueError("Unexpected data manifest schema/tokenizer")
    if sha256(Path(tokenizer_path) / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from prepared data manifest")
    if sha256(manifest["recipe"]) != manifest["recipe_sha256"]:
        raise ValueError("J20 recipe changed after preparation")
    if require_ready:
        ready = json.loads((Path(index_root) / "ready.json").read_text())
        if ready.get("manifest_sha256") != sha256(path):
            raise ValueError("Byte indexes belong to another manifest; rerun prepare_data --build-index")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index-root", required=True)
    parser.add_argument(
        "--build-index", action="store_true", help="One CPU read pass over JSONL; reusable, no training"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = make_manifest(args.data_root, args.recipe, args.tokenizer)
    path = Path(args.manifest)
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing manifest differs; use a new preparation directory")
    if not path.exists():
        atomic_json(path, manifest)
    files = [f for s in manifest["sources"] for f in s["files"]]
    print(f"Manifest: {len(manifest['sources'])} sources, {len(files)} JSONL files", flush=True)
    if args.build_index:
        activate()
        get_offsets = importlib.import_module(f"{PACKAGE}.indexed_jsonl").get_record_offsets

        def index(entry):
            offsets = get_offsets(entry["path"], args.index_root)
            return len(offsets) - 1

        rows = 0
        file_rows = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for count, nrows in enumerate(pool.map(index, files), 1):
                rows += nrows
                file_rows[files[count - 1]["path"]] = nrows
                if count % 1000 == 0:
                    print(f"Indexed {count}/{len(files)} files", flush=True)
        atomic_json(
            Path(args.index_root) / "ready.json",
            dict(manifest_sha256=sha256(path), files=len(files), rows=rows, file_rows=file_rows),
        )
        print(f"Indexes ready: {args.index_root}", flush=True)


if __name__ == "__main__":
    main()
