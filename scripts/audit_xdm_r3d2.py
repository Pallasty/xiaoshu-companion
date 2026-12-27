"""D2B: reconcile a two-shard tensor directory against D1 prefix graph sources."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from scripts import audit_xdm_r3 as native

GLOBAL = {"token_embd.weight": "embedding", "per_layer_token_embd.weight": "shared_ple",
          "output.weight": "output", "output_hc_down.weight": "output",
          "output_hc_norm.weight": "output", "output_hc_up.weight": "output"}
KEEP = {"embedding", "shared_ple", "prefix"}


def group(name: str) -> str:
    if name in GLOBAL:
        return GLOBAL[name]
    match = re.fullmatch(r"blk\.(\d+)\..+", name)
    if not match or int(match[1]) > 40:
        raise ValueError("unclassified weight")
    layer = int(match[1])
    return "prefix" if layer < 16 else "suffix" if layer < 40 else "nextn"


def summarize(raw: dict[str, Any]) -> dict[str, Any]:
    """Reject unclassified weights, changed metadata, overlaps and dependency mismatches."""
    ref = json.loads(native.SOURCE.with_name("cpu_audit.json").read_text())["models"]["qwen4"]["shards"]
    if ref != raw["shards"]:
        raise ValueError("unexpected GGUF metadata")
    entries = raw["tensors"]
    names = {t["name"] for t in entries}
    if len(names) != len(entries) or not names.issuperset(GLOBAL):
        raise ValueError("duplicate or missing weight")
    if {int(n.split(".")[1]) for n in names if n.startswith("blk.")} != set(range(41)):
        raise ValueError("incomplete layer inventory")
    keep = {n for n in names if group(n) in KEEP}
    if keep != set(raw["sources"]) or len(keep) != len(raw["sources"]):
        raise ValueError("scheduled sources differ from prefix inventory")
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    shards = []
    for i, shard in enumerate(ref, start=1):
        rows = sorted((t for t in entries if t["shard"] == i), key=lambda t: t["offset"])
        if Counter(t["type"] for t in rows) != shard["tensors"]:
            raise ValueError("unexpected shard tensor types")
        storage: Counter[str] = Counter()
        end = kept = 0
        for t in rows:
            size, name = t["bytes"], t["name"]
            if size <= 0 or t["offset"] < end or t["offset"] + size > shard["bytes"]:
                raise ValueError("overlapping or out-of-bounds tensor")
            end = t["offset"] + size
            storage[t["type"]] += size
            sizes[group(name)] += size
            counts[group(name)] += 1
            if name in keep:
                kept += size
        if storage != shard["tensor_bytes"]:
            raise ValueError("unexpected tensor sizes")
        shards.append({"shard": i, "file_bytes": shard["bytes"], "payload_bytes": sum(storage.values()),
                       "overhead_bytes": shard["bytes"] - sum(storage.values()), "keep_bytes": kept})
    if sum(counts.values()) != len(entries):
        raise ValueError("unknown shard")
    total = sum(sizes.values())
    kept = sum(sizes[g] for g in KEEP)
    return {"groups": {k: {"tensors": counts[k], "bytes": sizes[k]} for k in sorted(counts)},
            "shards": shards, "scheduled_sources": len(keep), "total_tensors": len(entries),
            "total_bytes": total, "keep_bytes": kept, "candidate_excluded_bytes": total - kept,
            "source_names_sha256": hashlib.sha256("\n".join(sorted(keep)).encode()).hexdigest()}
