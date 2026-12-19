"""Record what was downloaded, so a result can be traced to the bytes it came from.

The raw download is 40,336 small files, which makes a per-file checksum list impractical to
commit (it would be larger than the code). The manifest therefore records, per hospital
system, the file count, the total byte size, and a single sha256 over the sorted
``name,size,sha256`` lines - a digest of digests. That is enough to detect any change to any
file while staying a few lines long.

Paths are stored relative to a named root so that no user name or folder layout is committed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from . import schema

MANIFEST_VERSION = 1


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def hospital_manifest(raw_dir: Path | str, hospital: str) -> dict:
    """File count, byte total and digest-of-digests for one hospital system."""
    if hospital not in schema.HOSPITALS:
        raise ValueError(f"unknown hospital {hospital!r}")
    directory = Path(raw_dir) / f"training_set{hospital}"
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    lines: list[str] = []
    total_bytes = 0
    for path in sorted(directory.glob("p*.psv")):
        size = path.stat().st_size
        total_bytes += size
        lines.append(f"{path.name},{size},{file_sha256(path)}")
    rollup = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return {
        "hospital": hospital,
        "relative_dir": f"training_set{hospital}",
        "n_files": len(lines),
        "total_bytes": total_bytes,
        "sha256_of_file_digests": rollup,
    }


def build_manifest(
    raw_dir: Path | str,
    hospitals: Sequence[str] = schema.HOSPITALS,
    source_url: str | None = None,
    citation: str | None = None,
    licence: str | None = None,
) -> dict:
    """The full manifest, ready to be written next to the results."""
    entries = [hospital_manifest(raw_dir, h) for h in hospitals]
    return {
        "manifest_version": MANIFEST_VERSION,
        "root": "${SEPSIS_RAW}",
        "source_url": source_url,
        "citation": citation,
        "licence": licence,
        "hospitals": entries,
        "n_files_total": sum(e["n_files"] for e in entries),
        "total_bytes": sum(e["total_bytes"] for e in entries),
    }


def write_manifest(manifest: dict, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def check_counts(manifest: dict, expected: dict[str, int]) -> list[str]:
    """Compare the manifest's per-hospital file counts with what the source advertises.

    A guard, not a formality: the first thing that goes wrong with a 40,000-file download is
    that it stops early and every downstream number is computed on a prefix of the cohort.
    """
    problems = []
    found = {e["hospital"]: e["n_files"] for e in manifest["hospitals"]}
    for hospital, count in expected.items():
        if hospital not in found:
            problems.append(f"hospital {hospital} missing from manifest")
        elif found[hospital] != count:
            problems.append(
                f"hospital {hospital}: manifest has {found[hospital]} files, expected {count}"
            )
    return problems
