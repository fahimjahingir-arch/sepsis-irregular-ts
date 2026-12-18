"""Download the PhysioNet/CinC 2019 training records.

    python scripts/00_download.py --dest "$SEPSIS_RAW"

The data is published as 40,336 individual ``.psv`` files with no archive, so this fetches
them in parallel and verifies that nothing arrived empty.

**Follow redirects.** PhysioNet answers every file path with a 302 to its storage host. A
fetch without redirect following returns HTTP 302 with a zero-length body and *succeeds* - the
first run of this download produced 40,336 empty files and reported no error at all. The
`--location` behaviour is not optional here, and the non-empty check below exists because a
plausible-looking directory of files was the failure mode, not a missing one.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"
EXPECTED = {"A": 20336, "B": 20000}


def listing(hospital: str) -> list[str]:
    """File names advertised by the source's own directory listing."""
    import re

    url = f"{BASE}/training_set{hospital}/"
    with urllib.request.urlopen(url, timeout=120) as response:
        html = response.read().decode("utf-8", "replace")
    names = sorted(set(re.findall(r'href="(p\d+\.psv)"', html)))
    return names


def fetch(hospital: str, name: str, dest: Path, retries: int = 3) -> tuple[str, int, str]:
    target = dest / f"training_set{hospital}" / name
    if target.exists() and target.stat().st_size > 0:
        return name, target.stat().st_size, "cached"
    url = f"{BASE}/training_set{hospital}/{name}"
    last = ""
    for attempt in range(retries):
        try:
            # urlopen follows 3xx by default; this is the behaviour the module docstring is
            # about, and it is why the size check below is the real guard.
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            if not payload:
                last = "empty body"
                continue
            target.write_bytes(payload)
            return name, len(payload), "downloaded"
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last = str(exc)
    return name, 0, f"failed: {last}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--hospitals", default="AB")
    args = parser.parse_args()

    failures = 0
    for hospital in args.hospitals:
        directory = args.dest / f"training_set{hospital}"
        directory.mkdir(parents=True, exist_ok=True)
        names = listing(hospital)
        print(f"set{hospital}: {len(names)} files advertised (expected {EXPECTED.get(hospital)})")
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, hospital, n, args.dest) for n in names]
            for future in concurrent.futures.as_completed(futures):
                name, size, status = future.result()
                done += 1
                if size == 0:
                    failures += 1
                    print(f"  {name}: {status}", file=sys.stderr)
                if done % 2000 == 0:
                    print(f"  {done}/{len(names)}")
        empty = [p.name for p in directory.glob("p*.psv") if p.stat().st_size == 0]
        print(f"set{hospital}: {len(list(directory.glob('p*.psv')))} files on disk, {len(empty)} empty")
        failures += len(empty)

    if failures:
        print(f"{failures} file(s) are missing or empty - re-run to fill the gaps", file=sys.stderr)
        return 1
    print("download complete and non-empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
