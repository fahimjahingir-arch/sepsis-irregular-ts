import json

import pytest

from sepsis_ts import provenance


def test_hospital_manifest(raw_dir):
    manifest = provenance.hospital_manifest(raw_dir, "A")
    assert manifest["n_files"] == 2
    assert manifest["total_bytes"] > 0
    assert len(manifest["sha256_of_file_digests"]) == 64
    assert manifest["relative_dir"] == "training_setA"


def test_manifest_digest_changes_when_a_byte_changes(raw_dir):
    before = provenance.hospital_manifest(raw_dir, "A")["sha256_of_file_digests"]
    path = raw_dir / "training_setA" / "p000002.psv"
    path.write_text(path.read_text().replace("NaN", "nan", 1), encoding="utf-8")
    after = provenance.hospital_manifest(raw_dir, "A")["sha256_of_file_digests"]
    assert before != after


def test_manifest_rejects_unknown_hospital_and_missing_dir(raw_dir, tmp_path):
    with pytest.raises(ValueError):
        provenance.hospital_manifest(raw_dir, "Z")
    with pytest.raises(FileNotFoundError):
        provenance.hospital_manifest(tmp_path / "nowhere", "A")


def test_build_and_write_manifest(raw_dir, tmp_path):
    manifest = provenance.build_manifest(
        raw_dir, source_url="https://example.invalid", citation="c", licence="l"
    )
    assert manifest["n_files_total"] == 3
    assert manifest["root"] == "${SEPSIS_RAW}"
    path = provenance.write_manifest(manifest, tmp_path / "manifest.json")
    back = json.loads(path.read_text())
    assert back == manifest


def test_manifest_records_no_absolute_paths(raw_dir, tmp_path):
    """Nothing about this machine's folder layout may reach the repository."""
    manifest = provenance.build_manifest(raw_dir)
    text = json.dumps(manifest)
    assert str(raw_dir) not in text
    assert "Users" not in text


def test_check_counts_guards_a_short_download(raw_dir):
    manifest = provenance.build_manifest(raw_dir)
    assert provenance.check_counts(manifest, {"A": 2, "B": 1}) == []
    problems = provenance.check_counts(manifest, {"A": 20336, "B": 20000})
    assert len(problems) == 2
    assert "expected 20336" in problems[0]
    assert provenance.check_counts(manifest, {"C": 1}) == ["hospital C missing from manifest"]
