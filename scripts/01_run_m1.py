"""M1: build the cohort, write the splits, and run the audits that gate everything after.

    python scripts/01_run_m1.py --config configs/m1.yaml

Writes to ``results/m1/``. Nothing here trains anything; the point of the milestone is to know
what the data is before a model gets a chance to flatter itself on it.
"""

from __future__ import annotations

import argparse
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sepsis_ts import audit, features, loader, missingness, provenance, schema, splits

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m1"


def expand(value):
    """Expand ``${NAME}`` from the environment, recursively through the config."""
    if isinstance(value, str):
        try:
            return string.Template(value).substitute(os.environ)
        except KeyError as exc:
            raise SystemExit(
                f"config refers to ${{{exc.args[0]}}} but that environment variable is not set"
            ) from exc
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value


def rel(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise - a smoke run writes outside the repo."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def write_csv(frame: pd.DataFrame, name: str) -> None:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    print(f"  wrote {rel(path)} ({len(frame)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "m1.yaml")
    parser.add_argument("--limit", type=int, default=None, help="records per hospital, for a smoke run")
    parser.add_argument(
        "--hospitals",
        default="".join(schema.HOSPITALS),
        help="restrict to some hospital systems, for a smoke run; the full result needs both",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write elsewhere than results/m1 (use for smoke runs so they cannot overwrite a real result)",
    )
    args = parser.parse_args()
    hospitals = tuple(args.hospitals)
    smoke = args.limit is not None or hospitals != schema.HOSPITALS
    global RESULTS
    if args.out is not None:
        RESULTS = args.out

    config = expand(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    raw_dir = Path(config["data"]["raw_dir"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # --- provenance ------------------------------------------------------------------
    print("manifest")
    manifest = provenance.build_manifest(
        raw_dir,
        hospitals=hospitals,
        source_url=config["data"]["source_url"],
        citation=config["data"]["citation"],
        licence=config["data"]["licence"],
    )
    problems = provenance.check_counts(manifest, config["data"]["expected_files"])
    if problems and not smoke:
        raise SystemExit("download does not match the source listing:\n  " + "\n  ".join(problems))
    provenance.write_manifest(manifest, RESULTS / "raw_manifest.json")
    print(f"  {manifest['n_files_total']} files, {manifest['total_bytes'] / 1e6:.1f} MB")

    # --- cohort ----------------------------------------------------------------------
    print("cohort")
    t0 = time.time()
    cohort, issues = loader.build_cohort(raw_dir, hospitals=hospitals, limit=args.limit)
    print(f"  {len(cohort):,} stay-hours in {time.time() - t0:.0f} s")
    stays = loader.stay_summary(cohort)
    write_csv(loader.issues_frame(issues), "record_issues.csv")
    issue_counts = loader.issues_frame(issues)["kind"].value_counts().to_dict()
    if not smoke:
        cache = Path(config["data"]["cohort_parquet"])
        loader.write_cohort(cohort, cache)
        print(f"  cached cohort at {cache}")

    # Stay-level table is small enough to commit and is what every later milestone groups on.
    write_csv(stays, "stays.csv")

    # --- label and leakage audits ------------------------------------------------------
    print("audits")
    label_report = audit.label_audit(cohort)
    onset = audit.onset_table(stays)
    truncation = audit.truncation_audit(stays)
    signature = audit.hospital_signature(cohort)
    write_csv(onset, "onset_by_hospital.csv")
    write_csv(truncation, "truncation_after_onset.csv")
    write_csv(signature, "hospital_signature.csv")

    # --- missingness --------------------------------------------------------------------
    print("missingness")
    observed = missingness.observed_fraction(cohort)
    intervals = missingness.interval_stats(cohort)
    hospital_table = missingness.by_hospital(cohort)
    write_csv(observed.merge(intervals.drop(columns=["group"]), on="variable"), "observation_rates.csv")
    write_csv(hospital_table, "observation_rates_by_hospital.csv")

    # --- splits ---------------------------------------------------------------------
    print("splits")
    split_dir = RESULTS / "splits"
    rows = []
    for hospital in hospitals:
        block = stays[stays["hospital"].astype(str) == hospital]
        for seed in config["splits"]["seeds"]:
            assignment = splits.stratified_patient_split(
                block["patient_id"].astype(str).tolist(),
                block["any_sepsis"].tolist(),
                seed=seed,
                fractions=config["splits"]["fractions"],
            )
            bad = splits.check_disjoint(assignment, block)
            if bad:
                raise SystemExit(f"within-{hospital} seed {seed}: " + "; ".join(bad))
            path = splits.write_split(assignment, split_dir / f"within_{hospital}_seed{seed}.csv")
            summary = splits.split_summary(assignment, block)
            summary.insert(0, "split", f"within_{hospital}")
            summary.insert(1, "seed", seed)
            summary["digest"] = splits.assignment_digest(assignment)
            rows.append(summary)
            del path
    for train_hospital in (hospitals if len(hospitals) > 1 else ()):
        assignment = splits.transfer_split(stays, train_hospital)
        bad = splits.check_disjoint(assignment, stays)
        if bad:
            raise SystemExit(f"transfer from {train_hospital}: " + "; ".join(bad))
        splits.write_split(assignment, split_dir / f"transfer_train{train_hospital}.csv")
        summary = splits.split_summary(assignment, stays)
        summary.insert(0, "split", f"transfer_train{train_hospital}")
        summary.insert(1, "seed", -1)
        summary["digest"] = splits.assignment_digest(assignment)
        rows.append(summary)
    write_csv(pd.concat(rows, ignore_index=True), "split_summary.csv")

    # --- causality audit ------------------------------------------------------------
    print("causality audit")
    cfg = config["audit"]
    rng = np.random.default_rng(cfg["causality_seed"])
    keys = list(zip(stays["hospital"].astype(str), stays["patient_id"].astype(str)))
    # Sample stays long enough for a trailing window to have something to chew on.
    eligible = [k for k, n in zip(keys, stays["n_hours"]) if n >= cfg["feature_window"] * 2]
    chosen = [eligible[i] for i in rng.choice(len(eligible), size=min(cfg["causality_stays"], len(eligible)), replace=False)]
    # Extract the chosen stays once rather than re-filtering 1.5 M rows per builder.
    chosen_set = {pid for _, pid in chosen}
    block = cohort[cohort["patient_id"].isin(chosen_set)]
    # Keyed by (hospital, patient_id), not by id alone: the two systems happen to use
    # disjoint id ranges, but a dict keyed on the id would silently drop a stay if they ever
    # collided, and that is not a failure worth risking for one tuple.
    stay_frames = {
        (str(hospital), str(pid)): group.sort_values("ICULOS").reset_index(drop=True)
        for (hospital, pid), group in block.groupby(["hospital", "patient_id"], observed=True)
    }

    audit_rows = []
    all_violations = []
    for name, builder in features.BUILDERS.items():
        n_checks = 0
        violations: list[audit.CausalityViolation] = []
        for hospital, pid in chosen:
            stay = stay_frames[(hospital, pid)]
            hours = sorted(
                rng.choice(len(stay), size=min(cfg["causality_hours_per_stay"], len(stay)), replace=False) + 1
            )
            n_checks += len(hours)
            found = audit.causality_violations(builder, stay, hours=[int(h) for h in hours])
            violations.extend(found)
            for v in found[:50]:
                all_violations.append({"builder": name, "patient_id": pid, **{
                    "hour": v.hour, "column": v.column, "full_value": v.full_value,
                    "truncated_value": v.truncated_value}})
        audit_rows.append(
            {
                "builder": name,
                "n_stays_checked": len(chosen),
                "n_hours_checked": n_checks,
                "n_violations": len(violations),
                "n_columns_affected": len({v.column for v in violations}),
                "causal": len(violations) == 0,
                "expected_causal": name in features.EXPECTED_CAUSAL,
            }
        )
        print(f"  {name}: {len(violations)} violation(s) over {n_checks} hour(s)")
    causality = pd.DataFrame(audit_rows)
    write_csv(causality, "causality_audit.csv")
    write_csv(pd.DataFrame(all_violations), "causality_violations_sample.csv")
    disagreements = causality[causality["causal"] != causality["expected_causal"]]
    if len(disagreements):
        raise SystemExit(f"builders disagree with EXPECTED_CAUSAL:\n{disagreements}")

    # --- headline numbers -------------------------------------------------------------
    summary = {
        "n_stays": int(len(stays)),
        "n_stay_hours": int(len(cohort)),
        "record_issue_counts": {str(k): int(v) for k, v in issue_counts.items()},
        "label": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in label_report.items()},
        "onset": json.loads(onset.to_json(orient="records")),
        "truncation_top": json.loads(truncation.nlargest(5, "n_stays").to_json(orient="records")),
        "hospital_separating_columns": signature.loc[signature["separates"], "variable"].tolist(),
        "causality": json.loads(causality.to_json(orient="records")),
        "causality_sampling": {
            "stays": int(len(chosen)),
            "hours_per_stay": int(cfg["causality_hours_per_stay"]),
            "seed": int(cfg["causality_seed"]),
        },
        "hospitals": list(hospitals),
        "smoke_run": smoke,
        "runtime_seconds": round(time.time() - started, 1),
    }
    (RESULTS / "m1_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {rel(RESULTS / 'm1_summary.json')} in {summary['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
