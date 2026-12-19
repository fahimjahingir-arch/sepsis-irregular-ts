"""M2: LOCF baselines within each hospital system, under two variable sets.

    python scripts/03_run_m2.py --config configs/m2.yaml

Writes to ``results/m2/``. Needs M1's cached cohort and split files.

The run answers two things at once. What a last-observation-carried-forward baseline is worth
hour by hour inside a single hospital, and what it costs to drop the variables the two systems
record differently - the question M1 left open and deliberately did not decide.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sepsis_ts import dataset, evaluate, loader, models, splits

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m2"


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
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def write_csv(frame: pd.DataFrame, name: str) -> None:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    print(f"  wrote {rel(path)} ({len(frame)} rows)")


def design_for(
    cohort: pd.DataFrame,
    feature_set: dataset.FeatureSet,
    hospital: str,
    window: int,
    design_dir: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (or reuse) the design matrix for one hospital and one feature set.

    The cache key includes a digest of the variable list, so editing the availability rule can
    never silently reuse the previous rule's matrix.
    """
    key = hashlib.sha256(
        json.dumps(
            {
                "variables": list(feature_set.variables),
                "stay_constant": list(feature_set.stay_constant),
                "window": window,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]
    path = None if design_dir is None else design_dir / f"design_{hospital}_{feature_set.name}_{key}.parquet"
    if path is not None and path.exists():
        X, meta = dataset.read_design(path)
        print(f"  {feature_set.name}: reused {X.shape[0]:,} x {X.shape[1]} from cache")
        return X, meta
    t0 = time.time()
    block = cohort[cohort["hospital"].astype(str) == hospital]
    X, meta = dataset.design_matrix(block, feature_set, window=window)
    print(f"  {feature_set.name}: built {X.shape[0]:,} x {X.shape[1]} in {time.time() - t0:.0f} s")
    if path is not None:
        dataset.write_design(X, meta, path)
    return X, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "m2.yaml")
    parser.add_argument("--stays", type=int, default=None, help="stays per hospital, for a smoke run")
    parser.add_argument("--out", type=Path, default=None, help="write elsewhere than results/m2")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write cached designs")
    args = parser.parse_args()
    smoke = args.stays is not None
    global RESULTS
    if args.out is not None:
        RESULTS = args.out

    config = expand(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    exp = config["experiment"]
    seed = int(exp["seed"])
    window = int(exp["feature_window"])
    hospitals = [str(h) for h in exp["hospitals"]]
    design_dir = None if (args.no_cache or smoke) else Path(config["data"]["design_dir"])
    splits_dir = REPO / config["data"]["splits_dir"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print("cohort")
    cohort = loader.read_cohort(config["data"]["cohort_parquet"])
    if smoke:
        keep = (
            cohort[["hospital", "patient_id"]]
            .drop_duplicates()
            .groupby("hospital", observed=True)
            .head(args.stays)
        )
        cohort = cohort.merge(keep, on=["hospital", "patient_id"], how="inner")
    print(f"  {len(cohort):,} stay-hours, {cohort.groupby(['hospital', 'patient_id'], observed=True).ngroups:,} stays")

    # --- which variables -------------------------------------------------------------
    print("variable availability")
    availability = dataset.variable_availability(cohort)
    sets = dataset.feature_sets(
        availability,
        min_hour_fraction=float(config["variables"]["min_hour_fraction"]),
        max_ratio=float(config["variables"]["max_ratio"]),
    )
    write_csv(availability.sort_values("ratio", ascending=False), "variable_availability.csv")
    (RESULTS / "feature_sets.json").write_text(
        json.dumps(
            {
                name: {
                    "n_variables": len(fs.variables),
                    "variables": list(fs.variables),
                    "stay_constant": list(fs.stay_constant),
                    "dropped": list(fs.dropped),
                    "rule": fs.rule,
                }
                for name, fs in sets.items()
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  all: {len(sets['all'].variables)} variables; shared: {len(sets['shared'].variables)}")
    print(f"  dropped: {', '.join(sets['shared'].dropped) or 'none'}")

    metric_rows: list[dict] = []
    selection_rows: list[pd.DataFrame] = []
    difference_rows: list[dict] = []

    for hospital in hospitals:
        print(f"hospital {hospital}")
        split_path = splits_dir / f"within_{hospital}_seed{seed}.csv"
        assignment = splits.read_split(split_path)
        test_proba: dict[tuple[str, str], np.ndarray] = {}
        test_reference: pd.DataFrame | None = None

        for name, feature_set in sets.items():
            X, meta = design_for(cohort, feature_set, hospital, window, design_dir)
            fold = dataset.apply_split(meta, assignment)
            y = meta["label"].to_numpy()
            masks = {f: fold == f for f in ("train", "val", "test")}
            counts = {f: int(m.sum()) for f, m in masks.items()}
            if min(counts.values()) == 0:
                raise SystemExit(f"hospital {hospital}: a fold is empty ({counts})")

            X_lr = dataset.add_missingness_indicators(X)
            parts = {f: (X[m], X_lr[m], y[m]) for f, m in masks.items()}
            test_meta = meta[masks["test"]].reset_index(drop=True)
            if test_reference is None:
                test_reference = test_meta
            elif not test_reference[["patient_id", "hour"]].equals(test_meta[["patient_id", "hour"]]):
                # The paired bootstrap subtracts two score vectors row for row, so this has to
                # be checked rather than trusted to the sort order.
                raise SystemExit(f"hospital {hospital}: feature sets disagree on the test rows")

            fitted = [
                models.fit_prevalence(parts["train"][0], parts["train"][2]),
                models.fit_logreg(
                    parts["train"][1], parts["train"][2], parts["val"][1], parts["val"][2],
                    alphas=config["models"]["logreg"]["alphas"], seed=seed,
                    max_iter=int(config["models"]["logreg"]["max_iter"]),
                    score=evaluate.SELECTION_METRIC,
                ),
                models.fit_hist_gb(
                    parts["train"][0], parts["train"][2], parts["val"][0], parts["val"][2],
                    seed=seed,
                    max_iter=int(config["models"]["hist_gb"]["max_iter"]),
                    learning_rate=float(config["models"]["hist_gb"]["learning_rate"]),
                    max_leaf_nodes=int(config["models"]["hist_gb"]["max_leaf_nodes"]),
                    score=evaluate.SELECTION_METRIC,
                    stride=int(config["models"]["hist_gb"]["stride"]),
                ),
            ]

            for model in fitted:
                design = parts["test"][1] if model.name == "logreg_locf" else parts["test"][0]
                proba = model.predict_proba(design)
                row = evaluate.hour_metrics(parts["test"][2], proba, test_meta["patient_id"])
                row.update(
                    {
                        "hospital": hospital,
                        "feature_set": name,
                        "model": model.name,
                        "fold": "test",
                        "n_features": model.n_features,
                        "chosen": json.dumps(model.chosen, sort_keys=True),
                        "n_train_rows": counts["train"],
                        "n_val_rows": counts["val"],
                    }
                )
                metric_rows.append(row)
                test_proba[(name, model.name)] = proba
                if len(model.selection):
                    table = model.selection.copy()
                    table.insert(0, "hospital", hospital)
                    table.insert(1, "feature_set", name)
                    selection_rows.append(table)
                print(
                    f"  {name:7s} {model.name:12s} auprc {row['auprc']:.4f} "
                    f"(lift {row['auprc_lift']:.2f}) auroc {row['auroc']:.4f} brier {row['brier']:.5f}"
                )

        # --- what the restriction costs, measured on identical rows --------------------
        assert test_reference is not None
        y_test = test_reference["label"].to_numpy()
        for model_name in models.MODEL_NAMES:
            diff = evaluate.cluster_bootstrap_difference(
                y_test,
                test_proba[("all", model_name)],
                test_proba[("shared", model_name)],
                test_reference["patient_id"],
                n_boot=int(config["bootstrap"]["n_boot"]),
                seed=int(config["bootstrap"]["seed"]),
            )
            diff.update({"hospital": hospital, "model": model_name, "metric": "auprc",
                         "contrast": "all - shared"})
            difference_rows.append(diff)
            print(
                f"  all - shared, {model_name}: {diff['mean']:+.4f} "
                f"[{diff['lo']:+.4f}, {diff['hi']:+.4f}], {diff['fraction_positive']:.0%} of resamples positive"
            )

    metrics = evaluate.metrics_frame(metric_rows)
    write_csv(metrics, "metrics.csv")
    write_csv(pd.concat(selection_rows, ignore_index=True), "selection.csv")
    differences = pd.DataFrame(difference_rows)
    write_csv(differences[["hospital", "model", "metric", "contrast", "mean", "lo", "hi",
                           "fraction_positive", "n_boot", "n_skipped"]], "feature_set_differences.csv")

    summary = {
        "seed": seed,
        "hospitals": hospitals,
        "feature_sets": {name: len(fs.variables) for name, fs in sets.items()},
        "dropped_variables": list(sets["shared"].dropped),
        "variable_rule": sets["shared"].rule,
        "metrics": json.loads(metrics.to_json(orient="records")),
        "feature_set_differences": json.loads(differences.to_json(orient="records")),
        "smoke_run": smoke,
        "runtime_seconds": round(time.time() - started, 1),
    }
    (RESULTS / "m2_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {rel(RESULTS / 'm2_summary.json')} in {summary['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
