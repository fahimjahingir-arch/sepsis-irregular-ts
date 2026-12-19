"""M3: GRU-D against a plain GRU and against M2's tabular baselines.

    python scripts/05_run_m3.py --config configs/m3.yaml

Writes to ``results/m3/``. Needs M1's cached cohort and splits; reuses M2's cached designs.

The comparison that matters is ``gru_d - gru``: both models see the same value/mask/delta
channels on the same stays, and only the decay mechanism differs. ``gru_d - hist_gb`` is the
second question - whether a sequence model earns its complexity over a boosted tree on a
trailing-window design at all.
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
from sklearn.metrics import average_precision_score

from sepsis_ts import dataset, evaluate, loader, models, recurrent, sequences, splits

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m3"


def expand(value):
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


def design_path(feature_set, window: int, hospital: str, design_dir: Path | None) -> Path | None:
    """The same cache key M2 writes, so this run reuses those matrices instead of rebuilding."""
    if design_dir is None:
        return None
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
    return design_dir / f"design_{hospital}_{feature_set.name}_{key}.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "m3.yaml")
    parser.add_argument("--stays", type=int, default=None, help="stays per hospital, for a smoke run")
    parser.add_argument("--out", type=Path, default=None, help="write elsewhere than results/m3")
    parser.add_argument("--hospitals", default=None, help="comma-separated subset, for a smoke run")
    parser.add_argument("--skip-tabular", action="store_true", help="sequence models only")
    args = parser.parse_args()
    smoke = args.stays is not None
    global RESULTS
    if args.out is not None:
        RESULTS = args.out

    config = expand(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    exp = config["experiment"]
    seq_cfg = config["sequence"]
    seed = int(exp["seed"])
    window = int(exp["feature_window"])
    hospitals = args.hospitals.split(",") if args.hospitals else [str(h) for h in exp["hospitals"]]
    design_dir = None if smoke else Path(config["data"]["design_dir"])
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
    print(f"  {len(cohort):,} stay-hours")

    availability = dataset.variable_availability(cohort)
    sets = dataset.feature_sets(
        availability,
        min_hour_fraction=float(config["variables"]["min_hour_fraction"]),
        max_ratio=float(config["variables"]["max_ratio"]),
    )
    feature_set = sets[str(exp["feature_set"])]
    print(f"  feature set '{feature_set.name}': {len(feature_set.variables)} variables")

    metric_rows: list[dict] = []
    epoch_rows: list[dict] = []
    difference_rows: list[dict] = []
    seed_rows: list[dict] = []

    for hospital in hospitals:
        print(f"hospital {hospital}")
        block = cohort[cohort["hospital"].astype(str) == hospital]
        assignment = splits.read_split(splits_dir / f"within_{hospital}_seed{seed}.csv")
        # The set is built once. Writing `set(...)` inside the comprehension's condition
        # rebuilds it per item - 20,336 scans of a 790,000-row column, which turned a one
        # second filter into twenty-eight minutes and looked exactly like a slow model.
        present = set(block["patient_id"].astype(str))
        assignment = {p: f for p, f in assignment.items() if p in present}

        # --- sequences ----------------------------------------------------------------
        train_patients = [p for p, f in assignment.items() if f == "train"]
        t0 = time.time()
        normaliser = sequences.fit_normaliser(
            block, feature_set.variables, feature_set.stay_constant, train_patients
        )
        stays = sequences.build_stays(
            block, feature_set.variables, feature_set.stay_constant, normaliser
        )
        folds = sequences.split_stays(stays, assignment)
        print(f"  built {len(stays):,} stays in {time.time() - t0:.0f} s "
              f"(train {len(folds['train']):,} / val {len(folds['val']):,} / test {len(folds['test']):,})")

        test_frame = sequences.stack_hours(folds["test"])
        val_labels = np.concatenate([s.label for s in folds["val"]])
        y_test = test_frame["label"].to_numpy()
        test_patients = test_frame["patient_id"].tolist()
        proba: dict[str, np.ndarray] = {}

        n_constants = len(stays[0].constant)
        n_step = stays[0].step.shape[1]
        for name in recurrent.MODEL_NAMES:
            t0 = time.time()
            model = recurrent.build_model(
                name, len(feature_set.variables), n_constants,
                hidden=int(seq_cfg["hidden"]), dropout=float(seq_cfg["dropout"]), seed=seed,
                n_step=n_step,
            )
            n_params = sum(p.numel() for p in model.parameters())
            model, log = recurrent.train(
                model, folds["train"], folds["val"], val_labels, average_precision_score,
                epochs=int(seq_cfg["epochs"]), batch_size=int(seq_cfg["batch_size"]),
                lr=float(seq_cfg["learning_rate"]), weight_decay=float(seq_cfg["weight_decay"]),
                seed=seed, patience=int(seq_cfg["patience"]),
                log=lambda row, n=name: print(
                    f"    {n} epoch {row['epoch']}: loss {row['train_loss']:.5f}"
                    f" val AUPRC {row['val_auprc']:.4f}"
                ),
            )
            for row in log.rows:
                epoch_rows.append({"hospital": hospital, "model": name, "seed": seed, **row})
            proba[name] = recurrent.predict(model, folds["test"])
            best = log.best_epoch()
            metric_rows.append(
                {
                    "hospital": hospital, "feature_set": feature_set.name, "model": name,
                    "fold": "test", **evaluate.hour_metrics(y_test, proba[name], test_patients),
                    "n_parameters": int(n_params), "n_epochs_run": len(log.rows),
                    "best_epoch": int(best["epoch"]), "val_auprc": float(best["val_auprc"]),
                    "fit_seconds": round(time.time() - t0, 1),
                }
            )
            print(f"    {name}: test AUPRC {metric_rows[-1]['auprc']:.4f}"
                  f" lift {metric_rows[-1]['auprc_lift']:.2f}x in {metric_rows[-1]['fit_seconds']:.0f} s")

        # --- the tabular models, on the same test rows --------------------------------
        if not args.skip_tabular:
            path = design_path(feature_set, window, hospital, design_dir)
            if path is not None and path.exists():
                X, meta = dataset.read_design(path)
                print(f"  reused design {X.shape[0]:,} x {X.shape[1]}")
            else:
                X, meta = dataset.design_matrix(block, feature_set, window=window)
            fold_of = dataset.apply_split(meta, assignment)
            y = meta["label"].to_numpy()
            masks = {f: fold_of == f for f in ("train", "val", "test")}
            design_test = meta[masks["test"]].reset_index(drop=True)
            # The two pipelines sort independently, so alignment is checked rather than assumed:
            # the paired bootstrap subtracts score vectors row for row.
            if not design_test[["patient_id", "hour"]].reset_index(drop=True).equals(
                test_frame[["patient_id", "hour"]].reset_index(drop=True)
            ):
                raise SystemExit(f"hospital {hospital}: sequence and design test rows differ")
            X_lr = dataset.add_missingness_indicators(X)
            t0 = time.time()
            fitted = [
                models.fit_logreg(
                    X_lr[masks["train"]], y[masks["train"]], X_lr[masks["val"]], y[masks["val"]],
                    alphas=config["models"]["logreg"]["alphas"], seed=seed,
                    max_iter=int(config["models"]["logreg"]["max_iter"]),
                    score=evaluate.SELECTION_METRIC,
                ),
                models.fit_hist_gb(
                    X[masks["train"]], y[masks["train"]], X[masks["val"]], y[masks["val"]],
                    seed=seed, max_iter=int(config["models"]["hist_gb"]["max_iter"]),
                    learning_rate=float(config["models"]["hist_gb"]["learning_rate"]),
                    max_leaf_nodes=int(config["models"]["hist_gb"]["max_leaf_nodes"]),
                    score=evaluate.SELECTION_METRIC,
                    stride=int(config["models"]["hist_gb"]["stride"]),
                ),
            ]
            for fit in fitted:
                source = X_lr if fit.name == "logreg_locf" else X
                proba[fit.name] = fit.predict_proba(source[masks["test"]])
                metric_rows.append(
                    {
                        "hospital": hospital, "feature_set": feature_set.name, "model": fit.name,
                        "fold": "test", **evaluate.hour_metrics(y_test, proba[fit.name], test_patients),
                        "n_parameters": int(fit.n_features), "n_epochs_run": 0,
                        "best_epoch": int(fit.n_iterations or 0),
                        "val_auprc": float(fit.chosen.get("val_score", float("nan"))),
                        "fit_seconds": round(time.time() - t0, 1),
                    }
                )
                print(f"    {fit.name}: test AUPRC {metric_rows[-1]['auprc']:.4f}"
                      f" lift {metric_rows[-1]['auprc_lift']:.2f}x")

        # --- paired differences --------------------------------------------------------
        contrasts = [("gru_d", "gru")]
        if not args.skip_tabular:
            contrasts += [("gru_d", "hist_gb"), ("gru_d", "logreg_locf"), ("gru", "hist_gb")]
        for a, b in contrasts:
            diff = evaluate.cluster_bootstrap_difference(
                y_test, proba[a], proba[b], test_patients,
                n_boot=int(config["bootstrap"]["n_boot"]), seed=int(config["bootstrap"]["seed"]),
            )
            difference_rows.append({"hospital": hospital, "a": a, "b": b,
                                    "point": float(average_precision_score(y_test, proba[a])
                                                   - average_precision_score(y_test, proba[b])),
                                    **diff})
            print(f"    {a} - {b}: {difference_rows[-1]['point']:+.4f} "
                  f"[{diff['lo']:+.4f}, {diff['hi']:+.4f}] in {diff['fraction_positive']:.0%} of resamples")

        # --- seed stability of the architecture comparison ----------------------------
        stability_hospitals = [str(h) for h in seq_cfg.get("stability_hospitals", [])]
        extra_seeds = [] if hospital not in stability_hospitals else [
            int(s) for s in seq_cfg.get("stability_seeds", []) if int(s) != seed
        ]
        for other in extra_seeds:
            run: dict[str, np.ndarray] = {}
            for name in recurrent.MODEL_NAMES:
                model = recurrent.build_model(
                    name, len(feature_set.variables), n_constants,
                    hidden=int(seq_cfg["hidden"]), dropout=float(seq_cfg["dropout"]), seed=int(other),
                    n_step=n_step,
                )
                model, _ = recurrent.train(
                    model, folds["train"], folds["val"], val_labels, average_precision_score,
                    epochs=int(seq_cfg["epochs"]), batch_size=int(seq_cfg["batch_size"]),
                    lr=float(seq_cfg["learning_rate"]), weight_decay=float(seq_cfg["weight_decay"]),
                    seed=int(other), patience=int(seq_cfg["patience"]),
                )
                run[name] = recurrent.predict(model, folds["test"])
            row = {
                "hospital": hospital, "init_seed": int(other),
                "gru_d_auprc": float(average_precision_score(y_test, run["gru_d"])),
                "gru_auprc": float(average_precision_score(y_test, run["gru"])),
            }
            row["difference"] = row["gru_d_auprc"] - row["gru_auprc"]
            seed_rows.append(row)
            print(f"    init seed {other}: gru_d {row['gru_d_auprc']:.4f}"
                  f" gru {row['gru_auprc']:.4f} diff {row['difference']:+.4f}")

    metrics = evaluate.metrics_frame(metric_rows)
    write_csv(metrics, "metrics.csv")
    write_csv(pd.DataFrame(epoch_rows), "training_log.csv")
    write_csv(pd.DataFrame(difference_rows), "model_differences.csv")
    if seed_rows:
        write_csv(pd.DataFrame(seed_rows), "seed_stability.csv")

    summary = {
        "feature_set": {"name": feature_set.name, "n_variables": len(feature_set.variables),
                        "rule": feature_set.rule, "dropped": list(feature_set.dropped)},
        "sequence_config": {k: seq_cfg[k] for k in ("hidden", "dropout", "batch_size", "epochs",
                                                    "patience", "learning_rate", "weight_decay",
                                                    "stability_seeds", "stability_hospitals")},
        "split_seed": seed,
        "hospitals": hospitals,
        "metrics": json.loads(metrics.to_json(orient="records")),
        "differences": difference_rows,
        "seed_stability": seed_rows,
        "smoke_run": smoke,
        "runtime_seconds": round(time.time() - started, 1),
    }
    (RESULTS / "m3_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {rel(RESULTS / 'm3_summary.json')} in {summary['runtime_seconds'] / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
