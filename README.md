# sepsis-irregular-ts

**Question:** how much of a sepsis early-warning model's apparent performance survives a move
to a different hospital system - and how much of any gap is genuine distribution shift rather
than a recording convention that silently differs between the two?

Research and education only. **Not for clinical use.**

## What M1 measured

40,336 ICU stays, 1,552,210 stay-hours, 2,932 of them septic (7.27% of stays, 1.80% of
hours). Four things that constrain every result after this one.

**1. Within a septic stay, the record's end gives away the onset hour.** 99.35% of septic
stays stop being recorded 7, 8 or 9 hours after the label turns on - 63.8% at exactly 9.
Guessing `onset = last hour - 8` is therefore within one hour for 99.35% of septic stays
*without reading a single measurement*.

The careful version matters: this does **not** leak whether a stay is septic. Median stay
length is 38 hours for septic stays against 39 for the rest, so length alone separates
nothing. What it leaks is *when*, conditional on *whether* - and since the task is scored
hour by hour, a model with any view of the end of the record gets the timing for free. Any
feature touching stay length, remaining hours, or position-from-the-end is disqualified, and
a per-stay normalisation is disqualified for the same reason.

**2. The two systems record different things.** `EtCO2` appears in 16.08% of hospital B's
stays and in **none** of hospital A's. `DBP` is present in 86.1% of B's stay-hours against
51.9% of A's. Blood-gas labs run the other way: `BaseExcess` 10.4% of hours in A against
0.23% in B, `pH` 11.5% against 2.2%, `HCO3` 8.1% against 0.19%. A transfer result that does
not account for this is measuring a charting convention, not generalisation.

**3. Prevalence differs between the systems by a factor of 1.54** - 8.80% of stays in A,
5.71% in B. Precision-recall numbers move with prevalence on their own, so A→B and B→A are
not symmetric experiments and both directions are measured.

**4. 21.8% of records do not start at hour 1** (8,793 of 40,336), and the two systems differ
sharply: hospital A has records starting as late as ICULOS 304, hospital B no later than 26.
The row count and the hour index are therefore different numbers. An earlier version of the
truncation audit subtracted an hour index from a row count and was wrong by exactly
`first_hour - 1`; a test now pins two stays that differ only in where their index starts.

The causality audit, over 20 stays and 240 hours per builder: the causal builder 0 violations,
the per-stay z-score 1,531 across 8 columns, the backward fill 328 across 8. The leaky pair is
kept in the package on purpose, because a leakage check that has only run against code which
passes is not evidence that it works.

Full numbers in [`results/m1/m1_summary.json`](results/m1/m1_summary.json); figures in
[`results/m1/figures`](results/m1/figures).

![Where the label window starts, and how long a septic stay keeps being recorded](results/m1/figures/onset_and_truncation.png)

## What M2 measured

Hour-level baselines inside each hospital system, on held-out patients: a prevalence model, a
LOCF logistic regression with explicit missingness indicators, and histogram gradient boosting
consuming `NaN` directly. Split seed 0, 70/15/15 by patient, hyperparameters chosen on the
validation fold only.

AUPRC is reported against its floor, because the floor differs between the systems (2.18% of
test hours positive in A, 1.41% in B) and a raw AUPRC comparison across them is meaningless.

| | A, all | A, shared | B, all | B, shared |
|---|---|---|---|---|
| prevalence floor | 0.0218 | 0.0218 | 0.0141 | 0.0141 |
| `logreg_locf` AUPRC (lift) | 0.0988 (4.5x) | 0.1004 (4.6x) | 0.0936 (6.6x) | 0.0918 (6.5x) |
| `hist_gb` AUPRC (lift) | 0.1012 (4.6x) | 0.0979 (4.5x) | 0.0621 (4.4x) | 0.0828 (5.9x) |
| `logreg_locf` AUROC | 0.793 | 0.791 | 0.804 | 0.797 |
| `hist_gb` AUROC | 0.824 | 0.802 | 0.806 | 0.812 |

**M1's open question has a measured answer: dropping the variables the two systems record
differently costs nothing.** The rule - observed in at least 1% of stay-hours in *both*
systems and within a factor of 3 of each other - removes 11 of 34 variables, among them
`EtCO2` (absent from A entirely), `BaseExcess` (45x), `HCO3` (43x) and `pH` (5.2x). Scored on
identical test rows with a patient-clustered paired bootstrap (200 resamples):

| | AUPRC, all minus shared | 95% interval |
|---|---|---|
| A, `logreg_locf` | -0.0016 | -0.0138 to +0.0078 |
| A, `hist_gb` | +0.0039 | -0.0069 to +0.0140 |
| B, `logreg_locf` | +0.0004 | -0.0146 to +0.0162 |
| B, `hist_gb` | **-0.0208** | **-0.0380 to -0.0051** |

Three of the four intervals straddle zero. The fourth goes the other way: in hospital B the
tree model is **better** without the unevenly recorded variables, in 200 of 200 resamples.
Those variables are nearly empty in B, so what the model gains from them there is splits on
columns that are almost always missing. Restricting to the shared set is therefore not a
concession made for the sake of the transfer experiment - it is free in A and an improvement
in B.

![AUPRC against the prevalence floor](results/m2/figures/auprc_lift.png)

Two things this milestone does *not* claim.

**The tree model is the better ranker and the worse probability.** `hist_gb` has the higher
AUROC in three of four cells, and in B on all variables its Brier score is 0.0170 against the
prevalence model's 0.0139 - worse than predicting the base rate at every hour. Calibration is
M4's subject; it is flagged here because the AUPRC table alone would hide it.

**Both hyperparameter searches are uninformative, in opposite ways.** The logistic
regression's validation AUPRC moves by less than 0.001 across two orders of magnitude of
`alpha`, so which value wins is noise. Gradient boosting peaks at 10 or 20 trees out of 300
and then falls steadily - validation AUPRC 0.104 at 10 trees against 0.079 at 300 in B - and
10 is the smallest count the stride of 10 ever scores, so the real optimum may lie below the
grid. That the model overfits within a few dozen trees on half a million rows is a property of
the hour-level task worth taking into M3, not a tuning detail.

Full numbers in [`results/m2/m2_summary.json`](results/m2/m2_summary.json); figures in
[`results/m2/figures`](results/m2/figures). One run, 55 minutes on 14 CPU cores, of which
about 45 minutes is building the four design matrices.

## What M3 measured

Sequence models for the irregular sampling: GRU-D (Che et al. 2018), which decays a stale
value back towards the training mean and decays the hidden state between observations, against
a plain GRU given the identical value/mask/delta channels. Shared variable set, same split
seed, same test rows as M2, all four models scored together.

| hospital A | AUPRC | lift | AUROC | hospital B | AUPRC | lift | AUROC |
|---|---|---|---|---|---|---|---|
| `logreg_locf` | 0.1004 | 4.60x | 0.791 | `logreg_locf` | 0.0918 | 6.49x | 0.797 |
| `hist_gb` | 0.0979 | 4.49x | 0.802 | `hist_gb` | 0.0828 | 5.85x | 0.812 |
| `gru` | 0.0530 | 2.43x | 0.717 | `gru` | 0.0308 | 2.18x | 0.692 |
| `gru_d` | 0.0489 | 2.24x | 0.703 | `gru_d` | 0.0366 | 2.59x | 0.712 |

**Both sequence models lose to both tabular baselines, by about half the AUPRC, in both
hospitals.** Every one of the four paired contrasts against a tabular model is negative in
200 of 200 patient-clustered resamples: `gru_d - hist_gb` is -0.049 in A and -0.046 in B.
This is the least flattering result the milestone could have produced and it is the headline.

**The decay mechanism does not reliably earn its place.** `gru_d - gru`, same inputs, same
stays, paired bootstrap:

| | difference | 95% interval | resamples favouring GRU-D |
|---|---|---|---|
| A, split seed 0 | -0.0041 | -0.0168 to +0.0035 | 16% |
| A, second initialisation | -0.0128 | - | - |
| B, split seed 0 | **+0.0058** | **+0.0020 to +0.0101** | **100%** |

The sign flips between hospitals, and the within-hospital effect in B (+0.006) is an eighth of
the gap to the tabular models (-0.046). A result reported from hospital B alone would read as
"GRU-D beats the GRU in 200 of 200 resamples", which is true and misleading.

![Each contrast on identical test rows](results/m3/figures/paired_differences.png)

**What this does not show.** The budget binds: in hospital A both networks' best epoch was
their *last* (10 of 10) and validation AUPRC was still climbing, so this is a comparison at a
fixed 10-epoch, 48-unit budget rather than a statement about what GRU-D can do here. The
tabular models also arrive with engineered trailing-window features - 8-hour rolling means and
deltas, per-variable observation counts - that the networks have to learn from raw channels.
Both are recorded as open; neither is a reason to soften the measured numbers.

One asymmetry *was* fixed rather than caveated. The first version fed the networks only the
per-variable channels while the tabular design carried `iculos`, so the baselines knew how
long the patient had been in the unit and the networks did not. The hour index is now an input
to both, as `log1p(ICULOS)`; it is position from the *start* of the stay, which M1's
truncation leak does not touch.

Full numbers in [`results/m3/m3_summary.json`](results/m3/m3_summary.json). One run, 25.5
minutes on CPU; GRU-D costs 311 s per fit against 112 s for the fused GRU, because its decay
has to step through time in Python.

## Data

PhysioNet/Computing in Cardiology Challenge 2019, training sets A and B: two independent
hospital systems, one `.psv` file per ICU stay, one row per hour of stay, 40 clinical
variables plus a label.

- Source: <https://physionet.org/content/challenge-2019/1.0.0/>
- Licence: Open Data Commons Open Database License v1.0 (open access, no credentialing)
- Citation: Reyna MA, Josef CS, Jeter R, et al. *Early Prediction of Sepsis From Clinical
  Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Crit Care Med 48, 210-217
  (2020). doi:10.1097/CCM.0000000000004145

The raw files are never committed. `scripts/00_download.py` fetches them and verifies that
nothing arrived empty; `results/m1/raw_manifest.json` records the file count, byte total and a
digest over every file's digest, with paths relative to a named root so no local folder layout
is published.

### The label is not "septic now"

`SepsisLabel` is 1 from six hours *before* Sepsis-3 onset onwards. A model scoring the first
positive hour correctly is making a six-hour-early warning, and a label at hour *t* is a
statement about hours *t* to *t+6*. Every forward-looking feature therefore leaks, including
ones that do not look like leaks: a per-stay z-score, a centred rolling window, a backward
fill. `sepsis_ts.audit.causality_violations` checks a feature builder by construction rather
than by reading it - recompute the features on the stay truncated at hour *t*, and require the
row for hour *t* to be unchanged.

## Layout

```
src/sepsis_ts/
  schema.py       column contract, variable groups, label semantics
  provenance.py   download inventory and checksums
  loader.py       read one record, validate it, build the cohort table
  splits.py       patient-level and hospital-transfer splits
  missingness.py  observation rates and sampling intervals
  audit.py        label-window, hospital-signature and causality audits
  features.py     the causal baseline builder, plus two leaky ones kept on purpose
  dataset.py      the hour-level design matrix and the variable-availability rule
  models.py       the three baselines and the validation-fold selection rule
  evaluate.py     hour-level metrics, patient-clustered bootstrap intervals
  sequences.py    per-stay value/mask/delta tensors and their normaliser
  recurrent.py    GRU-D and the plain-GRU control (needs the 'sequence' extra)
scripts/          00 download, then 01/02 M1, 03/04 M2, 05/06 M3 (run, figures)
configs/          m1.yaml, m2.yaml, m3.yaml - paths via ${SEPSIS_RAW} / ${SEPSIS_CACHE}
results/m1/       every M1 number quoted here
results/m2/       every M2 number quoted here
results/m3/       every M3 number quoted here
```

PyTorch is an optional extra, not a dependency: it is a large wheel and only the two sequence
models need it. `pip install -e ".[dev]"` runs everything else, and the tests that need torch
skip rather than fail.

## Reproducing

The download is 40,336 files and about 255 MB. Point the two environment variables at
somewhere outside the repository.

**Linux / macOS**

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,analysis]"
export SEPSIS_RAW="$HOME/data/sepsis-cinc2019/raw"
export SEPSIS_CACHE="$HOME/data/sepsis-cinc2019/cache"
python scripts/00_download.py --dest "$SEPSIS_RAW"
python scripts/01_run_m1.py
python scripts/02_m1_figures.py
python scripts/03_run_m2.py     # about an hour on CPU
python scripts/04_m2_figures.py
pip install -e ".[sequence]"    # PyTorch, for the sequence models only
python scripts/05_run_m3.py     # about 25 minutes on CPU
python scripts/06_m3_figures.py
pytest -q
```

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,analysis]"
$env:SEPSIS_RAW   = "$env:LOCALAPPDATA\sepsis-cinc2019\raw"
$env:SEPSIS_CACHE = "$env:LOCALAPPDATA\sepsis-cinc2019\cache"
python scripts\00_download.py --dest $env:SEPSIS_RAW
python scripts\01_run_m1.py
python scripts\02_m1_figures.py
python scripts\03_run_m2.py     # about an hour on CPU
python scripts\04_m2_figures.py
pip install -e ".[sequence]"    # PyTorch, for the sequence models only
python scripts\05_run_m3.py     # about 25 minutes on CPU
python scripts\06_m3_figures.py
pytest -q
```

The test suite needs none of the data: every test builds its own synthetic records, which is
what lets the structural checks run in CI.
