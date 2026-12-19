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
scripts/          00 download, 01 the M1 run, 02 figures
configs/m1.yaml   paths via ${SEPSIS_RAW} / ${SEPSIS_CACHE}, seeds, audit sampling
results/m1/       every number quoted here
```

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
pytest -q
```

The test suite needs none of the data: every test builds its own synthetic records, which is
what lets the structural checks run in CI.
