# sepsis-irregular-ts

**Question:** how much of a sepsis early-warning model's apparent performance survives a move
to a different hospital system - and how much of any gap is genuine distribution shift rather
than a recording convention that silently differs between the two?

Research and education only. **Not for clinical use.**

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
