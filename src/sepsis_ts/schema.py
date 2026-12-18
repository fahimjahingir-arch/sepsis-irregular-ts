"""The column contract for PhysioNet/CinC 2019 records.

Every record is a pipe-separated table with one row per hour of ICU stay and a fixed set of
41 columns. Grouping them matters for everything downstream: vitals are measured often,
laboratory values rarely, and the last six columns are not measurements at all.

The label column carries the challenge's own definition, which is *not* "septic now":

    SepsisLabel = 1 for every hour t >= t_sepsis - 6, where t_sepsis is the Sepsis-3 onset
    hour (the challenge shifts the label six hours earlier so that a model scoring 1 at the
    first positive hour is making a six-hour-early warning).

That shift is the single most important fact in the dataset and the reason this package has an
audit module. A label at hour t is a statement about hours t..t+6, so any feature that looks
forward - a centred rolling mean, a per-stay normalisation, an imputation that fills backwards -
leaks the answer. ``sepsis_ts.audit`` checks the shift is present and the direction is the one
documented, rather than assuming it.
"""

from __future__ import annotations

# The 40 feature columns in file order, then the label. Order is part of the contract: the
# files have a header, but a silent reordering upstream would otherwise go unnoticed.
VITALS: tuple[str, ...] = (
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
)

LABS: tuple[str, ...] = (
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
)

# Not measurements. Age/Gender/HospAdmTime are fixed for a stay; ICULOS is the hour index;
# Unit1/Unit2 are one-hot ICU identifiers that only one of the two hospital systems records
# (measured in the audit, not assumed here).
DEMOGRAPHICS: tuple[str, ...] = (
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
)

LABEL: str = "SepsisLabel"

COLUMNS: tuple[str, ...] = VITALS + LABS + DEMOGRAPHICS + (LABEL,)

# Columns whose value cannot change within a stay. HospAdmTime is hours from hospital
# admission to ICU admission and is negative for almost every stay.
STAY_CONSTANT: tuple[str, ...] = ("Age", "Gender", "HospAdmTime", "Unit1", "Unit2")

# The number of hours the challenge shifts the label earlier than Sepsis-3 onset.
LABEL_SHIFT_HOURS: int = 6

#: Hospital systems, as the download names them.
HOSPITALS: tuple[str, ...] = ("A", "B")


def variable_group(column: str) -> str:
    """Return ``"vital"``, ``"lab"``, ``"demographic"`` or ``"label"`` for *column*."""
    if column in VITALS:
        return "vital"
    if column in LABS:
        return "lab"
    if column in DEMOGRAPHICS:
        return "demographic"
    if column == LABEL:
        return "label"
    raise KeyError(f"{column!r} is not a CinC 2019 column")
