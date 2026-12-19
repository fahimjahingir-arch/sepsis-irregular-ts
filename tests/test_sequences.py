import numpy as np
import pandas as pd
import pytest

from conftest import make_cohort, make_record
from sepsis_ts import audit, sequences

VARS = ("HR", "Lactate")
CONSTANTS = ("Age", "Gender")


def _normaliser(cohort, variables=VARS, constants=CONSTANTS, train=None):
    train = train or sorted(set(cohort["patient_id"].astype(str)))
    return sequences.fit_normaliser(cohort, variables, constants, train)


def test_normaliser_uses_observed_values_not_the_carried_series():
    """A value measured once must count once, however many hours it is carried forward."""
    cohort = make_cohort([("A", "p1", {"n_hours": 40, "labs_every": 40, "seed": 1})])
    cohort.loc[:, "Lactate"] = np.nan
    cohort.loc[0, "Lactate"] = 2.0
    cohort.loc[20, "Lactate"] = 6.0
    norm = _normaliser(cohort)
    i = norm.variables.index("Lactate")
    assert norm.centre[i] == pytest.approx(4.0)


def test_normaliser_rejects_an_empty_or_absent_training_set(cohort):
    with pytest.raises(ValueError, match="no training patients"):
        sequences.fit_normaliser(cohort, VARS, CONSTANTS, [])
    with pytest.raises(ValueError, match="none of the training patients"):
        sequences.fit_normaliser(cohort, VARS, CONSTANTS, ["nobody"])


def test_constant_variable_does_not_produce_infinite_scale():
    cohort = make_cohort([("A", "p1", {"n_hours": 10, "seed": 1})])
    cohort["HR"] = 70.0
    norm = _normaliser(cohort)
    assert np.isfinite(norm.scale).all()
    assert norm.scale[norm.variables.index("HR")] == 1.0


def test_channels_forward_fill_and_count_staleness():
    frame = make_record(n_hours=8, onset_hour=None, seed=1)
    frame["HR"] = np.nan
    frame.loc[2, "HR"] = 90.0  # ICULOS 3
    frame.loc[5, "HR"] = 100.0  # ICULOS 6
    cohort = make_cohort([("A", "p1", {"n_hours": 8, "seed": 1})])
    norm = _normaliser(cohort, variables=("HR",))
    value, mask, delta = sequences.stay_channels(frame, ("HR",), norm)
    assert list(mask[:, 0]) == [0, 0, 1, 0, 0, 1, 0, 0]
    assert list(delta[:, 0]) == [0, 1, 0, 1, 2, 0, 1, 2]
    # Before the first observation the value is the fill, not the stay's later values.
    assert value[0, 0] == norm.fill[0]
    assert value[3, 0] == value[2, 0]
    assert value[5, 0] != value[4, 0]


def test_channels_are_finite_even_when_a_variable_is_never_observed():
    frame = make_record(n_hours=6, onset_hour=None, seed=1)
    frame["Lactate"] = np.nan
    cohort = make_cohort([("A", "p1", {"n_hours": 6, "seed": 1})])
    norm = _normaliser(cohort)
    value, mask, delta = sequences.stay_channels(frame, VARS, norm)
    j = VARS.index("Lactate")
    assert np.isfinite(value).all()
    assert mask[:, j].sum() == 0
    assert list(delta[:, j]) == [0, 1, 2, 3, 4, 5]


def test_delta_follows_the_hour_index_not_the_row_number():
    """Hours are consecutive in this release, but the channel is defined on ICULOS."""
    frame = make_record(n_hours=4, onset_hour=None, seed=1)
    frame["HR"] = np.nan
    frame.loc[0, "HR"] = 80.0
    frame["ICULOS"] = [1.0, 2.0, 5.0, 6.0]
    cohort = make_cohort([("A", "p1", {"n_hours": 4, "seed": 1})])
    norm = _normaliser(cohort, variables=("HR",))
    _, _, delta = sequences.stay_channels(frame, ("HR",), norm)
    assert list(delta[:, 0]) == [0.0, 1.0, 4.0, 5.0]


def test_build_stays_shapes_and_order(cohort):
    norm = _normaliser(cohort)
    stays = sequences.build_stays(cohort, VARS, CONSTANTS, norm)
    assert [s.patient_id for s in stays] == ["p000001", "p000002", "p000003", "p100001", "p100002"]
    first = stays[0]
    assert first.value.shape == (30, 2)
    assert len(first.label) == 30
    # Two constants plus their two present/absent indicators.
    assert len(first.constant) == 4
    first.check()


def test_step_channel_is_the_log_hour_index(cohort):
    """The tabular design carries ``iculos``; the sequence input has to carry it too."""
    norm = _normaliser(cohort)
    stay = sequences.build_stays(cohort, VARS, CONSTANTS, norm)[0]
    assert stay.step.shape == (30, 1)
    assert stay.step[0, 0] == pytest.approx(np.log1p(1.0))
    assert stay.step[29, 0] == pytest.approx(np.log1p(30.0))
    # Position from the START of the stay. M1's leak is position from the end, and nothing
    # in this channel can see where the record stops.
    assert np.all(np.diff(stay.step[:, 0]) > 0)


def test_build_stays_rejects_a_mismatched_normaliser(cohort):
    norm = _normaliser(cohort)
    with pytest.raises(ValueError, match="different variable list"):
        sequences.build_stays(cohort, ("HR",), CONSTANTS, norm)


def test_missing_stay_constant_becomes_zero_with_an_indicator():
    cohort = make_cohort([("B", "p1", {"n_hours": 6, "unit1": None, "seed": 1})])
    norm = sequences.fit_normaliser(cohort, VARS, ("Unit1",), ["p1"])
    stay = sequences.build_stays(cohort, VARS, ("Unit1",), norm)[0]
    assert stay.constant[0] == 0.0
    assert stay.constant[1] == 0.0  # the indicator says it was absent
    assert np.isfinite(stay.constant).all()


def test_split_stays_refuses_to_drop_an_unassigned_stay(cohort):
    norm = _normaliser(cohort)
    stays = sequences.build_stays(cohort, VARS, CONSTANTS, norm)
    assignment = {s.patient_id: "train" for s in stays}
    assignment.pop("p000002")
    with pytest.raises(ValueError, match="no fold"):
        sequences.split_stays(stays, assignment)
    assignment["p000002"] = "test"
    folds = sequences.split_stays(stays, assignment)
    assert sum(len(v) for v in folds.values()) == len(stays)


def test_stack_hours_is_contiguous_per_patient_and_aligned(cohort):
    norm = _normaliser(cohort)
    stays = sequences.build_stays(cohort, VARS, CONSTANTS, norm)
    frame = sequences.stack_hours(stays)
    assert len(frame) == sum(len(s) for s in stays)
    # The cluster bootstrap refuses a frame whose patients are not contiguous.
    from sepsis_ts import evaluate

    evaluate.patient_starts(frame["patient_id"])
    assert list(frame["label"][:30]) == list(stays[0].label)


def test_sequence_channels_pass_the_causality_audit():
    """The sequence input goes through M1's own leakage check, not a promise about the model."""
    cohort = make_cohort([("A", "p1", {"n_hours": 30, "onset_hour": 18, "labs_every": 7, "seed": 2})])
    norm = _normaliser(cohort)

    def builder(frame: pd.DataFrame) -> pd.DataFrame:
        value, mask, delta = sequences.stay_channels(frame, VARS, norm)
        stay = sequences.Stay(
            hospital="A", patient_id="p1", hour=frame["ICULOS"].to_numpy(),
            label=frame["SepsisLabel"].to_numpy(), value=value, mask=mask, delta=delta,
            step=np.log1p(frame["ICULOS"].to_numpy(dtype="float64")).reshape(-1, 1),
            constant=np.zeros(1),
        )
        return sequences.channel_frame(stay, VARS)

    assert audit.causality_violations(builder, cohort.reset_index(drop=True)) == []


def test_a_backward_filled_channel_would_be_caught():
    """The audit above is only evidence if it can fail. This is the same shape, filled backwards."""
    cohort = make_cohort([("A", "p1", {"n_hours": 20, "onset_hour": None, "seed": 4})])
    cohort.loc[:, "HR"] = np.nan
    cohort.loc[9, "HR"] = 88.0

    def leaky(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"HR_value": frame["HR"].bfill().fillna(0.0).to_numpy()})

    assert audit.causality_violations(leaky, cohort.reset_index(drop=True))
