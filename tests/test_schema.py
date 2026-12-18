import pytest

from sepsis_ts import schema


def test_column_count_and_order():
    assert len(schema.COLUMNS) == 41
    assert schema.COLUMNS[0] == "HR"
    assert schema.COLUMNS[-1] == "SepsisLabel"
    # The groups must partition the columns exactly once each.
    joined = list(schema.VITALS) + list(schema.LABS) + list(schema.DEMOGRAPHICS) + [schema.LABEL]
    assert joined == list(schema.COLUMNS)
    assert len(set(schema.COLUMNS)) == len(schema.COLUMNS)


def test_group_sizes():
    assert len(schema.VITALS) == 8
    assert len(schema.LABS) == 26
    assert len(schema.DEMOGRAPHICS) == 6


def test_variable_group():
    assert schema.variable_group("HR") == "vital"
    assert schema.variable_group("Lactate") == "lab"
    assert schema.variable_group("ICULOS") == "demographic"
    assert schema.variable_group("SepsisLabel") == "label"
    with pytest.raises(KeyError):
        schema.variable_group("NotAColumn")


def test_stay_constant_are_demographics():
    assert set(schema.STAY_CONSTANT) <= set(schema.DEMOGRAPHICS)
    # ICULOS is the one demographic-slot column that must change within a stay.
    assert "ICULOS" not in schema.STAY_CONSTANT


def test_label_shift_is_six_hours():
    assert schema.LABEL_SHIFT_HOURS == 6
