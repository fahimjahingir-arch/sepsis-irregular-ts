import numpy as np
import pytest

from conftest import make_cohort
from sepsis_ts import sequences

torch = pytest.importorskip("torch", reason="needs the 'sequence' extra")
recurrent = pytest.importorskip("sepsis_ts.recurrent", reason="needs the 'sequence' extra")

VARS = ("HR", "Lactate")
CONSTANTS = ("Age", "Gender")


@pytest.fixture
def stays():
    cohort = make_cohort(
        [
            ("A", "p1", {"n_hours": 12, "onset_hour": 8, "seed": 1}),
            ("A", "p2", {"n_hours": 5, "onset_hour": None, "seed": 2}),
            ("A", "p3", {"n_hours": 20, "onset_hour": 15, "seed": 3}),
        ]
    )
    norm = sequences.fit_normaliser(cohort, VARS, CONSTANTS, ["p1", "p2", "p3"])
    return sequences.build_stays(cohort, VARS, CONSTANTS, norm)


def test_collate_pads_and_records_lengths(stays):
    batch = recurrent.collate(stays)
    assert batch.value.shape == (3, 20, 2)
    assert batch.step.shape == (3, 20, 1)
    assert list(batch.lengths) == [12, 5, 20]
    valid = batch.valid()
    assert valid.sum().item() == 12 + 5 + 20
    # Padding is zero in every channel, and the mask is what keeps it out of the loss.
    assert batch.value[1, 5:].abs().sum().item() == 0.0
    assert not valid[1, 5].item()


def test_collate_rejects_an_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        recurrent.collate([])


def test_masked_loss_ignores_padding(stays):
    """Padding a batch with a longer stay must not change the loss of the shorter ones."""
    torch.manual_seed(0)
    model = recurrent.build_model("gru", 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
    model.eval()
    short = recurrent.collate(stays[:2])
    with_long = recurrent.collate(stays)
    loss_short = recurrent.masked_bce(model(short), short).item()
    # Recompute the same two stays' contribution out of the bigger batch by hand.
    logits = model(with_long)
    valid = with_long.valid()
    per_hour = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, with_long.label, reduction="none"
    )
    subset = (per_hour[:2] * valid[:2]).sum() / valid[:2].sum()
    assert subset.item() == pytest.approx(loss_short, rel=1e-5)


def test_predict_returns_one_probability_per_real_hour(stays):
    model = recurrent.build_model("gru_d", 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
    proba = recurrent.predict(model, stays, batch_size=2)
    assert proba.shape == (sum(len(s) for s in stays),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_prediction_for_an_hour_does_not_depend_on_later_hours(stays):
    """The architecture is unidirectional; this is the check that says so out loud."""
    model = recurrent.build_model("gru_d", 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
    model.eval()
    full = recurrent.predict(model, [stays[0]])
    for cut in (3, 7, 11):
        truncated_stay = sequences.Stay(
            hospital=stays[0].hospital,
            patient_id=stays[0].patient_id,
            hour=stays[0].hour[:cut],
            label=stays[0].label[:cut],
            value=stays[0].value[:cut],
            mask=stays[0].mask[:cut],
            delta=stays[0].delta[:cut],
            step=stays[0].step[:cut],
            constant=stays[0].constant,
        )
        part = recurrent.predict(model, [truncated_stay])
        assert part == pytest.approx(full[:cut], abs=1e-6)


def test_both_models_are_unidirectional_in_the_same_way(stays):
    for name in recurrent.MODEL_NAMES:
        model = recurrent.build_model(name, 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
        model.eval()
        full = recurrent.predict(model, [stays[2]])
        cut = 9
        truncated = sequences.Stay(
            hospital="A", patient_id="p3", hour=stays[2].hour[:cut], label=stays[2].label[:cut],
            value=stays[2].value[:cut], mask=stays[2].mask[:cut], delta=stays[2].delta[:cut],
            step=stays[2].step[:cut], constant=stays[2].constant,
        )
        assert recurrent.predict(model, [truncated]) == pytest.approx(full[:cut], abs=1e-6), name


def test_the_hour_index_reaches_both_models():
    """Both architectures must see the hour, because the tabular design has it as a feature.

    Without it the sequence models would be compared to a baseline that knows how long the
    patient has been in the unit while they do not, which measures inputs, not architectures.
    """
    gru_d = recurrent.build_model("gru_d", 5, 3, hidden=8, dropout=0.0, seed=0)
    gru = recurrent.build_model("gru", 5, 3, hidden=8, dropout=0.0, seed=0)
    assert gru_d.cell.input_size == 2 * 5 + 1 + 3
    assert gru.rnn.input_size == 3 * 5 + 1 + 3


def test_input_decay_is_bounded_and_falls_with_staleness():
    """gamma = exp(-relu(w*delta + b)) must stay in (0, 1] whatever the weights become."""
    model = recurrent.build_model("gru_d", 3, 2, hidden=8, dropout=0.0, seed=0)
    with torch.no_grad():
        model.input_decay_w.copy_(torch.tensor([0.5, -0.5, 0.0]))
        model.input_decay_b.copy_(torch.tensor([0.0, 0.0, 0.0]))
    delta = torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    with torch.no_grad():
        gamma = torch.exp(-torch.relu(model.input_decay_w * delta + model.input_decay_b))
    assert (gamma > 0).all() and (gamma <= 1).all()
    assert gamma[1, 0] < gamma[0, 0]  # positive weight: decays
    assert gamma[1, 1] == pytest.approx(1.0)  # negative weight: relu clamps, never amplifies


def test_length_batches_cover_every_stay_once(stays):
    rng = np.random.default_rng(0)
    batches = recurrent.length_batches(stays * 4, batch_size=5, rng=rng)
    ids = [s.patient_id for b in batches for s in b]
    assert len(ids) == 12
    assert sorted(ids) == sorted([s.patient_id for s in stays * 4])


def test_length_batches_group_similar_lengths(stays):
    rng = np.random.default_rng(0)
    batches = recurrent.length_batches(stays, batch_size=2, rng=rng)
    spreads = [max(len(s) for s in b) - min(len(s) for s in b) for b in batches]
    assert max(spreads) <= 7  # 5 and 12 together, 20 alone


def test_training_reduces_the_loss_and_keeps_the_best_epoch(stays):
    from sklearn.metrics import average_precision_score

    train_stays = stays * 6
    val_stays = stays
    val_labels = np.concatenate([s.label for s in val_stays])
    model = recurrent.build_model("gru_d", 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
    model, log = recurrent.train(
        model, train_stays, val_stays, val_labels, average_precision_score,
        epochs=4, batch_size=4, lr=0.01, seed=0, patience=4,
    )
    assert len(log.rows) == 4
    assert log.rows[-1]["train_loss"] < log.rows[0]["train_loss"]
    assert log.best_epoch()["val_auprc"] == max(r["val_auprc"] for r in log.rows)


def test_training_stops_early_when_validation_stops_improving(stays):
    def never_improves(y, proba):
        never_improves.calls += 1
        return -never_improves.calls

    never_improves.calls = 0
    val_labels = np.concatenate([s.label for s in stays])
    model = recurrent.build_model("gru", 2, len(stays[0].constant), hidden=8, dropout=0.0, seed=0)
    _, log = recurrent.train(
        model, stays * 3, stays, val_labels, never_improves,
        epochs=10, batch_size=4, seed=0, patience=2,
    )
    assert len(log.rows) == 3  # one epoch sets the best, two more exhaust the patience


def test_build_model_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        recurrent.build_model("lstm", 2, 2, hidden=4, dropout=0.0, seed=0)


def test_models_are_deterministic_given_a_seed(stays):
    a = recurrent.predict(recurrent.build_model("gru_d", 2, 4, 8, 0.0, seed=3), stays)
    b = recurrent.predict(recurrent.build_model("gru_d", 2, 4, 8, 0.0, seed=3), stays)
    c = recurrent.predict(recurrent.build_model("gru_d", 2, 4, 8, 0.0, seed=4), stays)
    assert a == pytest.approx(b)
    assert not np.allclose(a, c)
