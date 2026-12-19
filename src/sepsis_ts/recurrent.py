"""GRU-D and the control it has to beat.

The milestone's question is narrow on purpose: **does modelling the irregular sampling with
decay buy anything over telling a plain GRU the same three channels?** Both models see
exactly the same inputs - value, mask, hours-since-observation, and the stay constants - on
exactly the same stays. The only difference is the mechanism:

``GRUD``  two learned exponential decays (Che et al. 2018, doi:10.1038/s41598-018-24271-9).
          The *input* decay pulls a stale value back towards the training mean at a rate the
          model learns per variable, so "measured twenty hours ago" and "measured now" are not
          the same number. The *hidden* decay shrinks the state itself between observations.
``GRU``   an ordinary GRU over the concatenated channels. It can learn any function of the
          same inputs, including something decay-shaped, but nothing in its architecture says
          that a stale value should be trusted less.

If the control matches GRU-D, the honest conclusion is that the decay mechanism earns nothing
here and the channels were doing the work. That is a result, and it is the reason the control
exists rather than a tabular-only comparison.

Everything is unidirectional and the loss is masked to real hours, so hour *t*'s output
depends on hours 1..t only. That is structural, but :mod:`sepsis_ts.audit` still checks the
*inputs* for causality, because a correct architecture fed a leaky channel leaks.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np

try:  # pragma: no cover - exercised by whether torch is installed, not by a branch test
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError(
        "sepsis_ts.recurrent needs PyTorch. Install the project's 'sequence' extra:\n"
        "    pip install -e '.[sequence]'"
    ) from exc

from .sequences import Stay

MODEL_NAMES: tuple[str, ...] = ("gru_d", "gru")


@dataclasses.dataclass(frozen=True)
class Batch:
    """A padded batch. ``lengths`` is what keeps padding out of the loss and the metrics."""

    value: torch.Tensor  # (B, T, V)
    mask: torch.Tensor  # (B, T, V)
    delta: torch.Tensor  # (B, T, V)
    step: torch.Tensor  # (B, T, S) - per-hour, not per-variable
    constant: torch.Tensor  # (B, C)
    label: torch.Tensor  # (B, T)
    lengths: torch.Tensor  # (B,)

    def valid(self) -> torch.Tensor:
        """``(B, T)`` boolean: True on real hours, False on padding."""
        T = self.value.shape[1]
        steps = torch.arange(T, device=self.lengths.device).unsqueeze(0)
        return steps < self.lengths.unsqueeze(1)


def collate(stays: Sequence[Stay]) -> Batch:
    """Pad a list of stays to the longest one in the list.

    Padding is zeros everywhere including the label, and every consumer uses ``lengths``. The
    alternative - a sentinel label - is one forgotten comparison away from training on
    padding, and this dataset's padding would all be negatives.
    """
    if not stays:
        raise ValueError("empty batch")
    lengths = [len(s) for s in stays]
    T = max(lengths)
    V = stays[0].value.shape[1]
    C = len(stays[0].constant)
    S = stays[0].step.shape[1]
    value = np.zeros((len(stays), T, V), dtype="float32")
    mask = np.zeros_like(value)
    delta = np.zeros_like(value)
    step = np.zeros((len(stays), T, S), dtype="float32")
    label = np.zeros((len(stays), T), dtype="float32")
    constant = np.zeros((len(stays), C), dtype="float32")
    for i, stay in enumerate(stays):
        n = len(stay)
        value[i, :n] = stay.value
        mask[i, :n] = stay.mask
        delta[i, :n] = stay.delta
        step[i, :n] = stay.step
        label[i, :n] = stay.label
        constant[i] = stay.constant
    return Batch(
        value=torch.from_numpy(value),
        mask=torch.from_numpy(mask),
        delta=torch.from_numpy(delta),
        step=torch.from_numpy(step),
        constant=torch.from_numpy(constant),
        label=torch.from_numpy(label),
        lengths=torch.tensor(lengths, dtype=torch.long),
    )


def length_batches(stays: Sequence[Stay], batch_size: int, rng: np.random.Generator) -> list[list[Stay]]:
    """Batches of similar-length stays, in a shuffled order.

    Stay length runs from a few hours to over 300, so batching at random pads the short stays
    out to the longest in the batch and spends most of the compute on zeros. Sorting by length
    first and shuffling the *batches* keeps the padding small while still giving the optimiser
    a different order every epoch. The within-batch length correlation this introduces is
    harmless here: the loss is a per-hour sum, not a per-stay average.
    """
    order = np.argsort([len(s) for s in stays], kind="stable")
    batches = [
        [stays[int(i)] for i in order[start : start + batch_size]]
        for start in range(0, len(order), batch_size)
    ]
    rng.shuffle(batches)
    return batches


class GRUD(nn.Module):
    """GRU with learned input and hidden decay on the time since each observation."""

    def __init__(
        self, n_variables: int, n_constants: int, hidden: int = 48, dropout: float = 0.0,
        n_step: int = 1,
    ):
        super().__init__()
        self.n_variables = n_variables
        self.hidden = hidden
        # Per-variable input decay: a diagonal weight, as in the paper's "GRU-D (diagonal)".
        # A full matrix would let one variable's staleness decay another's value, which is both
        # more parameters and harder to argue for.
        self.input_decay_w = nn.Parameter(torch.zeros(n_variables))
        self.input_decay_b = nn.Parameter(torch.zeros(n_variables))
        self.hidden_decay = nn.Linear(n_variables, hidden)
        self.cell = nn.GRUCell(2 * n_variables + n_step + n_constants, hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.hidden_decay.weight)
        nn.init.zeros_(self.hidden_decay.bias)

    def forward(self, batch: Batch) -> torch.Tensor:
        B, T, _ = batch.value.shape
        h = torch.zeros(B, self.hidden, dtype=batch.value.dtype)
        outputs = []
        for t in range(T):
            x, m, d = batch.value[:, t], batch.mask[:, t], batch.delta[:, t]
            # gamma = exp(-relu(w*delta + b)) in (0, 1]: 1 at delta = 0, falling as the value
            # goes stale. relu keeps it from growing above 1, which would amplify old values.
            gamma_x = torch.exp(-torch.relu(self.input_decay_w * d + self.input_decay_b))
            # The fill target is 0 because the channels are standardised on the training stays,
            # so decaying towards 0 is decaying towards the training mean.
            x_hat = m * x + (1 - m) * (gamma_x * x)
            gamma_h = torch.exp(-torch.relu(self.hidden_decay(d)))
            h = gamma_h * h
            h = self.cell(torch.cat([x_hat, m, batch.step[:, t], batch.constant], dim=1), h)
            outputs.append(self.head(self.dropout(h)).squeeze(1))
        return torch.stack(outputs, dim=1)


class PlainGRU(nn.Module):
    """The control: a GRU over the same three channels, with no decay mechanism."""

    def __init__(
        self, n_variables: int, n_constants: int, hidden: int = 48, dropout: float = 0.0,
        n_step: int = 1,
    ):
        super().__init__()
        self.hidden = hidden
        self.rnn = nn.GRU(3 * n_variables + n_step + n_constants, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch: Batch) -> torch.Tensor:
        B, T, _ = batch.value.shape
        constant = batch.constant.unsqueeze(1).expand(B, T, batch.constant.shape[1])
        # log1p on delta, not delta: hours-since-observation runs to several hundred for the
        # rare labs, and feeding that raw next to standardised values makes the first layer
        # spend its capacity on scale. GRU-D does not need this because its delta only ever
        # goes through exp(-relu(.)).
        inputs = torch.cat(
            [batch.value, batch.mask, torch.log1p(batch.delta), batch.step, constant], dim=2
        )
        out, _ = self.rnn(inputs)
        return self.head(self.dropout(out)).squeeze(2)


def build_model(
    name: str, n_variables: int, n_constants: int, hidden: int, dropout: float, seed: int,
    n_step: int = 1,
):
    torch.manual_seed(seed)
    if name == "gru_d":
        return GRUD(n_variables, n_constants, hidden=hidden, dropout=dropout, n_step=n_step)
    if name == "gru":
        return PlainGRU(n_variables, n_constants, hidden=hidden, dropout=dropout, n_step=n_step)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def masked_bce(logits: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Mean binary cross-entropy over real hours only."""
    valid = batch.valid()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, batch.label, reduction="none")
    total = (loss * valid).sum()
    n = valid.sum()
    return total / torch.clamp(n, min=1)


@torch.no_grad()
def predict(model: nn.Module, stays: Sequence[Stay], batch_size: int = 256) -> np.ndarray:
    """Hour-level probabilities for *stays*, concatenated in the order the stays are given.

    The order matters: the evaluation code pairs these with the frame from
    :func:`sepsis_ts.sequences.stack_hours`, which is built from the same list.
    """
    model.eval()
    out: list[np.ndarray] = []
    for start in range(0, len(stays), batch_size):
        chunk = stays[start : start + batch_size]
        batch = collate(chunk)
        proba = torch.sigmoid(model(batch)).numpy()
        for i, stay in enumerate(chunk):
            out.append(proba[i, : len(stay)])
    return np.concatenate(out) if out else np.empty(0)


@dataclasses.dataclass
class TrainLog:
    """Per-epoch record, kept so the selection can be written to a results file."""

    rows: list[dict]

    def best_epoch(self, metric: str = "val_auprc") -> dict:
        return max(self.rows, key=lambda r: r[metric])


def train(
    model: nn.Module,
    train_stays: Sequence[Stay],
    val_stays: Sequence[Stay],
    val_labels: np.ndarray,
    score: "callable",
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    patience: int = 3,
    log: "callable | None" = None,
) -> tuple[nn.Module, TrainLog]:
    """Fit, scoring the validation fold after every epoch and keeping the best state.

    Early stopping is on held-out *patients*, never on a random slice of training rows - the
    same rule M2 applied to the booster's iteration count, and for the same reason: hours of
    one stay are not independent draws.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rows: list[dict] = []
    best_score = -math.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    since_best = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total, n_batches = 0.0, 0
        for chunk in length_batches(train_stays, batch_size, rng):
            batch = collate(chunk)
            optimiser.zero_grad()
            loss = masked_bce(model(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach())
            n_batches += 1
        val_proba = predict(model, val_stays)
        val_score = float(score(val_labels, val_proba))
        rows.append({"epoch": epoch, "train_loss": total / max(n_batches, 1), "val_auprc": val_score})
        if log is not None:
            log(rows[-1])
        if val_score > best_score:
            best_score = val_score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                break

    model.load_state_dict(best_state)
    return model, TrainLog(rows)
