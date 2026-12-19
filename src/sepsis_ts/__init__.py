"""Irregular clinical time series: PhysioNet/CinC 2019 early sepsis prediction.

The package is deliberately split so that nothing that reads the raw download is also
responsible for interpreting it:

``schema``       the column contract, variable groups and label semantics
``provenance``   file inventory and checksums for the raw download
``loader``       parse one ``.psv`` record, validate it, build the cohort table
``splits``       patient-level and hospital-level splits
``missingness``  observation frequency and sampling-interval statistics
``audit``        label-window and leakage checks that must pass before modelling
``features``     per-stay feature builders, two of them non-causal on purpose
``dataset``      the hour-level design matrix, and which variables go into it
``models``       the baselines and the validation-fold rule for choosing between variants
``evaluate``     hour-level metrics and patient-clustered bootstrap intervals
``sequences``    per-stay value/mask/delta tensors for the sequence models
``recurrent``    GRU-D and its plain-GRU control; needs the optional ``sequence`` extra
"""

__version__ = "0.1.0"
