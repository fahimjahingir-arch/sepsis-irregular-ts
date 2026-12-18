"""Irregular clinical time series: PhysioNet/CinC 2019 early sepsis prediction.

The package is deliberately split so that nothing that reads the raw download is also
responsible for interpreting it:

``schema``       the column contract, variable groups and label semantics
``provenance``   file inventory and checksums for the raw download
``loader``       parse one ``.psv`` record, validate it, build the cohort table
``splits``       patient-level and hospital-level splits
``missingness``  observation frequency and sampling-interval statistics
``audit``        label-window and leakage checks that must pass before modelling
"""

__version__ = "0.1.0"
