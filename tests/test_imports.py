"""Import every module, so an undeclared dependency fails as one clear error.

This exists because of a real failure on a sibling project: a package imported pandas while
declaring it only as an optional extra, and CI reported it as an unrelated test file failing to
collect. One import test says what actually broke.
"""

import importlib

MODULES = [
    "sepsis_ts",
    "sepsis_ts.schema",
    "sepsis_ts.provenance",
    "sepsis_ts.loader",
    "sepsis_ts.splits",
    "sepsis_ts.missingness",
    "sepsis_ts.audit",
    "sepsis_ts.features",
]


def test_every_module_imports():
    for name in MODULES:
        importlib.import_module(name)


def test_version_is_declared():
    import sepsis_ts

    assert sepsis_ts.__version__.count(".") == 2
