"""Import every module, so an undeclared dependency fails as one clear error.

This exists because of a real failure on a sibling project: a package imported pandas while
declaring it only as an optional extra, and CI reported it as an unrelated test file failing to
collect. One import test says what actually broke.
"""

import importlib
import importlib.util

import pytest

MODULES = [
    "sepsis_ts",
    "sepsis_ts.schema",
    "sepsis_ts.provenance",
    "sepsis_ts.loader",
    "sepsis_ts.splits",
    "sepsis_ts.missingness",
    "sepsis_ts.audit",
    "sepsis_ts.features",
    "sepsis_ts.dataset",
    "sepsis_ts.models",
    "sepsis_ts.evaluate",
    "sepsis_ts.sequences",
]

#: Needs the ``sequence`` extra. Listed separately rather than left out, so that adding a
#: module and forgetting to declare its dependency still fails somewhere obvious.
OPTIONAL_MODULES = {"sepsis_ts.recurrent": "torch"}


def test_every_module_imports():
    for name in MODULES:
        importlib.import_module(name)


@pytest.mark.parametrize("name,requirement", sorted(OPTIONAL_MODULES.items()))
def test_optional_module_imports_or_says_why(name, requirement):
    if importlib.util.find_spec(requirement) is None:
        with pytest.raises(ModuleNotFoundError, match="sequence"):
            importlib.import_module(name)
        pytest.skip(f"{requirement} not installed; {name} raised the documented message")
    importlib.import_module(name)


def test_version_is_declared():
    import sepsis_ts

    assert sepsis_ts.__version__.count(".") == 2
