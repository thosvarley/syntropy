"""Smoke test: every public submodule imports cleanly."""

import importlib
import subprocess
import sys

import pytest

CORE = [
    "syntropy.discrete",
    "syntropy.gaussian",
    "syntropy.knn",
    "syntropy.mixed",
    "syntropy.lattices",
]


@pytest.mark.parametrize("module", CORE)
def test_core_imports(module):
    assert importlib.import_module(module) is not None


def test_neural_imports():
    pytest.importorskip("torch")
    pytest.importorskip("nflows")
    assert importlib.import_module("syntropy.neural") is not None


def test_star_import_does_not_load_neural():
    # Run in a new interpreter, because other tests may already have loaded torch.
    code = """
import sys
from syntropy import *
discrete, gaussian, knn, mixed, lattices
assert "torch" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_neural_is_loaded_on_access():
    pytest.importorskip("torch")
    pytest.importorskip("nflows")
    import syntropy

    assert syntropy.neural.mutual_information is not None
