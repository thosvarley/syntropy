"""
The tables of available measures in the README and the documentation must agree
with what can actually be imported from each estimator's module.
"""

import csv
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parent.parent
ESTIMATORS = ["discrete", "gaussian", "knn", "neural", "mixed"]

# Each row of the tables, in order: the label in the README, the label in the
# documentation, and the functions that provide the measure. An estimator offers
# the measure if it exports at least one of them.
MEASURES = [
    ("Entropy", "Entropy", ["shannon_entropy", "differential_entropy"]),
    ("Conditional Ent.", "Conditional entropy", ["conditional_entropy"]),
    ("Mutual Information", "Mutual information", ["mutual_information"]),
    (
        "Conditional MI",
        "Conditional mutual information",
        ["conditional_mutual_information"],
    ),
    (
        "KL Divergence",
        "Kullback-Leibler divergence",
        ["kullback_leibler_divergence"],
    ),
    ("Total Correlation", "Total correlation", ["total_correlation"]),
    ("Dual Total Correlation", "Dual total correlation", ["dual_total_correlation"]),
    ("O-Information", "O-information", ["o_information"]),
    ("S-Information", "S-information", ["s_information"]),
    ("Co-Information", "Co-information", ["co_information"]),
    ("TSE Complexity", "TSE complexity", ["tse_complexity"]),
    (
        "Partial Info. Decomp.",
        "Partial information decomposition",
        ["partial_information_decomposition"],
    ),
    (
        "Partial Entropy Decomp.",
        "Partial entropy decomposition",
        ["partial_entropy_decomposition"],
    ),
    (
        "Generalized Info. Decomp.",
        "Generalized information decomposition",
        ["generalized_information_decomposition"],
    ),
    (
        r"Integrated ($\Phi$) Info. Decomp.",
        "Integrated (Φ) information decomposition",
        ["integrated_information_decomposition"],
    ),
    (
        "Entropy Rate",
        "Entropy rate",
        ["lempel_ziv_complexity", "differential_entropy_rate", "sample_entropy"],
    ),
    (
        "MI and Higher-Order Rates",
        "Mutual information and higher-order rates",
        ["lempel_ziv_mutual_information", "mutual_information_rate"],
    ),
    ("Connected Information", "Connected information", ["connected_information"]),
    (
        r"$\alpha$-Synergy Decomp.",
        "α-synergy decomposition",
        ["partial_entropy_spectra"],
    ),
    (
        "I_dep Decomp.",
        "I_dep decomposition",
        ["idep_partial_information_decomposition"],
    ),
]


def readme_table() -> dict[str, list[bool]]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("## Available Measures")[1].split("\n#")[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    table = {}
    for row in rows:
        label, *cells = [cell.strip() for cell in row.split("|")[1:]]
        # Trailing empty cells may be left out of the README's rows.
        cells = (cells + [""] * len(ESTIMATORS))[: len(ESTIMATORS)]
        table[label] = [cell == "x" for cell in cells]
    return table


def overview_table() -> dict[str, list[bool]]:
    text = (ROOT / "docs/source/overview.rst").read_text(encoding="utf-8")
    section = text.split(".. csv-table:: Available measures by estimator")[1]
    rows = [line.strip() for line in section.splitlines() if line.startswith('   "')]
    return {
        label: [cell == "✓" for cell in cells]
        for label, *cells in csv.reader(rows, skipinitialspace=True)
    }


def test_tables_list_every_measure():
    assert list(readme_table()) == [readme for readme, _, _ in MEASURES]
    assert list(overview_table()) == [overview for _, overview, _ in MEASURES]


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_tables_match_exports(estimator):
    if estimator == "neural":
        pytest.importorskip("torch")
        pytest.importorskip("nflows")
    exported = importlib.import_module(f"syntropy.{estimator}").__all__

    column = ESTIMATORS.index(estimator)
    readme, overview = readme_table(), overview_table()
    for readme_label, overview_label, functions in MEASURES:
        available = any(function in exported for function in functions)
        assert readme[readme_label][column] == available, readme_label
        assert overview[overview_label][column] == available, overview_label
