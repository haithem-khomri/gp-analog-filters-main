"""The published statistical table is reproduced without SciPy."""
import csv
from collections import defaultdict

import analyse_results as stats


def _load(folder):
    with open(f"{folder}/experiments.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    nodes, success, order = defaultdict(list), defaultdict(list), []
    for row in rows:
        name = row["config"]
        if name not in nodes:
            order.append(name)
        nodes[name].append(float(row["n_nodes"]))
        success[name].append(int(row["success"]))
    return order, nodes, success


def test_paper_run_statistics_match_the_stored_table():
    order, nodes, success = _load("results/paper_run")
    with open("results/paper_run/statistical_tests.csv", encoding="utf-8") as handle:
        stored = list(csv.DictReader(handle))
    reference = order[0]
    n_tests = len(order) - 1
    assert [row["config"] for row in stored] == order[1:]
    for row in stored:
        name = row["config"]
        raw = stats.mann_whitney_p(nodes[reference], nodes[name])
        if raw != raw:
            assert row["p_nodes_raw"] == "nan"
            assert float(row["p_nodes_bonferroni"]) == 1.0
        else:
            assert abs(raw - float(row["p_nodes_raw"])) < 5e-6
            corrected = min(1.0, raw * n_tests)
            assert abs(corrected - float(row["p_nodes_bonferroni"])) < 5e-5
        table = [[sum(success[reference]), len(success[reference]) - sum(success[reference])],
                 [sum(success[name]), len(success[name]) - sum(success[name])]]
        assert abs(stats.fisher_exact_pvalue(table) - float(row["p_success_fisher"])) < 5e-5
        assert abs(stats.a12(nodes[reference], nodes[name]) - float(row["A12_nodes"])) < 5e-4