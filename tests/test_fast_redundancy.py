# -*- coding: utf-8 -*-
#
# Tests for ``canalization/fast_redundancy.py`` and the input redundancy of ``BooleanNode``.
# References come from CANA's own prime implicants (Quine-McCluskey) and their coverage.
#
import math
import os
import subprocess
import sys
from fractions import Fraction
from statistics import mean

import numpy as np
import pytest

import cana.canalization.fast_redundancy as fr
from cana.boolean_node import BooleanNode
from cana.cutils import statenum_to_binstate
from cana.function_properties.sampling import WILDCARD  # '2' in prime implicants

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#
# References from the prime-implicant coverage
#
def pi_coverage(outputs):
    return BooleanNode.from_bit_lut(list(outputs)).pi_coverage()


def reference_counts(outputs):
    """Prime count and total # of each LUT entry, in LUT order."""
    k = len(outputs).bit_length() - 1
    coverage = pi_coverage(outputs)
    states = [coverage[statenum_to_binstate(i, k)] for i in range(2**k)]
    return (
        np.array([len(pis) for pis in states]),
        np.array([sum(pi.count(WILDCARD) for pi in pis) for pis in states]),
    )


def reference_exact(outputs):
    """The exact k_r, as a Fraction."""
    coverage = pi_coverage(outputs)
    entries = [Fraction(sum(pi.count(WILDCARD) for pi in pis), len(pis)) for pis in coverage.values()]
    return sum(entries) / len(entries)


def reference_rounded(outputs, operator=mean):
    """k_r as computed by the prime-implicant code before the fast path was added."""
    coverage = pi_coverage(outputs)
    redundancy = [operator([pi.count(WILDCARD) for pi in pis]) for pis in coverage.values()]
    return math.fsum(redundancy) / len(redundancy)


def reference_extremes(outputs, operator):
    """Smallest or largest # count of the primes covering each entry, in LUT order."""
    k = len(outputs).bit_length() - 1
    coverage = pi_coverage(outputs)
    states = [coverage[statenum_to_binstate(i, k)] for i in range(2**k)]
    return np.array([operator(pi.count(WILDCARD) for pi in pis) for pis in states])


#
# Rules
#
def random_rules(k, n, seed):
    return np.random.default_rng(seed).integers(0, 2, size=(n, 2**k))


def lut(k, f):
    """LUT of f(bits), bits[0] being input 0 (the most significant bit)."""
    return [int(f([(i >> (k - 1 - p)) & 1 for p in range(k)])) for i in range(2**k)]


def embedded(k, inputs, f):
    """LUT over k inputs of a function f of only some of them."""
    return lut(k, lambda x: f([x[p] for p in inputs]))


def structured_rules():
    rules = []
    for k in range(1, 11):
        rules += [
            ("constant 0", k, [0] * 2**k),
            ("constant 1", k, [1] * 2**k),
            ("parity", k, lut(k, lambda x: sum(x) % 2)),
            ("negated parity", k, lut(k, lambda x: 1 - sum(x) % 2)),
            ("majority", k, lut(k, lambda x: 2 * sum(x) > len(x))),
            ("AND", k, lut(k, all)),
            ("OR", k, lut(k, any)),
        ]
    rng = np.random.default_rng(7)
    for k in range(2, 11):
        for m in (1, k // 2, k - 1):
            inputs = sorted(rng.choice(k, size=m, replace=False).tolist())
            table = rng.integers(0, 2, size=2**m)
            f = lambda x, t=table, m=m: t[int("".join(map(str, x)), 2)]  # noqa: E731
            rules.append(("random on inputs %s" % inputs, k, embedded(k, inputs, f)))
        # nested canalizing: x0 -> 1, else x1 -> 0, else ... alternating
        rules.append(
            ("nested canalizing", k, lut(k, lambda x: next((i % 2 == 0 for i, b in enumerate(x) if b), 0)))
        )
    return rules


RANDOM_CASES = [(k, 20 if k <= 8 else 5) for k in range(1, 11)]
STRUCTURED = structured_rules()


#
# Engines against CANA's prime implicants
#
@pytest.mark.parametrize("k,n", RANDOM_CASES)
def test_random_rules(k, n):
    rules = random_rules(k, n, seed=k)
    count, total = fr.input_redundancy_counts(rules)
    exact = fr.input_redundancy_batch(rules, norm=False, exact_sum=True)
    exact_norm = fr.input_redundancy_batch(rules, norm=True, exact_sum=True)
    rounded = fr.input_redundancy_batch(rules, norm=False)
    rounded_norm = fr.input_redundancy_batch(rules, norm=True)
    for r, rule in enumerate(rules):
        ref_count, ref_total = reference_counts(rule)
        assert (count[r] == ref_count).all() and (total[r] == ref_total).all()
        assert exact[r] == float(reference_exact(rule))
        assert exact_norm[r] == float(reference_exact(rule) / k)
        assert rounded[r] == reference_rounded(rule)
        assert rounded_norm[r] == reference_rounded(rule) / k
    for operator in (min, max):
        values = fr._extremes(rules.astype(np.uint8), k, largest=operator is max)
        k_r = fr.input_redundancy_batch(rules, operator=operator, norm=False)
        k_r_norm = fr.input_redundancy_batch(rules, operator=operator, norm=True)
        for r, rule in enumerate(rules):
            assert (values[r] == reference_extremes(rule, operator)).all()
            assert k_r[r] == reference_rounded(rule, operator)
            assert k_r_norm[r] == reference_rounded(rule, operator) / k


@pytest.mark.parametrize("name,k,rule", STRUCTURED, ids=["%s k=%d" % (n, k) for n, k, _ in STRUCTURED])
def test_structured_rules(name, k, rule):
    count, total = fr.input_redundancy_counts(rule)
    ref_count, ref_total = reference_counts(rule)
    assert (count[0] == ref_count).all() and (total[0] == ref_total).all()
    assert fr.input_redundancy_batch(rule, norm=False, exact_sum=True)[0] == float(reference_exact(rule))
    assert fr.input_redundancy_batch(rule, norm=False)[0] == reference_rounded(rule)
    for operator in (min, max):
        k_r = fr.input_redundancy_batch(rule, operator=operator, norm=False)[0]
        assert k_r == reference_rounded(rule, operator)


def test_closed_forms():
    for k in range(1, 11):
        assert fr.input_redundancy_batch([0] * 2**k, norm=False, exact_sum=True)[0] == k
        assert fr.input_redundancy_batch(lut(k, lambda x: sum(x) % 2), norm=False, exact_sum=True)[0] == 0


@pytest.mark.parametrize("k", [11, 12, 13])
def test_larger_k(k):
    rules = random_rules(k, 2, seed=k)
    exact = fr.input_redundancy_batch(rules, norm=False, exact_sum=True)
    rounded = fr.input_redundancy_batch(rules, norm=False)
    for r, rule in enumerate(rules):
        assert exact[r] == float(reference_exact(rule))
        assert rounded[r] == reference_rounded(rule)
        for operator in (min, max):
            k_r = fr.input_redundancy_batch(rule, operator=operator, norm=False)
            assert k_r[0] == reference_rounded(rule, operator)


def test_exact_differs_from_rounded_only_in_last_place():
    rules = random_rules(8, 200, seed=0)
    exact = fr.input_redundancy_batch(rules, norm=False, exact_sum=True)
    rounded = fr.input_redundancy_batch(rules, norm=False)
    differ = exact != rounded
    assert differ.any()  # the reason exact_sum=True exists
    assert (np.abs(exact - rounded) <= np.spacing(exact))[differ].all()


def test_word_sizes():
    # 8-, 16-, 32- and 64-bit words, and several words, give the same counts as one rule alone.
    rules = random_rules(5, 130, seed=4)
    alone = [fr.input_redundancy_counts(rule) for rule in rules]
    alone_max = [fr._extremes(rule[None].astype(np.uint8), 5, largest=True) for rule in rules]
    for n in (1, 7, 8, 9, 16, 17, 32, 33, 64, 65, 130):
        count, total = fr.input_redundancy_counts(rules[:n])
        largest = fr._extremes(rules[:n].astype(np.uint8), 5, largest=True)
        for r in range(n):
            assert (count[r] == alone[r][0][0]).all() and (total[r] == alone[r][1][0]).all()
            assert (largest[r] == alone_max[r][0]).all()


def test_batches_split_in_chunks(monkeypatch):
    rules = random_rules(6, 300, seed=3)  # not a multiple of 64
    whole = fr.input_redundancy_counts(rules)
    whole_min = fr.input_redundancy_batch(rules, operator=min)
    per_rule = 3**6 * (2 * 2 + 2) + 2**6 * 16  # bytes per rule, as in _chunk_size
    for memory, chunk in ((100 * per_rule, 64), (20 * per_rule, 20), (1, 1)):
        monkeypatch.setattr(fr, "BATCH_MEMORY", memory)
        assert fr._chunk_size(6) == chunk
        for a, b in zip(whole, fr.input_redundancy_counts(rules)):
            assert (a == b).all()
        assert (whole_min == fr.input_redundancy_batch(rules, operator=min)).all()


def test_input_checks():
    assert fr.input_redundancy_batch(list("0110"), norm=False)[0] == 0
    assert fr.input_redundancy_batch(np.array([[False, True]]), norm=False)[0] == 0
    for bad in ([0, 1, 1], [0], [0, 2], [[[0, 1]]]):
        with pytest.raises(ValueError):
            fr.input_redundancy_batch(bad)
    with pytest.raises(ValueError):
        fr.input_redundancy_batch([0, 1], operator=np.mean)


def test_large_k_refused_without_flag():
    rule = np.zeros(2**16, dtype=np.uint8)  # k = 16; refused before any grid is built
    for function in (fr.input_redundancy_counts, fr.input_redundancy_batch):
        with pytest.raises(ValueError, match="allow_large_k"):
            function(rule)


def test_counter_dtype_bound():
    # The bound used to pick 16-bit counters, checked on the largest per-entry counts found.
    for k in range(1, 11):
        count, total = fr.input_redundancy_counts(random_rules(k, 64, seed=k))
        assert count.max() <= math.comb(k, k // 2)
        assert total.max() <= k * math.comb(k, k // 2)
    assert fr._counter_dtype(14) == np.uint16
    assert fr._counter_dtype(15) == np.uint32


def test_32_bit_counters(monkeypatch):
    rules = random_rules(7, 20, seed=8)
    counts = fr.input_redundancy_counts(rules)
    monkeypatch.setattr(fr, "_counter_dtype", lambda k: np.uint32)  # the dtype used for k >= 15
    for a, b in zip(counts, fr.input_redundancy_counts(rules)):
        assert b.dtype == np.uint32 and (a == b).all()


#
# BooleanNode
#
@pytest.mark.parametrize("k", range(1, 11))
def test_boolean_node_mean(k):
    for rule in random_rules(k, 5, seed=50 + k):
        node = BooleanNode.from_bit_lut(list(rule))
        exact = reference_exact(rule)
        assert node.input_redundancy(norm=False) == reference_rounded(rule)
        assert node.input_redundancy(norm=True) == reference_rounded(rule) / k
        assert node.input_redundancy(norm=False, exact_sum=True) == float(exact)
        assert node.input_redundancy(norm=True, exact_sum=True) == float(exact / k)
        assert node.effective_connectivity(norm=False) == k - reference_rounded(rule)
        assert node.effective_connectivity(norm=False, exact_sum=True) == float(k - exact)
        assert node.effective_connectivity(norm=True, exact_sum=True) == float((k - exact) / k)
        # The grid (k >= 4) lists no prime implicants; below that the PI path is used.
        assert (node._prime_implicants is None) == (k >= 4)


@pytest.mark.parametrize("k", range(1, 11))
def test_boolean_node_min_max(k):
    for rule in random_rules(k, 5, seed=60 + k):
        node = BooleanNode.from_bit_lut(list(rule))
        for operator in (min, max):
            old = reference_rounded(rule, operator)
            assert node.input_redundancy(operator=operator, norm=False) == old
            assert node.input_redundancy(operator=operator, norm=True) == old / k
            assert node.input_redundancy(operator=operator, norm=False, exact_sum=True) == old
            assert node.effective_connectivity(operator=operator, norm=False) == k - old
            assert node.effective_connectivity(operator=operator, norm=True, exact_sum=True) == (k - old) / k
        assert (node._prime_implicants is None) == (k >= 4)


def test_boolean_node_other_operators_unchanged():
    median = lambda values: sorted(values)[len(values) // 2]  # noqa: E731
    for rule in random_rules(6, 10, seed=5):
        node = BooleanNode.from_bit_lut(list(rule))
        assert node.input_redundancy(operator=median, norm=False) == reference_rounded(rule, median)
        with pytest.raises(ValueError):
            node.input_redundancy(operator=median, exact_sum=True)
        with pytest.raises(ValueError):
            node.effective_connectivity(operator=median, exact_sum=True)


def test_boolean_node_prime_implicant_fallback(monkeypatch):
    """Beyond AUTO_MAX_K the prime implicants are used."""
    def all_values(node):
        return [
            node.input_redundancy(norm=False),
            node.input_redundancy(norm=False, exact_sum=True),
            node.input_redundancy(operator=min, norm=False),
            node.input_redundancy(operator=max, norm=False),
        ]

    rules = random_rules(5, 10, seed=9)
    values = [all_values(BooleanNode.from_bit_lut(list(r))) for r in rules]
    monkeypatch.setattr(fr, "AUTO_MAX_K", 4)
    for rule, value in zip(rules, values):
        node = BooleanNode.from_bit_lut(list(rule))
        assert all_values(node) == value
        assert node._pi_coverage is not None



#
# Separate processes
#
def run_python(code, **env):
    environment = dict(os.environ, PYTHONPATH=REPO, **env)
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=environment, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


VALUES_SCRIPT = """
import numpy as np
from cana.boolean_node import BooleanNode
import cana.canalization.fast_redundancy as fr
rules = np.random.default_rng(1).integers(0, 2, size=(30, 2**7))
print([BooleanNode.from_bit_lut(list(r)).input_redundancy(norm=False) for r in rules])
print([BooleanNode.from_bit_lut(list(r)).input_redundancy(norm=False, exact_sum=True) for r in rules])
print([BooleanNode.from_bit_lut(list(r)).input_redundancy(operator=max, norm=False) for r in rules])
print(fr.input_redundancy_batch(rules, norm=False).tolist())
print(fr.input_redundancy_batch(rules, norm=False, exact_sum=True).tolist())
print(fr.input_redundancy_batch(rules, operator=max, norm=False).tolist())
"""


def test_same_values_under_any_hash_seed():
    outputs = {seed: run_python(VALUES_SCRIPT, PYTHONHASHSEED=seed) for seed in ("0", "1", "4242", "random")}
    assert len(set(outputs.values())) == 1
    lines = outputs["0"].splitlines()
    rules = np.random.default_rng(1).integers(0, 2, size=(30, 2**7))
    assert eval(lines[0]) == [reference_rounded(r) for r in rules]
    assert eval(lines[1]) == [float(reference_exact(r)) for r in rules]
    assert eval(lines[2]) == [reference_rounded(r, max) for r in rules]
    assert lines[3:6] == lines[:3]
