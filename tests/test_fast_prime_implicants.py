# -*- coding: utf-8 -*-
#
# Tests for ``canalization/fast_prime_implicants.py``: the prime implicants and their coverage
# must equal those of Quine-McCluskey (``find_implicants_qm``) and ``return_pi_coverage``, and
# everything computed from them must be identical, in value and in order.
#
import itertools
import os
import subprocess
import sys

import pytest

import cana.canalization.cboolean_canalization as cBCanalization
import cana.canalization.fast_prime_implicants as fpi
import cana.canalization.fast_redundancy as fr
from cana.boolean_node import BooleanNode
from cana.cutils import outputs_to_binstates_of_given_type
from test_fast_redundancy import STRUCTURED, random_rules

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


#
# The computation before this change
#
def qm_prime_implicants(outputs):
    outputs = list(map(int, outputs))
    k = len(outputs).bit_length() - 1
    return {
        output: cBCanalization.find_implicants_qm(
            input_binstates=outputs_to_binstates_of_given_type(outputs, output=output, k=k)
        )
        for output in sorted(set(outputs))
    }


def qm_coverage(prime_implicants):
    coverage = dict()
    for piset in prime_implicants.values():
        coverage.update(cBCanalization.return_pi_coverage(piset))
    return coverage


def qm_node(outputs):
    """A node whose prime implicants and coverage come from the code before this change."""
    node = BooleanNode.from_bit_lut(list(outputs))
    node._prime_implicants = qm_prime_implicants(outputs)
    node.function.one_symbol_is_prime_implicant = True
    node._pi_coverage = qm_coverage(node._prime_implicants)
    return node


def all_rules(k):
    return [list(rule) for rule in itertools.product((0, 1), repeat=2**k)]


RULES = (
    [rule for k in range(1, 4) for rule in all_rules(k)]
    + [list(rule) for k in range(4, 11) for rule in random_rules(k, 20 if k <= 8 else 5, seed=200 + k)]
    + [rule for _, _, rule in STRUCTURED]
)

# Rules whose two-symbol schemata are quick to compute. That step (unchanged here) takes
# seconds per rule from k = 8, and for fully symmetric rules already from k = 6 (parity: 8 s
# at k = 6; majority: minutes at k = 7).
SYMMETRIC = ("parity", "negated parity", "majority", "AND", "OR")
QUICK_RULES = [
    rule
    for name, k, rule in [("", len(r).bit_length() - 1, r) for r in RULES[: -len(STRUCTURED)]] + STRUCTURED
    if k <= 7 and not (k >= 6 and name in SYMMETRIC)
]


#
# Prime implicants and coverage
#
def test_prime_implicants():
    for rule in RULES:
        new, old = fpi.prime_implicants(rule), qm_prime_implicants(rule)
        assert list(new) == list(old)  # keys, in the same order
        assert new == old


def test_coverage_same_order():
    """Same keys in the same order, and each set built by the same sequence of insertions,
    so repr (which follows iteration order) is identical."""
    for rule in RULES:
        k = len(rule).bit_length() - 1
        old = qm_coverage(qm_prime_implicants(rule))
        assert repr(fpi.pi_coverage(fpi.prime_implicants(rule), k)) == repr(old)
        assert repr(fpi.pi_coverage(qm_prime_implicants(rule), k)) == repr(old)


def test_node_uses_grid(monkeypatch):
    node = BooleanNode.from_bit_lut(RULES[-1])
    assert repr(node.pi_coverage()) == repr(qm_node(RULES[-1])._pi_coverage)
    # Beyond AUTO_MAX_K, Quine-McCluskey finds the prime implicants.
    monkeypatch.setattr(fpi, "prime_implicants", None)
    monkeypatch.setattr(fr, "AUTO_MAX_K", 0)
    rule = RULES[-1]
    node = BooleanNode.from_bit_lut(rule)
    old = qm_prime_implicants(rule)
    assert repr(node.pi_coverage()) == repr(qm_coverage(old))
    assert node._prime_implicants == old


def test_input_checks():
    with pytest.raises(ValueError):
        fpi.prime_implicants([[0, 1], [1, 0]])
    assert fpi.prime_implicants([0, 0]) == {0: {"2"}}
    assert fpi.prime_implicants(["1", "1"]) == {1: {"2"}}


#
# Everything computed from them
#
def median(values):
    return sorted(values)[len(values) // 2]


def measures(node):
    """repr of every node measure that uses the prime implicants or their coverage."""
    graph = node.canalizing_map()
    return [
        repr(node.schemata_look_up_table(type="pi").values.tolist()),
        repr(node.schemata_look_up_table(type="ts").values.tolist()),
        repr(node.input_redundancy(operator=median, norm=False)),
        repr([node.edge_redundancy(bound=b) for b in ("lower", "mean", "upper", "tuple")]),
        repr(node.edge_effectiveness()),
        repr(cBCanalization.input_wildcard_coverage(node.pi_coverage())),
        repr(node.pi_coverage()),
        repr(node._two_symbols),
        repr(node.ts_coverage()),
        repr([node.input_symmetry(aggOp=op) for op in ("mean", "max", "min")]),
        repr(node.input_symmetry(sameSymbol=True)),
        repr(node.input_symmetry_mean()),
        repr((list(graph.nodes(data=True)), list(graph.edges(data=True)))),
    ]


@pytest.mark.parametrize("k", range(1, 8))
def test_measures_identical(k):
    for rule in [r for r in QUICK_RULES if len(r) == 2**k][:30]:
        assert measures(BooleanNode.from_bit_lut(rule)) == measures(qm_node(rule))


MEASURES_SCRIPT = """
import sys
sys.path[:0] = [%r, %r]
from test_fast_prime_implicants import QUICK_RULES, measures, qm_node
from cana.boolean_node import BooleanNode
rules = [r for r in QUICK_RULES if len(r) <= 2**6][::5]
new = [measures(BooleanNode.from_bit_lut(r)) for r in rules]
old = [measures(qm_node(r)) for r in rules]
print("identical" if new == old else "DIFFERENT")
import hashlib
print(hashlib.md5(repr(new).encode()).hexdigest(), hashlib.md5(repr(old).encode()).hexdigest())
""" % (REPO, os.path.join(REPO, "tests"))


def test_measures_identical_under_any_hash_seed():
    """In every process the new and old measures are identical. Across processes, the new
    ones vary exactly when the old ones do (some, like pi_coverage's sets, follow hashing)."""
    runs = []
    for seed in ("0", "1", "4242", "random"):
        environment = dict(os.environ, PYTHONPATH=REPO, PYTHONHASHSEED=seed)
        result = subprocess.run(
            [sys.executable, "-c", MEASURES_SCRIPT], cwd=REPO, env=environment,
            capture_output=True, text=True, timeout=600,
        )
        assert result.returncode == 0, result.stderr
        lines = result.stdout.splitlines()
        assert lines[0] == "identical"
        runs.append(tuple(lines[1].split()))
    new_hashes, old_hashes = zip(*runs)
    for i, j in itertools.combinations(range(len(runs)), 2):
        assert (new_hashes[i] == new_hashes[j]) == (old_hashes[i] == old_hashes[j])


#
# Review follow-ups: the grid is really used, the k = 15 / 16 switch, odd covers
#
def test_grid_used_not_qm(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Quine-McCluskey called")
    monkeypatch.setattr(cBCanalization, "find_implicants_qm", refuse)
    for rule in [r for r in RULES if len(r) >= 2**fpi.GRID_MIN_K][::10]:
        node = BooleanNode.from_bit_lut(rule)
        assert repr(node.pi_coverage()) == repr(qm_coverage(fpi.prime_implicants(rule)))


def test_boundary_k15_grid_k16_qm(monkeypatch):
    """k = 15 uses the grid (checked against the known primes); k = 16 goes to Quine-McCluskey
    (stubbed: on this function it takes minutes). k = 15 against QM itself is in vetting/."""
    from cana.function_outputs.bit_lut import BitLut
    from cana.function_outputs.one_symbol import bit_lut_to_one_symbol

    calls, qm_calls = [], []
    real = fpi.prime_implicants
    monkeypatch.setattr(fpi, "prime_implicants", lambda o: calls.append(len(o)) or real(o))
    monkeypatch.setattr(cBCanalization, "find_implicants_qm",
                        lambda input_binstates, verbose=False: qm_calls.append(1) or set())
    for k in (15, 16):
        # input 0 or input 1
        lut = [int(bool(i >> (k - 1) & 1 or i >> (k - 2) & 1)) for i in range(2**k)]
        calls.clear(), qm_calls.clear()
        got = bit_lut_to_one_symbol(BitLut.from_sequence(lut))
        if k == 15:
            assert calls and not qm_calls
            assert got == {0: {"00" + "2" * (k - 2)}, 1: {"1" + "2" * (k - 1), "21" + "2" * (k - 2)}}
        else:
            assert qm_calls and not calls


def test_coverage_like_dict_update():
    """An inconsistent cover (both outputs cover a state): the later output replaces, as
    upstream's dict.update of return_pi_coverage does."""
    cover = {0: {"02"}, 1: {"12", "21"}}
    assert repr(fpi.pi_coverage(cover, 2)) == repr(qm_coverage(cover))


@pytest.mark.parametrize("cover", [{0: {"0"}, 1: {"1"}}, {0: {"022"}}, {0: {"0#"}, 1: {"1#"}},
                                   {0: {("0", "2")}}, {0: {"0 "}}])
def test_coverage_rejects_bad_schemata(cover):
    with pytest.raises(ValueError):
        fpi.pi_coverage(cover, 2)


def test_small_k_uses_qm(monkeypatch):
    """Below GRID_MIN_K Quine-McCluskey is faster, so it is used."""
    from cana.function_outputs.bit_lut import BitLut
    from cana.function_outputs.one_symbol import bit_lut_to_one_symbol

    calls = []
    real = fpi.prime_implicants
    monkeypatch.setattr(fpi, "prime_implicants", lambda o: calls.append(len(o)) or real(o))
    for rule in RULES:
        k = len(rule).bit_length() - 1
        calls.clear()
        assert bit_lut_to_one_symbol(BitLut.from_sequence(rule)) == qm_prime_implicants(rule)
        assert bool(calls) == (fpi.GRID_MIN_K <= k <= fr.AUTO_MAX_K)


def test_memory_guard():
    """Called directly, the grid functions refuse k above AUTO_MAX_K unless allow_large_k."""
    big = [0] * 2 ** (fr.AUTO_MAX_K + 1)
    for f in (fpi.prime_implicants, fr.input_redundancy_counts, fr.input_redundancy_batch):
        with pytest.raises(ValueError, match="allow_large_k"):
            f(big)
    assert fpi.prime_implicants(big, allow_large_k=True) == {0: {"2" * (fr.AUTO_MAX_K + 1)}}
