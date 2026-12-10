# -*- coding: utf-8 -*-
"""
Fast Prime Implicants
=====================

Prime implicants of a Boolean rule, read off the grid of
:mod:`cana.canalization.fast_redundancy` instead of found by the Quine-McCluskey algorithm
(:func:`~cana.canalization.cboolean_canalization.find_implicants_qm`), and their coverage of
the LUT, built with integer masks instead of expanded strings
(:func:`~cana.canalization.cboolean_canalization.return_pi_coverage`).

The grid is the dense bit-slice Quine-McCluskey of DenseQMC :cite:`Udovenko:2023` (C++
code: https://github.com/hellman/Quine-McCluskey), which traces the idea back to
:cite:`Scheinman:1962`. The integer-mask coverage is not part of DenseQMC and was written
for CANA.

Both give the same results as the functions they replace. The coverage is also built in the
same order: its keys, and the elements of each of its sets, are inserted in the same
sequence, so iterating over it gives the same order as before. The sets of prime implicants
have the same elements as Quine-McCluskey's, but are filled in a different order, so
iterating over one of them directly can give another order (as Quine-McCluskey's own order
already varies with ``PYTHONHASHSEED``); everything in CANA that depends on order sorts them.
"""
from functools import lru_cache

import numpy as np

from cana.canalization.fast_redundancy import _as_rules, _primes

# Unicode code points of the schema symbols for grid digits 0, 1 and 2.
_SYMBOLS = np.array([ord("0"), ord("1"), ord("2")], dtype=np.uint32)
_SCHEMA_CHARS = frozenset("012")

# Smallest k for which bit_lut_to_one_symbol uses the grid. Below it, Quine-McCluskey is
# faster: the grid costs about 45 us whatever k is, QM 4 us at k = 1 and 46 us at k = 4
# (random rules; see the vetting benchmark of 2026-12-10).
GRID_MIN_K = 5


def _schemata(cells, k):
    """Grid cells as schema strings of ``0``, ``1`` and ``2`` (``2`` = don't-care), input 0 first."""
    if len(cells) == 0:
        return []
    digits = cells[:, None] // 3 ** np.arange(k - 1, -1, -1, dtype=np.int64) % 3
    return _SYMBOLS[digits].view("U%d" % k).ravel().tolist()


def prime_implicants(outputs, allow_large_k=False):
    """Prime implicants of each output value of a rule.

    Args:
        outputs (array_like) : The ``2**k`` outputs, 0 or 1, entry ``i`` being the output for
            the input state whose binary expansion (input 0 most significant) is ``i``.
        allow_large_k (bool) : Run even when ``k > AUTO_MAX_K``; otherwise raise ``ValueError``,
            since the ``3**k`` grid needs gigabytes of memory there.

    Returns:
        (dict) : For each output value present, in increasing order (0, 1), the set of
            its prime implicants, as schema strings of ``0``, ``1`` and ``2`` (``2`` = don't-care). The same as
            :func:`~cana.canalization.cboolean_canalization.find_implicants_qm` for each value.
    """
    rules, k = _as_rules(outputs, allow_large_k)
    if len(rules) != 1:
        raise ValueError("outputs must be a single rule.")
    cells = np.flatnonzero(_primes(rules, k)[:, 0])
    digits = cells[:, None] // 3 ** np.arange(k - 1, -1, -1, dtype=np.int64) % 3
    # A prime is an implicant of one output only: read it at the lowest state it covers (2 -> 0).
    lowest = (digits == 1) @ (1 << np.arange(k - 1, -1, -1, dtype=np.int64))
    values = rules[0][lowest].tolist()
    schemata = _schemata(cells, k)
    result = {int(value): set() for value in sorted(set(rules[0].tolist()))}
    for schema, value in zip(schemata, values):
        result[value].add(schema)
    return result


# Small cache: at k = 20 one entry is about 80 MB of strings.
@lru_cache(maxsize=4)
def _binstates(k):
    return tuple(format(i, "0%db" % k) for i in range(2**k))


def pi_coverage(prime_implicants, k):
    """For each input state, the set of prime implicants covering it.

    The same dict as updating an empty dict with
    :func:`~cana.canalization.cboolean_canalization.return_pi_coverage` of each set of
    ``prime_implicants`` in turn, built in the same order: prime implicants sorted, and the
    input states of each in increasing order. Only input states covered by some prime
    implicant are keys. As with ``dict.update``, if schemata of two outputs cover the same
    input state (an inconsistent cover), the later output's set replaces the earlier one.

    Args:
        prime_implicants (dict) : Sets of prime implicants, as returned by
            :func:`prime_implicants`.
        k (int) : The number of inputs, at least 1.

    Returns:
        (dict) : Input state (string of ``0`` and ``1``) to set of prime implicants.

    Raises:
        ValueError : If a schema is not a string of length ``k`` over ``0``, ``1``, ``2``.
    """
    binstates = _binstates(k)
    coverage = dict()
    for piset in prime_implicants.values():
        part = dict()  # one output's coverage, merged like dict.update
        for pi in sorted(piset):
            if not isinstance(pi, str) or len(pi) != k or not _SCHEMA_CHARS.issuperset(pi):
                raise ValueError("Schema %r is not a string of length k=%d over 0, 1, 2." % (pi, k))
            value = int(pi.replace("2", "0"), 2)
            wildcards = int(pi.replace("1", "0").replace("2", "1"), 2)
            subset = 0
            while True:  # every subset of the wildcard bits, in increasing order
                binstate = binstates[value | subset]
                pis = part.get(binstate)
                if pis is None:
                    pis = part[binstate] = set()
                pis.add(pi)
                subset = (subset - wildcards) & wildcards
                if subset == 0:
                    break
        coverage.update(part)
    return coverage
