# -*- coding: utf-8 -*-
"""
Fast Prime Implicants
=====================

Prime implicants of a Boolean rule, read off the grid of
:mod:`cana.canalization.fast_redundancy` instead of found by the Quine-McCluskey algorithm
(:func:`~cana.canalization.cboolean_canalization.find_implicants_qm`), and their coverage of
the LUT, built with integer masks instead of expanded strings
(:func:`~cana.canalization.cboolean_canalization.return_pi_coverage`).

Both give the same results as the functions they replace. The coverage is also built in the
same order: its keys, and the elements of each of its sets, are inserted in the same
sequence, so iterating over it gives the same order as before.
"""
from functools import lru_cache

import numpy as np

from cana.canalization.fast_redundancy import _as_rules, _prime_words

# Unicode code points of the schema symbols for grid digits 0, 1 and 2.
_SYMBOLS = np.array([ord("0"), ord("1"), ord("2")], dtype=np.uint32)


def _schemata(cells, k):
    """Grid cells as schema strings of ``0``, ``1`` and ``2`` (``2`` = don't-care), input 0 first."""
    if len(cells) == 0:
        return []
    digits = cells[:, None] // 3 ** np.arange(k - 1, -1, -1, dtype=np.int64) % 3
    return _SYMBOLS[digits].view("U%d" % k).ravel().tolist()


def prime_implicants(outputs):
    """Prime implicants of each output value of a rule.

    Args:
        outputs (array_like) : The ``2**k`` outputs, 0 or 1, entry ``i`` being the output for
            the input state whose binary expansion (input 0 most significant) is ``i``.

    Returns:
        (dict) : For each output value present, in increasing order (0, 1), the set of
            its prime implicants, as schema strings of ``0``, ``1`` and ``2`` (``2`` = don't-care). The same as
            :func:`~cana.canalization.cboolean_canalization.find_implicants_qm` for each value.
    """
    rules, k = _as_rules(outputs)
    if len(rules) != 1:
        raise ValueError("outputs must be a single rule.")
    prime = _prime_words(rules, k)[:, :, 0] & 1  # bit 0: the only rule
    return {
        int(value): set(_schemata(np.flatnonzero(prime[value]), k))
        for value in sorted(set(rules[0].tolist()))
    }


@lru_cache(maxsize=None)
def _binstates(k):
    return tuple(format(i, "0%db" % k) for i in range(2**k))


def pi_coverage(prime_implicants, k):
    """For each input state, the set of prime implicants covering it.

    The same dict as updating an empty dict with
    :func:`~cana.canalization.cboolean_canalization.return_pi_coverage` of each set of
    ``prime_implicants`` in turn, built in the same order: prime implicants sorted, and the
    input states of each in increasing order. Only input states covered by some prime
    implicant are keys.

    Args:
        prime_implicants (dict) : Sets of prime implicants, as returned by
            :func:`prime_implicants`.
        k (int) : The number of inputs, at least 1.

    Returns:
        (dict) : Input state (string of ``0`` and ``1``) to set of prime implicants.
    """
    binstates = _binstates(k)
    coverage = dict()
    for piset in prime_implicants.values():
        for pi in sorted(piset):
            value = int(pi.replace("2", "0"), 2)
            wildcards = int(pi.replace("1", "0").replace("2", "1"), 2)
            subset = 0
            while True:  # every subset of the wildcard bits, in increasing order
                binstate = binstates[value | subset]
                pis = coverage.get(binstate)
                if pis is None:
                    pis = coverage[binstate] = set()
                pis.add(pi)
                subset = (subset - wildcards) & wildcards
                if subset == 0:
                    break
    return coverage
