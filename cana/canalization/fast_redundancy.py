# -*- coding: utf-8 -*-
"""
Fast Input Redundancy
=====================

Computes the input redundancy :math:`k_r` of Boolean rules without listing their prime
implicants one by one. Every wildcard schema over ``k`` inputs (each input ``0``, ``1`` or
``#``) is one cell of a grid with ``3**k`` cells, and three sweeps over the ``k`` axes of
that grid give, for every LUT entry, the number of prime implicants covering it and their
total number of ``#`` symbols (or, for ``min`` and ``max``, their smallest or largest
number of ``#``):

1. Implicants. A schema with ``#`` at input ``p`` lies inside the 1-set (or the 0-set)
   exactly when both of its halves (``0`` at ``p`` and ``1`` at ``p``) do.
2. Primes. An implicant is prime when no schema with one more ``#`` is an implicant of the
   same output.
3. Coverage. Every prime carries the pair (1, its number of ``#``) down each ``#`` axis into
   both halves, so each LUT entry ends up with the sum over the primes covering it.

:math:`k_r` is then the mean over the ``2**k`` entries of (total ``#``) / (number of primes).
Sweeps 1 and 2 handle 64 rules per bitwise operation, so batches of rules are much faster
per rule than single ones.

Sweeps 1 and 2, the dense ``3**k`` table of all schemata filled one input at a time with
bit-sliced words, are the method of DenseQMC :cite:`Udovenko:2023` (C++ code:
https://github.com/hellman/Quine-McCluskey), which traces the idea back to
:cite:`Scheinman:1962`. Sweep 3, the per-entry coverage counts that give :math:`k_r`
without listing the primes, is not part of DenseQMC and was written for CANA.

For the mean, two roundings are available. The default reproduces the value of the prime-implicant
computation in :meth:`~cana.boolean_node.BooleanNode.input_redundancy` bit for bit: each
entry mean is rounded to a float, then the means are summed with :func:`math.fsum`. With
``exact=True`` the sum is done in integers instead and rounded once, giving the float
nearest to the exact rational :math:`k_r`. The two differ, in the last digit, for a few
percent of random rules.
"""
import math
from functools import lru_cache
from statistics import mean

import numpy as np

# Largest k for which BooleanNode.input_redundancy uses the grid on its own. The grid has
# 3**k cells: at k = 15 one rule takes about 1 s and 140 MB, and each further input triples
# both. Beyond this, the prime-implicant code is used: slower, but its memory depends on the
# rule rather than on k alone.
AUTO_MAX_K = 15

# Memory a batch may use per chunk of rules, in bytes.
BATCH_MEMORY = 256 * 2**20

# Largest k the grid functions accept, called directly or through BooleanNode. Even one rule
# needs the whole grid: measured on 2026-12-10, prime implicants alone take about 4.3 bytes
# per cell, 70 MB at k = 15, 205 MB at k = 16, 1.8 GB at k = 18 and (estimated) 15 GB at
# k = 20, and the redundancy counts about twice that. 16 stays well inside a laptop's memory;
# raise it only on a machine that has room.
MAX_GRID_K = 16

#
# Grid bookkeeping
#
@lru_cache(maxsize=None)
def _grid_tables(k):
    """Grid index of each LUT entry, and the number of ``#`` in each grid cell.

    The grid is flat, in base 3 with input 0 as the most significant digit and digit 2
    standing for ``#``. LUT entry ``i`` is the input state whose binary expansion (input 0
    most significant) equals ``i``, so its cell has the same digits read in base 3.
    """
    entry_index = np.zeros(1, dtype=np.int64)
    n_wildcards = np.zeros(1, dtype=np.uint8)
    for p in range(k):  # append input p as the new least significant digit
        entry_index = (3 * entry_index[:, None] + np.arange(2)).ravel()
        n_wildcards = (n_wildcards[:, None] + np.array([0, 0, 1], dtype=np.uint8)).ravel()
    entry_index.flags.writeable = False
    n_wildcards.flags.writeable = False
    return entry_index, n_wildcards


def _counter_dtype(k):
    """Smallest unsigned integer that holds every coverage counter for ``k`` inputs.

    The primes containing a given cell never have one's ``#`` positions inside another's
    (the smaller one would then lie inside the larger and not be prime), so there are at
    most ``comb(k, k // 2)`` of them (Sperner's theorem), with at most ``k`` ``#`` each.
    """
    return np.uint16 if k * math.comb(k, k // 2) < 2**16 else np.uint32


def _axis_view(grid, k, p):
    """View of a ``(..., 3**k, m)`` grid with axis ``p`` second: ``(-1, 3, 3**(k-1-p), m)``."""
    return grid.reshape((-1, 3, 3 ** (k - 1 - p), grid.shape[-1]))


#
# The three sweeps
#
def _prime_words(rules, k):
    """Sweeps 1 and 2: which grid cells are prime implicants of each output, bit-packed.

    This is the dense bit-slice Quine-McCluskey of DenseQMC :cite:`Udovenko:2023`.

    Args:
        rules (np.ndarray) : ``(n, 2**k)`` uint8 array of 0/1 outputs.
        k (int) : The number of inputs.

    Returns:
        (np.ndarray) : ``(2, 3**k, words)`` array. Bit ``r % bits`` of word ``r // bits`` of
            ``[v, c]`` is set when cell ``c`` is a prime implicant of output ``v`` of rule ``r``,
            ``bits`` being the size of the words (8 for up to 8 rules, ..., 64).
    """
    n = rules.shape[0]
    bits = next(b for b in (8, 16, 32, 64) if n <= b or b == 64)  # word size
    words = -(-n // bits)
    word = np.dtype("<u%d" % (bits // 8))
    entry_index, n_wildcards = _grid_tables(k)

    # Rule r is bit (r % bits) of word (r // bits); padding rules are the constant 0.
    ones = np.zeros((bits * words, 2**k), dtype=bool)
    ones[:n] = rules
    ones = np.packbits(ones, axis=0, bitorder="little")
    ones = np.ascontiguousarray(ones.T).view(word)  # (2**k, words)

    # 1. Implicants of the 0-set (index 0) and of the 1-set (index 1), filled axis by axis.
    # (DenseQMC's MergeAll, Udovenko 2023.)
    implicant = np.zeros((2, 3**k, words), dtype=word)
    implicant[0, entry_index] = ~ones
    implicant[1, entry_index] = ones
    for p in range(k):
        v = _axis_view(implicant, k, p)
        np.bitwise_and(v[:, 0], v[:, 1], out=v[:, 2])

    # 2. Primes: implicants whose parents with one more # are not implicants.
    # (Same result as DenseQMC's ReduceAll, Udovenko 2023, computed from the final pass-1 grid.)
    extendable = np.zeros_like(implicant)
    for p in range(k):
        v, e = _axis_view(implicant, k, p), _axis_view(extendable, k, p)
        e[:, 0] |= v[:, 2]
        e[:, 1] |= v[:, 2]
    np.invert(extendable, out=extendable)
    implicant &= extendable
    return implicant


def _primes(rules, k):
    """Which grid cells are prime implicants (of either output).

    Returns:
        (np.ndarray) : ``(3**k, n)`` uint8 array, 1 where the cell is a prime implicant.
    """
    prime = _prime_words(rules, k)
    prime = prime[0] | prime[1]
    return np.unpackbits(prime.view(np.uint8), axis=1, count=rules.shape[0], bitorder="little")


def _counts_one_chunk(rules, k):
    """Per-entry prime counts and ``#`` totals for a batch of rules.

    Returns:
        (tuple) : Two ``(n, 2**k)`` integer arrays, the number of primes covering each entry
            and their total number of ``#``.
    """
    entry_index, n_wildcards = _grid_tables(k)
    is_prime = _primes(rules, k)

    # 3. Coverage: push (1, number of #) of each prime down every # axis.
    # (Not in DenseQMC; written for CANA.)
    coverage = np.empty((2, 3**k, rules.shape[0]), dtype=_counter_dtype(k))
    coverage[0] = is_prime
    np.multiply(is_prime, n_wildcards[:, None], out=coverage[1])
    del is_prime
    for p in range(k):
        v = _axis_view(coverage, k, p)
        v[:, 0] += v[:, 2]
        v[:, 1] += v[:, 2]
    return coverage[0, entry_index].T, coverage[1, entry_index].T


def _extremes_one_chunk(rules, k, largest):
    """Per-entry smallest (or largest) number of ``#`` among the primes covering it.

    Returns:
        (np.ndarray) : ``(n, 2**k)`` uint8 array.
    """
    entry_index, n_wildcards = _grid_tables(k)
    is_prime = _primes(rules, k).astype(bool)

    # 3. Coverage: push the number of # of each prime down every # axis, keeping the
    # smallest (largest). Non-prime cells start above (below) any number of #.
    # (Not in DenseQMC; written for CANA.)
    empty = np.uint8(0 if largest else 255)
    value = np.where(is_prime, n_wildcards[:, None], empty)
    del is_prime
    keep = np.maximum if largest else np.minimum
    for p in range(k):
        v = _axis_view(value, k, p)
        keep(v[:, 0], v[:, 2], out=v[:, 0])
        keep(v[:, 1], v[:, 2], out=v[:, 1])
    return value[entry_index].T


def _chunk_size(k):
    # Coverage counters, prime flags, and the transposed results.
    per_rule = 3**k * (2 * np.dtype(_counter_dtype(k)).itemsize + 2) + 2**k * 16
    chunk = BATCH_MEMORY // per_rule
    return chunk // 64 * 64 if chunk >= 64 else max(1, chunk)


#
# From counts to k_r
#
def _finish_rounded(count, total, k):
    """Sum of the per-entry means, each rounded to a float, summed with :func:`math.fsum`.

    ``statistics.mean`` of the ``#`` counts of an entry's primes is their exact mean rounded
    to the nearest float, and so is ``total / count`` in float64 (both are exact integers),
    so this reproduces the prime-implicant computation bit for bit, in any order.
    """
    means = total.astype(np.float64) / count.astype(np.float64)
    return [math.fsum(row) / 2**k for row in means.tolist()]


def _exact_fraction(count, total, k):
    """:math:`k_r` of one rule as an exact fraction ``(numerator, denominator)`` of ints.

    The entry means are put over the lowest common multiple ``L`` of the prime counts, so
    :math:`k_r = \\sum_e total_e (L / count_e) / (L \\cdot 2^k)`. Python integers have no
    size limit and their division rounds correctly, so ``numerator / denominator`` is the
    float nearest to the exact value.
    """
    count = np.asarray(count, dtype=np.int64)
    sums = np.bincount(count, weights=total)  # float64, exact: every sum is below 2**53
    counts = np.flatnonzero(np.bincount(count)).tolist()
    lcm = math.lcm(*counts)
    numerator = sum(int(sums[c]) * (lcm // c) for c in counts)
    return numerator, lcm << k


#
# Public functions
#
def _as_rules(outputs):
    rules = np.asarray(outputs)
    if rules.ndim == 1:
        rules = rules[None, :]
    if rules.ndim != 2:
        raise ValueError("outputs must be a 2-D array with one rule per row.")
    size = rules.shape[1]
    if size < 2 or size & (size - 1):
        raise ValueError("Each rule must have 2**k outputs with k >= 1, not %d." % size)
    k = size.bit_length() - 1
    if k > MAX_GRID_K:
        raise ValueError(
            "k=%d is above MAX_GRID_K=%d: the 3**k grid would need about %.1f GB per rule. "
            "Use BooleanNode (Quine-McCluskey above k=%d) or raise "
            "cana.canalization.fast_redundancy.MAX_GRID_K." % (k, MAX_GRID_K, 4.3 * 3**k / 1e9, AUTO_MAX_K)
        )
    if rules.dtype.kind in "US":
        rules = rules.astype(np.int64)
    if ((rules != 0) & (rules != 1)).any():
        raise ValueError("Outputs must all be 0 or 1.")
    return rules.astype(np.uint8), size.bit_length() - 1


def _in_chunks(function, rules, k):
    chunk = _chunk_size(k)
    if len(rules) <= chunk:
        return function(rules, k)
    parts = [function(rules[i : i + chunk], k) for i in range(0, len(rules), chunk)]
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))
    return np.concatenate(parts)


def _counts(rules, k):
    """Per-entry prime counts and ``#`` totals, for the mean."""
    return _in_chunks(_counts_one_chunk, rules, k)


def _extremes(rules, k, largest):
    """Per-entry smallest (or largest) number of ``#`` among the covering primes."""
    return _in_chunks(lambda r, k: _extremes_one_chunk(r, k, largest), rules, k)


def input_redundancy_counts(outputs):
    """Number of prime implicants covering each LUT entry, and their total number of ``#``.

    Args:
        outputs (array_like) : ``(n, 2**k)`` array of 0/1 outputs, one rule per row, entry
            ``i`` being the output for the input state whose binary expansion (input 0 most
            significant) is ``i``. A single rule may be given as a 1-D array.

    Returns:
        (tuple) : Two ``(n, 2**k)`` integer arrays, the prime counts and the ``#`` totals.
    """
    rules, k = _as_rules(outputs)
    return _counts(rules, k)


def input_redundancy_batch(outputs, operator=mean, norm=True, exact=False):
    """Input redundancy :math:`k_r` of many rules with the same number of inputs.

    Gives the same values as :meth:`~cana.boolean_node.BooleanNode.input_redundancy`.

    Args:
        outputs (array_like) : ``(n, 2**k)`` array of 0/1 outputs, one rule per row, entry
            ``i`` being the output for the input state whose binary expansion (input 0 most
            significant) is ``i``. A single rule may be given as a 1-D array.
        operator (function) : How the ``#`` counts of the primes covering an entry are
            combined: ``statistics.mean`` (default), ``min`` or ``max``.
        norm (bool) : Divide by ``k``, as in :meth:`~cana.boolean_node.BooleanNode.input_redundancy`.
        exact (bool) : With the mean, return the float nearest to the exact rational
            :math:`k_r`, instead of the value of the prime-implicant computation, which can
            differ in the last digit. With ``min`` and ``max`` the value is always exact.

    Returns:
        (np.ndarray) : The :math:`k_r` values, as float64.
    """
    rules, k = _as_rules(outputs)
    if operator is min or operator is max:
        # Whole numbers per entry: the sum and the division by 2**k are exact.
        values = _extremes(rules, k, largest=operator is max)
        k_r = values.sum(axis=1, dtype=np.int64) / 2**k
        return k_r / k if norm else k_r
    if operator is not mean:
        raise ValueError("operator must be statistics.mean, min or max.")
    count, total = _counts(rules, k)
    if exact:
        fractions = [_exact_fraction(c, t, k) for c, t in zip(count, total)]
        return np.array([num / (den * k if norm else den) for num, den in fractions])
    k_r = np.array(_finish_rounded(count, total, k))
    return k_r / k if norm else k_r
