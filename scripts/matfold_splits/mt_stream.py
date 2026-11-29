"""Emulate CPython's `random.sample` and `random.shuffle` on the seed-0 Mersenne-Twister stream.

For populations below 2**32, every `randbelow(n)` draw consumes one 32-bit output word per attempt
(`getrandbits(k)` for k <= 32 is the top k bits of one word). Any earlier use of `random` therefore
only advances the stream by a whole number of words, and a call made after unknown earlier calls is
fully described by its start offset `w` into that stream. These functions replay a call from offset
`w` and return the offset where it stops, so the next call's start is known as well.
"""

from __future__ import annotations

import math
import random
from collections.abc import Container, Sequence
from typing import TypeVar

T = TypeVar("T")


def seed0_words(n: int) -> list[int]:
    """Return the first `n` 32-bit words of `random.seed(0)`."""
    rng = random.Random(0)
    return [rng.getrandbits(32) for _ in range(n)]


def advance_to(w: int) -> None:
    """Put the global `random` module (the one MatFold uses) at offset `w` of the seed-0 stream."""
    random.seed(0)
    for _ in range(w):
        random.getrandbits(32)


def _randbelow(words: Sequence[int], pos: int, n: int) -> tuple[int, int]:
    k = n.bit_length()
    while True:
        r = words[pos] >> (32 - k)
        pos += 1
        if r < n:
            return r, pos


def sample_at(
    words: Sequence[int],
    pos: int,
    population: Sequence[T],
    k: int,
    must_be_in: Container[T] | None = None,
) -> tuple[list[T] | None, int]:
    """Replay `random.sample(population, k)` from offset `pos`; return (result, end offset).

    With `must_be_in`, stops early and returns (None, pos) as soon as a drawn item is not in it.
    """
    n = len(population)
    setsize = 21
    if k > 5:
        setsize += 4 ** math.ceil(math.log(k * 3, 4))
    result: list[T] = []
    if n <= setsize:
        pool = list(population)
        for i in range(k):
            j, pos = _randbelow(words, pos, n - i)
            x = pool[j]
            if must_be_in is not None and x not in must_be_in:
                return None, pos
            result.append(x)
            pool[j] = pool[n - i - 1]
    else:
        selected: set[int] = set()
        for _ in range(k):
            j, pos = _randbelow(words, pos, n)
            while j in selected:
                j, pos = _randbelow(words, pos, n)
            selected.add(j)
            x = population[j]
            if must_be_in is not None and x not in must_be_in:
                return None, pos
            result.append(x)
    return result, pos


def shuffle_at(words: Sequence[int], pos: int, items: Sequence[T]) -> tuple[list[T], int]:
    """Replay `random.shuffle` on a copy of `items` from offset `pos`; return (result, end)."""
    x = list(items)
    for i in reversed(range(1, len(x))):
        j, pos = _randbelow(words, pos, i + 1)
        x[i], x[j] = x[j], x[i]
    return x, pos
