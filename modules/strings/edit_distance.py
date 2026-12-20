"""Edit distance (Levenshtein) with alignment traceback.

``dp[i][j]`` = minimum edits (insert / delete / substitute, cost 1
each) turning ``a[:i]`` into ``b[:j]``.  The recurrence considers the
last operation: delete a[i-1], insert b[j-1], or match/substitute
a[i-1] -> b[j-1].  Optimal substructure holds because the prefix before
the last operation must itself be transformed optimally -- otherwise
replacing it with a cheaper transformation would cheapen the whole.

Complexity: O(n*m) time.  Distance alone needs O(min(n, m)) space (two
rows); recovering an alignment needs the full table (or Hirschberg's
divide-and-conquer for O(min(n,m)) space at 2x time -- noted, not
implemented).  No algorithm beats O(n*m) in general under the Strong
Exponential Time Hypothesis (Backurs-Indyk 2015), so the DP is
essentially optimal for arbitrary strings.
"""

from __future__ import annotations

# An alignment step: (operation, char_from_a or None, char_from_b or None)
# operation in {"match", "substitute", "delete", "insert"}.
AlignmentStep = tuple[str, str | None, str | None]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between ``a`` and ``b``.  O(n*m) / O(m).

    >>> edit_distance("kitten", "sitting")
    3
    >>> edit_distance("", "abc"), edit_distance("abc", "abc")
    (3, 0)
    """
    if len(a) < len(b):
        a, b = b, a  # keep the row short: O(min(n, m)) space
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            current[j] = min(
                previous[j] + 1,  # delete ca
                current[j - 1] + 1,  # insert cb
                previous[j - 1] + (ca != cb),  # match / substitute
            )
        previous = current
    return previous[len(b)]


def edit_alignment(a: str, b: str) -> tuple[int, list[AlignmentStep]]:
    """Distance plus one optimal alignment (list of steps).

    Applying the steps to ``a`` yields ``b``; the number of non-match
    steps equals the distance.  Ties are broken preferring
    match/substitute, then delete, then insert.

    >>> dist, steps = edit_alignment("abc", "adc")
    >>> dist, [op for op, _, _ in steps]
    (1, ['match', 'substitute', 'match'])
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
            )
    steps: list[AlignmentStep] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            op = "match" if a[i - 1] == b[j - 1] else "substitute"
            steps.append((op, a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            steps.append(("delete", a[i - 1], None))
            i -= 1
        else:
            steps.append(("insert", None, b[j - 1]))
            j -= 1
    steps.reverse()
    return dp[n][m], steps


def apply_alignment(a: str, steps: list[AlignmentStep]) -> str:
    """Replay alignment steps on ``a`` (validates consumption of ``a``)."""
    out: list[str] = []
    pos = 0
    for op, ca, cb in steps:
        if op in ("match", "substitute", "delete"):
            if pos >= len(a) or a[pos] != ca:
                raise ValueError(f"alignment does not consume {a!r} at {pos}")
            pos += 1
        if op in ("match", "substitute", "insert"):
            if cb is None:
                raise ValueError(f"{op} step missing target character")
            out.append(cb)
        elif op != "delete":
            raise ValueError(f"unknown operation {op!r}")
    if pos != len(a):
        raise ValueError("alignment leaves input unconsumed")
    return "".join(out)


def alignment_cost(steps: list[AlignmentStep]) -> int:
    """Number of non-match steps."""
    return sum(1 for op, _, _ in steps if op != "match")


def hamming_distance(a: str, b: str) -> int:
    """Positions where equal-length strings differ.

    >>> hamming_distance("karolin", "kathrin")
    3
    """
    if len(a) != len(b):
        raise ValueError("hamming distance needs equal lengths")
    return sum(ca != cb for ca, cb in zip(a, b))


def damerau_levenshtein(a: str, b: str) -> int:
    """Optimal string alignment distance (adjacent transposition = 1).

    This is the restricted Damerau variant: no substring is edited more
    than once, so it can differ from unrestricted Damerau-Levenshtein
    (e.g. "ca" -> "abc" is 3 here, 2 unrestricted).  Documented rather
    than hidden.

    >>> damerau_levenshtein("ab", "ba"), edit_distance("ab", "ba")
    (1, 2)
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return dp[n][m]


def lcs_length(a: str, b: str) -> int:
    """Length of a longest common subsequence.  O(n*m) / O(m).

    Related to edit distance with only insert/delete:
    distance_ins_del = n + m - 2 * lcs_length.
    """
    previous = [0] * (len(b) + 1)
    for ca in a:
        current = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            current[j] = previous[j - 1] + 1 if ca == cb else max(previous[j], current[j - 1])
        previous = current
    return previous[len(b)]
