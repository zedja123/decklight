"""Learned side decking: swap plans, their estimated value, and best-of-3 matches played with them.

A context is (deck, opponent, going first). A plan is a list of (card in, card out) swaps. Its value is the difference
in duel wins between the sided and the unsided deck on the same deal, fitted as a ridge regression on the cards that
came in and out. Card effects are shared between contexts at several levels (every deck, one deck, one matchup), so a
staple in many side decks is learned faster than from one matchup alone. "No swap" is the default answer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Context = tuple[str, str, bool]  # (deck, opponent, going first)
Swap = tuple[int, int]  # (code in, code out)
EXTRA_TYPES = 0x40 | 0x2000 | 0x800000 | 0x4000000  # Fusion, Synchro, Xyz, Link: they live in the Extra Deck


def apply_swaps(main: Sequence[int], swaps: Iterable[Swap]) -> list[int]:
    """The main deck with every swap done slot for slot, so an unswapped card keeps its place in the shuffle."""
    out = list(main)
    for code_in, code_out in swaps:
        out[out.index(code_out)] = code_in
    return out


def features(ctx: Context, swaps: Sequence[Swap]) -> dict[tuple, float]:
    """Feature -> weight. A smaller weight at a narrower level means a stronger pull towards the shared effect."""
    deck, opp, first = ctx
    k = len(swaps)
    f = {("k",): k / 2, ("k", deck, first): 0.6 * k / 2, ("k", deck, opp, first): 0.4 * k / 2}
    for side, codes in (("in", Counter(i for i, _ in swaps)), ("out", Counter(o for _, o in swaps))):
        for code, n in codes.items():
            f[side, code] = 1.0 * n
            f[side, code, first] = 0.7 * n
            f[side, code, opp, first] = 0.6 * n
            f[side, code, deck, first] = 0.5 * n
            f[side, code, deck, opp, first] = 0.5 * n
    return f


@dataclass
class Fit:
    """Mean and covariance of the feature weights."""

    index: dict[tuple, int]
    mean: np.ndarray
    cov: np.ndarray
    lam: float
    helps: bool  # better than predicting no effect, on held-out deals

    def value(self, ctx: Context, swaps: Sequence[Swap]) -> tuple[float, float]:
        """(estimated gain in win probability, its standard error)."""
        if not swaps:
            return 0.0, 0.0
        items = [(self.index[k], v) for k, v in features(ctx, swaps).items() if k in self.index]
        i = np.array([a for a, _ in items])
        v = np.array([b for _, b in items])
        return float(self.mean[i] @ v), float(np.sqrt(max(v @ self.cov[np.ix_(i, i)] @ v, 0.0)))


def paired(rows: Iterable[dict]) -> list[tuple[int, Context, list[Swap], float]]:
    """(deal, context, swaps, win minus the unsided deck's win) for every sided duel. Arm 0 is the unsided deck."""
    groups: dict[tuple, dict[int, dict]] = {}
    for r in rows:
        groups.setdefault((r["seed"], r["deck"], r["opp"], r["first"], r["osided"]), {})[r["arm"]] = r
    out = []
    for n, ((_, deck, opp, first, _), g) in enumerate(sorted(groups.items())):
        if 0 in g:
            out += [(n, (deck, opp, first), [tuple(s) for s in r["swaps"]], r["win"] - g[0]["win"])
                    for arm, r in sorted(g.items()) if arm and r["swaps"]]
    return out


def fit(data: Sequence[tuple[int, Context, list[Swap], float]], lams=(1000.0, 300.0, 100.0, 30.0), folds: int = 5) -> Fit:
    """Ridge regression; the penalty comes from cross-validation over deals, the errors are clustered by deal."""
    index: dict[tuple, int] = {}
    xs = []
    for _, ctx, swaps, _ in data:
        f = features(ctx, swaps)
        xs.append((np.array([index.setdefault(k, len(index)) for k in f]), np.array(list(f.values()))))
    p = len(index)
    y = np.array([d[3] for d in data])
    deal = np.array([d[0] for d in data])
    fold = np.random.default_rng(0).integers(0, folds, deal.max() + 1)[deal]
    hs, bs = np.zeros((folds, p, p)), np.zeros((folds, p))
    for (i, v), target, k in zip(xs, y, fold):
        hs[k][np.ix_(i, i)] += np.outer(v, v)
        bs[k][i] += v * target
    h, b = hs.sum(0), bs.sum(0)
    base = float(np.mean(y**2))
    scores = {}
    for lam in lams:
        err = 0.0
        for k in range(folds):
            w = np.linalg.solve(h - hs[k] + lam * np.eye(p), b - bs[k])
            err += sum((target - w[i] @ v) ** 2 for (i, v), target, kk in zip(xs, y, fold) if kk == k)
        scores[lam] = err / len(y)
    lam = min(scores, key=scores.get)
    inv = np.linalg.inv(h + lam * np.eye(p))
    mean = inv @ b
    # The sided duels of one deal share the unsided duel, so their errors are summed per deal before squaring.
    g = np.zeros((deal.max() + 1, p), np.float32)
    for (i, v), target, d in zip(xs, y, deal):
        g[d, i] += v * (target - mean[i] @ v)
    meat = (g.T @ g).astype(np.float64) + lam * np.var(y) * np.eye(p)
    return Fit(index, mean, inv @ meat @ inv, lam, scores[lam] < base)


def candidates(side: Counter, main: Counter, swaps: Sequence[Swap]) -> list[Swap]:
    """Every swap that can be added: copies left, and no card both comes in and goes out."""
    ins, outs = Counter(i for i, _ in swaps), Counter(o for _, o in swaps)
    return [(i, o) for i in side if ins[i] < side[i] and i not in outs
            for o in main if outs[o] < main[o] and o not in ins and o != i]


def best_plan(model: Fit, ctx: Context, side: Counter, main: Counter, z: float = 1.0, cap: int = 6) -> tuple[list[Swap], float, float]:
    """(swaps, gain, standard error): grown one swap at a time by gain - z * error; empty if none beats not siding."""
    best: tuple[float, list[Swap], float, float] = (0.0, [], 0.0, 0.0)
    cur: list[Swap] = []
    for _ in range(cap):
        scored = [(m - z * se, s, m, se) for s in candidates(side, main, cur) for m, se in [model.value(ctx, [*cur, s])]]
        if not scored:
            break
        top = max(scored)
        cur = [*cur, top[1]]
        if top[0] > best[0]:
            best = (top[0], cur, top[2], top[3])
    return best[1], best[2], best[3]


def draw_plans(model: Fit, contexts: Sequence[Context], cards: dict[str, tuple[Counter, Counter]], n: int,
               rng: np.random.Generator, cap: int = 5) -> dict[Context, list[list[Swap]]]:
    """Thompson sampling: plans that are best under random draws of the weights, so duels go to plausible plans."""
    root = np.linalg.cholesky(model.cov + 1e-9 * np.eye(len(model.mean)))
    out: dict[Context, list[list[Swap]]] = {c: [] for c in contexts}
    for _ in range(n):
        w = model.mean + root @ rng.standard_normal(len(model.mean))
        for ctx in contexts:
            side, main = cards[ctx[0]]

            def gain(kind: str, code: int, ctx=ctx, w=w) -> float:
                probe = features(ctx, [(code, -1)] if kind == "in" else [(-1, code)])
                return sum(w[model.index[k]] * v for k, v in probe.items() if k[0] == kind and code in k and k in model.index)

            per_swap = sum(w[model.index[k]] * v for k, v in features(ctx, [(-1, -2)]).items() if k[0] == "k" and k in model.index)
            ins = sorted(((gain("in", c), c) for c, m in side.items() for _ in range(m)), reverse=True)
            outs = sorted(((gain("out", c), c) for c, m in main.items() for _ in range(m)), reverse=True)
            plan: list[Swap] = []
            for (a, i), (b, o) in zip(ins, outs):
                if len(plan) == cap or (plan and a + b + per_swap <= 0):
                    break
                if i in {x for _, x in plan} | {o} or o in {x for x, _ in plan}:
                    continue
                plan.append((i, o))
            out[ctx].append(plan)
    return out


# ---- best-of-3 matches ----

NEVER, SIDE, SIDE_AND_START = 0, 1, 2
"""Strategies: resend the same deck and go first when asked; side by the plans; also choose the better seat."""


@dataclass(frozen=True)
class Plans:
    swaps: dict[Context, list[Swap]]
    second: frozenset  # (deck, opponent) that win more often going second

    def starts(self, strategy: int, deck: str, opp: str) -> bool:
        """Does the loser of the last duel choose to go first?"""
        return not (strategy == SIDE_AND_START and (deck, opp) in self.second)

    def side(self, strategy: int, deck: str, opp: str, lost: bool) -> tuple[Swap, ...]:
        """The swaps before duel 2 or 3. Decks are changed before the loser chooses who starts, so the winner sides for
        the seat it expects: the loser's own best seat, or going second if it does not think about seats."""
        if strategy == NEVER:
            return ()
        first = self.starts(strategy, deck, opp) if lost else not self.starts(strategy, opp, deck)
        return tuple(self.swaps.get((deck, opp, first), ()))


def score(results: Sequence[int | None]) -> float | None:
    """Player 0's match result (1, 0.5, 0), or None while the match goes on. `results`: winner of each duel, None = draw."""
    a, b = results.count(0), results.count(1)
    if max(a, b) == 2 or len(results) == 3:
        return 1.0 if a > b else 0.0 if b > a else 0.5
    return None
