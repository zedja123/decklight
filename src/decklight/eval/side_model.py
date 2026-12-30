"""A side deck model that also works against decks it never met.

`siding.py` learns one table of swaps per pair of decks. Here the value of a card is a function of its text embedding
and of what is known about the opponent, so it carries over to other decks and to cards without duels of their own:

    gain(swaps) = sum of value(card in) - sum of value(card out) + a term for the number of swaps

Known about the opponent (`Guess`): the cards seen in the earlier duels of the match, and the decklists that explain
them. Seen cards are stacked per card by the most copies seen in one duel, never added up: one copy in duel 1 and one in
duel 2 prove one copy. A card of duel 1 has to be in a list's Main or Extra Deck; one that first shows up later can also
come from its Side Deck. A card counts for a guess by its rarity, so an archetype's own cards decide it and staples do
not. The confidence scales the guess in the model: with a weak guess mostly the seen cards themselves speak.

The model is a Bayesian linear regression on products of card and opponent features. Duel results are very noisy (one
pair of duels has a standard deviation about ten times a good plan's gain), so the shrinkage matters more than the shape
of the function, and the regression gives the error of every estimate: a swap that is not clearly good is not made.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from decklight.eval.siding import EXTRA_TYPES, Swap

Seen = Sequence[Mapping[int, int]]  # per earlier duel: opponent card -> most copies seen at the same time
NEVER, GENERAL, FIRST, STACKED = "never", "general", "duel1", "stacked"
"""Strategies: no siding; the same swaps against everyone; the model with the cards of duel 1; with all duels."""
CARD, OPP = 24, 12  # text components of a card, and of a group of cards
TYPES = (0x1, 0x2, 0x4, 0x10000, 0x100000, 0x80)  # Monster, Spell, Trap, Quick-Play, Counter, Ritual


def stack(seen: Seen) -> tuple[Counter, Counter]:
    """(copies seen in duel 1, further copies that only a later duel showed)."""
    first = Counter({c: n for c, n in seen[0].items() if n > 0}) if seen else Counter()
    top = Counter(first)
    for duel in seen[1:]:
        top |= Counter(duel)
    return first, top - first


@dataclass(frozen=True)
class Known:
    """What a player knows of the opponent, as vectors of OPP text components. Each is already scaled by how much is
    known, so all are zero before the first duel."""

    seen: np.ndarray
    guess: np.ndarray  # the probable Main and Extra Deck
    side: np.ndarray  # its probable Side Deck
    confidence: float

    def vector(self) -> np.ndarray:
        return np.concatenate([self.seen, self.guess, self.side])


class CardSpace:
    """Card -> text components (principal axes over the cards of the known lists) and type flags."""

    def __init__(self, codes: np.ndarray, emb: np.ndarray, types: Mapping[int, int], basis: Iterable[int],
                 canon=None) -> None:
        self.row = {int(c): i for i, c in enumerate(np.asarray(codes).tolist())}
        self.canon = canon or (lambda c: c if c in self.row else None)
        x = np.asarray(emb, np.float64)
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
        rows = sorted({self.row[c] for c in map(self.canon, basis) if c is not None})
        b = x[rows]
        centre = b.mean(0)
        _, s, vt = np.linalg.svd(b - centre, full_matrices=False)
        n = min(CARD, len(s))
        # a fixed sign, so that a saved model fits the axes of a later process
        axes = vt[:n] * np.sign(vt[:n][np.arange(n), np.abs(vt[:n]).argmax(1)])[:, None]
        z = (x - centre) @ axes.T
        z /= np.sqrt((z[rows] ** 2).sum(1).mean())  # an average card has length 1
        self.z = np.zeros((len(x), CARD))
        self.z[:, :n] = z
        self.types = types

    def text(self, code: int) -> np.ndarray:
        c = self.canon(code)
        return self.z[self.row[c]] if c is not None else np.zeros(CARD)

    def card(self, code: int) -> np.ndarray:
        """Text components and type flags. A card without a text has only the flags."""
        t = self.types.get(code, 0)
        return np.concatenate([self.text(code), [0.5 * bool(t & m) for m in TYPES]])


class Guess:
    """Seen cards -> `Known`, by the decklists of `lists` and, where no list fits, by the learned deck guesser."""

    def __init__(self, lists: Sequence[tuple[Counter, Counter]], space: CardSpace, guesser=None, sharp: float = 6.0) -> None:
        """lists: (Main and Extra Deck, Side Deck) as card counts. guesser: a model.deck_guess.DeckGuesser."""
        self.space, self.guesser, self.sharp = space, guesser, sharp
        self.col = {c: i for i, c in enumerate(sorted({c for a, b in lists for c in (*a, *b)}))}
        self.base, self.side = (np.zeros((len(lists), len(self.col))) for _ in range(2))
        for i, pair in enumerate(lists):
            for m, cards in zip((self.base, self.side), pair):
                for c, n in cards.items():
                    m[i, self.col[c]] = n
        df = ((self.base + self.side) > 0).sum(0)
        rare = np.log((len(lists) + 1) / (df + 1))
        self.rare = np.clip(rare / np.log((len(lists) + 1) / 2), 0.02, 1.0)  # 1: in one list or in none
        text = np.stack([space.text(c)[:OPP] for c in self.col]) if self.col else np.zeros((0, OPP))
        # per list: the sum of its cards' text components by rarity, and the sum of the rarities
        self.sums = [(m @ (text * self.rare[:, None]), m @ self.rare) for m in (self.base, self.side)]
        self.both, self._rarity = self.base + self.side, dict(zip(self.col, self.rare.tolist()))
        self.cache: dict[tuple, Known] = {}

    def rarity(self, code: int) -> float:
        return self._rarity.get(code, 1.0)

    def lists(self, seen: Seen, without: frozenset = frozenset()) -> tuple[np.ndarray, float]:
        """(probability of every list, confidence 0..1): the share of the evidence that the best list explains, less when
        little rare evidence was seen. `without`: indices of lists that may not be used."""
        miss, total = np.zeros(len(self.base)), 0.0
        first, later = stack(seen)
        for c, n in first.items():
            w = self.rarity(c)
            total += w * n
            miss += w * (np.maximum(n - self.base[:, self.col[c]], 0) if c in self.col else n)
        for c, n in later.items():
            w = self.rarity(c)
            total += w * n
            miss += w * (np.maximum(n - np.maximum(self.both[:, self.col[c]] - first[c], 0), 0) if c in self.col else n)
        if without:
            miss[list(without)] = np.inf
        p = np.exp(-self.sharp * (miss - miss.min()))
        fit = 1 - miss.min() / total if total else 0.0
        return p / p.sum(), float(fit * total / (total + 2.0))

    def _mean(self, items: Iterable[tuple[int, float]]) -> np.ndarray:
        out, tot = np.zeros(OPP), 0.0
        for c, n in items:
            w = n * self.rarity(c)
            out += w * self.space.text(c)[:OPP]
            tot += w
        return out / tot if tot else out

    def known(self, seen: Seen, without: frozenset = frozenset()) -> Known:
        key = (without, *(tuple(sorted(d.items())) for d in seen))
        if key in self.cache:
            return self.cache[key]
        first, later = stack(seen)
        cards = first + later
        n = sum(k * self.rarity(c) for c, k in cards.items())
        if not cards:
            out = Known(np.zeros(OPP), np.zeros(OPP), np.zeros(OPP), 0.0)
        else:
            p, conf = self.lists(seen, without)

            main, side = (p @ v / max(p @ w, 1e-9) for v, w in self.sums)
            guess = conf * main
            if self.guesser is not None:
                guess = guess + (1 - conf) * self._learned(cards)
            out = Known(n / (n + 4) * self._mean(cards.items()), guess, conf * side, conf)
        if len(self.cache) > 50_000:
            self.cache.clear()
        self.cache[key] = out
        return out

    def _learned(self, cards: Counter, top: int = 60) -> np.ndarray:
        ids = Counter()
        for c, n in cards.items():
            k = self.space.canon(c)
            if k is not None and k in self.guesser.index:
                ids[k] += n
        p, copies = self.guesser.predict(dict(ids), 55)
        w = np.asarray(p) * np.maximum(copies, 1.0)
        best = np.argpartition(-w, top)[:top]
        codes = self.guesser.codes.cpu().numpy()
        return self._mean([(int(codes[i]), float(w[i])) for i in best])


@dataclass(frozen=True)
class Situation:
    """One decision: whose deck, against what, and which seat is expected. `main` and `side` are Main Deck cards."""

    deck: str
    main: Counter
    side: Counter
    first: bool
    known: np.ndarray  # Known.vector()


class SideModel:
    """Features, fit, and plans. `named`: cards with weights of their own, on top of what their text says."""

    def __init__(self, space: CardSpace, named: Iterable[int] = (), focus: str = "", use_opponent: bool = True) -> None:
        self.space, self.focus, self.use_opponent = space, focus, use_opponent
        self.named = {c: i for i, c in enumerate(sorted(set(named)))}
        self.c = CARD + len(TYPES)
        self.blocks = 2 + (OPP * 5 if use_opponent else 0) + OPP
        self.p = self.c * self.blocks + 4 * len(self.named) + 4
        self.mean = np.zeros(self.p)
        self.cov: np.ndarray | None = None
        self.lam, self.helps, self.skill = 0.0, False, 0.0
        self._cards: dict[int, np.ndarray] = {}

    def _card(self, code: int) -> np.ndarray:
        if code not in self._cards:
            self._cards[code] = self.space.card(code)
        return self._cards[code]

    def context(self, s: Situation) -> np.ndarray:
        """The factor of every block. A smaller one means stronger shrinkage towards the shared value."""
        seat = 1.0 if s.first else -1.0
        n = sum(s.main.values())
        own = sum((k * self.space.text(c)[:OPP] for c, k in s.main.items()), np.zeros(OPP)) / max(n, 1)
        parts = [np.array([1.0, 0.7 * seat]), 1.0 * own]
        if self.use_opponent:
            seen, guess, side = np.split(s.known, 3)
            # averages over a deck are short vectors: brought to about the length of a card's
            parts += [2.0 * seen, 2.0 * guess, 1.0 * side, 1.4 * seat * seen, 1.4 * seat * guess]
        return np.concatenate(parts)

    def rows(self, s: Situation, codes: Sequence[int]) -> np.ndarray:
        """Feature rows of the value of each card in this situation."""
        out = np.zeros((len(codes), self.p), np.float32)
        ctx = self.context(s)
        seat = 1.0 if s.first else -1.0
        at = self.c * self.blocks
        for r, code in enumerate(codes):
            out[r, :at] = np.outer(ctx, self._card(code)).ravel()
            i = self.named.get(code)
            if i is not None:
                out[r, at + 4 * i: at + 4 * i + 2] = 0.7, 0.5 * seat
                if s.deck == self.focus:
                    out[r, at + 4 * i + 2: at + 4 * i + 4] = 0.7, 0.5 * seat
        return out

    def count_row(self, s: Situation, k: int) -> np.ndarray:
        out = np.zeros(self.p, np.float32)
        out[-4:] = k / 2, 0.5 * k / 2 * (1 if s.first else -1), k * k / 12, 0.5 * k / 2 * (s.deck == self.focus)
        return out

    def plan_row(self, s: Situation, swaps: Sequence[Swap], rows: Mapping[int, np.ndarray]) -> np.ndarray:
        return sum((rows[i] - rows[o] for i, o in swaps), self.count_row(s, len(swaps)))

    def fit(self, deals: Sequence[tuple[str, Situation, list[tuple[list[Swap], float]]]],
            lams: Sequence[float] = (3000.0, 1000.0, 300.0, 100.0), folds: int = 5) -> SideModel:
        """deals: (group, situation, [(swaps, win minus the unsided deck's win on the same deal)]).

        The shrinkage is chosen by cross-validation over groups. With the opponent's deck as the group it is the best one
        for opponents that are not in the data."""
        order = {g: i for i, g in enumerate(sorted({d[0] for d in deals}))}
        fold_of = np.random.default_rng(0).permutation(len(order)) % folds
        hs, bs = np.zeros((folds, self.p, self.p)), np.zeros((folds, self.p))
        store: list[list] = [[] for _ in range(folds)]
        pending: list[list] = [[] for _ in range(folds)]

        def flush(k):
            if pending[k]:
                x = np.concatenate([a for a, _ in pending[k]])
                y = np.concatenate([b for _, b in pending[k]])
                xd = x.astype(np.float64)
                hs[k] += xd.T @ xd
                bs[k] += xd.T @ y
                store[k].append((x, y, np.repeat(np.arange(len(pending[k])), [len(b) for _, b in pending[k]])))
                pending[k].clear()

        for group, s, arms in deals:
            arms = [(w, y) for w, y in arms if w]
            if not arms:
                continue
            codes = sorted({c for w, _ in arms for swap in w for c in swap})
            rows = dict(zip(codes, self.rows(s, codes)))
            k = fold_of[order[group]]
            pending[k].append((np.stack([self.plan_row(s, w, rows) for w, _ in arms]), np.array([y for _, y in arms])))
            if len(pending[k]) >= 500:
                flush(k)
        for k in range(folds):
            flush(k)
        h, b = hs.sum(0), bs.sum(0)
        n = sum(len(y) for part in store for _, y, _ in part)
        if not n:
            return self
        base = sum(float(y @ y) for part in store for _, y, _ in part)
        eye, score = np.eye(self.p), {}
        for lam in lams:
            err = 0.0
            for k in range(folds):
                w = np.linalg.solve(h - hs[k] + lam * eye, b - bs[k])
                err += sum(float(((y - x @ w) ** 2).sum()) for x, y, _ in store[k])
            score[lam] = err
        self.lam = min(score, key=score.get)
        self.skill = 1 - score[self.lam] / base if base else 0.0  # base 0: no swap changed a result yet
        self.helps = self.skill > 0
        inv = np.linalg.inv(h + self.lam * eye)
        self.mean = inv @ b
        # The arms of one deal share the unsided duel, so their errors are summed per deal before squaring.
        meat = self.lam * base / n * eye
        for part in store:
            for x, y, deal in part:
                r = (y - x @ self.mean)[:, None].astype(np.float32) * x
                g = np.add.reduceat(r, np.flatnonzero(np.r_[True, deal[1:] != deal[:-1]]))
                meat += (g.T @ g).astype(np.float64)
        self.cov = (inv @ meat @ inv).astype(np.float32)
        return self

    # ---- plans ----

    def _small(self, s: Situation, cap: int) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
        """Mean and covariance of everything a plan in this situation is made of: cards in, cards out, number of swaps."""
        ins, outs = sorted(s.side), sorted(s.main)
        b = np.concatenate([self.rows(s, ins), -self.rows(s, outs), [self.count_row(s, k) for k in range(cap + 1)]])
        cov = b @ (self.cov @ b.T) if self.cov is not None else np.zeros((len(b), len(b)))
        return ins, outs, (b @ self.mean).astype(np.float64), np.asarray(cov, np.float64)

    def plan(self, s: Situation, z: float = 1.0, cap: int = 8, weights=None) -> tuple[list[Swap], float, float]:
        """(swaps, estimated gain, its error): one swap at a time by gain - z * error; empty if nothing beats no siding."""
        if not self.helps or not s.side:
            return [], 0.0, 0.0
        ins, outs, mean, cov = weights or self._small(s, cap)
        ni, no = len(ins), len(outs)
        have, used = np.array([s.side[c] for c in ins]), np.zeros(ni, int)
        left, gone = np.array([s.main[c] for c in outs]), np.zeros(no, int)
        same = np.array([[i == o for o in outs] for i in ins])
        cur, swaps, best = np.zeros(len(mean)), [], (0.0, [], 0.0, 0.0)
        for k in range(1, cap + 1):
            free = (used < have)[:, None] & (gone < left)[None] & ~same
            # no card both comes in and goes out
            free &= ~(same @ gone > 0)[:, None] & ~(used @ same > 0)[None]
            if not free.any():
                break
            i, o = np.nonzero(free)
            q = np.repeat(cur[None], len(i), 0)
            q[np.arange(len(i)), i] += 1
            q[np.arange(len(i)), ni + o] += 1
            q[:, ni + no:] = 0
            q[:, ni + no + k] = 1
            m = q @ mean
            se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", q, cov, q), 0)) if z else np.zeros(len(m))
            t = int(np.argmax(m - z * se))
            cur, swaps = q[t], [*swaps, (ins[i[t]], outs[o[t]])]
            used[i[t]] += 1
            gone[o[t]] += 1
            if m[t] - z * se[t] > best[0]:
                best = (float(m[t] - z * se[t]), swaps, float(m[t]), float(se[t]))
        return best[1], best[2], best[3]

    def draws(self, s: Situation, n: int, rng: np.random.Generator, cap: int = 6) -> list[list[Swap]]:
        """Thompson sampling: plans that are best under random draws of the weights, so duels go to plausible plans."""
        if self.cov is None or not s.side:
            return []
        ins, outs, mean, cov = self._small(s, cap)
        size, axes = np.linalg.eigh((cov + cov.T) / 2)  # saved in single precision: not exactly positive definite
        root = axes * np.sqrt(np.maximum(size, 0))
        keep, self.helps = self.helps, True
        try:
            return [self.plan(s, 0.0, cap, (ins, outs, mean + root @ rng.standard_normal(len(mean)), cov))[0] for _ in range(n)]
        finally:
            self.helps = keep

    def save(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean.astype(np.float32), "cov": self.cov, "named": np.array(sorted(self.named), np.int64),
                "meta": np.array([self.lam, self.helps, self.skill, self.use_opponent]), "focus": np.array(self.focus)}

    @classmethod
    def load(cls, space: CardSpace, z: Mapping[str, np.ndarray], prefix: str = "") -> SideModel:
        meta = z[prefix + "meta"]
        out = cls(space, z[prefix + "named"].tolist(), str(z[prefix + "focus"]), bool(meta[3]))
        out.mean, out.cov = z[prefix + "mean"].astype(np.float64), z[prefix + "cov"]
        out.lam, out.helps, out.skill = float(meta[0]), bool(meta[1]), float(meta[2])
        if len(out.mean) != out.p:
            raise ValueError("the saved side model does not fit this version of the code")
        return out


class Sider:
    """Decides the swaps before duel 2 or 3 by a strategy."""

    def __init__(self, guess: Guess, full: SideModel, general: SideModel) -> None:
        self.guess, self.full, self.general = guess, full, general
        self._plans: dict[tuple, tuple[Swap, ...]] = {}

    def situation(self, deck: str, main: Counter, side: Counter, first: bool, seen: Seen) -> Situation:
        return Situation(deck, main, side, first, self.guess.known(seen).vector())

    def side(self, strategy: str, deck: str, main: Counter, side: Counter, first: bool, seen: Seen) -> tuple[Swap, ...]:
        if strategy == NEVER:
            return ()
        s = self.situation(deck, main, side, first, seen[:1] if strategy == FIRST else seen)
        # the main deck is part of the deck's name here; the side deck can be another one (side_model.py --staples)
        key = (strategy == GENERAL, deck, frozenset(side.items()), first, b"" if strategy == GENERAL else s.known.tobytes())
        if key not in self._plans:
            self._plans[key] = tuple((self.general if strategy == GENERAL else self.full).plan(s)[0])
        return self._plans[key]


def split_deck(main: Sequence[int], side: Sequence[int], types: Mapping[int, int]) -> tuple[Counter, Counter]:
    """(Main Deck, the Side Deck's Main Deck cards)."""
    return Counter(main), Counter(c for c in side if not types.get(c, 0) & EXTRA_TYPES)
