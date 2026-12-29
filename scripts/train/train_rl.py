"""RL v0: PPO self-play from a BC checkpoint, KL-anchored to the frozen BC policy (PLAN Phase 5, first feel).

    uv run python scripts/train/train_rl.py --init runs/<run>/bc/best.pt --out runs/<name>/rl --hours 1.5 --device cuda

Rollouts: `--envs` C++ envs over the pool decks (holdout excluded) + the gauntlet decks. Each episode is either
self-play (both seats sampled from the learner, both trained) or, with probability `--p-bc`, learner vs the frozen BC
policy (sampled, temperature 1; only the learner seat is trained). Reward +1/-1 at the end, 0 draw, `--trunc-reward`
for both seats when a game hits `--max-decisions`. Value head new (trained alone for `--value-warmup` iterations).
Loss: clipped PPO + value MSE - entropy + `--kl-coef` * KL(pi || pi_BC) over legal options.

Progress is measured only on the fixed gauntlet every `--eval-every` iterations (and at iteration 0 / the end):
greedy learner vs greedy BC (both seats, 4 train + 4 holdout decks) and vs ygo-agent 0546 (its 31 lists in
decks/gauntlet, each vs its next 4), via the same
play_match/BCPolicy path as scripts/eval/playtest.py. Never read the training win rates as progress.

League (`--league 1`): PFSP mix over self / base / snapshots / ygo-agent, plus fixed
checkpoints (`--league-fixed name=path` with `--league-fixed-share`) and the scripted
greedy policy (`--league-greedy-share`). `--ga-episode-share F` makes F of episodes
gauntlet-vs-gauntlet (drawn by the VecEnv); ygo-agent only plays those (share G of
them via `--ga-ygo-share`), so every ygo-agent training game is a report-card matchup.
With F = 0 (and no fixed/greedy shares) the league draws are bit-identical to before.

Curriculum (`--curric 1`, PLAN section 0a step 3): pass-rate tracking over the DAGS
starts (src/decklight/rl/curriculum.py) with weights pushed every `--curric-every`
iterations; solved/hopeless starts are dropped from the PPO batch
(`--curric-drop-solved 0` keeps them). Hinted self-distillation (`--hint-bank` +
`--hint-coef C`, banked by scripts/train/hint_bank.py): `C x CE(policy, banked action)`
on a minibatch of banked decisions per PPO update. Human decisions as the hint source
(`--hint-shards DIR`, shards from the internal human-shard builder +
`--hint-coef C`): the same extra step with train_bc's set target (the equiv-set CE).
Mutually exclusive with `--hint-bank`. All default off (bit-identical).

MyCard starts (`--dags-starts2 PATH`): S1 and S2 start files sampled 1:1 by count, with
per-kind episode stats (`start_s1_*`, `start_s2_*`, `fresh_*`, read from the start file's
learner seat; fresh episodes from the collector's learner seat). Works with
`--turn-window` (`--curric 0`): the start's prefix is replayed inside the VecEnv and never
stored, so an episode that starts at turn 2 trains only its turn-2 decisions.

Output (`--out`): metrics.jsonl (first record "args" carries the BC architecture so BCPolicy/playtest load the
checkpoints), iter-NNNN.pt (fp16 policy weights at each eval, no value head), last.pt (full, with optimizer).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from decklight.decks import load_ydk
from decklight.engine.cpp_env import VecEnv
from decklight.engine.duel import Engine
from decklight.eval.bc_policy import _run_args
from decklight.eval.loopguard import KIND_PASS, MSG_SELECT_CHAIN, STATE_KEYS, state_key
from decklight.model.bc_data import OBS_HISTORY_KEYS, OBS_KEYS
from decklight.model.ckpt import load_state
from decklight.model.policy import PolicyNet
from decklight.model.policy_v3 import ARCH_KEYS, make_policy
from decklight.rl import dist as distmod
from decklight.rl.critic import critic_obs
from decklight.rl.dags import start_kind, start_team
from decklight.rl.evaluate import AsyncEvaluator, format_eval_line, run_eval
from decklight.rl.league import League
from decklight.rl.ppo import (
    SlotStore,
    explained_variance,
    gae,
    gather,
    masked_log_softmax,
    opp_shape_potential,
    ppo_loss,
    ppo_loss_priv,
    potential_step_rewards,
    repeat_step_rewards,
    to_torch,
    window_gae,
)
from decklight.rl.remote import ExtFeed, publish_weights
from decklight.rl.rollout import Collector
from decklight.rl.vrpo import ppo_loss_vrpo, ppo_loss_vrpo_priv
from decklight.rl.vrpo import vrpo_batch as _vrpo_batch

ROOT = Path(__file__).resolve().parents[2]
SEAT_SCHEDULE_GAMES = 200_000  # --seat-decks schedule length per rank (a 40-iteration run plays ~15k games)


def _effective_cores() -> int:
    """Usable CPUs: sched affinity count, capped by the cgroup quota when set."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 4
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if period > 0:
                n = min(n, max(1, quota // period))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _autocast(dev: torch.device, prec: str):
    if prec == "bf16" and dev.type == "cuda":
        return torch.autocast(dev.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _as_cpu_tensor(arr) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu()
    return torch.as_tensor(arr)


def _compact_upload_dtype(t: torch.Tensor, precision: str) -> torch.Tensor:
    """Reduce PCIe bandwidth by casting floating obs/tensors to bf16/fp16 when safe."""
    if t.dtype == torch.float32 and precision == "bf16":
        return t.to(torch.bfloat16)
    if t.dtype == torch.float32 and precision == "fp16":
        return t.to(torch.float16)
    if t.dtype == torch.int64 and t.numel() > 0:
        mn, mx = int(t.min().item()), int(t.max().item())
        if -(1 << 31) <= mn and mx <= (1 << 31) - 1:
            return t.to(torch.int32)
    return t


class H2DStagingCache:
    """Bounded pinned CPU staging buffers + optional dedicated H2D transfer stream."""

    def __init__(
        self,
        dev: torch.device,
        precision: str = "bf16",
        max_pin_bytes: int = 2 * 1024**3,  # 2 GiB cap on pinned staging RAM
    ) -> None:
        self.dev = dev
        self.precision = precision
        self.use_cuda = dev.type == "cuda"
        self.max_pin_bytes = max_pin_bytes
        self.h2d_stream = torch.cuda.Stream(dev) if self.use_cuda else None
        self._pin_bufs: dict[tuple[str, tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._pin_bytes = 0
        self._idx_pin: dict[tuple[int, torch.dtype], torch.Tensor] = {}

    def _bucket_n(self, n: int) -> int:
        # Round up to powers/multiples to avoid per-iteration shape churn
        if n <= 1024:
            return 1024
        return ((n + 4095) // 4096) * 4096

    def _evict_if_needed(self, incoming_bytes: int) -> None:
        while self._pin_bufs and (self._pin_bytes + incoming_bytes > self.max_pin_bytes):
            oldest_key = next(iter(self._pin_bufs))
            buf = self._pin_bufs.pop(oldest_key)
            self._pin_bytes -= buf.numel() * buf.element_size()

    def _get_pin_buffer(self, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        if not self.use_cuda:
            return None
        n_bkt = self._bucket_n(shape[0]) if shape else 0
        bkt_shape = (n_bkt,) + shape[1:] if shape else shape
        sig = (key, bkt_shape, dtype)
        buf = self._pin_bufs.pop(sig, None)
        if buf is not None:
            # Re-insert at end (LRU)
            self._pin_bufs[sig] = buf
            return buf
        elem = torch.empty((), dtype=dtype).element_size()
        need = (n_bkt * int(np.prod(shape[1:], dtype=np.int64)) if shape else 1) * elem
        if need > self.max_pin_bytes:
            return None
        self._evict_if_needed(need)
        try:
            buf = torch.empty(bkt_shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            # Fallback if host shm/pinned allocation fails
            self.clear()
            return None
        self._pin_bufs[sig] = buf
        self._pin_bytes += buf.numel() * buf.element_size()
        return buf

    def clear(self) -> None:
        self._pin_bufs.clear()
        self._idx_pin.clear()
        self._pin_bytes = 0

    def _to_cpu_tensor(self, arr_or_tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        if isinstance(arr_or_tensor, torch.Tensor):
            t = arr_or_tensor.detach()
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            return t
        if hasattr(arr_or_tensor, "__array__"):
            t = torch.from_numpy(np.ascontiguousarray(np.asarray(arr_or_tensor)))
        else:
            t = torch.as_tensor(arr_or_tensor)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def _gather_single(self, key: str, src, slots: np.ndarray, compact_float: bool = False) -> torch.Tensor:
        slots_np = np.asarray(slots, dtype=np.int64)
        n = int(slots_np.shape[0])

        if isinstance(src, torch.Tensor) and src.device.type == "cuda":
            idx_dev = torch.as_tensor(slots_np, device=src.device, dtype=torch.long)
            out = src.index_select(0, idx_dev)
            if compact_float:
                out = _compact_upload_dtype(out, self.precision)
            if self.use_cuda and self.h2d_stream is not None and src.device != self.dev:
                with torch.cuda.stream(self.h2d_stream):
                    out = out.to(self.dev, non_blocking=True)
            else:
                out = out.to(self.dev, non_blocking=True)
            return out

        src_t = self._to_cpu_tensor(src)
        gathered = src_t[slots_np] if n > 0 else src_t[:0]
        if compact_float:
            gathered = _compact_upload_dtype(gathered, self.precision)

        if not self.use_cuda:
            return gathered.to(self.dev)

        pin = self._get_pin_buffer(key, tuple(gathered.shape), gathered.dtype)
        stream = self.h2d_stream or torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(stream):
            if pin is not None and n > 0:
                pin[:n].copy_(gathered)
                out = torch.empty(gathered.shape, dtype=gathered.dtype, device=self.dev)
                out.copy_(pin[:n], non_blocking=True)
            else:
                out = gathered.to(self.dev, non_blocking=True)
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        return out

    def gather_to_device(
        self,
        data,
        slots,
        compact_float: bool = False,
        keys: tuple[str, ...] | list[str] | None = None,
    ):
        slots_np = np.asarray(slots, dtype=np.int64)
        if isinstance(data, dict):
            out = {}
            iter_keys = keys if keys is not None else data.keys()
            for k in iter_keys:
                out[k] = self._gather_single(f"obs_{k}", data[k], slots_np, compact_float=compact_float)
            return out
        return self._gather_single("gather", data, slots_np, compact_float=compact_float)

    def upload_tensor(self, key: str, arr_or_tensor, compact_float: bool = False) -> torch.Tensor:
        t = self._to_cpu_tensor(arr_or_tensor)
        if compact_float:
            t = _compact_upload_dtype(t, self.precision)
        if not self.use_cuda:
            return t.to(self.dev)
        if t.device.type == "cuda":
            return t.to(self.dev, non_blocking=True)
        pin = self._get_pin_buffer(key, tuple(t.shape), t.dtype)
        stream = self.h2d_stream or torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(stream):
            if pin is not None and t.numel() > 0:
                n = t.shape[0]
                pin[:n].copy_(t)
                out = torch.empty(t.shape, dtype=t.dtype, device=self.dev)
                out.copy_(pin[:n], non_blocking=True)
            else:
                out = t.to(self.dev, non_blocking=True)
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        return out


def _preload_hint_to_gpu(hint: dict, dev: torch.device, precision: str, staging: H2DStagingCache) -> None:
    """Preload hint bank/shards onto GPU when VRAM headroom allows."""
    if dev.type != "cuda" or hint.get("_on_gpu"):
        return
    obs_bytes = sum(int(np.asarray(v).nbytes) for v in hint["obs"].values())
    act_bytes = int(np.asarray(hint["act"]).nbytes)
    eq_bytes = int(np.asarray(hint["equiv"]).nbytes) if hint.get("equiv") is not None else 0
    total_bytes = obs_bytes + act_bytes + eq_bytes
    free_vram, _ = torch.cuda.mem_get_info(dev)
    # Keep at least 25% of free VRAM as headroom for model/optimizer/activations
    if total_bytes > int(free_vram * 0.4):
        return
    gpu_obs = {}
    for k, v in hint["obs"].items():
        t = staging.upload_tensor(f"hint_obs_{k}", v, compact_float=(k not in ("action_mask",)))
        gpu_obs[k] = t
    hint["obs"] = gpu_obs
    hint["act"] = staging.upload_tensor("hint_act", hint["act"])
    if hint.get("equiv") is not None:
        hint["equiv"] = staging.upload_tensor("hint_equiv", hint["equiv"])
    hint["_on_gpu"] = True


def load_net(ckpt: Path, emb: dict, a: dict, value: bool, q: bool = False) -> PolicyNet:
    net = make_policy(emb, a, dropout=0.0, value=value, q=q)
    state = torch.load(ckpt, map_location="cpu")
    state = state.get("model", state)

    cleaned = {}
    for k, v in state.items():
        key = k
        for prefix in ("module.", "policy.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if not value and (key == "value_head" or key.startswith("value_head.")):
            continue
        if not q and (key == "q_head" or key.startswith("q_head.")):
            continue
        cleaned[key] = v.float() if v.is_floating_point() else v

    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    ok = all(k.startswith("value_head.") or (q and k.startswith("q_head.")) for k in missing)
    assert not unexpected and ok, (missing, unexpected)
    return net


def load_opp(ckpt: Path, emb: dict, a: dict) -> PolicyNet:
    """A frozen opponent (--league-fixed, --deck-opps; .pt or a forge pack's .safetensors) with the --init
    architecture, except its own history kind: full-history specialists next to an observable-history learner (X2).
    The kind comes from the weights (an observable-history net carries the `hist_observable` buffer), else the metrics.jsonl
    next to the checkpoint (none: full history); strict load catches a wrong one."""
    state = load_state(ckpt)
    obs_hist = "hist_observable" in state or bool(_run_args(ckpt).get("observable_history", False))
    net = make_policy(emb, {**a, "observable_history": obs_hist}, dropout=0.0, value=False)
    missing, unexpected = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False)  # fmt: skip
    assert not unexpected and all(k.startswith("value_head.") for k in missing), (missing, unexpected)
    return net


def load_critic(ckpt: Path, emb: dict, a: dict, q: bool = False) -> PolicyNet:
    """Privileged critic: PolicyNet(known=True, value=True), init from `--critic-init`.

    Non-strict load: the checkpoint may lack the known inputs (a BC checkpoint trained
    without --known) and/or the value head (any BC checkpoint); only those may be missing.
    With `q=True` the critic also carries the VRPO Q head, which may additionally be missing
    (a BC/GAE checkpoint); it stays at its zero init then, so Q(s,.) == V(s) at start.
    """
    net = make_policy(emb, a, dropout=0.0, known=True, value=True, q=q)
    state = torch.load(ckpt, map_location="cpu")
    state = state.get("model", state)
    missing, unexpected = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False)  # fmt: skip
    assert not unexpected and all(k.startswith("value_head.") or k.startswith("known_emb.")
                                  or (q and k.startswith("q_head."))
                                  for k in missing), (missing, unexpected)
    if any(k.startswith("known_emb.") for k in missing):
        torch.nn.init.zeros_(net.known_emb.weight)
    return net


@torch.no_grad()
def sample(logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    lp = masked_log_softmax(logits)
    p = lp.exp() * torch.isfinite(logits)
    a = torch.multinomial(p, 1).squeeze(1)
    return a.cpu().numpy().astype(np.int32), lp.gather(1, a[:, None]).squeeze(1).cpu().numpy()


def policy_state(model: PolicyNet) -> dict:
    return {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()
            if not k.startswith("value_head.") and not k.startswith("q_head.")}  # fmt: skip


def same_deck(a, b) -> bool:
    return tuple(sorted(a.main)) == tuple(sorted(b.main)) and tuple(sorted(a.extra)) == tuple(sorted(b.extra))


def bind_deck_opps(pool: list, key_name: dict) -> dict[int, str]:
    return {j: key_name[k] for j, d in enumerate(pool)
            if (k := (tuple(sorted(d.main)), tuple(sorted(d.extra)))) in key_name}


def focus_copies(n_other: int, share: float) -> int:
    if not 0.0 < share < 1.0:
        raise ValueError(f"--focus-share must be in (0, 1), got {share}")
    if n_other <= 0:
        raise ValueError(f"focus dedup left no other decks (n_other={n_other})")
    return max(1, round(share * n_other / (1.0 - share)))


def decks_without_text(decks, codes) -> list[int]:
    """Card codes of `decks` that the embeddings lack: the model reads each of them as the one "unknown" card."""
    have = {int(c) for c in codes}
    return sorted({int(c) for d in decks for c in (*d.main, *d.extra)} - have)


def apply_focus_deck(pool_train: list, g_decks: list, focus_decks, share: float,
                     learner_gauntlet: int) -> tuple[list, set[int], list, list]:
    if not isinstance(focus_decks, (list, tuple)):
        focus_decks = [focus_decks]
    focus_decks = list(focus_decks)
    if not focus_decks:
        raise ValueError("--focus-deck needs at least one deck")
    pool = [d for d in pool_train if not any(same_deck(d, f) for f in focus_decks)]
    gaunt = [d for d in g_decks if not any(same_deck(d, f) for f in focus_decks)]
    n_other = len(pool) + len(gaunt) if learner_gauntlet else len(pool)
    k = focus_copies(n_other, share)
    if k < len(focus_decks):
        raise ValueError(f"--focus-deck has {len(focus_decks)} decks but --focus-share {share} "
                         f"gives only k={k} focus slots (each focus deck needs at least one slot)")
    slots = [focus_decks[i % len(focus_decks)] for i in range(k)]
    if learner_gauntlet:
        return pool + gaunt + slots, set(range(len(pool) + len(gaunt),
               len(pool) + len(gaunt) + k)), pool, gaunt
    new_pool = pool + slots
    return new_pool + gaunt, set(range(len(pool), len(pool) + k)), new_pool, gaunt


def starts_pair_files(path: Path) -> list[Path]:
    if Path(path).is_dir():
        files = [Path(path) / "s1.jsonl", Path(path) / "s2.jsonl"]
    else:
        files = [Path(p) for p in str(path).split(",") if p.strip()]
    if len(files) != 2:
        raise ValueError(f"--dags-starts2 {path}: want a dir holding s1.jsonl + s2.jsonl or S1,S2")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise ValueError(f"--dags-starts2 {path}: missing {missing}")
    return files


def load_starts_kinds(path: Path, always: bool = False) -> tuple[list, list[str] | None, list[int] | None]:
    from decklight.rl.dags import to_set_starts

    lines = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    if not lines:
        raise ValueError(f"no DAGS starts in {path}")
    starts = [to_set_starts(line) for line in lines]
    kinds = [start_kind(line) for line in lines]
    teams = [start_team(line) for line in lines]
    if always or any(k is not None for k in kinds):
        return starts, kinds, teams
    return starts, None, None


def load_starts_pair(path: Path) -> tuple[list, list[str], list[int], list[Path]]:
    f1, f2 = starts_pair_files(Path(path))
    s1, k1, t1 = load_starts_kinds(f1, always=True)
    s2, k2, t2 = load_starts_kinds(f2, always=True)
    assert k1 is not None and k2 is not None and t1 is not None and t2 is not None
    for f, kinds in ((f1, k1), (f2, k2)):
        if len(set(kinds)) != 1:
            raise ValueError(f"--dags-starts2 {f}: mixed kinds {sorted(set(kinds))} (one kind per file)")
    if set(k1) == set(k2):
        raise ValueError(f"--dags-starts2: both {f1.name} and {f2.name} hold {k1[0]} starts")
    n = min(len(s1), len(s2))
    if n == 0:
        raise ValueError(f"--dags-starts2: empty starts file ({len(s1)} {f1.name}, {len(s2)} {f2.name})")
    starts: list = []
    kinds: list[str] = []
    teams: list[int] = []
    for i in range(n):
        starts += [s1[i], s2[i]]
        kinds += [k1[i], k2[i]]
        teams += [t1[i], t2[i]]
    return starts, kinds, teams, [f1, f2]


def load_hint_shards(path: Path, hist: int, known: bool, observable: bool) -> dict:
    from decklight.model.bc_data import load_shards
    from decklight.rl.ppo import model_keys

    path = Path(path)
    files = sorted(path.glob("*.npz"))
    if not files:
        raise ValueError(f"--hint-shards {path}: no *.npz shards")
    data = load_shards(path)
    n = len(data.get("action", []))
    if n == 0:
        raise ValueError(f"--hint-shards {path}: shards hold 0 decisions")
    keys: list[str] = []
    for k in model_keys(hist, known, observable):
        if k in ("hist_long", "hist_long_mask"):
            raise ValueError(f"--hint-shards {path}: the net reads {k} (hist={hist}) but BC shards carry no "
                             f"history log; such a net needs hist=0 (observable history is fine)")
        keys.append(k)
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"--hint-shards {path}: shards miss {missing} (hold {sorted(data)})")
    for k in keys:
        a = np.asarray(data[k])
        if len(a) != n:
            raise ValueError(f"--hint-shards {path}: {k} has {len(a)} rows, action has {n}")
    actions = np.asarray(data["actions"])
    mask = np.asarray(data["action_mask"], dtype=bool)
    act = np.asarray(data["action"], dtype=np.int64)
    clip = np.clip(act, 0, actions.shape[1] - 1)
    bad = (act != clip) | ~mask[np.arange(n), clip]
    if bad.any():
        raise ValueError(f"--hint-shards {path}: {int(bad.sum())}/{n} actions are illegal at their decision "
                         f"(first row {int(np.flatnonzero(bad)[0])})")
    if "equiv" in data:
        equiv = np.asarray(data["equiv"], dtype=bool)
        if equiv.shape[0] != n:
            raise ValueError(f"--hint-shards {path}: equiv has {equiv.shape[0]} rows, action has {n}")
    else:
        equiv = np.zeros((n, actions.shape[1]), dtype=bool)
        equiv[np.arange(n), act] = True
    if not equiv[np.arange(n), act].all():
        raise ValueError(f"--hint-shards {path}: {int((~equiv[np.arange(n), act]).sum())} actions are not in "
                         f"their own equiv set")
    obs = {k: np.asarray(data[k]) for k in keys}
    return {"obs": obs, "act": act.astype(np.int32), "equiv": equiv, "rows": len(files), "n_decisions": n}


def check_hint_obs(hint: dict, store: SlotStore) -> None:
    got, want = set(hint["obs"]), set(store.obs)
    if got != want:
        raise ValueError(f"hint shards hold {sorted(got)}, the policy reads {sorted(want)} "
                         f"(missing {sorted(want - got)}, extra {sorted(got - want)})")
    for k in sorted(want):
        v = hint["obs"][k]
        a = tuple(v.shape[1:]) if isinstance(v, torch.Tensor) else np.asarray(v).shape[1:]
        b = tuple(store.obs[k].shape[1:])
        if a != b:
            raise ValueError(f"hint shard {k} is {a} per row, the policy reads {b}")


def focus_log_fields(focus_traj: float, focus_traj_n: float,
                     focus_bc_games: float, focus_bc_wins: float,
                     focus_bc_first_games: float | None = None,
                     focus_bc_first_wins: float | None = None,
                     focus_bc_second_games: float | None = None,
                     focus_bc_second_wins: float | None = None,
                     focus_value_sse: float | None = None,
                     focus_value_n: float | None = None,
                     focus_value_open_sse: float | None = None,
                     focus_value_open_n: float | None = None,
                     focus_dtype_entropy: float | None = None,
                     focus_line_distinct: float | None = None,
                     focus_line_top_share: float | None = None) -> dict:
    rec = {
        "focus_seat_share": round(focus_traj / max(focus_traj_n, 1), 3),
        "focus_wr_vs_bc": round(focus_bc_wins / max(focus_bc_games, 1), 3),
        "focus_n_vs_bc": int(focus_bc_games),
    }
    if focus_bc_first_games is None:
        return rec
    assert focus_bc_second_games is not None and focus_bc_second_wins is not None
    assert focus_bc_first_wins is not None
    assert focus_value_sse is not None and focus_value_n is not None
    assert focus_value_open_sse is not None and focus_value_open_n is not None
    rec.update({
        "focus_wr_vs_bc_first": (round(focus_bc_first_wins / focus_bc_first_games, 3)
                                 if focus_bc_first_games else None),
        "focus_n_vs_bc_first": int(focus_bc_first_games),
        "focus_wr_vs_bc_second": (round(focus_bc_second_wins / focus_bc_second_games, 3)
                                  if focus_bc_second_games else None),
        "focus_n_vs_bc_second": int(focus_bc_second_games),
        "focus_value_brier": round(focus_value_sse / focus_value_n, 4) if focus_value_n else None,
        "focus_value_n": int(focus_value_n),
        "focus_value_brier_open": (round(focus_value_open_sse / focus_value_open_n, 4)
                                   if focus_value_open_n else None),
    })
    if focus_dtype_entropy is None:
        return rec
    assert focus_line_distinct is not None and focus_line_top_share is not None
    rec.update({
        "focus_dtype_entropy": round(float(focus_dtype_entropy), 3),
        "focus_line_distinct": int(focus_line_distinct),
        "focus_line_top_share": round(float(focus_line_top_share), 3),
    })
    return rec


def log_game_records(games: list[dict], out_dir: Path, it: int, k: int,
                     rng: np.random.Generator) -> int:
    pool = [g for g in games if not g.get("dags") and int(g.get("deck0", -1)) >= 0
            and int(g.get("deck1", -1)) >= 0 and g.get("choices")]
    if not pool or k <= 0:
        return 0
    n = min(k, len(pool))
    idx = rng.choice(len(pool), n, replace=False) if len(pool) > n else list(range(len(pool)))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"it-{it:04d}.jsonl").open("w") as f:
        for j in idx:
            f.write(json.dumps({**pool[int(j)], "it": it}) + "\n")
    return n


class CollectTask:
    """One `col.collect(n)` in a background thread; `join` re-raises the original error, never hangs."""

    def __init__(self, col: Collector, n_samples: int, xfer_stream: torch.cuda.Stream | None = None) -> None:
        self.col = col
        self.n = n_samples
        self.xfer_stream = xfer_stream
        self.finished = None
        self.stats = None
        self.elapsed = 0.0
        self._exc = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "CollectTask":
        self._thread.start()
        return self

    def _run(self) -> None:
        t0 = time.time()
        try:
            dev = getattr(self.col, "device", None)
            cuda = dev is not None and dev.type == "cuda"
            collect_stream = torch.cuda.Stream(dev) if cuda else None
            with torch.cuda.stream(collect_stream) if collect_stream is not None else contextlib.nullcontext():
                finished, stats = self.col.collect(self.n)
            if cuda and self.xfer_stream is not None and collect_stream is not None:
                self.xfer_stream.wait_stream(collect_stream)
        except BaseException:
            self._exc = sys.exc_info()
            return
        self.finished, self.stats = finished, stats
        self.elapsed = time.time() - t0

    def join(self, timeout: float | None = None):
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("collect thread did not finish")
        if self._exc is not None:
            _, exc, tb = self._exc
            raise exc.with_traceback(tb)
        return self.finished, self.stats


def sync_actor(actor: PolicyNet, model: PolicyNet) -> None:
    actor.load_state_dict(model.state_dict())
    actor.eval()


def league_snapshot(model: PolicyNet, league: League, it: int, snap_every: int, league_size: int) -> None:
    if league_size <= 0 or it % snap_every != 0:
        return
    snap = copy.deepcopy(model).eval()
    for p in snap.parameters():
        p.requires_grad_(False)
    league.add_snapshot(f"snap:{it}", snap)


def league_line(it: int, st: dict) -> str:
    parts = [f"{name} g={d['games']} wr={d['wr']:.3f} w={d['pfsp_w']:.3f}"
             for name, d in st.get("league", {}).items()]
    return f"[league it {it}] " + " | ".join(parts)


def league_fail_checks(it: int, st: dict, league: League, snap_every: int, league_size: int, fail) -> None:
    if st.get("opp_games", 0) > 0 and st.get("opp_learner_samples", 0) == 0:
        fail(f"iteration {it}: {st['opp_games']} opponent episodes but 0 learner samples from them")
    if league_size > 0 and it >= 2 * snap_every and league.added == 0:
        fail(f"iteration {it}: snapshots enabled (--snap-every {snap_every}) but none added")


def priv_fail_checks(it: int, st: dict, priv_critic: bool, fail) -> None:
    if priv_critic and st.get("priv_rows", 0) > 0 and st.get("priv_nonzero", 0) == 0:
        fail(f"iteration {it}: priv_code all zero over {st['priv_rows']} learner rows "
             f"(the privileged feature is not reaching the critic)")


def dags_fail_checks(it: int, st: dict, dags_p: float, vec, fail) -> None:
    if dags_p > 0 and st.get("dags_games", 0) == 0:
        fail(f"iteration {it}: --dags-p {dags_p} but 0 DAGS episodes finished")
    bad, used = int(vec.dags_bad), int(vec.dags_used) + int(vec.dags_bad)
    if used > 0 and bad / used > 0.2:
        fail(f"iteration {it}: DAGS prefix failure rate {bad}/{used} > 0.2")
    if "line_games" in st and it >= 2:
        if st["line_games"] == 0:
            fail(f"iteration {it}: --line-starts but 0 combo-line episodes finished")
        elif st["line_followed"] == 0:
            fail(f"iteration {it}: {st['line_games']} combo-line episodes but 0 scripted opponent decisions played")
        ended = st.get("line_completed", 0) + st.get("line_broken", 0)
        if ended >= 20 and st.get("line_broken0", 0) > 0.05 * ended:
            fail(f"iteration {it}: {st['line_broken0']}/{ended} combo-line scripts mismatched at their first decision "
                 f"(before our bot acted): fingerprint/replay bug")


def validate_hint_flags(args: argparse.Namespace, fail) -> None:
    if args.hint_bank is not None and args.hint_shards is not None:
        fail("--hint-bank and --hint-shards are mutually exclusive (one hint source)")
    if (args.hint_coef > 0 or args.hint_start_bonus > 0) and args.hint_bank is None \
            and args.hint_shards is None:
        fail("--hint-coef/--hint-start-bonus need --hint-bank or --hint-shards (no decisions to distil)")
    if args.hint_start_bonus > 0 and args.hint_bank is None:
        fail("--hint-start-bonus > 0 needs --hint-bank (its starts come from the bank's rows)")
    if args.hint_start_bonus > 0 and not args.curric:
        fail("--hint-start-bonus > 0 needs --curric 1")
    if args.hint_shards is not None and args.hint_coef <= 0:
        fail("--hint-shards needs --hint-coef > 0 (the auxiliary loss coef)")


def start_kind_fail_checks(it: int, st: dict, start_kinds: list[str] | None, dags_p: float, fail) -> None:
    if start_kinds is None or dags_p < 0.1 or it < 2:
        return
    for kind in sorted({k for k in start_kinds if k}):
        if int(st.get(f"start_{kind}_n", 0)) == 0:
            fail(f"iteration {it}: {start_kinds.count(kind)} {kind} starts configured (--dags-p {dags_p}) "
                 f"but 0 {kind} episodes finished")


def ga_fail_checks(it: int, st: dict, learner_gauntlet: int, ga_share: float, fail) -> None:
    if int(learner_gauntlet) != 0:
        return
    if int(st.get("learner_ga", 0)) > 0:
        fail(f"iteration {it}: {st['learner_ga']} learner samples on gauntlet-deck seats "
             f"(overfitting rule: --learner-gauntlet 0)")
    if ga_share > 0 and it >= 2 and int(st.get("ga_games", 0)) == 0:
        fail(f"iteration {it}: --ga-episode-share {ga_share} but 0 gauntlet episodes finished")


def gae_batch(store: SlotStore, finished: list, lam: float, shape_opp: float = 0.0,
              stats: dict | None = None, step_rewards: list[np.ndarray] | None = None):
    if step_rewards is not None and len(step_rewards) != len(finished):
        raise ValueError(f"{len(finished)} trajectories but {len(step_rewards)} step-reward arrays")
    slots = np.concatenate([np.array(s, np.int64) for s, _ in finished])
    advs, rets = [], []
    shape_abs = shape_n = 0
    for j, (s, rew) in enumerate(finished):
        s_arr = np.array(s, np.int64)
        sr = None
        if shape_opp > 0.0:
            phi = opp_shape_potential(store.obs["global"][s_arr], shape_opp)
            sr = np.empty_like(phi)
            if len(phi) > 1:
                sr[:-1] = phi[1:] - phi[:-1]
            sr[-1] = -phi[-1]
            shape_abs += float(np.abs(phi).sum())
            shape_n += len(phi)
        if step_rewards is not None:
            rs = np.asarray(step_rewards[j], np.float32)
            if len(rs) != len(s_arr):
                raise ValueError(f"trajectory {j}: {len(rs)} step rewards for {len(s_arr)} decisions")
            sr = rs if sr is None else sr + rs
        ad, rt = gae(store.value[s_arr], rew, lam, step_rewards=sr)
        advs.append(ad)
        rets.append(rt)
    adv, ret = np.concatenate(advs), np.concatenate(rets)
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    if stats is not None:
        stats["shape_mean_abs"] = shape_abs / max(shape_n, 1)
    return slots, adv, ret, adv_n


def repeat_rewards_batch(store: SlotStore, finished: list, cost: float,
                         stats: dict | None = None) -> list[np.ndarray]:
    missing = [k for k in STATE_KEYS if k not in store.obs]
    if missing:
        raise ValueError(f"the slot store has no {missing} (holds {sorted(store.obs)}); "
                         f"--repeat-cost reads the position from the non-history obs keys")
    keys = list(STATE_KEYS)
    out, n_pen, n_dec, n_traj_pen = [], 0, 0, 0
    for s, _rew in finished:
        s_arr = np.array(s, np.int64)
        sub = {k: store.obs[k][s_arr] for k in keys}
        traj_keys = [state_key({k: sub[k][i] for k in keys}) for i in range(len(s_arr))]
        taken = store.obs["actions"][s_arr, np.asarray(store.action[s_arr], np.int64), 0]
        exempt = (store.obs["global"][s_arr, 21] == MSG_SELECT_CHAIN) & (taken == KIND_PASS)
        sr = repeat_step_rewards(traj_keys, store.obs["global"][s_arr, 2], cost, exempt=exempt)
        out.append(sr)
        p = int((sr != 0).sum())
        n_pen += p
        n_dec += len(sr)
        n_traj_pen += int(p > 0)
    if stats is not None:
        stats["repeat_share"] = round(n_pen / max(n_dec, 1), 4)
        stats["repeat_traj_share"] = round(n_traj_pen / max(len(finished), 1), 4)
    return out


CONC_KEYS = ("cards", "card_mask", "global", "chain", "chain_mask", "history", "history_mask")


def load_conc_net(d: Path, emb: Path, device: torch.device):
    from decklight.model.concession import load_concession

    cargs = json.loads((d / "metrics.jsonl").read_text().splitlines()[0])["args"]
    return load_concession(d / "best.pt", emb, cargs, device)


def conc_potential(store: SlotStore, slots: np.ndarray, net, dev: torch.device,
                   batch: int = 1024, obs_gpu: dict[str, torch.Tensor] | None = None,
                   staging: H2DStagingCache | None = None) -> np.ndarray:
    from decklight.model.concession import HEADS, concession_logits

    i_self, i_other = HEADS.index("self_turn"), HEADS.index("other_turn")
    out = np.empty(len(slots), np.float32)
    staging = staging or H2DStagingCache(dev)
    with torch.no_grad():
        for i in range(0, len(slots), batch):
            sel = slots[i:i + batch]
            if obs_gpu is not None and all(k in obs_gpu for k in CONC_KEYS):
                sel_t = torch.as_tensor(sel, dtype=torch.long, device=dev)
                b = {k: obs_gpu[k].index_select(0, sel_t) for k in CONC_KEYS}
            else:
                b = staging.gather_to_device(store.obs, sel, keys=CONC_KEYS)
            p = torch.sigmoid(concession_logits(net, b).float()).cpu().numpy()
            out[i:i + len(sel)] = p[:, i_other] - p[:, i_self]
    if not np.isfinite(out).all():
        raise RuntimeError(f"{int((~np.isfinite(out)).sum())} non-finite concession potentials (--conc-shape)")
    return out


def conc_rewards_batch(store: SlotStore, finished: list, net, coef: float, dev: torch.device,
                       stats: dict | None = None, obs_gpu: dict[str, torch.Tensor] | None = None,
                       staging: H2DStagingCache | None = None) -> list[np.ndarray]:
    lens = [len(s) for s, _ in finished]
    if not finished:
        return []
    allslots = np.concatenate([np.array(s, np.int64) for s, _ in finished])
    phi = conc_potential(store, allslots, net, dev, obs_gpu=obs_gpu, staging=staging)
    out, k = [], 0
    for n in lens:
        out.append(potential_step_rewards(phi[k:k + n], coef))
        k += n
    if stats is not None:
        turns = store.obs["global"][allslots, 2].astype(np.int64)
        stats["conc_phi_mean"] = round(float(phi.mean()), 4)
        stats["conc_phi_first"] = round(float(np.mean([phi[sum(lens[:j])] for j in range(len(lens))])), 4)
        stats["conc_sr_abs"] = round(float(np.mean(np.abs(np.concatenate(out)))), 5)
        for t in (1, 2, 3):
            m = turns == t
            if m.any():
                stats[f"conc_phi_t{t}"] = round(float(phi[m].mean()), 4)
    return out


def add_step_rewards(a: list[np.ndarray] | None, b: list[np.ndarray] | None) -> list[np.ndarray] | None:
    if a is None or b is None:
        return a if b is None else b
    if len(a) != len(b):
        raise ValueError(f"{len(a)} vs {len(b)} step-reward arrays")
    return [x + y for x, y in zip(a, b, strict=True)]


def load_human_value(path: Path, emb: Path, device: torch.device):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "vhe", ROOT / "scripts/eval/audit/value_human_eval.py")
    vhe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vhe)
    return vhe.load(path, emb, device)


def per_turn_targets(values: np.ndarray, turns: np.ndarray, lo: int, hi: int,
                     terminals: list, lam: float,
                     step_rewards: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(terminals) != hi - lo + 1:
        raise ValueError(f"{len(terminals)} terminals for turns {lo}..{hi}")
    idxs, advs, rets = [], [], []
    for k, t in enumerate(range(int(lo), int(hi) + 1)):
        idx, adv_t, ret_t = window_gae(values, turns, t, t, float(terminals[k]), lam,
                                       step_rewards=step_rewards)
        if not len(idx):
            continue
        idxs.append(idx)
        advs.append(adv_t)
        rets.append(ret_t)
    if not idxs:
        return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
    return np.concatenate(idxs), np.concatenate(advs), np.concatenate(rets)


def turn_boundary_values(store: SlotStore, fin_bound: list, net, keys: list[str],
                         dev: torch.device, batch: int = 1024,
                         obs_gpu: dict[str, torch.Tensor] | None = None,
                         staging: H2DStagingCache | None = None) -> dict[int, float]:
    bs = np.array([int(b) for entry in fin_bound for b, _ in entry if int(b) >= 0], np.int64)
    if not len(bs):
        return {}
    uniq = np.unique(bs)
    out = np.empty(len(uniq), np.float32)
    staging = staging or H2DStagingCache(dev)
    with torch.no_grad():
        for i in range(0, len(uniq), batch):
            sel = uniq[i:i + batch]
            if obs_gpu is not None and all(k in obs_gpu for k in keys):
                sel_t = torch.as_tensor(sel, dtype=torch.long, device=dev)
                b = {k: obs_gpu[k].index_select(0, sel_t) for k in keys}
            else:
                b = staging.gather_to_device(store.obs, sel, keys=keys)
            out[i:i + len(sel)] = net.forward_value(b)[1].float().cpu().numpy()
    if not np.isfinite(out).all():
        raise RuntimeError(f"{int((~np.isfinite(out)).sum())} non-finite human values on "
                           f"{len(uniq)} boundary states (--turn-value)")
    return {int(s): float(v) for s, v in zip(uniq, out)}


def turn_window_batch(store: SlotStore, finished: list, fin_bound: list, vb: dict[int, float],
                      lam: float, lo: int, hi: int, stats: dict | None = None,
                      step_rewards: list[np.ndarray] | None = None):
    n_turn = hi - lo + 1
    if len(fin_bound) != len(finished):
        raise RuntimeError(f"{len(finished)} finished trajectories but {len(fin_bound)} "
                           f"window boundaries")
    if step_rewards is not None and len(step_rewards) != len(finished):
        raise ValueError(f"{len(finished)} trajectories but {len(step_rewards)} step-reward arrays")
    slot_parts, advs, rets = [], [], []
    n_traj = n_seg = n_bound = 0
    terms: list[float] = []
    vals: list[float] = []
    turn_samples: dict[int, int] = {}
    turn_terms: dict[int, list[float]] = {}
    for j, ((s, rew), entry) in enumerate(zip(finished, fin_bound, strict=True)):
        if len(entry) != n_turn:
            raise RuntimeError(f"turn-window entry has {len(entry)} turns, want {n_turn} "
                               f"(turns {lo}..{hi})")
        terminals = []
        for bslot, sign in entry:
            bslot, sign = int(bslot), int(sign)
            if bslot < 0:
                terminals.append(float(rew))
                continue
            if bslot not in vb:
                raise RuntimeError(f"boundary slot {bslot} was not scored")
            vals.append(float(vb[bslot]))
            terminals.append(sign * float(vb[bslot]))
        s_arr = np.array(s, np.int64)
        turns = store.obs["global"][s_arr, 2].astype(np.int64)
        segs = [t for t in range(lo, hi + 1) if (turns == t).any()]
        if not segs:
            continue
        idx, adv_t, ret_t = per_turn_targets(store.value[s_arr], turns, lo, hi, terminals, lam,
                                             step_rewards=None if step_rewards is None
                                             else step_rewards[j])
        if not len(idx):
            continue
        n_traj += 1
        n_seg += len(segs)
        for t in segs:
            k = t - lo
            n_bound += int(int(entry[k][0]) >= 0)
            terms.append(terminals[k])
            turn_terms.setdefault(t, []).append(terminals[k])
            turn_samples[t] = turn_samples.get(t, 0) + int((turns == t).sum())
        slot_parts.append(s_arr[idx])
        advs.append(adv_t)
        rets.append(ret_t)
    if advs:
        slots = np.concatenate(slot_parts)
        adv = np.concatenate(advs)
        ret = np.concatenate(rets)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    else:
        slots = np.zeros(0, np.int64)
        adv = ret = adv_n = np.zeros(0, np.float32)
    if stats is not None:
        stats.update(tw_traj=n_traj, tw_samples=len(adv),
                     tw_boundary_share=round(n_bound / max(n_seg, 1), 4),
                     tw_terminal_mean=round(float(np.mean(terms)) if terms else 0.0, 4),
                     tw_vb_mean=round(float(np.mean(vals)) if vals else 0.0, 4))
        if hi > lo:
            for t in range(lo, hi + 1):
                tt = turn_terms.get(t, [])
                stats[f"tw_samples_t{t}"] = turn_samples.get(t, 0)
                stats[f"tw_terminal_mean_t{t}"] = round(float(np.mean(tt)) if tt else 0.0, 4)
    return slots, adv, ret, adv_n


def _spearman(x, y) -> float | None:
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if len(x) < 2 or len(y) != len(x):
        return None

    def ranks(a):
        order = np.argsort(a, kind="stable")
        out = np.empty(len(a), np.float64)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and a[order[j]] == a[order[i]]:
                j += 1
            out[order[i:j]] = (i + 1 + j) / 2.0
            i = j
        return out

    rx, ry = ranks(x), ranks(y)
    sx, sy = rx.std(), ry.std()
    if sx <= 0.0 or sy <= 0.0:
        return None
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def grpo_batch(store: SlotStore, finished: list, fin_bound: list, fin_group: list,
               vb: dict[int, float], lo: int, hi: int, stats: dict | None = None,
               step_rewards: list[np.ndarray] | None = None, min_std: float = 0.02,
               group_size: int = 1):
    if group_size < 1:
        raise ValueError(f"group_size={group_size} must be >= 1")
    if min_std < 0.0 or not np.isfinite(min_std):
        raise ValueError(f"min_std={min_std} must be a finite value >= 0")
    if len(fin_bound) != len(finished) or len(fin_group) != len(finished):
        raise RuntimeError(f"{len(finished)} finished trajectories but {len(fin_bound)} window "
                           f"boundaries and {len(fin_group)} group ids")
    if step_rewards is not None and len(step_rewards) != len(finished):
        raise ValueError(f"{len(finished)} trajectories but {len(step_rewards)} step-reward arrays")
    n_turn = int(hi) - int(lo) + 1
    gs_count: dict[tuple[int, int], int] = {}
    records: dict[tuple[int, int, int], list[tuple[float, int, np.ndarray, float]]] = {}
    n_ungrouped = 0
    for j, ((s, rew), entry) in enumerate(zip(finished, fin_bound, strict=True)):
        gid = int(fin_group[j])
        if gid < 0:
            n_ungrouped += 1
            continue
        g, seat = divmod(gid, 2)
        gs_count[(g, seat)] = gs_count.get((g, seat), 0) + 1
        if len(entry) != n_turn:
            raise RuntimeError(f"turn-window entry has {len(entry)} turns, want {n_turn} "
                               f"(turns {lo}..{hi})")
        s_arr = np.array(s, np.int64)
        turns = store.obs["global"][s_arr, 2].astype(np.int64)
        for t in range(int(lo), int(hi) + 1):
            idx = np.flatnonzero(turns == t)
            if not len(idx):
                continue
            bslot, sign = entry[t - lo]
            bslot, sign = int(bslot), int(sign)
            if bslot < 0:
                r = float(rew)
            else:
                if bslot not in vb:
                    raise RuntimeError(f"boundary slot {bslot} was not scored")
                r = sign * float(vb[bslot])
            if step_rewards is not None:
                sr = np.asarray(step_rewards[j], np.float32)
                if len(sr) != len(s_arr):
                    raise ValueError(f"trajectory {j}: {len(sr)} step rewards for {len(s_arr)} decisions")
                r += float(np.sum(sr[idx]))
            records.setdefault((g, seat, t), []).append((r, j, s_arr[idx], float(rew)))
    complete = {k for k, n in gs_count.items() if n == group_size}
    n_partial = len(gs_count) - len(complete)
    slot_parts, advs, rets = [], [], []
    r_all: list[float] = []
    within_std: list[float] = []
    rank_items: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    n_groups = n_flat = 0
    for (g, seat, t), members in records.items():
        if (g, seat) not in complete:
            continue
        n_groups += 1
        rs = np.array([m[0] for m in members], np.float64)
        r_all.extend(rs.tolist())
        if len(members) < 2:
            n_flat += 1
            continue
        std = float(rs.std())
        within_std.append(std)
        if not np.isfinite(std) or std < float(min_std):
            n_flat += 1
            continue
        z = (rs - rs.mean()) / std
        for (r, _j, idx, rew), zz in zip(members, z, strict=True):
            slot_parts.append(idx)
            advs.append(np.full(len(idx), zz, np.float32))
            rets.append(np.full(len(idx), r, np.float32))
            if rew in (-1.0, 0.0, 1.0):
                rank_items.setdefault((g, seat, t), []).append((float(r), float(rew)))
    if slot_parts:
        slots = np.concatenate(slot_parts)
        adv = np.concatenate(advs)
        ret = np.concatenate(rets)
    else:
        slots = np.zeros(0, np.int64)
        adv = ret = adv_n = np.zeros(0, np.float32)
    adv_n = adv.copy()
    corrs = []
    for vals in rank_items.values():
        if len(vals) < 3:
            continue
        c = _spearman([v[0] for v in vals], [v[1] for v in vals])
        if c is not None:
            corrs.append(c)
    if stats is not None:
        stats.update(grpo_groups=n_groups, grpo_partial_groups=n_partial,
                     grpo_flat_groups=n_flat, grpo_ungrouped=n_ungrouped,
                     grpo_distinct_starts=len({g for g, _s in complete}),
                     grpo_R_mean=round(float(np.mean(r_all)) if r_all else 0.0, 4),
                     grpo_R_std_within=round(float(np.mean(within_std)) if within_std else 0.0, 4),
                     grpo_rank_corr=round(float(np.mean(corrs)) if corrs else 0.0, 4),
                     grpo_rank_n=len(corrs), grpo_samples=len(adv),
                     tw_samples=len(adv))
    if n_ungrouped:
        raise RuntimeError(f"GRPO: {n_ungrouped} finished trajectories have no group id "
                           f"(the start plan exhausted or a start was not planned)")
    return slots, adv, ret, adv_n


class GrpoPendingGroups:
    def __init__(self, max_age: int, group_size: int) -> None:
        if int(group_size) < 1:
            raise ValueError(f"group_size={group_size} must be >= 1")
        if int(max_age) < 0:
            raise ValueError(f"max_age={max_age} must be >= 0")
        self.max_age = int(max_age)
        self.group_size = int(group_size)
        self._pending: dict[tuple[int, int], list[dict]] = {}

    def add(self, records: list[dict], it: int) -> tuple[list[dict], list[dict], dict]:
        for rec in records:
            gid = int(rec["gid"])
            if gid < 0:
                raise RuntimeError("GRPO: finished trajectory has no group id (the start plan "
                                   "exhausted or a start was not planned)")
            g, seat = divmod(gid, 2)
            self._pending.setdefault((g, seat), []).append({**rec, "finish_it": int(it)})
        used: list[dict] = []
        expired: list[dict] = []
        n_expired = n_partial = 0
        for key in list(self._pending):
            members = self._pending[key]
            if len(members) > self.group_size:
                raise RuntimeError(f"GRPO: group {key[0]} seat {key[1]} has {len(members)} "
                                   f"members, want at most {self.group_size}")
            if int(it) - min(int(m["finish_it"]) for m in members) > self.max_age:
                expired.extend(members)
                del self._pending[key]
                n_expired += 1
            elif len(members) == self.group_size:
                used.extend(members)
                del self._pending[key]
            else:
                n_partial += 1
        ages = [int(it) - int(m["finish_it"]) for m in used]
        stats = {
            "grpo_partial_groups": n_partial + n_expired,
            "grpo_expired_groups": n_expired,
            "grpo_pending_traj": sum(len(v) for v in self._pending.values()),
            "grpo_pending_groups": len(self._pending),
            "grpo_mean_age": round(float(np.mean(ages)) if ages else 0.0, 4),
        }
        return used, expired, stats

    def counts(self, it: int | None = None) -> dict[int, int]:
        out: dict[int, int] = {}
        for (g, seat), members in self._pending.items():
            if it is not None and int(it) - min(int(m["finish_it"]) for m in members) > self.max_age:
                continue
            out[2 * g + seat] = len(members)
        return out


def build_start_plan(n_dags: int, n_fresh: int, n_episodes: int, group_size: int,
                     dags_p: float, rng: np.random.Generator) -> list[int]:
    if group_size < 1:
        raise ValueError(f"group_size={group_size} must be >= 1")
    if n_dags < 0 or n_fresh < 0 or n_dags + n_fresh <= 0:
        raise ValueError(f"no starts available (dags {n_dags}, fresh {n_fresh})")
    n_groups = max(1, -(-int(n_episodes) // int(group_size)))

    def cycle(ids: list[int]):
        pool: list[int] = []
        while True:
            if not pool:
                pool = list(ids)
                rng.shuffle(pool)
            yield pool.pop()

    dags = cycle(list(range(n_dags))) if n_dags else None
    fresh = cycle(list(range(n_dags, n_dags + n_fresh))) if n_fresh else None
    plan: list[int] = []
    for _ in range(n_groups):
        if dags is None:
            take_dags = False
        elif fresh is None:
            take_dags = True
        else:
            take_dags = bool(rng.random() < float(dags_p))
        idx = next(dags) if take_dags else next(fresh)
        plan.extend([idx] * int(group_size))
    return plan


def validate_adv_filter(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    q = float(args.adv_filter_q)
    if not 0.0 <= q < 1.0:
        ap.error(f"--adv-filter-q must be in [0, 1), got {args.adv_filter_q}")
    if q > 0 and (args.adv == "vrpo" or int(args.priv_critic) == 1):
        ap.error("--adv-filter-q supports the plain GAE path only "
                 "(not with --adv vrpo or --priv-critic 1)")


def validate_opp_shaping(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    if not 0.0 <= float(args.win_explore) <= 1.0:
        ap.error(f"--win-explore must be in [0, 1], got {args.win_explore}")
    if not 0.0 <= float(args.isw_floor) <= 1.0:
        ap.error(f"--isw-floor must be in [0, 1], got {args.isw_floor}")
    if float(args.isw_floor) > 0.0 and float(args.win_explore) <= 0.0:
        ap.error("--isw-floor > 0 requires --win-explore > 0")
    if not np.isfinite(args.shape_opp) or args.shape_opp < 0.0:
        ap.error(f"--shape-opp must be a finite value >= 0, got {args.shape_opp}")
    rc = float(getattr(args, "repeat_cost", 0.0))
    if not np.isfinite(rc) or rc < 0.0:
        ap.error(f"--repeat-cost must be a finite value >= 0, got {args.repeat_cost}")
    if rc > 0.0 and args.adv not in ("gae", "grpo"):
        ap.error("--repeat-cost supports --adv gae or grpo only (not --adv vrpo)")
    kwm = float(getattr(args, "kl_win_mult", 1.0))
    if kwm != 1.0 and (int(getattr(args, "priv_critic", 0)) or args.adv != "gae"):
        ap.error("--kl-win-mult needs the plain PPO loss (--priv-critic 0, --adv gae)")
    if kwm < 0:
        ap.error(f"--kl-win-mult must be >= 0, got {kwm}")
    if getattr(args, "win_explore_lines_only", 0) and (args.win_explore <= 0.0
                                                       or getattr(args, "line_starts", None) is None):
        ap.error("--win-explore-lines-only needs --win-explore > 0 and --line-starts")
    if args.adv != "gae" and (args.win_explore > 0.0 or args.shape_opp > 0.0):
        ap.error("--win-explore/--shape-opp support the plain GAE path only (not --adv vrpo)")
    if getattr(args, "conc_shape", None) is not None:
        cc = float(args.conc_coef)
        if not np.isfinite(cc) or cc <= 0.0:
            ap.error(f"--conc-coef must be a finite value > 0, got {args.conc_coef}")
        if args.adv != "gae":
            ap.error("--conc-shape supports the plain GAE path only (not --adv vrpo)")
        if float(args.shape_opp) != 0.0:
            ap.error("--conc-shape needs --shape-opp 0 (one potential at a time)")
        if getattr(args, "ext_dir", None) is not None:
            ap.error("--conc-shape needs no --ext-dir")


def validate_turn_window(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    if args.turn_window is None:
        if args.turn_value is not None:
            ap.error("--turn-value needs --turn-window LO HI")
        return
    lo, hi = args.turn_window
    if not 1 <= lo <= hi:
        ap.error(f"--turn-window must satisfy 1 <= LO <= HI, got {lo} {hi}")
    if float(args.p_bc) != 0.0:
        ap.error("--turn-window needs --p-bc 0")
    if int(args.league) != 0 and float(getattr(args, "ga_episode_share", 0.0)) > 0:
        ap.error("--turn-window with --league 1 needs --ga-episode-share 0")
    if args.adv not in ("gae", "grpo"):
        ap.error("--turn-window supports --adv gae or grpo only")
    if float(args.shape_opp) != 0.0:
        ap.error("--turn-window needs --shape-opp 0")
    if args.line_starts is not None:
        ap.error("--turn-window needs no --line-starts")
    if (args.dags_starts is not None or getattr(args, "dags_starts2", None) is not None) \
            and getattr(args, "curric", None) != 0:
        ap.error("--turn-window with --dags-starts/--dags-starts2 needs --curric 0")
    if getattr(args, "hint_bank", None) is not None:
        ap.error("--turn-window needs no --hint-bank (searched hints; --hint-shards is the allowed source)")
    if float(args.hint_coef) != 0.0 and getattr(args, "hint_shards", None) is None:
        ap.error("--turn-window needs --hint-coef 0 (only --hint-shards may carry a hint coef)")
    if float(args.win_explore) != 0.0:
        ap.error("--turn-window needs --win-explore 0")
    if getattr(args, "ext_dir", None) is not None:
        ap.error("--turn-window needs no --ext-dir (external trajectories carry no window boundary)")
    if args.turn_value is None:
        ap.error("--turn-window needs --turn-value PATH (the human value of the boundary)")


def validate_group(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    g = int(args.group)
    if g < 0:
        ap.error(f"--group must be >= 0 (0 = off), got {g}")
    if g == 1:
        ap.error("--group 1 is a list of single-member groups (no baseline): use 0 or >= 2")
    if g == 0:
        if args.adv == "grpo":
            ap.error("--adv grpo needs --group > 1")
        return
    if args.adv == "grpo" and args.turn_window is None:
        ap.error("--adv grpo needs --turn-window LO HI (per-turn scores)")
    if args.adv == "grpo" and int(args.league) != 0:
        ap.error("--adv grpo needs --league 0 (self-play: both seats of each grouped start are stored)")
    if args.adv == "grpo" and int(args.priv_critic) == 1:
        ap.error("--adv grpo needs --priv-critic 0 (no critic on the GRPO path)")
    if int(getattr(args, "grpo_max_age", 0)) < 0:
        ap.error(f"--grpo-max-age must be >= 0, got {args.grpo_max_age}")
    if args.overlap:
        ap.error("--group does not support --overlap (refused: one collect/update code path)")
    if int(getattr(args, "curric", 0)) == 1:
        ap.error("--group does not support --curric 1 (a planned start list replaces the draw)")
    if getattr(args, "seat_decks", None) is not None:
        ap.error("--group does not support --seat-decks (the plan replaces the schedule draw)")
    if getattr(args, "ext_dir", None) is not None:
        ap.error("--group does not support --ext-dir (external trajectories carry no group id)")
    if getattr(args, "adv_filter_q", 0.0) > 0.0:
        ap.error("--group does not support --adv-filter-q")


def adv_filter_keep(adv: np.ndarray, q: float, min_thr: float) -> tuple[np.ndarray, float]:
    thr = max(float(np.quantile(np.abs(adv), float(q))), float(min_thr))
    return (np.abs(adv) >= thr), thr


def vrpo_targets_batch(store: SlotStore, finished: list, lam: float):
    slots, adv, ret, adv_n, info = _vrpo_batch(store, finished, lam)
    bad = (~np.isfinite(adv)).any() or (~np.isfinite(ret)).any()
    if bad or not np.isfinite(info["vbar_mean"]) or not np.isfinite(info["adv_diff"]):
        raise RuntimeError("non-finite Q/Vbar/advantage/return in VRPO targets")
    return slots, adv, ret, adv_n, info


def _fwd_of(m):
    return m.module if isinstance(m, DDP) else m


def _nan_debug(model, loss, stats, obs, act, olp, rl, a_t, r_t) -> None:
    out = Path(os.environ["YGO_NAN_DEBUG"])
    if (out / "nan_batch.pt").exists():
        return
    bad_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    out.mkdir(parents=True, exist_ok=True)
    cpu = {k: v.detach().cpu() for k, v in obs.items()}
    torch.save({"obs": cpu, "act": act.cpu(), "olp": olp.cpu(), "ref_lp": None if rl is None else rl.cpu(),
                "adv": a_t.cpu(), "ret": r_t.cpu(), "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
               out / "nan_batch.pt")  # fmt: skip
    print(f"NAN_DEBUG loss {loss.item()} stats {({k: float(v) for k, v in stats.items()})}", flush=True)
    print(f"NAN_DEBUG non-finite inputs: {[k for k, v in cpu.items() if v.is_floating_point() and not torch.isfinite(v).all()]}"
          f" olp {(~torch.isfinite(olp)).sum().item()} ref_lp {0 if rl is None else (~torch.isfinite(rl)).sum().item()}"
          f" adv {(~torch.isfinite(a_t)).sum().item()} ret {(~torch.isfinite(r_t)).sum().item()}", flush=True)  # fmt: skip
    print(f"NAN_DEBUG non-finite grads ({len(bad_grads)}): {bad_grads[:12]}", flush=True)


def upload_iteration_batch(
    store: SlotStore,
    slots: np.ndarray,
    adv_n: np.ndarray,
    ret: np.ndarray,
    dev: torch.device,
    *,
    kl_coef: float,
    precision: str,
    max_upload_gb: float,
    staging: H2DStagingCache,
    priv_critic: bool = False,
    adv_keep: np.ndarray | None = None,
    isw: np.ndarray | None = None,
) -> dict:
    """Upload obs/targets once per iteration via pinned staging + non_blocking H2D."""
    cobs_np = None
    if priv_critic:
        policy_keys = [k for k in store.obs if k != "priv_code"]
        cobs_np = critic_obs({k: np.ascontiguousarray(store.obs[k][slots]) for k in policy_keys},
                             np.ascontiguousarray(store.obs["priv_code"][slots]))
    per_slot = (sum(int(np.prod(v.shape[1:], dtype=np.int64)) * np.dtype(v.dtype).itemsize
                    for v in store.obs.values()) + 8 + 4 + 4 + 4 + 64 * 2 + 4 + 4)
    upload_once = per_slot * len(slots) <= max_upload_gb * 1e9
    bundle = {
        "upload_once": upload_once,
        "cobs_np": cobs_np,
        "obs_dev": None,
        "act_dev": None,
        "olp_dev": None,
        "ref_dev": None,
        "adv_dev": None,
        "ret_dev": None,
        "keep_dev": None,
        "isw_dev": None,
        "cobs_dev": None,
    }
    if not upload_once:
        return bundle
    compact_keys = {"cards", "global", "chain", "history", "obs_history", "hist_long"}
    obs_dev = staging.gather_to_device(store.obs, slots, compact_float=False)
    if precision in ("bf16", "fp16"):
        for k in compact_keys:
            if k in obs_dev:
                obs_dev[k] = _compact_upload_dtype(obs_dev[k], precision)
    bundle["obs_dev"] = obs_dev
    bundle["act_dev"] = staging.upload_tensor("batch_act", store.action[slots])
    bundle["olp_dev"] = staging.upload_tensor("batch_olp", store.logp[slots])
    if kl_coef > 0:
        bundle["ref_dev"] = staging.upload_tensor("batch_ref", store.ref_lp[slots])
    bundle["adv_dev"] = staging.upload_tensor("batch_adv", adv_n)
    bundle["ret_dev"] = staging.upload_tensor("batch_ret", ret)
    if adv_keep is not None:
        bundle["keep_dev"] = staging.upload_tensor("batch_keep", adv_keep)
    if isw is not None:
        bundle["isw_dev"] = staging.upload_tensor("batch_isw", isw)
    if priv_critic and cobs_np is not None:
        bundle["cobs_dev"] = staging.gather_to_device(cobs_np, np.arange(len(slots), dtype=np.int64))
    return bundle


def ppo_update(model: PolicyNet, upd_model, opt, vopt, store: SlotStore, slots: np.ndarray,
               adv_n: np.ndarray, ret: np.ndarray, rng: np.random.Generator, dev: torch.device,
               *, clip: float, vf_coef: float, kl_coef: float, ent_coef: float, epochs: int,
               minibatch: int, warm: bool, precision: str, max_upload_gb: float, compile: bool,
               critic: PolicyNet | None = None, copt=None, priv_critic: bool = False,
               adv: str = "gae", upd_critic=None, hint: dict | None = None,
               adv_keep: np.ndarray | None = None, isw: np.ndarray | None = None,
               kl_win_mult: float = 1.0,
               staging: H2DStagingCache | None = None,
               preuploaded: dict | None = None) -> dict:
    if priv_critic and (critic is None or copt is None or "priv_code" not in store.obs):
        raise ValueError("--priv-critic 1 needs a critic, its optimizer and priv_code in the slot store")
    staging = staging or H2DStagingCache(dev, precision)
    if preuploaded is not None:
        bundle = preuploaded
        upload_once = bool(bundle["upload_once"])
        cobs_np = bundle["cobs_np"]
    else:
        bundle = upload_iteration_batch(
            store, slots, adv_n, ret, dev,
            kl_coef=kl_coef, precision=precision, max_upload_gb=max_upload_gb,
            staging=staging, priv_critic=priv_critic, adv_keep=adv_keep, isw=isw,
        )
        upload_once = bool(bundle["upload_once"])
        cobs_np = bundle["cobs_np"]

    obs_dev = bundle["obs_dev"]
    act_dev = bundle["act_dev"]
    olp_dev = bundle["olp_dev"]
    ref_dev = bundle["ref_dev"]
    adv_dev = bundle["adv_dev"]
    ret_dev = bundle["ret_dev"]
    keep_dev = bundle["keep_dev"]
    isw_dev = bundle["isw_dev"]
    cobs_dev = bundle["cobs_dev"]

    t_up = time.time()
    model.train()
    if priv_critic:
        assert critic is not None
        critic.train()
    if compile:
        upd_model.train()
    agg_sum: dict[str, torch.Tensor] = {}
    agg_n = 0
    nan_skip = 0
    n_mb = 0
    bad_loss = False
    n_slots = len(slots)
    for _ in range(epochs):
        finite_epoch = torch.ones((), dtype=torch.bool, device=dev)
        n_local = (n_slots + minibatch - 1) // minibatch if n_slots else 0
        n_common = distmod.min_int(n_local, dev) if distmod.is_dist() else n_local
        if upload_once:
            perm_gpu = torch.randperm(n_slots, device=dev) if n_slots else torch.empty(0, dtype=torch.long, device=dev)
            perm = None
        else:
            perm = rng.permutation(n_slots)
            perm_gpu = None
        for k in range(0, n_common * minibatch, minibatch):
            if upload_once:
                assert perm_gpu is not None and obs_dev is not None
                idx = perm_gpu[k : k + minibatch]
                obs = {key: v.index_select(0, idx) for key, v in obs_dev.items()}
                act, olp = act_dev.index_select(0, idx), olp_dev.index_select(0, idx)
                rl = ref_dev.index_select(0, idx) if (kl_coef > 0 and ref_dev is not None) else None
                a_t = adv_dev.index_select(0, idx)
                r_t = ret_dev.index_select(0, idx)
                k_t = keep_dev.index_select(0, idx) if keep_dev is not None else None
                i_t = isw_dev.index_select(0, idx) if isw_dev is not None else None
                cobs_t = {key: v.index_select(0, idx) for key, v in cobs_dev.items()} if (priv_critic and cobs_dev is not None) else None
            else:
                assert perm is not None
                mb = perm[k : k + minibatch]
                sl = slots[mb]
                obs = staging.gather_to_device(store.obs, sl)
                act = staging.upload_tensor("mb_act", store.action[sl])
                olp = staging.upload_tensor("mb_olp", store.logp[sl])
                rl = staging.upload_tensor("mb_ref", store.ref_lp[sl]) if kl_coef > 0 else None
                a_t = staging.upload_tensor("mb_adv", adv_n[mb])
                r_t = staging.upload_tensor("mb_ret", ret[mb])
                k_t = staging.upload_tensor("mb_keep", adv_keep[mb]) if adv_keep is not None else None
                i_t = staging.upload_tensor("mb_isw", isw[mb]) if isw is not None else None
                cobs_t = staging.gather_to_device(cobs_np, mb) if (priv_critic and cobs_np is not None) else None
            fwd = _fwd_of(upd_model)
            cfwd = _fwd_of(upd_critic if upd_critic is not None else critic)
            if warm:
                if adv == "vrpo" and priv_critic:
                    assert critic is not None and copt is not None
                    with _autocast(dev, precision):
                        _, cq = cfwd.forward_q(cobs_t)
                        qa = cq.gather(1, act[:, None]).squeeze(1)
                        loss = torch.nn.functional.mse_loss(qa.float(), r_t)
                    finite_epoch = finite_epoch & torch.isfinite(loss).detach()
                    copt.zero_grad(set_to_none=True)
                    loss.backward()
                    for n, p in critic.named_parameters():
                        if not n.startswith("q_head.") and p.grad is not None:
                            p.grad = None
                    distmod.average_grads_(critic)
                    copt.step()
                    s = {"vf": loss.detach(), "q_ev": explained_variance(qa, r_t)}
                elif adv == "vrpo":
                    with _autocast(dev, precision):
                        _, mq = fwd.forward_q(obs)
                        qa = mq.gather(1, act[:, None]).squeeze(1)
                        loss = torch.nn.functional.mse_loss(qa.float(), r_t)
                    finite_epoch = finite_epoch & torch.isfinite(loss).detach()
                    vopt.zero_grad(set_to_none=True)
                    loss.backward()
                    distmod.average_grads_(model)
                    vopt.step()
                    s = {"vf": loss.detach(), "q_ev": explained_variance(qa, r_t)}
                elif priv_critic:
                    assert critic is not None and copt is not None
                    with _autocast(dev, precision):
                        with torch.no_grad():
                            _, cenc = cfwd._run(cobs_t)
                        cv = cfwd.value_head(cenc[:, 0]).squeeze(-1)
                        loss = torch.nn.functional.mse_loss(cv.float(), r_t)
                    finite_epoch = finite_epoch & torch.isfinite(loss).detach()
                    copt.zero_grad(set_to_none=True)
                    loss.backward()
                    distmod.average_grads_(critic)
                    copt.step()
                    s = {"vf": loss.detach(), "critic_ev": explained_variance(cv, r_t)}
                else:
                    with _autocast(dev, precision):
                        with torch.no_grad():
                            _, enc = fwd._run(obs)
                        v = fwd.value_head(enc[:, 0]).squeeze(-1)
                        loss = torch.nn.functional.mse_loss(v.float(), r_t)
                    finite_epoch = finite_epoch & torch.isfinite(loss).detach()
                    vopt.zero_grad(set_to_none=True)
                    loss.backward()
                    distmod.average_grads_(model)
                    vopt.step()
                    s = {"vf": loss.detach()}
            elif priv_critic:
                assert critic is not None and copt is not None
                with _autocast(dev, precision):
                    if adv == "vrpo":
                        loss_pol, loss_crit, s = ppo_loss_vrpo_priv(fwd, cfwd, rl, obs, cobs_t,
                                                                    act, olp, a_t, r_t, clip, vf_coef,
                                                                    kl_coef, ent_coef)  # fmt: skip
                    else:
                        loss_pol, loss_crit, s = ppo_loss_priv(fwd, cfwd, rl, obs, cobs_t, act,
                                                               olp, a_t, r_t, clip, vf_coef, kl_coef,
                                                               ent_coef, isw=i_t)  # fmt: skip
                finite_epoch = finite_epoch & torch.isfinite(loss_pol).detach() \
                    & torch.isfinite(loss_crit).detach()
                opt.zero_grad(set_to_none=True)
                loss_pol.backward()
                distmod.average_grads_(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                copt.zero_grad(set_to_none=True)
                loss_crit.backward()
                distmod.average_grads_(critic)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                copt.step()
            else:
                with _autocast(dev, precision):
                    if adv == "vrpo":
                        loss, s = ppo_loss_vrpo(fwd, rl, obs, act, olp, a_t, r_t, clip, vf_coef,
                                                kl_coef, ent_coef)  # fmt: skip
                    else:
                        loss, s = ppo_loss(fwd, rl, obs, act, olp, a_t, r_t, clip, vf_coef,
                                           kl_coef, ent_coef, keep=k_t, isw=i_t,
                                           kl_win_mult=kl_win_mult)  # fmt: skip
                opt.zero_grad(set_to_none=True)
                loss.backward()
                distmod.average_grads_(model)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                n_mb += 1
                if not bool((torch.isfinite(gn) & torch.isfinite(loss)).item()):
                    nan_skip += 1
                    if os.environ.get("YGO_NAN_DEBUG"):
                        _nan_debug(model, loss, s, obs, act, olp, rl, a_t, r_t)
                    opt.zero_grad(set_to_none=True)
                    continue
                finite_epoch = finite_epoch & torch.isfinite(loss).detach()
                opt.step()
            for key, val in s.items():
                t = val.detach()
                if key in agg_sum:
                    agg_sum[key] = agg_sum[key] + t
                else:
                    agg_sum[key] = t.clone()
            agg_n += 1
        if not bool(finite_epoch.item()):
            bad_loss = True
            break
    if bad_loss:
        raise RuntimeError("non-finite loss")
    if nan_skip:
        print(f"ALERT nan_skip: {nan_skip}/{n_mb} PPO minibatches had a non-finite loss/gradient (steps skipped)",
              flush=True)
        if nan_skip > max(1, n_mb // 20):
            raise RuntimeError(f"non-finite gradients in {nan_skip}/{n_mb} minibatches (> 5%)")
    hint_stats: dict[str, float] = {}
    if hint is not None and not warm and float(hint.get("coef", 0.0)) > 0.0:
        _preload_hint_to_gpu(hint, dev, precision, staging)
        hobs_raw, hact_raw = hint["obs"], hint["act"]
        hn_all = len(hact_raw)
        hn = min(int(hint.get("batch", 256)), hn_all)
        if hint.get("_on_gpu"):
            hidx_gpu = torch.randperm(hn_all, device=dev)[:hn]
            hobs = {k: v.index_select(0, hidx_gpu) for k, v in hobs_raw.items()}
            hact = hact_raw.index_select(0, hidx_gpu).to(torch.int64)
            heq = hint["equiv"].index_select(0, hidx_gpu) if hint.get("equiv") is not None else None
        else:
            hidx = rng.choice(hn_all, hn, replace=False)
            hobs = staging.gather_to_device(hobs_raw, hidx)
            hact = staging.upload_tensor("hint_act_mb", np.ascontiguousarray(hact_raw[hidx])).to(torch.int64)
            heq_np = hint.get("equiv")
            heq = staging.upload_tensor("hint_eq_mb", np.ascontiguousarray(heq_np[hidx])) if heq_np is not None else None
        fwd_h = _fwd_of(upd_model)
        model.train()
        with _autocast(dev, precision):
            hlogits = fwd_h(hobs)
            hlp = masked_log_softmax(hlogits)
            if heq is None:
                hce = -hlp.gather(1, hact[:, None]).squeeze(1).mean()
                hacc = (hlogits.argmax(1) == hact).float().mean()
                hacc_x = None
            else:
                if heq.shape[1] > hlogits.shape[1]:
                    heq = heq[:, : hlogits.shape[1]]
                elif heq.shape[1] < hlogits.shape[1]:
                    heq = torch.cat([heq, torch.zeros((len(heq), hlogits.shape[1] - heq.shape[1]),
                                                      dtype=torch.bool, device=dev)], 1)  # fmt: skip
                hce = (torch.logsumexp(hlogits, -1)
                       - torch.logsumexp(hlogits.masked_fill(~heq, float("-inf")), -1)).mean()
                am = hlogits.argmax(1)
                hacc = heq.gather(1, am[:, None]).squeeze(1).float().mean()
                hacc_x = (am == hact).float().mean()
        if not (bool(torch.isfinite(hce).item()) and bool(torch.isfinite(hacc).item())):
            raise RuntimeError("non-finite hint loss")
        opt.zero_grad(set_to_none=True)
        (float(hint["coef"]) * hce).backward()
        distmod.average_grads_(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hint_stats = {"hint_ce": float(hce.item()), "hint_acc": float(hacc.item()),
                      "hint_loss": float(hint["coef"]) * float(hce.item())}  # fmt: skip
        if hacc_x is not None:
            hint_stats["hint_acc_exact"] = float(hacc_x.item())
    agg_mean = {k: float((v / agg_n).item()) for k, v in agg_sum.items()} if agg_n else {}
    agg_mean.update(hint_stats)
    t_update = time.time() - t_up
    model.eval()
    if priv_critic:
        assert critic is not None
        critic.eval()
    return agg_mean, t_update


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True, help="BC checkpoint (its metrics.jsonl gives the architecture)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emb", type=Path,
                    default=os.environ.get("YGO_EMB") or ROOT / "data/cards/emb/qwen3-0.6b-d512.npz",
                    help="card text embeddings (default: $YGO_EMB, as in the product, then the stock file)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--envs", type=int, default=512)
    _eff = _effective_cores()
    _eval_default = max(1, _eff // 2)
    ap.add_argument("--threads", type=int, default=max(2, _eff - _eval_default))
    ap.add_argument("--eval-mode", choices=("async", "sync"), default="async")
    ap.add_argument("--eval-threads", type=int, default=_eval_default)
    ap.add_argument("--recv-batch", type=int, default=None)
    ap.add_argument("--precision", default=None)
    ap.add_argument("--max-upload-gb", type=float, default=6.0)
    ap.add_argument("--max-decisions", type=int, default=1500)
    ap.add_argument("--trunc-reward", type=float, default=-0.5)
    ap.add_argument("--p-bc", type=float, default=0.3)
    ap.add_argument("--dags-starts", type=Path, default=None)
    ap.add_argument("--dags-starts2", type=Path, default=None, metavar="PATH")
    ap.add_argument("--line-starts", type=Path, default=None)
    ap.add_argument("--dags-p", type=float, default=0.0)
    ap.add_argument("--curric", type=int, choices=(0, 1), default=0)
    ap.add_argument("--curric-every", type=int, default=5)
    ap.add_argument("--curric-eps", type=float, default=0.02)
    ap.add_argument("--curric-min-n", type=int, default=4)
    ap.add_argument("--curric-drop-solved", type=int, choices=(0, 1), default=1)
    ap.add_argument("--hint-bank", type=Path, default=None)
    ap.add_argument("--hint-shards", type=Path, default=None, metavar="DIR")
    ap.add_argument("--hint-coef", type=float, default=0.0)
    ap.add_argument("--hint-batch", type=int, default=256)
    ap.add_argument("--hint-start-bonus", type=float, default=0.0)
    ap.add_argument("--league", type=int, choices=(0, 1), default=0)
    ap.add_argument("--p-self", type=float, default=0.4)
    ap.add_argument("--p-ygoagent", type=float, default=0.15)
    ap.add_argument("--ga-episode-share", type=float, default=0.0)
    ap.add_argument("--ga-ygo-share", type=float, default=0.5)
    ap.add_argument("--learner-gauntlet", type=int, choices=(0, 1), default=0)
    ap.add_argument("--league-fixed", action="append", default=[], metavar="name=path")
    ap.add_argument("--league-fixed-share", type=float, default=0.0)
    ap.add_argument("--league-greedy-share", type=float, default=0.0)
    ap.add_argument("--snap-every", type=int, default=40)
    ap.add_argument("--league-size", type=int, default=6)
    ap.add_argument("--rollout", type=int, default=32768)
    ap.add_argument("--store", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--adv", choices=("gae", "vrpo", "grpo"), default="gae")
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--grpo-min-std", type=float, default=0.02)
    ap.add_argument("--grpo-max-age", type=int, default=4)
    ap.add_argument("--adv-filter-q", type=float, default=0.0)
    ap.add_argument("--adv-filter-min", type=float, default=0.01)
    ap.add_argument("--win-explore", type=float, default=0.0)
    ap.add_argument("--isw-floor", type=float, default=0.0)
    ap.add_argument("--shape-opp", type=float, default=0.0)
    ap.add_argument("--repeat-cost", type=float, default=0.0)
    ap.add_argument("--conc-shape", type=Path, default=None, metavar="DIR")
    ap.add_argument("--conc-coef", type=float, default=0.5)
    ap.add_argument("--turn-window", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--turn-value", type=Path, default=None)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--kl-win-mult", type=float, default=1.0)
    ap.add_argument("--win-explore-lines-only", type=int, choices=(0, 1), default=0)
    ap.add_argument("--value-warmup", type=int, default=2)
    ap.add_argument("--value-lr", type=float, default=3e-4)
    ap.add_argument("--priv-critic", type=int, choices=(0, 1), default=0)
    ap.add_argument("--value-init", type=Path, default=None)
    ap.add_argument("--focus-deck", type=Path, nargs="+", default=None)
    ap.add_argument("--focus-share", type=float, default=0.5)
    ap.add_argument("--log-games", type=int, default=0)
    ap.add_argument("--critic-init", type=Path, default=None)
    ap.add_argument("--ga-workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--eval-seeds", type=int, default=6)
    ap.add_argument("--ga-seeds", type=int, default=1)
    ap.add_argument("--gauntlet-decks", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--ga-opps", type=int, default=4)
    ap.add_argument("--no-ygoagent", action="store_true")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--deck-opps", type=Path, default=None)
    ap.add_argument("--seat-decks", type=Path, nargs=2, default=None, metavar=("FIRST", "SECOND"))
    ap.add_argument("--learner-seat", type=int, choices=(0, 1), default=None)
    ap.add_argument("--extra-pool", type=Path, nargs="+", default=None)
    ap.add_argument("--drop-pool", nargs="+", default=None)
    ap.add_argument("--deck-opp-share", type=float, default=1.0)
    ap.add_argument("--ext-dir", type=Path, default=None)
    ap.add_argument("--ext-share", type=float, default=0.3)
    ap.add_argument("--ext-max-lag", type=int, default=4)
    ap.add_argument("--ext-wait-s", type=float, default=600.0)
    ap.add_argument("--ext-zero-iters", type=int, default=3)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fused-adam", dest="fused_adam", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--overlap", action="store_true", default=False)
    args = ap.parse_args()
    validate_adv_filter(args, ap)
    validate_opp_shaping(args, ap)
    validate_turn_window(args, ap)
    validate_group(args, ap)
    if args.ext_dir is not None and not 0.0 < args.ext_share < 1.0:
        ap.error(f"--ext-share {args.ext_share} not in (0, 1)")
    t_start = time.time()
    _dev_type = torch.device(args.device).type
    dist_rank, dist_world = distmod.init_from_env(_dev_type)
    is_dist = dist_world > 1
    if is_dist and args.group > 0:
        ap.error(f"--group is not supported with DDP (world size {dist_world}): run one process")
    local_rank = int(os.environ.get("LOCAL_RANK", dist_rank)) if is_dist else 0
    seed_rank = args.seed + 1000 * dist_rank
    torch.manual_seed(seed_rank)
    rng = np.random.default_rng(seed_rank)
    dev = torch.device(args.device)
    if is_dist and dev.type == "cuda":
        dev = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(dev)
    if args.recv_batch is None:
        args.recv_batch = max(1, args.envs // 4)
    if args.precision is None:
        args.precision = "bf16" if dev.type == "cuda" else "fp32"
    if args.fused_adam is None:
        args.fused_adam = dev.type == "cuda"
    staging = H2DStagingCache(dev, args.precision)

    def fail(msg: str):
        line = f"ALERT train_rl: {msg}"
        print(line, flush=True)
        try:
            with open(args.out / "ALERT", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        raise SystemExit(3)

    def fail2(msg: str):
        line = f"ALERT train_rl: {msg}"
        print(line, flush=True)
        try:
            with open(args.out / "ALERT", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass
        raise SystemExit(2)

    def alert(msg: str):
        if is_dist and dist_rank != 0:
            return
        line = f"ALERT train_rl: {msg}"
        print(line, flush=True)
        try:
            with open(args.out / "ALERT", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _any_true(local: bool) -> bool:
        if not is_dist:
            return local
        t = torch.tensor([1 if local else 0], dtype=torch.long, device=dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return bool(t.item())

    def dfail_if_any(local_bad: bool, msg_fn) -> None:
        bad = _any_true(local_bad)
        if bad:
            if dist_rank == 0:
                fail(msg_fn())
            else:
                raise SystemExit(3)

    def check_params_match(tag: str) -> None:
        if not is_dist:
            return
        ok = distmod.checksum_ok(model, dev)
        dfail_if_any(not ok, lambda: f"{tag}: policy parameters differ across ranks")

    qev_bad = 0

    def note_qev(it: int, agg_mean: dict, warm: bool) -> None:
        nonlocal qev_bad
        if args.adv != "vrpo" or warm:
            return
        qev = agg_mean.get("q_ev")
        if qev is not None and qev < -1:
            qev_bad += 1
            if qev_bad >= 5:
                alert(f"iteration {it}: q_ev {qev:.3f} < -1 for 5 consecutive iterations")
                qev_bad = 0
        else:
            qev_bad = 0

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    if args.curric and not args.dags_p > 0:
        fail(f"--curric 1 without --dags-p > 0 (positions are DAGS starts)")
    validate_hint_flags(args, fail)

    hold = set((ROOT / "decks/pool/HOLDOUT").read_text().split()) | {"kewl-tune"}
    pool = sorted((ROOT / "decks/pool").glob("*.ydk"))
    gfiles = sorted(args.gauntlet_decks.glob("*.ydk"))
    drop = set(args.drop_pool or [])
    pool_train = [load_ydk(p) for p in pool if p.stem not in hold | drop]
    if args.extra_pool:
        _have = {(tuple(sorted(d.main)), tuple(sorted(d.extra))) for d in pool_train}
        n0 = len(pool_train)
        for p in args.extra_pool:
            if p.stem in drop:
                continue
            d = load_ydk(p)
            k = (tuple(sorted(d.main)), tuple(sorted(d.extra)))
            if k not in _have:
                _have.add(k)
                pool_train.append(d)
        if len(pool_train) == n0:
            fail(f"--extra-pool added no deck ({len(args.extra_pool)} given, all already in the pool)")
        print(f"[decks] --extra-pool: +{len(pool_train) - n0} lists, --drop-pool: {len(drop)} names", flush=True)
    deck_opp_specs: list[dict] = []
    deck_opp_idx: dict[int, str] = {}
    if args.deck_opps is not None:
        if not args.league:
            fail("--deck-opps needs --league 1")
        try:
            deck_opp_specs = json.loads(args.deck_opps.read_text())
        except (OSError, ValueError) as e:
            fail(f"--deck-opps {args.deck_opps}: {e}")
        def _dk(d):
            return (tuple(sorted(d.main)), tuple(sorted(d.extra)))
        have = {_dk(d): j for j, d in enumerate(pool_train)}
        for spec in deck_opp_specs:
            for dp in spec["decks"]:
                d = load_ydk(ROOT / dp)
                j = have.get(_dk(d))
                if j is None:
                    j = len(pool_train)
                    pool_train.append(d)
                    have[_dk(d)] = j
                if deck_opp_idx.get(j, spec["name"]) != spec["name"]:
                    fail(f"--deck-opps: {dp} bound to both {deck_opp_idx[j]} and {spec['name']}")
                deck_opp_idx[j] = spec["name"]
        deck_opp_key = {_dk(pool_train[j]): name for j, name in deck_opp_idx.items()}
        print(f"[deck-opps] {len(deck_opp_specs)} nets, {len(deck_opp_idx)} bound decks of {len(pool_train)} pool decks",
              flush=True)
    seat_n: tuple[int, int] | None = None
    if args.seat_decks is not None:
        if args.extra_pool or deck_opp_specs or args.focus_deck is not None or args.ga_episode_share > 0 \
                or args.dags_p > 0 or args.dags_starts is not None or args.dags_starts2 is not None \
                or args.line_starts is not None:
            fail2("--seat-decks replaces the pool and the deck draw: no --extra-pool / --deck-opps / --focus-deck / "
                  "--ga-episode-share / DAGS or line starts")
        if args.log_games < 1:
            fail2("--seat-decks needs --log-games >= 1 (the per-iteration seat checks read the game records)")
        seat_lists = []
        for d in args.seat_decks:
            fs = sorted(d.glob("*.ydk")) if d.is_dir() else [d]
            if not fs:
                fail2(f"--seat-decks {d}: no .ydk files")
            seat_lists.append([load_ydk(p) for p in fs])
        pool_train = seat_lists[0] + seat_lists[1]
        seat_n = (len(seat_lists[0]), len(seat_lists[1]))
        if dist_rank == 0:
            print(f"[seat-decks] seat 0: {seat_n[0]} lists ({args.seat_decks[0]}), seat 1: {seat_n[1]} lists "
                  f"({args.seat_decks[1]}), learner seat {args.learner_seat}", flush=True)
    train_decks = pool_train + [load_ydk(p) for p in gfiles]
    focus_idx: set[int] | None = None
    if args.focus_deck is not None:
        focus_paths: list[Path] = []
        for p in args.focus_deck:
            if p.is_dir():
                focus_paths.extend(sorted(p.glob("*.ydk")))
            else:
                focus_paths.append(p)
        if not focus_paths:
            fail2(f"--focus-deck: no .ydk files in {args.focus_deck}")
        focus_decks = []
        for p in focus_paths:
            try:
                _d = load_ydk(p)
            except OSError as e:
                fail2(f"--focus-deck {p}: cannot read: {e}")
            if not _d.main:
                fail2(f"--focus-deck {p}: no main-deck cards (unparseable deck)")
            focus_decks.append(_d)
        try:
            train_decks, focus_idx, pool_train, g_decks = apply_focus_deck(
                pool_train, [load_ydk(p) for p in gfiles],
                focus_decks, args.focus_share, args.learner_gauntlet)
        except ValueError as e:
            fail2(str(e))
        if dist_rank == 0:
            n_f = len(focus_idx)
            shown = ", ".join(str(p) for p in focus_paths)
            print(f"[focus] {shown} x{n_f} of {len(train_decks)} seats "
                  f"(share {n_f / len(train_decks):.3f}, target {args.focus_share})", flush=True)
        if deck_opp_specs:
            deck_opp_idx = bind_deck_opps(pool_train, deck_opp_key)
            if dist_rank == 0:
                print(f"[deck-opps] after focus: {len(deck_opp_idx)} bound seats of {len(pool_train)} pool decks", flush=True)
    r = random.Random(1234)
    ev_names = r.sample([p.stem for p in pool if p.stem not in hold], 4) + r.sample(sorted(hold & {p.stem for p in pool}), 4)
    ev_decks = [load_ydk(ROOT / "decks/pool" / f"{n}.ydk") for n in ev_names]
    if args.focus_deck is None:
        g_decks = [load_ydk(p) for p in gfiles]

    a = _run_args(args.init)
    hist, known = int(a.get("hist", 0) or 0), bool(a.get("known", False))
    observable = bool(a.get("observable_history", False))
    emb = dict(np.load(args.emb))
    if args.focus_deck is not None:
        no_text = decks_without_text(focus_decks, emb["codes"])
        if no_text:
            fail2(f"--focus-deck: {len(no_text)} cards have no text in {args.emb}, so the model cannot tell them "
                  f"apart: {no_text}. Build a merged file (scripts/data/embed_cards.py --only-missing, with "
                  f"YGO_EXTRA_CARDS set) and set YGO_EMB to it")
    use_q_policy = args.adv == "vrpo" and not args.priv_critic
    use_q_critic = args.adv == "vrpo" and bool(args.priv_critic)
    model = load_net(args.init, emb, a, value=True, q=use_q_policy).to(dev).eval()
    ref = load_net(args.init, emb, a, value=False).to(dev).eval()
    if args.value_init is not None:
        vs = torch.load(args.value_init, map_location="cpu")
        vs = {k[len("value_head."):]: v.float() for k, v in vs.get("model", vs).items() if k.startswith("value_head.")}
        if not vs:
            fail2(f"--value-init {args.value_init}: no value_head weights")
        model.value_head.load_state_dict(vs)
    for p in ref.parameters():
        p.requires_grad_(False)
    turn_net = None
    if args.turn_window is not None:
        if not args.turn_value.is_file():
            fail2(f"--turn-value {args.turn_value} missing")
        turn_net = load_human_value(args.turn_value, args.emb, dev)
        if dist_rank == 0:
            print(f"[turn-window] turns {args.turn_window[0]}-{args.turn_window[1]}, "
                  f"value {args.turn_value}", flush=True)
    conc_net = None
    if args.conc_shape is not None:
        if not (args.conc_shape / "best.pt").is_file() or not (args.conc_shape / "metrics.jsonl").is_file():
            fail2(f"--conc-shape {args.conc_shape}: best.pt or metrics.jsonl missing")
        conc_net = load_conc_net(args.conc_shape, args.emb, dev)
        if dist_rank == 0:
            print(f"[conc-shape] c {args.conc_coef}, model {args.conc_shape}", flush=True)
    vparams = list(model.value_head.parameters())
    trunk = [p for n, p in model.named_parameters() if not n.startswith("value_head.")]
    _fused = {"fused": True} if args.fused_adam and dev.type == "cuda" else {}
    opt = torch.optim.AdamW([{"params": trunk}, {"params": vparams, "lr": 1e-4}], lr=args.lr,
                            weight_decay=0.0, **_fused)
    if use_q_policy:
        vopt = torch.optim.AdamW(model.q_head.parameters(), lr=3e-4, **_fused)
    else:
        vopt = torch.optim.AdamW(model.value_head.parameters(), lr=args.value_lr, **_fused)
    critic, copt = None, None
    if args.priv_critic:
        critic = load_critic(args.critic_init or args.init, emb, a, q=use_q_critic).to(dev).eval()
        copt = torch.optim.AdamW(critic.parameters(), lr=3e-4, **_fused)
    it0 = 0
    if args.resume is not None:
        rpath = args.resume / "last.pt"
        if not rpath.is_file():
            fail2(f"--resume {args.resume}: no last.pt")
        rck = torch.load(rpath, map_location=dev, weights_only=False)
        if args.priv_critic and "critic" not in rck:
            fail2(f"--resume {rpath}: --priv-critic 1 but the checkpoint has no critic")
        model.load_state_dict(rck["model"])
        opt.load_state_dict(rck["opt"])
        if args.priv_critic:
            assert critic is not None and copt is not None
            critic.load_state_dict(rck["critic"])
            copt.load_state_dict(rck["copt"])
        it0 = int(rck["iter"])
        if it0 <= 0:
            fail2(f"--resume {rpath}: iteration {it0}")
        if args.iters and it0 >= args.iters:
            fail2(f"--resume {rpath}: already at iteration {it0} >= --iters {args.iters}")
        iref = args.resume / f"iter-{it0:04d}.pt"
        if iref.is_file():
            ist = torch.load(iref, map_location=dev, weights_only=False)
            ist = ist.get("model", ist)
            mst = model.state_dict()
            bad = [k for k, v in ist.items() if k in mst and v.is_floating_point()
                   and not torch.allclose(mst[k].float(), v.float(), atol=2e-3, rtol=2e-2)]
            if bad:
                fail2(f"--resume: last.pt (it {it0}) differs from {iref.name} in {len(bad)} tensors, e.g. {bad[0]}")
        isd = ref.state_dict()
        if all(torch.equal(v, isd[k]) for k, v in model.state_dict().items() if k in isd):
            fail2(f"--resume {rpath}: the loaded policy equals --init {args.init}")
        if dist_rank == 0:
            print(f"[resume] {rpath} at iteration {it0}", flush=True)
    if args.adv == "vrpo":
        owner = critic if args.priv_critic else model
        if owner is None or not getattr(owner, "has_q", False):
            fail2("--adv vrpo needs a Q-capable critic "
                  f"({'privileged critic' if args.priv_critic else 'policy net'} built with q=True)")
    if is_dist:
        ddp_kwargs = {"find_unused_parameters": True}
        if dev.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
        model_ddp = DDP(model, **ddp_kwargs)
        critic_ddp = DDP(critic, **ddp_kwargs) if critic is not None else None
        upd_model = model_ddp
        upd_critic = critic_ddp
        if args.compile and dist_rank == 0:
            print("[ddp] --compile skipped under DDP (eager forwards)", flush=True)
    else:
        upd_model = torch.compile(model, dynamic=True) if args.compile else model
        upd_critic = critic

    log = (args.out / "metrics.jsonl").open("a") if dist_rank == 0 else None
    if dist_rank == 0:
        assert log is not None
        arch = {k: a.get(k) for k in ARCH_KEYS}
        log.write(json.dumps({"args": {**arch, "rl": {k: str(v) for k, v in vars(args).items()}}, "eval_decks": ev_names,
                              "train_decks": len(train_decks)}) + "\n")  # fmt: skip
        log.flush()

    engine = Engine()

    def save_critic_pt() -> None:
        if args.priv_critic:
            assert critic is not None
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in critic.state_dict().items()},
                       args.out / "critic.pt")

    def save_last(it: int) -> None:
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "iter": it}
        if args.priv_critic:
            assert critic is not None and copt is not None
            ckpt["critic"] = critic.state_dict()
            ckpt["copt"] = copt.state_dict()
        torch.save(ckpt, args.out / "last.pt")

    def save_snap(it: int) -> None:
        if args.save_every > 0 and it % args.save_every == 0:
            snap = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            torch.save(snap, args.out / f"snap-{it:04d}.pt")

    def save_curriculum() -> None:
        if cur is not None and dist_rank == 0:
            cur.save(args.out / "curriculum.json")

    def evaluate(it: int) -> dict:
        ck = args.out / f"iter-{it:04d}.pt"
        torch.save(policy_state(model), ck)
        save_critic_pt()
        save_curriculum()
        res = run_eval(ck, args.init, args.emb, ev_names, hold, args.gauntlet_decks, args.eval_seeds,
                       args.ga_seeds, args.ga_opps, args.no_ygoagent, args.device, args.threads, it=it,
                       games_dir=args.out / "games" / f"iter-{it:04d}")  # fmt: skip
        print(format_eval_line(res), flush=True)
        log.write(json.dumps(res) + "\n")
        log.flush()
        return res

    asev: AsyncEvaluator | None = None
    recorded: set[int] = set()
    eval_started: set[int] = set()

    def relay(recs: list[dict]) -> None:
        for r in recs:
            print(format_eval_line(r), flush=True)
            log.write(json.dumps(r) + "\n")
            recorded.add(r.get("iter"))
        if recs:
            log.flush()

    def _ddp_sum(vals: list[float]) -> list[float]:
        if not is_dist:
            return list(vals)
        t = torch.tensor(vals, dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
        return [float(x) for x in t.tolist()]

    def _ddp_league_sync(st: dict) -> None:
        if not is_dist or league is None:
            return
        assert league is not None
        distmod.sync_league_ema(league)
        names = sorted(st.get("league", {}))
        if not names:
            return
        games = [float(st["league"][n]["games"]) for n in names]
        wins = [float(st["league"][n]["wr"]) * float(st["league"][n]["games"]) for n in names]
        tot = _ddp_sum(games + wins)
        probs = league.sampling_probs()
        for i, n in enumerate(names):
            g, w = tot[i], tot[len(names) + i]
            st["league"][n] = {"games": int(g), "wr": round(w / max(g, 1), 3),
                               "pfsp_w": round(probs.get(n, 0.0), 4)}

    def _ddp_checks(it: int, st: dict) -> None:
        if not is_dist:
            if league is not None:
                league_fail_checks(it, st, league, args.snap_every, args.league_size, fail)
            priv_fail_checks(it, st, bool(args.priv_critic), fail)
            dags_fail_checks(it, st, args.dags_p, vec, fail)
            start_kind_fail_checks(it, st, start_kinds, args.dags_p, fail)
            ga_fail_checks(it, st, args.learner_gauntlet, args.ga_episode_share, fail)
            return
        msgs: list[str] = []
        if league is not None:
            league_fail_checks(it, st, league, args.snap_every, args.league_size, msgs.append)
        priv_fail_checks(it, st, bool(args.priv_critic), msgs.append)
        dags_fail_checks(it, st, args.dags_p, vec, msgs.append)
        start_kind_fail_checks(it, st, start_kinds, args.dags_p, msgs.append)
        ga_fail_checks(it, st, args.learner_gauntlet, args.ga_episode_share, msgs.append)
        for m in msgs:
            print(f"ALERT train_rl: {m} (rank {dist_rank})", flush=True)
        dfail_if_any(bool(msgs),
                     lambda: f"iteration {it}: fail check triggered on some rank (see logs)")

    if args.eval_mode == "async":
        evals_path = args.out / "evals.jsonl"

        def _eval_cmd(it: int, ckpt: Path) -> list[str]:
            cmd = [sys.executable, str(ROOT / "scripts/eval/eval_ckpt.py"), "--ckpt", str(ckpt),
                   "--init", str(args.init), "--iter", str(it), "--emb", str(args.emb),
                   "--eval-names", ",".join(ev_names), "--gauntlet-decks", str(args.gauntlet_decks),
                   "--eval-seeds", str(args.eval_seeds), "--ga-seeds", str(args.ga_seeds),
                   "--ga-opps", str(args.ga_opps), "--device", str(args.device),
                   "--threads", str(args.eval_threads), "--out", str(evals_path),
                   "--games-dir", str(args.out / "games" / f"iter-{it:04d}")]  # fmt: skip
            if args.no_ygoagent:
                cmd.append("--no-ygoagent")
            return cmd

        asev = AsyncEvaluator(_eval_cmd, args.out)

    cur = None
    hint = None
    starts: list = []
    if dist_rank == 0 and args.resume is None:
        evaluate(0)
        recorded.add(0)
        eval_started.add(0)
    if is_dist:
        distmod.barrier()

    N = args.envs
    vec = VecEnv(engine, train_decks, N, args.threads, seed=seed_rank)
    vec.set_max_decisions(args.max_decisions)
    line_meta = None
    start_kinds: list[str] | None = None
    start_teams: list[int] | None = None
    group_n_dags = 0
    group_n_fresh = 0
    if (args.dags_starts is not None or args.dags_starts2 is not None
            or args.line_starts is not None or args.dags_p > 0 or args.group > 0):
        if args.dags_starts is None and args.dags_starts2 is None and args.line_starts is None \
                and args.group <= 0:
            fail(f"--dags-p {args.dags_p} without --dags-starts/--dags-starts2/--line-starts")
        if args.dags_starts is not None and args.dags_starts2 is not None:
            fail2("--dags-starts and --dags-starts2 are mutually exclusive (--dags-starts2 takes the S1,S2 pair)")
        if not args.dags_p > 0 and args.group <= 0:
            fail("--dags-starts/--dags-starts2/--line-starts with --dags-p 0 (no episode would use them)")

        starts = []
        start_files: list[Path] = []
        try:
            if args.dags_starts2 is not None:
                starts, start_kinds, start_teams, start_files = load_starts_pair(args.dags_starts2)
            elif args.dags_starts is not None:
                starts, start_kinds, start_teams = load_starts_kinds(args.dags_starts)
                start_files = [args.dags_starts]
            if args.line_starts is not None:
                from decklight.rl.lines import load_line_starts

                l_starts, l_meta = load_line_starts(args.line_starts)
                line_meta = [None] * len(starts) + l_meta
                if start_kinds is not None:
                    start_kinds = start_kinds + [None] * len(l_starts)
                    assert start_teams is not None
                    start_teams = start_teams + [0] * len(l_starts)
                starts = starts + l_starts
                start_files = start_files + [args.line_starts]
        except (OSError, ValueError) as e:
            fail(f"cannot load starts ({args.dags_starts or args.dags_starts2}, {args.line_starts}): {e}")
        if int(args.learner_gauntlet) == 0:
            g_mains = {tuple(sorted(d.main)) for d in g_decks}
            n_bad = sum(1 for f in start_files if f is not None
                        for l in Path(f).read_text().splitlines() if l.strip()
                        and any(tuple(sorted(json.loads(l)[k])) in g_mains for k in ("main0", "main1")))
            if n_bad:
                fail(f"starts {start_files}: {n_bad} use a gauntlet deck "
                     f"(overfitting rule, --learner-gauntlet 0)")
        group_n_dags = len(starts)
        plan_rng = np.random.default_rng(seed_rank + 0x4750)
        if args.group > 0:
            from decklight.engine.cpp_env import fresh_start

            n_fresh = max(256, min(4096, 8 * max(1, N // args.group)))
            for _ in range(n_fresh):
                d0 = int(plan_rng.integers(0, len(pool_train)))
                d1 = int(plan_rng.integers(0, len(pool_train)))
                seed = int(plan_rng.integers(0, 1 << 63))
                starts.append(fresh_start(pool_train[d0], pool_train[d1], seed))
            group_n_fresh = n_fresh
            if start_kinds is not None:
                start_kinds = start_kinds + [None] * n_fresh
                assert start_teams is not None
                start_teams = start_teams + [0] * n_fresh
            if dist_rank == 0:
                print(f"[group] {n_fresh} synthetic fresh starts added to {group_n_dags} DAGS starts "
                      f"(G={args.group}, dags_p={args.dags_p})", flush=True)
        vec.set_starts(starts, args.dags_p, seed_rank + 0xDA65)
        if dist_rank == 0:
            kinds = ""
            if start_kinds is not None:
                kinds = f" (s1 {start_kinds.count('s1')}, s2 {start_kinds.count('s2')})"
            print(f"[dags] {len(starts)} starts p={args.dags_p}{kinds}"
                  f"{f' ({sum(m is not None for m in line_meta)} combo-line starts)' if line_meta else ''}", flush=True)

    def prepare_plan() -> None:
        if args.group <= 0:
            return
        plan = build_start_plan(group_n_dags, group_n_fresh, args.rollout + N, args.group,
                                args.dags_p, plan_rng)
        try:
            vec.set_start_plan(plan, args.group)
        except (ValueError, IndexError, RuntimeError) as e:
            fail(f"cannot push the grouped start plan: {e}")
        if dist_rank == 0:
            print(f"[group] start plan: {len(plan) // args.group} groups x {args.group} "
                  f"(dags {group_n_dags}, fresh {group_n_fresh})", flush=True)

    prepare_plan()
    if args.hint_bank is not None:
        from decklight.rl.hints import load_bank
        from decklight.rl.ppo import model_keys

        try:
            bank = load_bank(args.hint_bank, engine, hist, known, tuple(model_keys(hist, known, observable)))
        except ValueError as e:
            fail(f"bad hint bank {args.hint_bank}: {e}")
        hint = {"obs": bank["obs"], "act": bank["act"], "coef": float(args.hint_coef),
                "batch": int(args.hint_batch), "rows": bank["rows"]}
        if dist_rank == 0:
            print(f"[hint] {bank['rows']} games, {bank['n_decisions']} decisions "
                  f"from {args.hint_bank} (coef {args.hint_coef})", flush=True)
    elif args.hint_shards is not None:
        try:
            hsh = load_hint_shards(args.hint_shards, hist, known, observable)
        except (OSError, ValueError) as e:
            fail(f"bad hint shards {args.hint_shards}: {e}")
        hint = {"obs": hsh["obs"], "act": hsh["act"], "equiv": hsh["equiv"],
                "coef": float(args.hint_coef), "batch": int(args.hint_batch), "rows": hsh["rows"]}
        if dist_rank == 0:
            mb = sum(np.asarray(v).nbytes for v in hsh["obs"].values()) / 1e6
            print(f"[hint] {hsh['rows']} shards, {hsh['n_decisions']} human decisions "
                  f"from {args.hint_shards} (coef {args.hint_coef}, set target, {mb:.0f} MB obs)", flush=True)
    cur = None
    if args.curric:
        if "start" not in vec.buf:
            fail("--curric 1 needs buf['start'] (rebuild the C++ env)")
        from decklight.rl.curriculum import PassRate

        bonus = {}
        if args.hint_start_bonus > 0:
            assert hint is not None
            bonus = {s: float(args.hint_start_bonus) for s in bank["start_ids"]
                     if 0 <= s < len(starts)}
        bonus = {2 * s + seat: b for s, b in bonus.items() for seat in (0, 1)}
        cur = PassRate(2 * len(starts), eps=args.curric_eps, min_n=args.curric_min_n,
                       hint_bonus=bonus)
        if args.resume is not None:
            cpath = args.resume / "curriculum.json"
            if not cpath.is_file():
                fail(f"--resume {args.resume}: --curric 1 but no curriculum.json")
            try:
                cur = PassRate.load(cpath)
            except (OSError, ValueError, KeyError) as e:
                fail(f"--resume: cannot load {cpath}: {e}")
            if cur.n_starts != 2 * len(starts) or cur.min_n != args.curric_min_n or cur.eps != args.curric_eps:
                fail(f"--resume: {cpath} has {cur.n_starts} slots, min_n {cur.min_n}, eps {cur.eps}; this run "
                     f"has {2 * len(starts)}, {args.curric_min_n}, {args.curric_eps} (same --dags-starts?)")
            cur.hint_bonus = bonus
            vec.set_start_weights(cur.start_weights())
            if dist_rank == 0:
                s_ = cur.stats()
                print(f"[resume] curriculum seen {s_['seen']} solved {s_['solved']} hopeless {s_['hopeless']}",
                      flush=True)
        if dist_rank == 0:
            print(f"[curric] {len(starts)} starts every={args.curric_every} eps={args.curric_eps} "
                  f"min_n={args.curric_min_n} drop_solved={args.curric_drop_solved} "
                  f"hint_bonus_starts={len(bonus)}", flush=True)
    store = SlotStore(args.store, gather(vec.buf, np.arange(1), hist, known, priv=bool(args.priv_critic), observable=observable),
                      vrpo=(args.adv == "vrpo"))
    if hint is not None:
        if args.hint_shards is not None:
            try:
                check_hint_obs(hint, store)
            except ValueError as e:
                fail(f"--hint-shards {args.hint_shards}: {e}")
        _preload_hint_to_gpu(hint, dev, args.precision, staging)
    turn_keys: list[str] = []
    tw_lo = tw_hi = 0
    if args.turn_window is not None:
        turn_keys = [k for k in (*OBS_KEYS, *OBS_HISTORY_KEYS) if k in store.obs]
        tw_lo, tw_hi = (int(x) for x in args.turn_window)
    if conc_net is not None and (miss := [k for k in CONC_KEYS if k not in store.obs]):
        fail2(f"--conc-shape: the store has no {miss} (the concession model reads {list(CONC_KEYS)})")
    ext_feed = None
    ext_quota = 0
    ext_zero = 0
    ext_last: dict = {}
    if args.ext_dir is not None:
        if args.adv != "gae" or args.priv_critic or hist or known or is_dist:
            fail2("--ext-dir needs --adv gae, no --priv-critic, a hist=0/known=False net, one process")
        ext_feed = ExtFeed(args.ext_dir)
        ext_quota = int(args.rollout * args.ext_share / (1.0 - args.ext_share))
        publish_weights(model, args.ext_dir / "weights.pt", it0)
        print(f"[ext] {args.ext_dir}: quota {ext_quota} samples per iteration, max lag {args.ext_max_lag}; "
              f"weights version {it0} published", flush=True)

    def ext_mix(it: int, finished: list) -> list:
        nonlocal ext_zero, ext_last
        if ext_feed is None:
            return finished
        more: list = []
        est = {"ext_files": 0, "ext_samples": 0, "ext_stale": 0, "ext_wins": 0.0, "ext_backlog": 0}
        t_wait = time.time()
        while True:
            try:
                got, e_st = ext_feed.take(store, ext_quota - est["ext_samples"], it - 1 - args.ext_max_lag, ref, dev)
            except (RuntimeError, MemoryError, OSError, ValueError) as e:
                fail(f"iteration {it}: --ext-dir intake failed: {e}")
            more += got
            for k in ("ext_files", "ext_samples", "ext_stale", "ext_wins"):
                est[k] += e_st[k]
            est["ext_backlog"] = e_st["ext_backlog"]
            if est["ext_samples"] >= ext_quota or time.time() - t_wait > args.ext_wait_s:
                break
            time.sleep(3.0)
        est["ext_wait_s"] = round(time.time() - t_wait, 1)
        ext_zero = ext_zero + 1 if not more else 0
        n = max(est["ext_files"], 1)
        ext_last = {"ext_games": est["ext_files"], "ext_samples": est["ext_samples"],
                    "ext_wr": round(est["ext_wins"] / n, 3), "ext_stale": est["ext_stale"],
                    "ext_backlog": est["ext_backlog"], "ext_wait_s": est["ext_wait_s"]}
        print(f"[ext it {it}] {ext_last}", flush=True)
        if ext_zero >= args.ext_zero_iters:
            fail(f"iteration {it}: --ext-dir gave 0 external episodes for {ext_zero} iterations "
                 f"(stale {est['ext_stale']}, backlog {est['ext_backlog']})")
        return finished + more

    def ext_publish(it: int) -> None:
        if ext_feed is not None:
            publish_weights(model, args.ext_dir / "weights.pt", it)

    actor = critic_actor = None
    col_rng = rng
    if args.overlap:
        actor = copy.deepcopy(model).eval()
        if args.priv_critic:
            assert critic is not None
            critic_actor = copy.deepcopy(critic).eval()
        col_rng = np.random.default_rng(seed_rank + 0x1234)
    ga_start = len(pool_train)
    ga_mixed = int(args.learner_gauntlet) == 0
    if ga_mixed:
        try:
            vec.set_pool_count(len(pool_train))
        except Exception as e:
            fail(f"bad train pool (pool {len(pool_train)} of {len(train_decks)} decks): {e}")
    try:
        vec.set_ga_share(args.ga_episode_share, ga_start, len(g_decks), ga_mixed)
    except Exception as e:
        fail(f"bad gauntlet pool (--ga-episode-share {args.ga_episode_share}, "
             f"ga slice [{ga_start}, {ga_start + len(g_decks)})): {e}")
    if dist_rank == 0:
        print(f"[decks] pool={len(pool_train)} gauntlet slice [{ga_start}, "
              f"{ga_start + len(g_decks)}) learner_gauntlet={args.learner_gauntlet} "
              f"ga_mixed={int(ga_mixed)}", flush=True)
    if seat_n is not None:
        _sr = np.random.default_rng(seed_rank + 0x5EA7)
        _k = SEAT_SCHEDULE_GAMES
        vec.set_schedule(list(zip(_sr.integers(0, seat_n[0], _k).tolist(),
                                  (seat_n[0] + _sr.integers(0, seat_n[1], _k)).tolist(),
                                  _sr.integers(0, 2**62, _k).tolist(), strict=True)))
    if args.ga_episode_share > 0:
        if not args.league:
            fail("--ga-episode-share > 0 needs --league 1 (deck-aware draws live in the league path)")
        if not g_decks:
            fail("--ga-episode-share > 0 needs a non-empty --gauntlet-decks dir")
        if args.p_ygoagent > 0:
            print(f"[league] --ga-episode-share {args.ga_episode_share}: --p-ygoagent "
                  f"{args.p_ygoagent} is inert (ygo-agent share is "
                  f"--ga-episode-share * --ga-ygo-share = "
                  f"{args.ga_episode_share * args.ga_ygo_share:.3f})", flush=True)
    league = None
    ygo_pol = None
    greedy_pol = None
    fixed_nets: dict[str, PolicyNet] = {}
    if args.league:
        from decklight.eval.ygoagent import MODEL_PATH as _YGO_MODEL

        need_ygo = (args.p_ygoagent > 0 and args.p_self < 1 and args.ga_episode_share <= 0) or \
            (args.ga_episode_share > 0 and args.ga_ygo_share > 0)
        if need_ygo and not _YGO_MODEL.is_file():
            fail(f"--league 1 needs the ygo-agent model ({_YGO_MODEL} missing)")
        for spec in args.league_fixed or []:
            if "=" not in spec:
                fail(f"--league-fixed {spec!r}: want name=path")
            name, spath = spec.split("=", 1)
            name, spath = name.strip(), Path(spath)
            if not name:
                fail(f"--league-fixed {spec!r}: empty name")
            if name in fixed_nets:
                fail(f"--league-fixed {name!r} given twice")
            if not spath.is_file():
                fail(f"--league-fixed {name!r}: {spath} missing")
            try:
                fnet = load_opp(spath, emb, a).to(dev).eval()
            except Exception as e:
                fail(f"--league-fixed {name!r}: cannot load {spath} with the --init architecture: {e}")
            for p in fnet.parameters():
                p.requires_grad_(False)
            fixed_nets[name] = fnet
        bound_nets: dict[str, PolicyNet] = {}
        for spec in deck_opp_specs:
            bpath = ROOT / spec["ckpt"]
            try:
                bnet = load_opp(bpath, emb, a).to(dev).eval()
            except Exception as e:
                fail(f"--deck-opps {spec['name']!r}: cannot load {bpath} with the --init architecture: {e}")
            for p_ in bnet.parameters():
                p_.requires_grad_(False)
            bound_nets[spec["name"]] = bnet
        if args.league_greedy_share > 0:
            from decklight.eval.policies import GreedyPolicy

            greedy_pol = GreedyPolicy(seed_rank + 0x617771)
        try:
            league = League(args.p_self, args.p_ygoagent, args.league_size, col_rng,
                            fixed=fixed_nets, p_fixed=args.league_fixed_share,
                            p_greedy=args.league_greedy_share, ga_ygo_share=args.ga_ygo_share,
                            bound=bound_nets)
        except ValueError as e:
            fail2(str(e))
        if args.resume is not None and args.league_size > 0:
            snap_its = [k for k in range(args.snap_every, it0 + 1, args.snap_every)][-args.league_size:]
            for k in snap_its:
                spath = args.resume / f"iter-{k:04d}.pt"
                if not spath.is_file():
                    fail(f"--resume: league snapshot {spath} missing")
                snet = load_net(spath, emb, a, value=False).to(dev).eval()
                for p_ in snet.parameters():
                    p_.requires_grad_(False)
                league.add_snapshot(f"snap:{k}", snet)
            if dist_rank == 0:
                print(f"[resume] league snapshots {[f'snap:{k}' for k in snap_its]}", flush=True)
        if args.p_ygoagent > 0 and args.p_self < 1 and args.ga_episode_share <= 0:
            from decklight.eval.ygoagent import YgoAgentPolicy

            ygo_pol = YgoAgentPolicy(seed=seed_rank + 0x5EED, sample=True, workers=args.ga_workers)
        if args.ga_episode_share > 0 and args.ga_ygo_share > 0:
            from decklight.eval.ygoagent import YgoAgentPolicy

            ygo_pol = YgoAgentPolicy(seed=seed_rank + 0x5EED, sample=True, workers=args.ga_workers)
        if dist_rank == 0:
            print(f"[league] gauntlet slice [{ga_start}, {ga_start + len(g_decks)}) "
                  f"ga_share={args.ga_episode_share} ga_ygo={args.ga_ygo_share} "
                  f"fixed={sorted(fixed_nets)}", flush=True)
    try:
        col = Collector(vec, actor if actor is not None else model, ref, store, hist, known, dev,
                        args.p_bc, args.trunc_reward, args.recv_batch, col_rng, args.precision,
                        league, ygo_pol,
                        critic=(critic_actor if critic_actor is not None else critic),
                        priv_critic=bool(args.priv_critic), adv=args.adv,
                        greedy=greedy_pol, ga_share=args.ga_episode_share,
                        ga_range=(ga_start, len(g_decks)), ga_mixed=ga_mixed, fail=fail,
                        focus_idx=focus_idx, log_games=args.log_games > 0, line_meta=line_meta,
                        win_explore=args.win_explore, isw_floor=args.isw_floor,
                        win_explore_lines_only=bool(args.win_explore_lines_only),
                        deck_opp=deck_opp_idx or None, deck_opp_share=args.deck_opp_share,
                        turn_window=(tw_lo, tw_hi) if args.turn_window is not None else None,
                        learner_seat=args.learner_seat, start_kinds=start_kinds, start_teams=start_teams,
                        grouped=args.group > 0)
    except ValueError as e:
        fail2(str(e))
    curric_pushed = False

    def curric_record(finished, st: dict, it: int) -> None:
        if cur is None:
            return
        assert cur is not None
        fin_starts = st.get("fin_starts", [])
        if len(fin_starts) != len(finished):
            fail(f"iteration {it}: {len(finished)} finished trajectories but "
                 f"{len(fin_starts)} start indices")
        for (_, rew), fst in zip(finished, fin_starts, strict=True):
            fsti = int(fst)
            if fsti < -1 or fsti >= cur.n_starts:
                fail(f"iteration {it}: buf['start'] {fsti} out of range "
                     f"[-1, {cur.n_starts})")
            if fsti >= 0:
                cur.record(fsti, 1.0 if rew > 0 else (0.5 if rew == 0 else 0.0))

    def curric_push(it: int, st: dict) -> None:
        nonlocal curric_pushed
        if cur is None or it % args.curric_every != 0:
            return
        w = cur.start_weights()
        if (not w or any(not np.isfinite(x) for x in w) or not sum(w) > 0.0
                or any(x < 0.0 for x in w)):
            fail(f"iteration {it}: curriculum weights all zero or non-finite")
        try:
            vec.set_start_weights(w)
        except ValueError as e:
            fail(f"iteration {it}: cannot push curriculum weights: {e}")
        curric_pushed = True
        if dist_rank == 0:
            s = cur.stats()
            print(f"[curriculum it {it}] seen {s['seen']}/{s['starts']} "
                  f"trainable {s['trainable']} solved {s['solved']} hopeless {s['hopeless']} "
                  f"ess {s['ess_share']}", flush=True)
        if it == 40:
            n_ready = sum(1 for c in cur.n if c >= cur.min_n)
            n_seen = sum(1 for c in cur.n if c > 0)
            if n_seen and n_ready < 0.05 * n_seen:
                fail(f"iteration {it}: curriculum inert: {n_ready}/{n_seen} seen slots have >= {cur.min_n} "
                     f"games (too many --dags-starts for the run; subsample them)")

    def curric_check_push_seen(it: int, st: dict) -> None:
        if cur is None or not curric_pushed:
            return
        n_dags = sum(1 for f in st.get("fin_starts", []) if int(f) >= 0)
        dfail_if_any(n_dags == 0,
                     lambda: f"iteration {it}: 0 DAGS episodes with a start index >= 0 "
                             f"after the first curriculum push")

    def curric_filter(finished, fin_starts, slots: np.ndarray, adv: np.ndarray, ret: np.ndarray,
                      adv_n: np.ndarray, it: int):
        if cur is None or not args.curric_drop_solved:
            return slots, adv, ret, adv_n, 0
        assert cur is not None
        drop = cur.solved_mask([int(f) for f in fin_starts])
        if not any(drop):
            return slots, adv, ret, adv_n, 0
        keep = np.zeros(len(slots), bool)
        pos = 0
        for (s, _), d in zip(finished, drop, strict=True):
            n = len(s)
            if not d:
                keep[pos:pos + n] = True
            pos += n
        assert pos == len(slots), (pos, len(slots))
        n_drop = len(slots) - int(keep.sum())
        if n_drop >= len(slots):
            fail(f"iteration {it}: curriculum dropped the whole PPO batch "
                 f"({n_drop}/{len(slots)} samples from solved starts)")
        return slots[keep], adv[keep], ret[keep], adv_n[keep], n_drop

    isw_floor_zero_streak = 0

    def seat_check(it: int, st: dict) -> None:
        if seat_n is None:
            return
        left = vec.remaining
        dfail_if_any(left < 4 * N, lambda: f"iteration {it}: --seat-decks schedule nearly used up ({left} games left)")
        gl = [g for g in st.get("games_log", []) if not g["truncated"]]
        bad = [g for g in gl if not (g["deck0"] < seat_n[0] <= g["deck1"])
               or (args.learner_seat is not None and g["learner_seat"] != args.learner_seat)]
        dfail_if_any(not gl or bool(bad), lambda: f"iteration {it}: --seat-decks {len(gl)} games, {len(bad)} with a deck "
                     f"on the wrong seat or the learner off seat {args.learner_seat}")
        won = [g for g in gl if g["winner"] == g["learner_seat"]]
        st["seat_games"] = len(gl)
        st["seat_wr"] = round(len(won) / len(gl), 3)
        st["seat_win_t2"] = round(sum(g["turns"] <= 2 for g in won) / len(gl), 3)

    def win_explore_check(it: int, st: dict) -> None:
        nonlocal isw_floor_zero_streak
        if args.win_explore <= 0.0 or it < 5:
            return
        wr = int(st.get("win_rows", 0))
        isw = float(st.get("isw_mean", 0.0))
        dfail_if_any(wr == 0 or not np.isfinite(isw) or isw <= 0.0 or isw > 1.0,
                     lambda: f"iteration {it}: --win-explore win_rows={wr}, isw_mean={isw:.6g}")
        if args.isw_floor > 0.0:
            share = float(st.get("isw_floored_share", 0.0))
            isw_floor_zero_streak = isw_floor_zero_streak + 1 if share == 0.0 else 0
            dfail_if_any(isw_floor_zero_streak >= 3,
                         lambda: f"iteration {it}: --isw-floor never applied "
                                 f"(isw_floored_share=0 for 3 iterations, win_rows={wr})")

    it, t_train = it0, time.time()
    tot = {"games": 0, "trunc": 0, "decisions": 0}
    if args.overlap:
        t0 = time.time()
        pending = col.collect(args.rollout)
        pending_roll = time.time() - t0
        dfail_if_any(not pending[0], lambda: "iteration 1: collected 0 samples")
        while True:
            it += 1
            t_it = time.time()
            finished, st = pending
            finished = ext_mix(it, finished)
            t_roll = pending_roll
            _ddp_league_sync(st)
            _ddp_checks(it, st)
            win_explore_check(it, st)
            seat_check(it, st)
            curric_record(finished, st, it)
            curric_push(it, st)
            curric_check_push_seen(it, st)
            task = None
            if not (args.iters and it >= args.iters):
                prepare_plan()
                task = CollectTask(col, args.rollout, xfer_stream=staging.h2d_stream).start()
            vrpo_info: dict = {}
            target_stats: dict = {}
            batch_ok = True
            fbound: list = []
            if turn_net is not None:
                fbound = st.get("fin_bound", [])
                if len(fbound) != len(finished):
                    fail(f"iteration {it}: {len(finished)} finished trajectories but "
                         f"{len(fbound)} turn-window boundaries")
            fgroup: list = []
            if args.adv == "grpo":
                fgroup = st.get("fin_group", [])
                if len(fgroup) != len(finished):
                    fail(f"iteration {it}: {len(finished)} finished trajectories but "
                         f"{len(fgroup)} group ids")
            all_slots_pre = np.concatenate([np.array(s, np.int64) for s, _ in finished]) if finished else np.zeros(0, np.int64)
            warm = it <= args.value_warmup
            isw_all = store.isw[all_slots_pre] if (args.win_explore > 0 and len(all_slots_pre)) else None
            pre_bundle = upload_iteration_batch(
                store, all_slots_pre, np.zeros(len(all_slots_pre), np.float32), np.zeros(len(all_slots_pre), np.float32), dev,
                kl_coef=args.kl_coef, precision=args.precision, max_upload_gb=args.max_upload_gb,
                staging=staging, priv_critic=bool(args.priv_critic), isw=isw_all,
            ) if len(all_slots_pre) else None
            obs_gpu_iter = pre_bundle["obs_dev"] if (pre_bundle and pre_bundle["upload_once"]) else None
            rep_sr = None
            if args.repeat_cost > 0:
                try:
                    rep_sr = repeat_rewards_batch(store, finished, args.repeat_cost, target_stats)
                except ValueError as e:
                    fail(f"iteration {it}: --repeat-cost: {e}")
            if conc_net is not None:
                try:
                    rep_sr = add_step_rewards(
                        rep_sr,
                        conc_rewards_batch(store, finished, conc_net, args.conc_coef, dev, target_stats,
                                           obs_gpu=obs_gpu_iter, staging=staging),
                    )
                except (RuntimeError, ValueError) as e:
                    fail(f"iteration {it}: --conc-shape: {e}")
            try:
                if args.adv == "vrpo":
                    slots, adv, ret, adv_n, vrpo_info = vrpo_targets_batch(store, finished, args.lam)
                elif args.adv == "grpo":
                    assert turn_net is not None
                    slots, adv, ret, adv_n = grpo_batch(
                        store, finished, fbound, fgroup,
                        turn_boundary_values(store, fbound, turn_net, turn_keys, dev,
                                             obs_gpu=obs_gpu_iter, staging=staging),
                        tw_lo, tw_hi, target_stats, step_rewards=rep_sr,
                        min_std=args.grpo_min_std, group_size=args.group)
                elif turn_net is not None:
                    slots, adv, ret, adv_n = turn_window_batch(
                        store, finished, fbound,
                        turn_boundary_values(store, fbound, turn_net, turn_keys, dev,
                                             obs_gpu=obs_gpu_iter, staging=staging),
                        args.lam, tw_lo, tw_hi, target_stats, step_rewards=rep_sr)
                else:
                    slots, adv, ret, adv_n = gae_batch(store, finished, args.lam,
                                                       args.shape_opp, target_stats,
                                                       step_rewards=rep_sr)
            except RuntimeError:
                batch_ok = False
                slots = np.zeros(0, np.int64)
                adv = ret = adv_n = np.zeros(0, np.float32)
            if args.adv == "grpo" and int(target_stats.get("grpo_ungrouped", 0)) > 0:
                fail(f"iteration {it}: --adv grpo: {target_stats['grpo_ungrouped']} finished "
                     f"trajectories have no group id (the start plan exhausted)")
            dfail_if_any(not batch_ok, lambda: f"iteration {it}: non-finite Q/Vbar/advantage/return")
            if turn_net is not None:
                dfail_if_any(int(target_stats.get("tw_samples", 0)) == 0,
                             lambda it=it: f"iteration {it}: --turn-window {tw_lo} {tw_hi} "
                             "trained 0 samples")
            if is_dist and args.adv != "grpo":
                _gmean, _gstd, _ = distmod.global_adv_stats(adv, dev)
                adv_n = ((adv - _gmean) / (_gstd + 1e-8)).astype(np.float32)
            else:
                _gstd = float(adv.std())
            if cur is not None and args.curric_drop_solved:
                slots, adv, ret, adv_n, _n_drop = curric_filter(
                    finished, st.get("fin_starts", []), slots, adv, ret, adv_n, it)
                if dist_rank == 0 and _n_drop:
                    print(f"[curriculum it {it}] dropped {_n_drop} solved-start samples", flush=True)
            dfail_if_any(len(slots) == 0, lambda: f"iteration {it}: collected 0 samples")
            adv_keep, adv_thr = None, None
            if args.adv_filter_q > 0 and len(slots):
                adv_keep, adv_thr = adv_filter_keep(adv, args.adv_filter_q, args.adv_filter_min)
                _n_keep = int(adv_keep.sum())
                if _n_keep < 0.01 * len(slots) or _n_keep > 0.99 * len(slots):
                    print(f"ALERT adv_filter: kept {_n_keep} of {len(slots)} samples "
                          f"(thr {adv_thr:.6g})", flush=True)
            isw_np = store.isw[slots] if args.win_explore > 0 else None
            if pre_bundle and pre_bundle["upload_once"] and len(slots) == len(all_slots_pre) and np.array_equal(slots, all_slots_pre):
                pre_bundle["adv_dev"] = staging.upload_tensor("batch_adv", adv_n)
                pre_bundle["ret_dev"] = staging.upload_tensor("batch_ret", ret)
                if adv_keep is not None:
                    pre_bundle["keep_dev"] = staging.upload_tensor("batch_keep", adv_keep)
                if isw_np is not None:
                    pre_bundle["isw_dev"] = staging.upload_tensor("batch_isw", isw_np)
                use_pre = pre_bundle
            else:
                use_pre = None
            upd_ok = True
            upd_err = ""
            try:
                agg_mean, t_update = ppo_update(
                    model, upd_model, opt, vopt, store, slots, adv_n, ret, rng, dev,
                    clip=args.clip, vf_coef=args.vf_coef, kl_coef=args.kl_coef,
                    ent_coef=args.ent_coef, epochs=args.epochs, minibatch=args.minibatch,
                    warm=warm, precision=args.precision, max_upload_gb=args.max_upload_gb,
                    compile=args.compile, critic=critic, copt=copt,
                    priv_critic=bool(args.priv_critic), adv=args.adv, upd_critic=upd_critic,
                    kl_win_mult=args.kl_win_mult,
                    hint=hint, adv_keep=adv_keep, isw=isw_np,
                    staging=staging, preuploaded=use_pre)
            except RuntimeError as e:
                upd_ok = False
                upd_err = f"{type(e).__name__}: {str(e)[:300]}"
                agg_mean, t_update = {}, 0.0
            dfail_if_any(not upd_ok, lambda e=upd_err: f"iteration {it}: update failed ({e})")
            del use_pre, pre_bundle, obs_gpu_iter
            if dev.type == "cuda" and it % 20 == 0:
                staging.clear()
                torch.cuda.empty_cache()
            if is_dist and it == 1:
                check_params_match("iteration 1")
            note_qev(it, agg_mean, warm)
            wait_s = 0.0
            if task is not None:
                t_join = time.time()
                try:
                    pending = task.join()
                except BaseException as e:
                    line = f"ALERT train_rl: overlap collect failed at iteration {it}: {e!r}"
                    print(line, flush=True)
                    try:
                        with open(args.out / "ALERT", "a") as f:
                            f.write(line + "\n")
                    except OSError:
                        pass
                    raise
                wait_s = time.time() - t_join
                pending_roll = task.elapsed
                if not pending[0]:
                    fail(f"iteration {it}: collected 0 samples")
            for s, _ in finished:
                store.release(s)
            ext_publish(it)
            assert actor is not None
            sync_actor(actor, model)
            if critic_actor is not None:
                assert critic is not None
                sync_actor(critic_actor, critic)
            if league is not None:
                league_snapshot(model, league, it, args.snap_every, args.league_size)

            _kl_zero = (not warm and args.kl_coef > 0 and agg_mean.get("kl_bc") is not None
                        and agg_mean["kl_bc"] == 0.0)
            dfail_if_any(_kl_zero,
                         lambda: f"iteration {it}: kl_bc exactly 0.0 with --kl-coef {args.kl_coef}")
            dt = time.time() - t_it
            _sps_local = len(slots) / max(dt, 1e-9)
            if is_dist:
                _lkeys = sorted(agg_mean)
                _lsum = _ddp_sum([float(agg_mean[k]) for k in _lkeys])
                agg_mean = {k: v / dist_world for k, v in zip(_lkeys, _lsum)}
                _cs = _ddp_sum([float(len(slots)), float(st["games"]), float(st["trunc"]),
                                 float(st["decisions"]), float(st["bc_games"]), float(st["bc_wins"]),
                                 float(st["dags_games"]),
                                 float(st["dags_wr"]) * float(st["dags_games"]),
                                 float(np.sum(st["lengths"])) if st["lengths"] else 0.0,
                                 float(len(st["lengths"])), float(ret.sum()) if len(ret) else 0.0,
                                 float(len(ret)), float(st.get("focus_traj", 0)),
                                 float(st.get("focus_traj_n", 0)),
                                 float(st.get("focus_bc_games", 0)),
                                 float(st.get("focus_bc_wins", 0)),
                                 float(st.get("focus_bc_first_games", 0)),
                                 float(st.get("focus_bc_first_wins", 0)),
                                 float(st.get("focus_bc_second_games", 0)),
                                 float(st.get("focus_bc_second_wins", 0)),
                                 float(st.get("focus_value_sse", 0)),
                                 float(st.get("focus_value_n", 0)),
                                 float(st.get("focus_value_open_sse", 0)),
                                 float(st.get("focus_value_open_n", 0)),
                                 float(st.get("focus_dtype_entropy", 0)) * float(st.get("focus_dtype_n", 0)),
                                 float(st.get("focus_dtype_n", 0)),
                                 float(st.get("focus_line_distinct", 0)),
                                 float(st.get("focus_line_top_share", 0)) * float(st.get("focus_line_n", 0)),
                                 float(st.get("focus_line_n", 0))])
                (_g_samples, _g_games, _g_trunc, _g_dec, _g_bcg, _g_bcw, _g_dg, _g_dw,
                 _g_sumlen, _g_nlen, _g_sumret, _g_nret,
                 _g_ft, _g_ftn, _g_fbcg, _g_fbcw,
                 _g_fbc1g, _g_fbc1w, _g_fbc2g, _g_fbc2w,
                 _g_vbrier, _g_vn, _g_vobrier, _g_von,
                 _g_div_num, _g_div_n, _g_lines, _g_top_num, _g_line_n) = _cs
                _g_adv_std, _g_ret_mean = _gstd, _g_sumret / max(_g_nret, 1)
                _g_div = _g_div_num / max(_g_div_n, 1)
                _g_top = _g_top_num / max(_g_line_n, 1)
                _sps_min = distmod.min_scalar(_sps_local, dev)
                _sps_max = distmod.max_scalar(_sps_local, dev)
            else:
                _g_samples, _g_games, _g_trunc, _g_dec = (float(len(slots)), float(st["games"]),
                                                          float(st["trunc"]), float(st["decisions"]))
                _g_bcg, _g_bcw = float(st["bc_games"]), float(st["bc_wins"])
                _g_dg = float(st["dags_games"])
                _g_dw = float(st["dags_wr"]) * float(st["dags_games"])
                _g_adv_std = _gstd
                _g_ret_mean = float(ret.mean()) if len(ret) else 0.0
                _g_sumlen = float(np.sum(st["lengths"])) if st["lengths"] else 0.0
                _g_nlen = float(len(st["lengths"]))
                _g_ft = float(st.get("focus_traj", 0))
                _g_ftn = float(st.get("focus_traj_n", 0))
                _g_fbcg = float(st.get("focus_bc_games", 0))
                _g_fbcw = float(st.get("focus_bc_wins", 0))
                _g_fbc1g = float(st.get("focus_bc_first_games", 0))
                _g_fbc1w = float(st.get("focus_bc_first_wins", 0))
                _g_fbc2g = float(st.get("focus_bc_second_games", 0))
                _g_fbc2w = float(st.get("focus_bc_second_wins", 0))
                _g_vbrier = float(st.get("focus_value_sse", 0))
                _g_vn = float(st.get("focus_value_n", 0))
                _g_vobrier = float(st.get("focus_value_open_sse", 0))
                _g_von = float(st.get("focus_value_open_n", 0))
                _g_div = float(st.get("focus_dtype_entropy", 0))
                _g_div_n = float(st.get("focus_dtype_n", 0))
                _g_lines = float(st.get("focus_line_distinct", 0))
                _g_top = float(st.get("focus_line_top_share", 0))
                _g_line_n = float(st.get("focus_line_n", 0))
                _sps_min = _sps_max = _sps_local
            if focus_idx is not None:
                dfail_if_any(round(_g_fbc1g) + round(_g_fbc2g) != round(_g_fbcg),
                             lambda it=it, a=_g_fbc1g, b=_g_fbc2g, c=_g_fbcg:
                             f"iteration {it}: focus seat split {a:.0f}+{b:.0f} != focus_n_vs_bc {c:.0f}")
            if dist_rank == 0:
                tot["games"] += _g_games
                tot["trunc"] += _g_trunc
                tot["decisions"] += _g_dec
                rec = {
                    "iter": it, "warmup": warm, "samples": _g_samples, "games": _g_games,
                    "trunc_rate": round(_g_trunc / max(_g_games, 1), 3),
                    "mean_game_decisions": round(_g_sumlen / max(_g_nlen, 1), 1),
                    "train_vs_bc_sampled": round(_g_bcw / max(_g_bcg, 1), 3), "bc_games": _g_bcg,
                    "dags_games": _g_dg, "dags_wr": round(_g_dw / max(_g_dg, 1), 3),
                    "dags_bad": st["dags_bad"], **ext_last,
                    **{k: st[k] for k in ("line_games", "line_wr", "line_followed", "line_broken", "line_broken0", "line_completed",
                                          "ga_games", "deck_opp_games", "deck_opp_wr", "seat_games", "seat_wr", "seat_win_t2",
                                          "start_s1_wr", "start_s1_n", "start_s2_wr", "start_s2_n", "fresh_wr", "fresh_n") if k in st},
                    **(focus_log_fields(_g_ft, _g_ftn, _g_fbcg, _g_fbcw,
                                        _g_fbc1g, _g_fbc1w, _g_fbc2g, _g_fbc2w,
                                        _g_vbrier, _g_vn, _g_vobrier, _g_von,
                                        _g_div, _g_lines, _g_top)
                       if focus_idx is not None else {}),
                    **({"curric": cur.stats()} if cur is not None else {}),
                    **({"hint_rows": hint["rows"]} if hint is not None else {}),
                    "adv_std": round(float(_g_adv_std), 3), "ret_mean": round(float(_g_ret_mean), 3),
                    "dps": round(_g_dec / t_roll), "rollout_s": round(t_roll, 1), "iter_s": round(dt, 1),
                    "t_env": round(st["t_env"], 1), "t_fwd": round(st["t_fwd"], 1),
                    "update_s": round(t_update, 1), "sps": round(_g_samples / dt, 1),
                    "store_free": store.free, "hours": round((time.time() - t_train) / 3600, 3),
                    "overlap": True, "wait_s": round(wait_s, 2),
                    **({"world_size": dist_world, "sps_min": round(_sps_min, 1),
                        "sps_max": round(_sps_max, 1)} if is_dist else {}),
                    **({"vbar_mean": round(vrpo_info["vbar_mean"], 4),
                        "adv_diff": round(vrpo_info["adv_diff"], 4)} if vrpo_info else {}),
                    **({"league": st["league"], "t_ga": round(st["t_ga"], 1)} if league is not None else {}),
                    **{k: st[k] for k in (
                        "win_rows", "win_explored", "win_act_argmax", "isw_mean",
                        "isw_floored_mean", "isw_floored_share") if k in st},
                    **target_stats,
                    **{k: round(v, 4) for k, v in agg_mean.items()},
                    **({"adv_keep": round(float(adv_keep.mean()), 4),
                        "adv_thr": round(float(adv_thr), 4)} if adv_keep is not None else {}),
                }  # fmt: skip
                print(json.dumps(rec), flush=True)
                if league is not None:
                    print(league_line(it, st), flush=True)
                assert log is not None
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if args.log_games > 0:
                    _n_log = log_game_records(st.get("games_log", []), args.out / "train_games",
                                              it, args.log_games, rng)
                    print(f"[games it {it}] logged {_n_log} replayable episodes", flush=True)
                save_snap(it)
            if focus_idx is not None and it >= 2:
                _fshare = _g_ft / max(_g_ftn, 1)
                dfail_if_any(_fshare < args.focus_share / 2,
                             lambda it=it, _fshare=_fshare: f"iteration {it}: "
                                     f"focus_seat_share {_fshare:.3f} < F/2 ({args.focus_share / 2:.3f})")
            _local_done = (time.time() - t_train) / 3600 >= args.hours or (args.iters and it >= args.iters)
            out_of_time = distmod.bcast_flag(_local_done if dist_rank == 0 else False)
            if args.eval_mode == "async" and dist_rank == 0:
                assert asev is not None
                relay(asev.poll())
            if it % args.eval_every == 0 or out_of_time:
                if is_dist:
                    check_params_match(f"eval it {it}")
                if dist_rank == 0:
                    save_last(it)
                    save_curriculum()
                    if args.eval_mode == "sync":
                        evaluate(it)
                        recorded.add(it)
                        eval_started.add(it)
                    else:
                        assert asev is not None
                        ck = args.out / f"iter-{it:04d}.pt"
                        torch.save(policy_state(model), ck)
                        save_critic_pt()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        if asev.maybe_start(it, ck):
                            eval_started.add(it)
                        else:
                            print(f"[eval it {it}] skipped (previous eval running)", flush=True)
                if is_dist and args.eval_mode == "sync":
                    distmod.barrier()
            if out_of_time:
                if task is not None:
                    for s, _ in pending[0]:
                        store.release(s)
                if args.eval_mode == "async" and dist_rank == 0:
                    assert asev is not None
                    relay(asev.poll())
                    relay(asev.wait())
                    if it not in recorded and it not in eval_started:
                        evaluate(it)
                        recorded.add(it)
                        eval_started.add(it)
                break
    grpo_pending = (GrpoPendingGroups(args.grpo_max_age, args.group)
                    if args.adv == "grpo" else None)
    while not args.overlap:
        it += 1
        if it > 1:
            prepare_plan()
        t_it = time.time()
        if grpo_pending is not None:
            finished, st = col.collect(args.rollout, min_complete_groups=1,
                                       group_size=args.group,
                                       pending_counts=grpo_pending.counts(it))
        else:
            finished, st = col.collect(args.rollout)
        t_roll = time.time() - t_it
        dfail_if_any(not finished, lambda: f"iteration {it}: collected 0 samples")
        finished = ext_mix(it, finished)
        _ddp_league_sync(st)
        _ddp_checks(it, st)
        win_explore_check(it, st)
        seat_check(it, st)
        curric_record(finished, st, it)
        curric_push(it, st)
        curric_check_push_seen(it, st)

        vrpo_info2: dict = {}
        target_stats2: dict = {}
        batch_ok2 = True
        grpo_used2: list[dict] = []
        grpo_expired2: list[dict] = []
        fbound2: list = []
        if turn_net is not None:
            fbound2 = st.get("fin_bound", [])
            if len(fbound2) != len(finished):
                fail(f"iteration {it}: {len(finished)} finished trajectories but "
                     f"{len(fbound2)} turn-window boundaries")
        fgroup2: list = []
        if args.adv == "grpo":
            fgroup2 = st.get("fin_group", [])
            if len(fgroup2) != len(finished):
                fail(f"iteration {it}: {len(finished)} finished trajectories but "
                     f"{len(fgroup2)} group ids")
        all_slots_pre2 = np.concatenate([np.array(s, np.int64) for s, _ in finished]) if finished else np.zeros(0, np.int64)
        warm = it <= args.value_warmup
        isw_all2 = store.isw[all_slots_pre2] if (args.win_explore > 0 and len(all_slots_pre2)) else None
        pre_bundle2 = upload_iteration_batch(
            store, all_slots_pre2, np.zeros(len(all_slots_pre2), np.float32), np.zeros(len(all_slots_pre2), np.float32), dev,
            kl_coef=args.kl_coef, precision=args.precision, max_upload_gb=args.max_upload_gb,
            staging=staging, priv_critic=bool(args.priv_critic), isw=isw_all2,
        ) if len(all_slots_pre2) else None
        obs_gpu_iter2 = pre_bundle2["obs_dev"] if (pre_bundle2 and pre_bundle2["upload_once"]) else None
        rep_sr2 = None
        if args.repeat_cost > 0:
            try:
                rep_sr2 = repeat_rewards_batch(store, finished, args.repeat_cost, target_stats2)
            except ValueError as e:
                fail(f"iteration {it}: --repeat-cost: {e}")
        if conc_net is not None:
            try:
                rep_sr2 = add_step_rewards(
                    rep_sr2,
                    conc_rewards_batch(store, finished, conc_net, args.conc_coef, dev, target_stats2,
                                       obs_gpu=obs_gpu_iter2, staging=staging),
                )
            except (RuntimeError, ValueError) as e:
                fail(f"iteration {it}: --conc-shape: {e}")
        try:
            if args.adv == "vrpo":
                slots, adv, ret, adv_n, vrpo_info2 = vrpo_targets_batch(store, finished, args.lam)
            elif args.adv == "grpo":
                assert turn_net is not None and grpo_pending is not None
                vb2 = turn_boundary_values(store, fbound2, turn_net, turn_keys, dev,
                                           obs_gpu=obs_gpu_iter2, staging=staging)
                records = [{
                    "slots": s, "rew": float(rew), "bound": entry, "gid": int(fgroup2[j]),
                    "sr": None if rep_sr2 is None else rep_sr2[j],
                    "vb": {int(b): float(vb2[int(b)]) for b, _sign in entry if int(b) >= 0},
                } for j, ((s, rew), entry) in enumerate(zip(finished, fbound2, strict=True))]
                try:
                    grpo_used2, grpo_expired2, pstats = grpo_pending.add(records, it)
                except RuntimeError as e:
                    fail(f"iteration {it}: --adv grpo: {e}")
                target_stats2.update(pstats)
                if grpo_used2:
                    used_vb: dict[int, float] = {}
                    for rec in grpo_used2:
                        used_vb.update(rec["vb"])
                    slots, adv, ret, adv_n = grpo_batch(
                        store,
                        [(rec["slots"], rec["rew"]) for rec in grpo_used2],
                        [rec["bound"] for rec in grpo_used2],
                        [rec["gid"] for rec in grpo_used2], used_vb,
                        tw_lo, tw_hi, target_stats2,
                        step_rewards=None if rep_sr2 is None
                        else [rec["sr"] for rec in grpo_used2],
                        min_std=args.grpo_min_std, group_size=args.group)
                else:
                    slots = np.zeros(0, np.int64)
                    adv = ret = adv_n = np.zeros(0, np.float32)
                target_stats2.update(pstats)
            elif turn_net is not None:
                slots, adv, ret, adv_n = turn_window_batch(
                    store, finished, fbound2,
                    turn_boundary_values(store, fbound2, turn_net, turn_keys, dev,
                                         obs_gpu=obs_gpu_iter2, staging=staging),
                    args.lam, tw_lo, tw_hi, target_stats2, step_rewards=rep_sr2)
            else:
                slots, adv, ret, adv_n = gae_batch(store, finished, args.lam,
                                                   args.shape_opp, target_stats2,
                                                   step_rewards=rep_sr2)
        except RuntimeError:
            batch_ok2 = False
            slots = np.zeros(0, np.int64)
            adv = ret = adv_n = np.zeros(0, np.float32)
        if args.adv == "grpo" and int(target_stats2.get("grpo_ungrouped", 0)) > 0:
            fail(f"iteration {it}: --adv grpo: {target_stats2['grpo_ungrouped']} finished "
                 f"trajectories have no group id (the start plan exhausted)")
        if grpo_pending is not None:
            dfail_if_any(not grpo_used2,
                         lambda it=it, n=target_stats2.get("grpo_pending_traj", 0):
                         f"iteration {it}: --adv grpo: no group completed this collect "
                         f"({n} trajectories still pending)")
        dfail_if_any(not batch_ok2, lambda: f"iteration {it}: non-finite Q/Vbar/advantage/return")
        if turn_net is not None:
            dfail_if_any(int(target_stats2.get("tw_samples", 0)) == 0,
                         lambda it=it: f"iteration {it}: --turn-window {tw_lo} {tw_hi} "
                         "trained 0 samples")
        if is_dist and args.adv != "grpo":
            _gmean2, _gstd2, _ = distmod.global_adv_stats(adv, dev)
            adv_n = ((adv - _gmean2) / (_gstd2 + 1e-8)).astype(np.float32)
        else:
            _gstd2 = float(adv.std())
        if cur is not None and args.curric_drop_solved:
            slots, adv, ret, adv_n, _n_drop = curric_filter(
                finished, st.get("fin_starts", []), slots, adv, ret, adv_n, it)
            if dist_rank == 0 and _n_drop:
                print(f"[curriculum it {it}] dropped {_n_drop} solved-start samples", flush=True)
        dfail_if_any(len(slots) == 0, lambda: f"iteration {it}: collected 0 samples")
        adv_keep, adv_thr = None, None
        if args.adv_filter_q > 0 and len(slots):
            adv_keep, adv_thr = adv_filter_keep(adv, args.adv_filter_q, args.adv_filter_min)
            _n_keep = int(adv_keep.sum())
            if _n_keep < 0.01 * len(slots) or _n_keep > 0.99 * len(slots):
                print(f"ALERT adv_filter: kept {_n_keep} of {len(slots)} samples "
                      f"(thr {adv_thr:.6g})", flush=True)
        isw_np = store.isw[slots] if args.win_explore > 0 else None
        if pre_bundle2 and pre_bundle2["upload_once"] and len(slots) == len(all_slots_pre2) and np.array_equal(slots, all_slots_pre2):
            pre_bundle2["adv_dev"] = staging.upload_tensor("batch_adv", adv_n)
            pre_bundle2["ret_dev"] = staging.upload_tensor("batch_ret", ret)
            if adv_keep is not None:
                pre_bundle2["keep_dev"] = staging.upload_tensor("batch_keep", adv_keep)
            if isw_np is not None:
                pre_bundle2["isw_dev"] = staging.upload_tensor("batch_isw", isw_np)
            use_pre2 = pre_bundle2
        else:
            use_pre2 = None
        upd_ok2 = True
        upd_err2 = ""
        try:
            agg_mean, t_update = ppo_update(
                model, upd_model, opt, vopt, store, slots, adv_n, ret, rng, dev,
                clip=args.clip, vf_coef=args.vf_coef, kl_coef=args.kl_coef,
                ent_coef=args.ent_coef, epochs=args.epochs, minibatch=args.minibatch,
                warm=warm, precision=args.precision, max_upload_gb=args.max_upload_gb,
                compile=args.compile, critic=critic, copt=copt,
                priv_critic=bool(args.priv_critic), adv=args.adv, upd_critic=upd_critic,
                hint=hint, adv_keep=adv_keep, isw=isw_np, kl_win_mult=args.kl_win_mult,
                staging=staging, preuploaded=use_pre2)
        except RuntimeError as e:
            upd_ok2 = False
            upd_err2 = f"{type(e).__name__}: {str(e)[:300]}"
            agg_mean, t_update = {}, 0.0
        dfail_if_any(not upd_ok2, lambda e=upd_err2: f"iteration {it}: update failed ({e})")
        del use_pre2, pre_bundle2, obs_gpu_iter2
        if dev.type == "cuda" and it % 20 == 0:
            staging.clear()
            torch.cuda.empty_cache()
        if is_dist and it == 1:
            check_params_match("iteration 1")
        note_qev(it, agg_mean, warm)
        if grpo_pending is not None:
            for rec in grpo_used2 + grpo_expired2:
                store.release(rec["slots"])
        else:
            for s, _ in finished:
                store.release(s)
        ext_publish(it)
        if league is not None:
            league_snapshot(model, league, it, args.snap_every, args.league_size)

        _kl_zero2 = (not warm and args.kl_coef > 0 and agg_mean.get("kl_bc") is not None
                     and agg_mean["kl_bc"] == 0.0)
        dfail_if_any(_kl_zero2,
                     lambda: f"iteration {it}: kl_bc exactly 0.0 with --kl-coef {args.kl_coef}")
        dt = time.time() - t_it
        _sps_local2 = len(slots) / max(dt, 1e-9)
        if is_dist:
            _lkeys2 = sorted(agg_mean)
            _lsum2 = _ddp_sum([float(agg_mean[k]) for k in _lkeys2])
            agg_mean = {k: v / dist_world for k, v in zip(_lkeys2, _lsum2)}
            _cs2 = _ddp_sum([float(len(slots)), float(st["games"]), float(st["trunc"]),
                              float(st["decisions"]), float(st["bc_games"]), float(st["bc_wins"]),
                              float(st["dags_games"]),
                              float(st["dags_wr"]) * float(st["dags_games"]),
                              float(np.sum(st["lengths"])) if st["lengths"] else 0.0,
                              float(len(st["lengths"])), float(ret.sum()) if len(ret) else 0.0,
                              float(len(ret)), float(st.get("focus_traj", 0)),
                              float(st.get("focus_traj_n", 0)),
                              float(st.get("focus_bc_games", 0)),
                              float(st.get("focus_bc_wins", 0)),
                              float(st.get("focus_bc_first_games", 0)),
                              float(st.get("focus_bc_first_wins", 0)),
                              float(st.get("focus_bc_second_games", 0)),
                              float(st.get("focus_bc_second_wins", 0)),
                              float(st.get("focus_value_sse", 0)),
                              float(st.get("focus_value_n", 0)),
                              float(st.get("focus_value_open_sse", 0)),
                              float(st.get("focus_value_open_n", 0)),
                              float(st.get("focus_dtype_entropy", 0)) * float(st.get("focus_dtype_n", 0)),
                              float(st.get("focus_dtype_n", 0)),
                              float(st.get("focus_line_distinct", 0)),
                              float(st.get("focus_line_top_share", 0)) * float(st.get("focus_line_n", 0)),
                              float(st.get("focus_line_n", 0))])
            (_g_samples, _g_games, _g_trunc, _g_dec, _g_bcg, _g_bcw, _g_dg, _g_dw,
             _g_sumlen, _g_nlen, _g_sumret, _g_nret,
             _g_ft, _g_ftn, _g_fbcg, _g_fbcw,
             _g_fbc1g, _g_fbc1w, _g_fbc2g, _g_fbc2w,
             _g_vbrier, _g_vn, _g_vobrier, _g_von,
             _g_div_num2, _g_div_n2, _g_lines2, _g_top_num2, _g_line_n2) = _cs2
            _g_adv_std, _g_ret_mean = _gstd2, _g_sumret / max(_g_nret, 1)
            _g_div2 = _g_div_num2 / max(_g_div_n2, 1)
            _g_top2 = _g_top_num2 / max(_g_line_n2, 1)
            _sps_min = distmod.min_scalar(_sps_local2, dev)
            _sps_max = distmod.max_scalar(_sps_local2, dev)
        else:
            _g_samples, _g_games, _g_trunc, _g_dec = (float(len(slots)), float(st["games"]),
                                                      float(st["trunc"]), float(st["decisions"]))
            _g_bcg, _g_bcw = float(st["bc_games"]), float(st["bc_wins"])
            _g_dg = float(st["dags_games"])
            _g_dw = float(st["dags_wr"]) * float(st["dags_games"])
            _g_adv_std = _gstd2
            _g_ret_mean = float(ret.mean()) if len(ret) else 0.0
            _g_sumlen = float(np.sum(st["lengths"])) if st["lengths"] else 0.0
            _g_nlen = float(len(st["lengths"]))
            _g_ft = float(st.get("focus_traj", 0))
            _g_ftn = float(st.get("focus_traj_n", 0))
            _g_fbcg = float(st.get("focus_bc_games", 0))
            _g_fbcw = float(st.get("focus_bc_wins", 0))
            _g_fbc1g = float(st.get("focus_bc_first_games", 0))
            _g_fbc1w = float(st.get("focus_bc_first_wins", 0))
            _g_fbc2g = float(st.get("focus_bc_second_games", 0))
            _g_fbc2w = float(st.get("focus_bc_second_wins", 0))
            _g_vbrier = float(st.get("focus_value_sse", 0))
            _g_vn = float(st.get("focus_value_n", 0))
            _g_vobrier = float(st.get("focus_value_open_sse", 0))
            _g_von = float(st.get("focus_value_open_n", 0))
            _g_div2 = float(st.get("focus_dtype_entropy", 0))
            _g_lines2 = float(st.get("focus_line_distinct", 0))
            _g_top2 = float(st.get("focus_line_top_share", 0))
            _sps_min = _sps_max = _sps_local2
        if focus_idx is not None:
            dfail_if_any(round(_g_fbc1g) + round(_g_fbc2g) != round(_g_fbcg),
                         lambda it=it, a=_g_fbc1g, b=_g_fbc2g, c=_g_fbcg:
                         f"iteration {it}: focus seat split {a:.0f}+{b:.0f} != focus_n_vs_bc {c:.0f}")
        if dist_rank == 0:
            tot["games"] += _g_games
            tot["trunc"] += _g_trunc
            tot["decisions"] += _g_dec
            rec = {
                "iter": it, "warmup": warm, "samples": _g_samples, "games": _g_games,
                "trunc_rate": round(_g_trunc / max(_g_games, 1), 3),
                "mean_game_decisions": round(_g_sumlen / max(_g_nlen, 1), 1),
                "train_vs_bc_sampled": round(_g_bcw / max(_g_bcg, 1), 3), "bc_games": _g_bcg,
                "dags_games": _g_dg, "dags_wr": round(_g_dw / max(_g_dg, 1), 3),
                "dags_bad": st["dags_bad"], **ext_last,
                **{k: st[k] for k in ("line_games", "line_wr", "line_followed", "line_broken", "line_broken0", "line_completed",
                                      "ga_games", "deck_opp_games", "deck_opp_wr", "seat_games", "seat_wr", "seat_win_t2",
                                      "start_s1_wr", "start_s1_n", "start_s2_wr", "start_s2_n", "fresh_wr", "fresh_n") if k in st},
                **(focus_log_fields(_g_ft, _g_ftn, _g_fbcg, _g_fbcw,
                                   _g_fbc1g, _g_fbc1w, _g_fbc2g, _g_fbc2w,
                                   _g_vbrier, _g_vn, _g_vobrier, _g_von,
                                   _g_div2, _g_lines2, _g_top2)
                   if focus_idx is not None else {}),
                **({"curric": cur.stats()} if cur is not None else {}),
                **({"hint_rows": hint["rows"]} if hint is not None else {}),
                "adv_std": round(float(_g_adv_std), 3), "ret_mean": round(float(_g_ret_mean), 3),
                "dps": round(_g_dec / t_roll), "rollout_s": round(t_roll, 1), "iter_s": round(dt, 1),
                "t_env": round(st["t_env"], 1), "t_fwd": round(st["t_fwd"], 1),
                "update_s": round(t_update, 1), "sps": round(_g_samples / dt, 1),
                "store_free": store.free, "hours": round((time.time() - t_train) / 3600, 3),
                **({"world_size": dist_world, "sps_min": round(_sps_min, 1),
                    "sps_max": round(_sps_max, 1)} if is_dist else {}),
                **({"vbar_mean": round(vrpo_info2["vbar_mean"], 4),
                    "adv_diff": round(vrpo_info2["adv_diff"], 4)} if vrpo_info2 else {}),
                **({"league": st["league"], "t_ga": round(st["t_ga"], 1)} if league is not None else {}),
                **{k: st[k] for k in (
                    "win_rows", "win_explored", "win_act_argmax", "isw_mean",
                    "isw_floored_mean", "isw_floored_share") if k in st},
                **target_stats2,
                **{k: round(v, 4) for k, v in agg_mean.items()},
                **({"adv_keep": round(float(adv_keep.mean()), 4),
                    "adv_thr": round(float(adv_thr), 4)} if adv_keep is not None else {}),
            }  # fmt: skip
            print(json.dumps(rec), flush=True)
            if league is not None:
                print(league_line(it, st), flush=True)
            assert log is not None
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if args.log_games > 0:
                _n_log2 = log_game_records(st.get("games_log", []), args.out / "train_games",
                                           it, args.log_games, rng)
                print(f"[games it {it}] logged {_n_log2} replayable episodes", flush=True)
            save_snap(it)
        if focus_idx is not None and it >= 2:
            _fshare2 = _g_ft / max(_g_ftn, 1)
            dfail_if_any(_fshare2 < args.focus_share / 2,
                         lambda it=it, _fshare2=_fshare2: f"iteration {it}: "
                                 f"focus_seat_share {_fshare2:.3f} < F/2 ({args.focus_share / 2:.3f})")
        _local_done2 = (time.time() - t_train) / 3600 >= args.hours or (args.iters and it >= args.iters)
        out_of_time = distmod.bcast_flag(_local_done2 if dist_rank == 0 else False)
        if args.eval_mode == "async" and dist_rank == 0:
            assert asev is not None
            relay(asev.poll())
        if it % args.eval_every == 0 or out_of_time:
            if is_dist:
                check_params_match(f"eval it {it}")
            if dist_rank == 0:
                save_last(it)
                save_curriculum()
                if args.eval_mode == "sync":
                    evaluate(it)
                    recorded.add(it)
                    eval_started.add(it)
                else:
                    assert asev is not None
                    ck = args.out / f"iter-{it:04d}.pt"
                    torch.save(policy_state(model), ck)
                    save_critic_pt()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if asev.maybe_start(it, ck):
                        eval_started.add(it)
                    else:
                        print(f"[eval it {it}] skipped (previous eval running)", flush=True)
            if is_dist and args.eval_mode == "sync":
                distmod.barrier()
        if out_of_time:
            if args.eval_mode == "async" and dist_rank == 0:
                assert asev is not None
                relay(asev.poll())
                relay(asev.wait())
                if it not in recorded and it not in eval_started:
                    evaluate(it)
                    recorded.add(it)
                    eval_started.add(it)
            break
    if dist_rank == 0:
        print(f"done: {it} iterations, {tot['games']} games, {tot['decisions']} decisions, "
              f"{(time.time() - t_start) / 3600:.2f} h", flush=True)  # fmt: skip
        alive = [f"{t.name}{'' if t.daemon else ' (non-daemon)'}" for t in threading.enumerate()
                 if t is not threading.main_thread()]
        print(f"threads alive at exit: {alive}", flush=True)
    distmod.teardown()


if __name__ == "__main__":
    main()
