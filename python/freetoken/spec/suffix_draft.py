"""Zero-VRAM host-RAM Suffix Automaton (SAM) drafter for opt-in hybrid MTP+Suffix speculation.

Request-local only: each active request maintains its own online Suffix Automaton
over its committed token history (prompt + generated tokens, including the current
pending token on CPU in ``req.input_ids``). Never shares raw tokens across requests
or clients, never triggers GPU-to-CPU syncs, and stays strictly opt-in behind
``FREETOKEN_SPEC_SUFFIX_DRAFT=1``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence

from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.core import Req

logger = init_logger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}


@dataclass
class SuffixRequestStats:
    queries: int = 0
    hits: int = 0
    tokens_indexed: int = 0
    build_ms: float = 0.0
    query_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.queries) if self.queries > 0 else 0.0


class TokenSuffixAutomaton:
    """Online Suffix Automaton over integer token IDs with O(1) amortized append and
    O(hops) longest-suffix continuation lookup.

    Tracks earliest (``first_pos``) and two most recent (``last_pos``, ``prev_pos``)
    end positions per equivalence class so queries prefer recent occurrences while
    strictly excluding self-matches and requiring a complete historical k-token
    continuation.
    """

    __slots__ = (
        "max_tokens",
        "tokens",
        "next_trans",
        "link",
        "length",
        "first_pos",
        "last_pos",
        "prev_pos",
        "last",
    )

    def __init__(self, max_tokens: int = 65536) -> None:
        self.max_tokens = max(256, int(max_tokens))
        self.tokens: List[int] = []
        self._reset_states()

    def _reset_states(self) -> None:
        self.next_trans: List[dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.first_pos: List[int] = [-1]
        self.last_pos: List[int] = [-1]
        self.prev_pos: List[int] = [-1]
        self.last: int = 0

    def _extend_one(self, token: int, pos: int) -> None:
        next_trans = self.next_trans
        link = self.link
        length = self.length
        first_pos = self.first_pos
        last_pos = self.last_pos
        prev_pos = self.prev_pos

        cur = len(next_trans)
        next_trans.append({})
        link.append(0)
        length.append(length[self.last] + 1)
        first_pos.append(pos)
        last_pos.append(pos)
        prev_pos.append(-1)

        p = self.last
        while p != -1 and token not in next_trans[p]:
            next_trans[p][token] = cur
            p = link[p]

        if p == -1:
            link[cur] = 0
        else:
            q = next_trans[p][token]
            if length[p] + 1 == length[q]:
                target = q
            else:
                clone = len(next_trans)
                next_trans.append(next_trans[q].copy())
                link.append(link[q])
                length.append(length[p] + 1)
                first_pos.append(first_pos[q])
                last_pos.append(last_pos[q])
                prev_pos.append(prev_pos[q])
                while p != -1 and next_trans[p].get(token) == q:
                    next_trans[p][token] = clone
                    p = link[p]
                link[q] = clone
                target = clone
            link[cur] = target
            if target > 0 and last_pos[target] != pos:
                prev_pos[target] = last_pos[target]
                last_pos[target] = pos

        self.last = cur

    def _compact_if_needed(self) -> None:
        if len(self.tokens) <= self.max_tokens:
            return
        keep = self.max_tokens // 2
        tail = self.tokens[-keep:]
        self.tokens = []
        self._reset_states()
        self.extend_many(tail)

    def extend(self, token: int) -> None:
        pos = len(self.tokens)
        self.tokens.append(token)
        self._extend_one(token, pos)
        if len(self.tokens) > self.max_tokens:
            self._compact_if_needed()

    def extend_many(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        if len(self.tokens) + len(new_tokens) > self.max_tokens:
            combined = self.tokens + list(new_tokens)
            # Leave ~half a window of headroom so subsequent small appends do not
            # trigger a full rebuild on every decode step.
            half = max(128, self.max_tokens // 2)
            keep = min(self.max_tokens, max(half, len(new_tokens)))
            tail = combined[-keep:]
            self.tokens = []
            self._reset_states()
            for pos, tok in enumerate(tail):
                self.tokens.append(tok)
                self._extend_one(tok, pos)
            return
        base = len(self.tokens)
        self.tokens.extend(new_tokens)
        for offset, tok in enumerate(new_tokens):
            self._extend_one(tok, base + offset)

    def query(self, k: int, min_match: int = 10, max_hops: int = 32) -> tuple[int, List[int]] | None:
        """Return ``(match_len, continuation[0:k])`` for the longest historical suffix
        of length >= ``min_match`` with a complete k-token continuation, or ``None``.

        Strictly excludes the current end position (no self-match) and requires
        ``cand + k <= pos`` so all ``k`` draft tokens are already committed in history.
        """
        n = len(self.tokens)
        if k <= 0 or n < min_match + k:
            return None
        pos = n - 1
        u = self.link[self.last]
        hops = 0
        link = self.link
        length = self.length
        last_pos = self.last_pos
        prev_pos = self.prev_pos
        first_pos = self.first_pos
        tokens = self.tokens

        while u > 0 and length[u] >= min_match and hops < max_hops:
            hops += 1
            for cand in (last_pos[u], prev_pos[u], first_pos[u]):
                if 0 <= cand < pos and cand + k <= pos:
                    return length[u], tokens[cand + 1 : cand + 1 + k]
            u = link[u]
        return None


class RequestSuffixCache:
    """Request-local Suffix Automaton manager wired into ``MTPProposer``.

    Keyed by ``req.table_idx`` with ``req.uid`` validation so table reuse or aborts
    never leak tokens across requests.
    """

    def __init__(self, *, min_match: int = 10, max_tokens: int = 65536) -> None:
        self.min_match = max(2, int(min_match))
        self.max_tokens = max(256, int(max_tokens))
        # table_idx -> (uid, indexed_len_in_req, sam, stats)
        self._entries: dict[int, tuple[int, int, TokenSuffixAutomaton, SuffixRequestStats]] = {}
        self.total_queries = 0
        self.total_hits = 0
        self.total_build_ms = 0.0
        self.total_query_ms = 0.0

    @classmethod
    def from_env(cls) -> RequestSuffixCache | None:
        raw = os.environ.get("FREETOKEN_SPEC_SUFFIX_DRAFT", "0").strip().lower()
        if raw not in _TRUTHY:
            return None

        # Safety guards: keep disabled when conf_stop, accept_head, or trace recording are active.
        conf_stop = float(os.environ.get("FREETOKEN_SPEC_CONF_STOP", "0") or "0")
        accept_head = os.environ.get("FREETOKEN_SPEC_ACCEPT_HEAD", "").strip()
        record_dir = os.environ.get("FREETOKEN_SPEC_RECORD_DIR", "").strip()
        if conf_stop > 0.0 or accept_head or record_dir:
            logger.warning(
                "FREETOKEN_SPEC_SUFFIX_DRAFT=1 ignored because conf_stop=%s, accept_head=%r, or record_dir=%r is active",
                conf_stop,
                accept_head,
                record_dir,
            )
            return None

        min_match = int(os.environ.get("FREETOKEN_SPEC_SUFFIX_MIN_MATCH", "10") or "10")
        max_tokens = int(os.environ.get("FREETOKEN_SPEC_SUFFIX_MAX_TOKENS", "65536") or "65536")
        logger.info_rank0(
            "spec suffix drafter enabled (opt-in): request-local SAM, min_match=%d, max_tokens=%d",
            max(2, min_match),
            max(256, max_tokens),
        )
        return cls(min_match=min_match, max_tokens=max_tokens)

    def propose_for_req(self, req: Req, k: int) -> List[int] | None:
        """Incrementally index ``req.input_ids`` (CPU) and query k verbatim continuation tokens."""
        params = getattr(req, "sampling_params", None)
        if params is None or not getattr(params, "is_greedy", False):
            return None
        input_ids = getattr(req, "input_ids", None)
        if input_ids is None or not input_ids.is_cpu:
            return None
        n = int(input_ids.numel())
        # Verify host input_ids is synchronized with cached_len + pending token (no GPU sync).
        if n != req.cached_len + 1:
            return None

        entry = self._entries.get(req.table_idx)
        if entry is None or entry[0] != req.uid or entry[1] > n:
            sam = TokenSuffixAutomaton(max_tokens=self.max_tokens)
            stats = SuffixRequestStats()
            indexed = 0
        else:
            _, indexed, sam, stats = entry

        if indexed < n:
            t0 = time.perf_counter()
            delta = input_ids[indexed:n].tolist()
            sam.extend_many(delta)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            stats.tokens_indexed += len(delta)
            stats.build_ms += dt_ms
            self.total_build_ms += dt_ms
            indexed = n

        self._entries[req.table_idx] = (req.uid, indexed, sam, stats)

        t1 = time.perf_counter()
        match = sam.query(k=k, min_match=self.min_match)
        q_ms = (time.perf_counter() - t1) * 1000.0
        stats.queries += 1
        stats.query_ms += q_ms
        self.total_queries += 1
        self.total_query_ms += q_ms

        if match is None:
            return None
        stats.hits += 1
        self.total_hits += 1
        return match[1]

    def get_req_stats(self, req: Req) -> SuffixRequestStats | None:
        entry = self._entries.get(req.table_idx)
        if entry is None or entry[0] != req.uid:
            return None
        return entry[3]

    def release(self, req: Req) -> SuffixRequestStats | None:
        entry = self._entries.pop(req.table_idx, None)
        if entry is None or entry[0] != req.uid:
            return None
        return entry[3]

    def clear(self) -> None:
        self._entries.clear()
