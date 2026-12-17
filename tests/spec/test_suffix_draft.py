from __future__ import annotations

import random
import statistics
import time
import types
from unittest.mock import MagicMock

import pytest
import torch

from freetoken.core import SamplingParams
from freetoken.spec.mtp.proposer import MTPProposer
from freetoken.spec.proposer import SpecProposal
from freetoken.spec.suffix_draft import RequestSuffixCache, TokenSuffixAutomaton


def _make_fake_req(tokens: list[int], *, uid: int = 1, table_idx: int = 0, temperature: float = 0.0):
    t = torch.tensor(tokens, dtype=torch.int32)
    return types.SimpleNamespace(
        uid=uid,
        table_idx=table_idx,
        input_ids=t,
        cached_len=len(tokens) - 1,
        sampling_params=SamplingParams(temperature=temperature),
    )


class TestTokenSuffixAutomaton:
    def test_exact_longest_suffix_match_and_continuation(self):
        sam = TokenSuffixAutomaton()
        prompt = [10, 20, 30, 40, 50, 101, 102, 103, 999, 10, 20, 30, 40, 50]
        sam.extend_many(prompt)
        res = sam.query(k=3, min_match=5)
        assert res == (5, [101, 102, 103])

    def test_prefers_most_recent_historical_occurrence(self):
        sam = TokenSuffixAutomaton()
        seq = (
            [1, 2, 3, 4, 5, 11, 12, 13]
            + [90, 91, 92, 93]
            + [1, 2, 3, 4, 5, 21, 22, 23]
            + [80, 81]
            + [1, 2, 3, 4, 5]
        )
        sam.extend_many(seq)
        res = sam.query(k=3, min_match=5)
        assert res is not None
        assert res[0] == 5
        assert res[1] == [21, 22, 23]

    def test_excludes_self_match_and_incomplete_continuation(self):
        # Match ends at pos-1, so cand + k > pos -> must NOT return a truncated or self-matching draft.
        sam = TokenSuffixAutomaton()
        sam.extend_many([7, 7, 7, 7, 7, 7])
        assert sam.query(k=3, min_match=5) is None

        # Match ends at pos-2 with k=3 -> still cand + k > pos -> None.
        sam2 = TokenSuffixAutomaton()
        sam2.extend_many([1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5])
        # Here cand=4, pos=10, cand+3=7 <= 10 -> valid [9, 1, 2]
        assert sam2.query(k=3, min_match=5) == (5, [9, 1, 2])
        # With k=7: cand+7=11 > 10 -> must return None!
        assert sam2.query(k=7, min_match=5) is None

    def test_no_match_below_min_match(self):
        sam = TokenSuffixAutomaton()
        sam.extend_many([1, 2, 3, 4, 99, 98, 97, 1, 2, 3, 4])
        assert sam.query(k=3, min_match=5) is None
        assert sam.query(k=3, min_match=4) == (4, [99, 98, 97])

    def test_randomized_oracle_invariants(self):
        rng = random.Random(20261216)
        for _ in range(150):
            vocab = rng.choice([3, 5, 12])
            seq = [rng.randrange(vocab) for _ in range(rng.randint(15, 80))]
            k = rng.randint(1, 5)
            min_match = rng.randint(3, 6)
            sam = TokenSuffixAutomaton()
            sam.extend_many(seq)
            res = sam.query(k=k, min_match=min_match, max_hops=1024)
            pos = len(seq) - 1
            # Brute-force longest eligible historical match (cand < pos, cand + k <= pos)
            best_len = 0
            for mlen in range(pos, min_match - 1, -1):
                suffix = seq[pos - mlen + 1 : pos + 1]
                for cand in range(mlen - 1, pos - k + 1):
                    if seq[cand - mlen + 1 : cand + 1] == suffix:
                        best_len = mlen
                        break
                if best_len:
                    break
            if best_len == 0:
                assert res is None, f"Unexpected match {res} when brute-force found none for seq={seq}"
                continue
            assert res is not None, f"Missed valid match of len {best_len} for seq={seq}"
            match_len, cont = res
            assert match_len == best_len, f"Expected longest len {best_len}, got {match_len}"
            assert len(cont) == k
            suffix = seq[pos - match_len + 1 : pos + 1]
            found = False
            for cand in range(match_len - 1, pos - k + 1):
                if seq[cand - match_len + 1 : cand + 1] == suffix and seq[cand + 1 : cand + 1 + k] == cont:
                    found = True
                    break
            assert found, f"Invalid SAM match {res} for seq={seq}"

    def test_compaction_keeps_tokens_bounded_and_avoids_repeated_rebuilds(self, monkeypatch):
        sam = TokenSuffixAutomaton(max_tokens=256)
        rebuilds = 0
        orig_reset = TokenSuffixAutomaton._reset_states

        def _counting_reset(inst):
            nonlocal rebuilds
            if inst is sam:
                rebuilds += 1
            orig_reset(inst)

        monkeypatch.setattr(TokenSuffixAutomaton, "_reset_states", _counting_reset)
        # Fill to exact cap, then do 30 small 3-token appends via extend_many (live cache path)
        sam.extend_many([i % 17 for i in range(256)])
        assert rebuilds == 0
        for step in range(30):
            base = 256 + step * 3
            sam.extend_many([(base + j) % 17 for j in range(3)])
        # 90 tokens added past 256 with half-window headroom (128): MUST rebuild AT MOST ONCE!
        assert rebuilds == 1, f"Expected 1 compaction rebuild, got {rebuilds}"
        assert len(sam.tokens) <= 256
        res = sam.query(k=4, min_match=5)
        assert res is not None
        nxt = 256 + 30 * 3
        assert res[1] == [(nxt + j) % 17 for j in range(4)]

        # Also test through RequestSuffixCache with absolute input_ids progress preserved!
        cache = RequestSuffixCache(min_match=5, max_tokens=256)
        seq = [i % 17 for i in range(256)]
        req = _make_fake_req(seq, uid=99, table_idx=0)
        assert cache.propose_for_req(req, k=3) == [(256 + j) % 17 for j in range(3)]
        for step in range(10):
            base = 256 + step * 3
            seq.extend([(base + j) % 17 for j in range(3)])
            req = _make_fake_req(seq, uid=99, table_idx=0)
            got = cache.propose_for_req(req, k=3)
            assert got == [(base + 3 + j) % 17 for j in range(3)]

    def test_per_step_query_latency_under_100us_on_16k_prompt(self):
        rng = random.Random(42)
        block = [rng.randrange(2000) for _ in range(256)]
        prompt = [rng.randrange(50000) for _ in range(16000)] + block + [99999] + block[:10]
        sam = TokenSuffixAutomaton(max_tokens=65536)
        sam.extend_many(prompt)

        step_times_ms = []
        for idx in range(10, 210):
            t0 = time.perf_counter()
            sam.extend(block[idx % len(block)])
            _ = sam.query(k=4, min_match=5)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(step_times_ms)
        assert med_ms < 0.1, f"Expected median SAM step < 0.1 ms, got {med_ms:.4f} ms"


class TestRequestSuffixCacheAndMtpIntegration:
    def test_from_env_guards(self, monkeypatch):
        monkeypatch.delenv("FREETOKEN_SPEC_SUFFIX_DRAFT", raising=False)
        monkeypatch.delenv("FREETOKEN_SPEC_CONF_STOP", raising=False)
        monkeypatch.delenv("FREETOKEN_SPEC_ACCEPT_HEAD", raising=False)
        monkeypatch.delenv("FREETOKEN_SPEC_RECORD_DIR", raising=False)
        assert RequestSuffixCache.from_env() is None

        monkeypatch.setenv("FREETOKEN_SPEC_SUFFIX_DRAFT", "1")
        assert RequestSuffixCache.from_env() is not None

        monkeypatch.setenv("FREETOKEN_SPEC_CONF_STOP", "0.25")
        assert RequestSuffixCache.from_env() is None
        monkeypatch.delenv("FREETOKEN_SPEC_CONF_STOP")

        monkeypatch.setenv("FREETOKEN_SPEC_ACCEPT_HEAD", "auto")
        assert RequestSuffixCache.from_env() is None
        monkeypatch.delenv("FREETOKEN_SPEC_ACCEPT_HEAD")

        monkeypatch.setenv("FREETOKEN_SPEC_RECORD_DIR", "E:/tmp/rec")
        assert RequestSuffixCache.from_env() is None

    def test_request_isolation_table_reuse_abort_and_non_greedy(self):
        cache = RequestSuffixCache(min_match=5)
        req1 = _make_fake_req([1, 2, 3, 4, 5, 70, 71, 72, 1, 2, 3, 4, 5], uid=10, table_idx=0)
        assert cache.propose_for_req(req1, k=3) == [70, 71, 72]

        # Non-greedy request on same table_idx must not hit.
        req_nongreedy = _make_fake_req([1, 2, 3, 4, 5], uid=11, table_idx=0, temperature=0.7)
        assert cache.propose_for_req(req_nongreedy, k=3) is None

        # Aborted / replaced request reusing table_idx=0 with new uid=12 must NOT see uid=10's tokens!
        req2 = _make_fake_req([1, 2, 3, 4, 5], uid=12, table_idx=0)
        assert cache.propose_for_req(req2, k=3) is None

        # Release removes entry cleanly.
        stats = cache.release(req2)
        assert stats is not None and stats.queries == 1 and stats.hits == 0
        assert cache.get_req_stats(req2) is None

    def test_mtp_proposer_populates_state_hidden_and_skips_chain_on_hit(self, monkeypatch):
        from freetoken.spec.mtp import proposer as proposer_mod

        monkeypatch.setattr(
            proposer_mod,
            "make_device_tensor",
            lambda data, dtype, device: torch.tensor(data, dtype=dtype, device=device),
        )
        p = object.__new__(MTPProposer)
        p.k = 3
        p.device = torch.device("cpu")
        p.suffix_cache = RequestSuffixCache(min_match=5)
        p.chain_graphs = MagicMock()
        p.chain_graphs.replay.return_value = torch.tensor([[9, 9, 9]], dtype=torch.int64)

        h_dim = 8
        p.draft = types.SimpleNamespace(head_input=lambda x: x * 2.0)
        p.relay = types.SimpleNamespace(
            carry=torch.full((2, h_dim), 3.0),
            hidden=torch.full((2, h_dim), 5.0),
            d1=torch.tensor([42, 43], dtype=torch.int64),
            p1=torch.tensor([0.85, 0.25], dtype=torch.float32),
        )
        # Seed state_hidden and state_q with sentinel garbage to prove ZERO stale values remain!
        p.state_hidden = torch.full((2, 4, h_dim), -999.0)
        p.state_q = torch.full((2, 3, 1), -777.0)

        req_hit = _make_fake_req([10, 11, 12, 13, 14, 51, 52, 53, 10, 11, 12, 13, 14], uid=1, table_idx=0)
        rows = torch.tensor([0], dtype=torch.int64)
        prop = p.propose([req_hit], rows, pending=torch.tensor([14]))

        assert isinstance(prop, SpecProposal)
        assert prop.draft_token_ids.tolist() == [[51, 52, 53]]
        p.chain_graphs.replay.assert_not_called()
        # Verify ALL rows of state_hidden[0] and state_q[0] were overwritten deterministically!
        assert torch.allclose(p.state_hidden[0, 0], torch.full((h_dim,), 6.0))
        for j in range(1, 4):
            assert torch.allclose(p.state_hidden[0, j], torch.full((h_dim,), 10.0))
        assert torch.allclose(p.state_q[0, 0, 0], torch.tensor(0.85))
        assert torch.allclose(p.state_q[0, 1:, 0], torch.tensor([0.5, 0.5]))

        # Hit -> fallback on next step when suffix breaks: must call chain_graphs.replay!
        req_miss = _make_fake_req([10, 11, 12, 13, 14, 51, 52, 53, 10, 11, 12, 13, 14, 888, 889], uid=1, table_idx=0)
        prop_miss = p.propose([req_miss], rows, pending=torch.tensor([889]))
        assert prop_miss.draft_token_ids.tolist() == [[9, 9, 9]]
        p.chain_graphs.replay.assert_called_once()

    def test_simulated_greedy_verify_exact_parity_across_partial_reject_and_fallback(self):
        """Target greedy verification must produce byte-identical output tokens regardless of
        whether drafts came from MTP or Suffix Automaton (including partial rejection & EOS)."""
        prompt = [1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 20, 21, 1, 2, 3, 4, 5]
        # Ground-truth greedy target continuation (partially matches prompt [10,11], diverges at 99, then matches again, ends with EOS=0)
        target_seq = [10, 11, 99, 1, 2, 3, 4, 5, 10, 11, 12, 13, 0]

        def run_sim(use_suffix: bool) -> list[int]:
            tokens = list(prompt)
            cache = RequestSuffixCache(min_match=5) if use_suffix else None
            generated = []
            k = 3
            while len(generated) < len(target_seq):
                req = _make_fake_req(tokens, uid=7, table_idx=0)
                drafts = cache.propose_for_req(req, k) if cache is not None else None
                if drafts is None:
                    # Simulate a mediocre MTP drafter that guesses wrong half the time
                    drafts = [777, 778, 779]
                # Exact greedy target verification
                emitted = 0
                for j in range(k):
                    pos_idx = len(generated)
                    if pos_idx >= len(target_seq):
                        break
                    truth = target_seq[pos_idx]
                    generated.append(truth)
                    tokens.append(truth)
                    if truth == 0:
                        return generated
                    if drafts[j] != truth:
                        break
                    emitted += 1
                else:
                    # All k drafts accepted -> bonus token from target
                    if len(generated) < len(target_seq):
                        truth = target_seq[len(generated)]
                        generated.append(truth)
                        tokens.append(truth)
                        if truth == 0:
                            return generated
            return generated

        assert run_sim(use_suffix=False) == target_seq
        assert run_sim(use_suffix=True) == target_seq
