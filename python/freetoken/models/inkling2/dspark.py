"""Inkling 2 Mini DSpark draft model (``mtp.safetensors``).

3-layer dense transformer over DFlare-mixed target-feature K/V ([5, 23, 41, 48])
followed by the recurrent ``rnn_hidden`` Markov head (matching vLLM's
``vllm/models/inkling2/nvidia/dspark.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from freetoken.models.loader import iter_weight_files


@dataclass(frozen=True)
class Inkling2DSparkConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    local_layer_ids: frozenset[int]
    sliding_window_size: int
    block_size: int
    markov_rank: int
    target_layer_ids: tuple[int, ...]
    vocab_size: int
    unpadded_vocab_size: int
    final_logit_softcapping: float


def parse_config(hf_config: Any) -> Inkling2DSparkConfig:
    mtp = getattr(hf_config, "mtp_config", None)
    if mtp is None:
        raise ValueError("checkpoint has no mtp_config (DSpark draft)")
    text = getattr(hf_config, "text_config", hf_config)

    def _g(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    return Inkling2DSparkConfig(
        hidden_size=int(_g(mtp, "hidden_size", 2304)),
        num_layers=int(_g(mtp, "num_hidden_layers", 3)),
        num_heads=int(_g(mtp, "num_attention_heads", 24)),
        num_kv_heads=int(_g(mtp, "num_key_value_heads", 8)),
        head_dim=int(_g(mtp, "head_dim", 128)),
        intermediate_size=int(_g(mtp, "intermediate_size", 9216)),
        max_position_embeddings=int(_g(mtp, "max_position_embeddings", 1048576)),
        rms_norm_eps=float(_g(mtp, "rms_norm_eps", 1e-6)),
        rope_theta=float(_g(mtp, "rope_theta", 1_000_000.0)),
        local_layer_ids=frozenset(int(i) for i in _g(mtp, "local_layer_ids", (0, 2))),
        sliding_window_size=int(_g(mtp, "sliding_window_size", 1024)),
        block_size=int(_g(mtp, "block_size", 8)),
        markov_rank=int(_g(mtp, "markov_rank", 256)),
        target_layer_ids=tuple(int(i) for i in _g(mtp, "target_layer_ids", (5, 23, 41, 48))),
        vocab_size=int(_g(text, "vocab_size", 201024)),
        unpadded_vocab_size=int(_g(text, "unpadded_vocab_size", 200058)),
        final_logit_softcapping=float(_g(text, "final_logit_softcapping", 30.0)),
    )


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, H, D], cos/sin: [max_pos, D//2] fp32
    pos = positions.long()
    c = cos.index_select(0, pos).unsqueeze(1)
    s = sin.index_select(0, pos).unsqueeze(1)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


def _build_rope(max_pos: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


class _DSparkLayer:
    def __init__(self, weights: dict[str, torch.Tensor], idx: int, cfg: Inkling2DSparkConfig) -> None:
        p = f"layers.{idx}."
        self.is_local = idx in cfg.local_layer_ids
        self.window = cfg.sliding_window_size
        self.eps = cfg.rms_norm_eps
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.dflare_norm = weights[p + "dflare_norm.weight"]
        self.input_ln = weights[p + "input_layernorm.weight"]
        self.post_ln = weights[p + "post_attention_layernorm.weight"]
        self.q_proj = weights[p + "self_attn.q_proj.weight"]
        self.k_proj = weights[p + "self_attn.k_proj.weight"]
        self.v_proj = weights[p + "self_attn.v_proj.weight"]
        self.k_proj_ctx = weights[p + "self_attn.k_proj_ctx.weight"]
        self.v_proj_ctx = weights[p + "self_attn.v_proj_ctx.weight"]
        self.o_proj = weights[p + "self_attn.o_proj.weight"]
        self.q_norm = weights[p + "self_attn.q_norm.weight"]
        self.k_norm = weights[p + "self_attn.k_norm.weight"]
        self.k_norm_ctx = weights[p + "self_attn.k_norm_ctx.weight"]
        self.gate_proj = weights[p + "mlp.gate_proj.weight"]
        self.up_proj = weights[p + "mlp.up_proj.weight"]
        self.down_proj = weights[p + "mlp.down_proj.weight"]

    def project_ctx_kv(self, ctx: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = F.linear(ctx, self.k_proj_ctx).view(-1, self.num_kv_heads, self.head_dim)
        v = F.linear(ctx, self.v_proj_ctx).view(-1, self.num_kv_heads, self.head_dim)
        k = _rmsnorm(k, self.k_norm_ctx, self.eps)
        k = _apply_rope(k, positions, cos, sin)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, H], ctx_k/ctx_v: [C, Hkv, D]
        h = _rmsnorm(x, self.input_ln, self.eps)
        q = _rmsnorm(F.linear(h, self.q_proj).view(-1, self.num_heads, self.head_dim), self.q_norm, self.eps)
        k = _rmsnorm(F.linear(h, self.k_proj).view(-1, self.num_kv_heads, self.head_dim), self.k_norm, self.eps)
        v = F.linear(h, self.v_proj).view(-1, self.num_kv_heads, self.head_dim)
        q = _apply_rope(q, positions, cos, sin)
        k = _apply_rope(k, positions, cos, sin)

        if self.is_local and ctx_k.shape[0] > self.window:
            ctx_k = ctx_k[-self.window :]
            ctx_v = ctx_v[-self.window :]
        full_k = torch.cat([ctx_k, k], dim=0) if ctx_k.shape[0] > 0 else k
        full_v = torch.cat([ctx_v, v], dim=0) if ctx_v.shape[0] > 0 else v

        # Bidirectional block attention: [1, Hq, B, D] x [1, Hkv, C+B, D]
        q_t = q.transpose(0, 1).unsqueeze(0)
        k_t = full_k.transpose(0, 1).unsqueeze(0)
        v_t = full_v.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, enable_gqa=(self.num_heads != self.num_kv_heads))
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(x.shape[0], -1)
        x = x + F.linear(attn_out, self.o_proj)

        h2 = _rmsnorm(x, self.post_ln, self.eps)
        mlp = F.silu(F.linear(h2, self.gate_proj).float()) * F.linear(h2, self.up_proj).float()
        x = x + F.linear(mlp.to(x.dtype), self.down_proj)
        return x


class Inkling2DSparkDraftModel:
    """Resident Inkling 2 Mini DSpark draft weights and forward methods."""

    def __init__(self, config: Inkling2DSparkConfig, target_model: Any, weights: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.layers = [_DSparkLayer(weights, i, config) for i in range(config.num_layers)]
        self.norm = weights["norm.weight"]
        self.mask_embed = weights["mask_embed"]
        self.fuse_alpha = torch.softmax(weights["fuse_weight"].float(), dim=-1).contiguous()
        # Markov RNN head
        self.markov_dflare_norm = weights["markov_head.dflare_norm.weight"]
        self.markov_w1 = weights["markov_head.markov_w1.weight"]
        self.rnn_proj_w = weights["markov_head.rnn_proj.weight"]
        self.rnn_proj_b = weights["markov_head.rnn_proj.bias"].float()
        self.hidden_out_w = weights["markov_head.hidden_out.weight"]
        self.hidden_out_b = weights["markov_head.hidden_out.bias"]
        # Shared target modules
        self._normed_embedding = target_model.model._normed_embedding
        self._lm_head = target_model.lm_head
        self.fold_weight: torch.Tensor | None = None
        self.fold_bias: torch.Tensor | None = None
        self._fold_markov_head()
        self.cos: torch.Tensor | None = None
        self.sin: torch.Tensor | None = None
        self._bytes = sum(t.nbytes for t in weights.values()) + (
            (self.fold_weight.nbytes + self.fold_bias.nbytes) if self.fold_weight is not None else 0
        )

    @torch.no_grad()
    def _fold_markov_head(self) -> None:
        lm_w = self._lm_head.weight  # [V, H]
        V = lm_w.shape[0]
        r = self.config.markov_rank
        proj = self.hidden_out_w.double()
        bias = self.hidden_out_b.double()
        self.fold_weight = lm_w.new_empty((V, r))
        self.fold_bias = lm_w.new_empty((V,))
        for start in range(0, V, 4096):
            sl = slice(start, min(start + 4096, V))
            hw = lm_w[sl].double()
            self.fold_weight[sl].copy_(hw @ proj)
            self.fold_bias[sl].copy_(hw @ bias)

    def ensure_rope(self, max_pos: int) -> None:
        if self.cos is None or self.cos.shape[0] < max_pos:
            self.cos, self.sin = _build_rope(max(max_pos, 4096), self.config.head_dim, self.config.rope_theta, self.device)

    @classmethod
    def load(cls, config: Inkling2DSparkConfig, target_model: Any, model_path: str, device: torch.device, dtype: torch.dtype) -> Inkling2DSparkDraftModel:
        p = Path(model_path)
        if p.is_file():
            mtp_path = p
        elif p.is_dir():
            mtp_path = p / "mtp.safetensors"
        else:
            first_weight = Path(next(iter(iter_weight_files(model_path))))
            mtp_path = first_weight.parent / "mtp.safetensors"
        if not mtp_path.exists():
            raise FileNotFoundError(f"Inkling2 DSpark weights not found at {mtp_path}")
        weights: dict[str, torch.Tensor] = {}
        with safe_open(str(mtp_path), framework="pt", device=str(device)) as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k).to(dtype=dtype)
        return cls(config, target_model, weights, device, dtype)

    def mix(self, features: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        # features: [T, taps * H] -> [T, taps, H]
        taps = len(self.config.target_layer_ids)
        x = features.view(features.shape[0], taps, self.config.hidden_size).float()
        alpha = self.fuse_alpha[row].view(1, taps, 1)
        mixed = (x * alpha).sum(dim=1)
        inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return (mixed * inv * norm_w.float()).to(self.dtype)

    def project_context(self, features: torch.Tensor, positions: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self.ensure_rope(int(positions.max().item()) + 16 if positions.numel() else 4096)
        assert self.cos is not None and self.sin is not None
        out = []
        for i, layer in enumerate(self.layers):
            ctx = self.mix(features, i, layer.dflare_norm)
            out.append(layer.project_ctx_kv(ctx, positions, self.cos, self.sin))
        return out

    @torch.no_grad()
    def draft_one(
        self,
        anchor_id: torch.Tensor,
        start_pos: int,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        last_features: torch.Tensor,
        temperature: float,
        greedy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draft k = block_size - 1 tokens for one request.
        Returns (draft_tokens [k], hidden [block, H], max_probs [k]).
        """
        cfg = self.config
        B = cfg.block_size
        k = B - 1
        self.ensure_rope(start_pos + B + 16)
        assert self.cos is not None and self.sin is not None

        positions = torch.arange(start_pos, start_pos + B, dtype=torch.int32, device=self.device)
        x = self.mask_embed.unsqueeze(0).expand(B, -1).clone()
        x[0] = self._normed_embedding.forward(anchor_id.view(1))[0]

        for i, layer in enumerate(self.layers):
            ck, cv = ctx_kv[i]
            x = layer.forward(x, positions, ck, cv, self.cos, self.sin)
        hidden = _rmsnorm(x, self.norm, cfg.rms_norm_eps)  # [B, H]

        # Base logits for prediction slots 1..k
        pred_h = hidden[1:]  # [k, H]
        base_logits = F.linear(pred_h, self._lm_head.weight)  # [k, V]

        # Markov RNN head
        f_rnn = self.mix(last_features.view(1, -1), -1, self.markov_dflare_norm)  # [1, H]
        r = cfg.markov_rank
        ctx_in = torch.cat([pred_h, f_rnn.expand(k, -1)], dim=-1)  # [k, 2H]
        rnn_ctx = torch.addmm(self.rnn_proj_b, ctx_in, self.rnn_proj_w[:, 2 * r :].T, out_dtype=torch.float32)  # [k, 3r]
        rnn_w_rec = self.rnn_proj_w[:, : 2 * r]

        state = torch.zeros((1, r), dtype=self.dtype, device=self.device)
        prev_tok = anchor_id.view(1).long()
        tokens = torch.empty((k,), dtype=torch.int64, device=self.device)
        probs = torch.empty((k,), dtype=torch.float32, device=self.device)
        softcap = cfg.final_logit_softcapping

        assert self.fold_weight is not None and self.fold_bias is not None
        for step in range(k):
            rec_in = torch.cat([state, self.markov_w1.index_select(0, prev_tok)], dim=-1)  # [1, 2r]
            raw = torch.addmm(rnn_ctx[step : step + 1], rec_in, rnn_w_rec.T, out_dtype=torch.float32)
            raw_bf = raw.to(self.dtype).float()
            gate = torch.sigmoid(raw_bf[:, :r]).to(self.dtype).float()
            cand = torch.tanh(raw_bf[:, r : 2 * r]).to(self.dtype).float()
            out_g = raw_bf[:, 2 * r :]
            state = (gate * state.float() + (1.0 - gate) * cand).to(self.dtype)
            latent = torch.tanh(out_g).to(self.dtype)
            bias = torch.addmm(self.fold_bias, latent, self.fold_weight.T)  # [1, V] bf16
            raw_logits = (base_logits[step : step + 1] + bias)[:, : cfg.unpadded_vocab_size]
            if greedy:
                # tanh(x / softcap) * softcap is strictly monotonic; argmax on raw bf16 logits is exact.
                top_vals, top_idx = torch.topk(raw_logits, 16, dim=-1)
                tok = top_idx[:, 0]
                tv = top_vals.float()
                if softcap > 0:
                    tv = torch.tanh(tv / softcap) * softcap
                p = torch.softmax(tv, dim=-1)[:, 0]
            else:
                logits = raw_logits.float()
                if softcap > 0:
                    logits = torch.tanh(logits / softcap) * softcap
                p_dist = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                tok = torch.multinomial(p_dist, 1).squeeze(-1)
                p = p_dist.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
            tokens[step] = tok[0]
            probs[step] = p[0]
            prev_tok = tok

        return tokens, hidden, probs
