"""Small decoder-only transformer for packed, document-masked training.

Pre-norm RMSNorm, RoPE (positions restart at each document), SwiGLU MLP, QK-norm,
no biases, tied input/output embeddings, logit soft-capping. Attention only sees
tokens from the same document, so a story can never read another story's time header.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layer: int = 4
    head_dim: int = 32
    mlp_ratio: float = 8 / 3          # SwiGLU hidden = mlp_ratio * d_model (param-matched to 4x GELU)
    max_seq_len: int = 1024
    softcap: float = 15.0
    rope_base: float = 10000.0
    ngram_buckets: int = 0            # >0: add hashed 2-gram and 3-gram input embeddings (Over-Tokenized style)


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, head_dim, max_len, base):
        super().__init__()
        inv = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x, pos):
        # x: (B, H, T, D); pos: (B, T) per-document positions
        cos = self.cos[pos][:, None].to(x.dtype)
        sin = self.sin[pos][:, None].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg, rotary):
        super().__init__()
        self.n_head = cfg.d_model // cfg.head_dim
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rotary = rotary

    def forward(self, x, pos, mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = rms_norm(q), rms_norm(k)                      # QK-norm
        q, k = self.rotary(q, pos), self.rotary(k, pos)
        if isinstance(mask, torch.Tensor):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:                                                # FlexAttention BlockMask
            from torch.nn.attention.flex_attention import flex_attention
            y = flex_attention(q, k, v, block_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(cfg.mlp_ratio * cfg.d_model)
        hidden = 64 * math.ceil(hidden / 64)                 # keep matmuls tensor-core friendly
        self.gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg, rotary):
        super().__init__()
        self.attn = Attention(cfg, rotary)
        self.mlp = MLP(cfg)

    def forward(self, x, pos, mask):
        x = x + self.attn(rms_norm(x), pos, mask)
        return x + self.mlp(rms_norm(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.head_dim == 0
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.ngram_buckets:
            # One table per n-gram order; the output softmax stays the plain vocabulary.
            self.ngram_embed = nn.ModuleList(nn.Embedding(cfg.ngram_buckets, cfg.d_model) for _ in (2, 3))
        rotary = Rotary(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
        self.blocks = nn.ModuleList(Block(cfg, rotary) for _ in range(cfg.n_layer))
        # With tied embeddings and zero-init residual branches, a token's own logit starts at |e|^2,
        # i.e. the untrained model predicts "repeat the input". A learned scale starting at 1/d
        # makes the initial prediction ~uniform instead.
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / cfg.d_model))
        self.apply(self._init)
        for b in self.blocks:                                # residual-branch outputs start at zero
            nn.init.zeros_(b.attn.proj.weight)
            nn.init.zeros_(b.mlp.down.weight)
        if cfg.ngram_buckets:                                # start identical to the plain model
            for e in self.ngram_embed:
                nn.init.zeros_(e.weight)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.5 / math.sqrt(m.in_features))
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=1.0)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if not non_embedding:
            return n
        emb = self.embed.weight.numel() + sum(e.weight.numel() for e in getattr(self, "ngram_embed", []))
        return n - emb

    def input_embedding(self, idx, pos):
        x = self.embed(idx)
        if self.cfg.ngram_buckets:
            prev1 = torch.roll(idx, 1, dims=1)
            prev2 = torch.roll(idx, 2, dims=1)
            for n, (table, mult) in enumerate(zip(self.ngram_embed, ((1000003, 0), (1000003, 999983))), start=2):
                h = (idx * 7919 + prev1 * mult[0] + prev2 * mult[1]) % self.cfg.ngram_buckets
                valid = (pos >= n - 1)[..., None]            # window stays inside the current document
                x = x + table(h) * valid
        return x

    def forward(self, idx, pos, mask, targets=None, reduction="mean"):
        x = rms_norm(self.input_embedding(idx, pos))
        for block in self.blocks:
            x = block(x, pos, mask)
        x = rms_norm(x)
        logits = F.linear(x, self.embed.weight) * self.logit_scale                # tied embeddings
        if self.cfg.softcap:                                 # 0 = off (exports exactly to HF Qwen3, see export_hf.py)
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                               ignore_index=-1, reduction=reduction)
        return logits, loss


def doc_mask(doc_ids, use_flex):
    """Causal mask restricted to each document. doc_ids: (B, T), -1 marks padding."""
    B, T = doc_ids.shape
    if use_flex:
        from torch.nn.attention.flex_attention import create_block_mask

        def mask_mod(b, h, q, kv):
            return (doc_ids[b, q] == doc_ids[b, kv]) & (kv <= q)

        return create_block_mask(mask_mod, B, None, T, T, device=doc_ids.device)
    same = doc_ids[:, :, None] == doc_ids[:, None, :]
    causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
    mask = same & causal
    mask |= torch.eye(T, dtype=torch.bool, device=doc_ids.device)  # padding rows attend to self (no NaNs)
    return mask[:, None]
