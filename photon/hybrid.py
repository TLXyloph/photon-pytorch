"""Fujitsu PHOTON x Looped-SSA Hybrid Architectures (PHOTONLoopedSSAModel & PHOTONBypassSSAModel)."""
from __future__ import annotations

import math, time
from dataclasses import dataclass, replace
from typing import Callable, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from photon.blocks import RMSNorm, RotaryEmbedding, StackKVCache, SwiGLUMLP, apply_rotary_pos_emb
from photon.config import PHOTONConfig, _validate_positive_int
from photon.generation import _sample_token, _sync_device, _validate_gen_args, hier_generate, rec_generate
from photon.hybrid_cache import (
    SparseLayerKVCache,
    TreeLevels,
    _complete_summaries,
    _repeat_kv,
    _route_tree_blocks,
    _sparse_sdpa,
    _to_heads,
    _tree_attend,
)
from photon.metrics import GenerationMetrics, KVTrafficTracker, build_generation_metrics
from photon.model import PHOTONModel, PHOTONOutput
TopRoutingMode = Literal["dense", "tree_ssa"]
HybridVariant = Literal["looped_ssa", "bypass_ssa"]


def _check_variant(variant: str) -> bool:
    if variant not in ("looped_ssa", "bypass_ssa"):
        raise ValueError(f"Unknown variant {variant!r}; expected 'looped_ssa' or 'bypass_ssa'")
    return variant == "bypass_ssa"


@dataclass(frozen=True)
class PHOTONHybridConfig(PHOTONConfig):
    """Configuration for PHOTON x Looped-SSA and Bypass-SSA hybrid architectures."""
    enc_layers_per_level: tuple[int, ...] = (1, 1)
    dec_layers_per_level: tuple[int, ...] = (1, 1)
    n_core_layers: int | None = None
    num_loops: int = 3
    loop_lora_rank: int = 8
    loop_lora_alpha: float = 16.0
    top_routing_mode: TopRoutingMode = "tree_ssa"
    top_attn_mask_mode: Literal["none", "early_staggered"] = "none"
    block_size: int = 16
    top_k_blocks: int = 4
    local_window_blocks: int = 2
    pin_sink_block: bool = True
    tree_fanout: int = 4
    beta_route: float = 1.0
    use_token_bypass: bool = False
    bypass_dim: int | None = None
    bypass_n_heads: int = 4
    bypass_block_size: int = 16
    bypass_top_k: int = 2
    bypass_local_window: int = 1
    bypass_pin_sink: bool = True
    bypass_conv_kernel: int = 1

    def __post_init__(self) -> None:
        if self.enc_layers_per_level:
            if self.n_core_layers is not None:
                _validate_positive_int("n_core_layers", self.n_core_layers)
                object.__setattr__(self, "enc_layers_per_level", (*self.enc_layers_per_level[:-1], self.n_core_layers))
            else:
                object.__setattr__(self, "n_core_layers", self.enc_layers_per_level[-1])
        super().__post_init__()
        assert self.n_core_layers is not None
        for nm, v in (("n_core_layers", self.n_core_layers), ("num_loops", self.num_loops), ("block_size", self.block_size), ("local_window_blocks", self.local_window_blocks), ("bypass_n_heads", self.bypass_n_heads), ("bypass_block_size", self.bypass_block_size), ("bypass_local_window", self.bypass_local_window), ("bypass_conv_kernel", self.bypass_conv_kernel)):
            _validate_positive_int(nm, v)
        if min(self.top_k_blocks, self.bypass_top_k, self.loop_lora_rank) < 0 or self.tree_fanout < 2:
            raise ValueError("top_k_blocks/bypass_top_k/loop_lora_rank must be >= 0 and tree_fanout >= 2")
        if self.top_routing_mode not in ("dense", "tree_ssa") or self.top_attn_mask_mode not in ("none", "early_staggered") or self.beta_route < 0.0 or self.loop_lora_alpha <= 0.0:
            raise ValueError("Invalid top_routing_mode, top_attn_mask_mode, beta_route, or loop_lora_alpha")
        b_dim = self.effective_bypass_dim
        if b_dim <= 0 or b_dim % self.bypass_n_heads != 0 or (b_dim // self.bypass_n_heads) % 2 != 0:
            raise ValueError(f"Invalid bypass_dim={b_dim} for bypass_n_heads={self.bypass_n_heads}")

    @property
    def core_layers(self) -> int: return self.enc_layers_per_level[-1]
    @property
    def effective_top_layers(self) -> int: return self.core_layers * self.num_loops
    @property
    def effective_bypass_dim(self) -> int: return self.bypass_dim if self.bypass_dim is not None else max(4, self.d_model // 4)
    def to_untied_photon_config(self, top_layers: int | None = None) -> PHOTONConfig:
        n_top = self.effective_top_layers if top_layers is None else top_layers
        return PHOTONConfig(vocab_size=self.vocab_size, d_model=self.d_model, intermediate_size=self.intermediate_size, n_heads=self.n_heads, n_kv_heads=self.n_kv_heads, chunk_sizes=self.chunk_sizes, enc_layers_per_level=(*self.enc_layers_per_level[:-1], n_top), dec_layers_per_level=self.dec_layers_per_level, converter_prefix_len=self.converter_prefix_len, alpha_rec=self.alpha_rec, rope_theta=self.rope_theta, rms_norm_eps=self.rms_norm_eps, max_seq_len=self.max_seq_len, include_level0_rec_loss=self.include_level0_rec_loss)
    @classmethod
    def tiny_test(cls, variant: HybridVariant = "looped_ssa", **overrides: object) -> PHOTONHybridConfig:
        return cls(**{**dict(block_size=4, top_k_blocks=2, local_window_blocks=1, max_seq_len=1024, use_token_bypass=_check_variant(variant), bypass_dim=48, bypass_n_heads=2, bypass_block_size=8), **overrides})  # type: ignore[arg-type]
    @classmethod
    def paper_125m(cls, variant: HybridVariant = "looped_ssa") -> PHOTONHybridConfig:
        return cls(vocab_size=50257, d_model=768, intermediate_size=2048, n_heads=12, n_kv_heads=4, enc_layers_per_level=(1, 2), dec_layers_per_level=(1, 1), n_core_layers=2, num_loops=4, loop_lora_rank=16, loop_lora_alpha=16.0, use_token_bypass=_check_variant(variant), bypass_dim=192)
    @classmethod
    def paper_600m(cls, variant: HybridVariant = "looped_ssa") -> PHOTONHybridConfig:
        return cls(vocab_size=32000, d_model=1536, intermediate_size=5120, n_heads=12, n_kv_heads=4, enc_layers_per_level=(4, 4), dec_layers_per_level=(4, 4), n_core_layers=4, num_loops=4, loop_lora_rank=32, loop_lora_alpha=32.0, use_token_bypass=_check_variant(variant), bypass_dim=384)
    @classmethod
    def paper_600m_fair(cls, variant: HybridVariant = "looped_ssa", top_attn_mask_mode: Literal["none", "early_staggered"] = "early_staggered") -> PHOTONHybridConfig:
        """Strictly MHA-matched & param-matched 600M vs Fujitsu PHOTONConfig.paper_600m (d=1664, H=H_kv=32, 4 eff. top layers = 1 core x 4 loops)."""
        return cls(vocab_size=32000, d_model=1664, intermediate_size=5504, n_heads=32, n_kv_heads=32, enc_layers_per_level=(4, 1), dec_layers_per_level=(4, 4), n_core_layers=1, num_loops=4, loop_lora_rank=16, loop_lora_alpha=16.0, top_attn_mask_mode=top_attn_mask_mode, max_seq_len=32768, use_token_bypass=_check_variant(variant), bypass_dim=416)
    @classmethod
    def paper_1_2b_fair(cls, variant: HybridVariant = "looped_ssa", top_attn_mask_mode: Literal["none", "early_staggered"] = "early_staggered") -> PHOTONHybridConfig:
        """Strictly MHA-matched & param-matched 1.2B vs Fujitsu PHOTONConfig.paper_1_2b (d=1920, H=H_kv=32, 6 eff. top layers = 2 core x 3 loops)."""
        return cls(vocab_size=32000, d_model=1920, intermediate_size=6656, n_heads=32, n_kv_heads=32, enc_layers_per_level=(6, 2), dec_layers_per_level=(6, 6), n_core_layers=2, num_loops=3, loop_lora_rank=16, loop_lora_alpha=16.0, top_attn_mask_mode=top_attn_mask_mode, max_seq_len=32768, use_token_bypass=_check_variant(variant), bypass_dim=480)


class _LoopLoRA(nn.Module):
    """Per-loop low-rank adapter with zero-init B so step-0 output equals exact identity."""
    def __init__(self, in_dim: int, out_dim: int, num_loops: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(num_loops, rank, in_dim))
        self.lora_b = nn.Parameter(torch.zeros(num_loops, out_dim, rank))
        self.reset_parameters()
    def reset_parameters(self) -> None:
        with torch.no_grad():
            for r in range(self.lora_a.shape[0]):
                nn.init.kaiming_uniform_(self.lora_a[r], a=math.sqrt(5.0))
            nn.init.zeros_(self.lora_b)
    def forward(self, x: Tensor, loop_idx: int) -> Tensor:
        i = min(loop_idx, self.lora_a.shape[0] - 1)
        return self.scaling * F.linear(F.linear(x, self.lora_a[i]), self.lora_b[i])


class LoopedSSABlock(nn.Module):
    """Pre-norm block with Loop-0 shared KV, optional per-loop Q/O LoRA, and dense/Tree-SSA."""
    def __init__(self, cfg: PHOTONHybridConfig) -> None:
        super().__init__()
        self.cfg, self.n_rep = cfg, cfg.n_heads // cfg.n_kv_heads
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps), RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_proj, self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False), nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj, self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False), nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.q_lora = _LoopLoRA(cfg.d_model, cfg.d_model, cfg.num_loops, cfg.loop_lora_rank, cfg.loop_lora_alpha) if cfg.loop_lora_rank > 0 else None
        self.o_lora = _LoopLoRA(cfg.d_model, cfg.d_model, cfg.num_loops, cfg.loop_lora_rank, cfg.loop_lora_alpha) if cfg.loop_lora_rank > 0 else None
        self.mlp = SwiGLUMLP(cfg.d_model, cfg.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, loop_idx: int, start_offset: int, kv_cache: SparseLayerKVCache | None = None, shared_kv: tuple[Tensor, Tensor, Tensor | None, Tensor | None] | None = None, is_decode: bool = False, write_kv: bool = True, run_attn: bool = True) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor | None, Tensor | None] | None]:
        if not run_attn:
            return x + self.mlp(self.post_attention_layernorm(x)), shared_kv
        bsz, sq, cfg, h = x.shape[0], x.shape[1], self.cfg, self.input_layernorm(x)
        use_tree = cfg.top_routing_mode == "tree_ssa"
        q_pre = _to_heads(self.q_proj(h) + (self.q_lora(h, loop_idx) if self.q_lora is not None else 0.0), cfg.n_heads, cfg.head_dim)
        if write_kv:
            k_pre, v_new = _to_heads(self.k_proj(h), cfg.n_kv_heads, cfg.head_dim), _to_heads(self.v_proj(h), cfg.n_kv_heads, cfg.head_dim)
            q_post, k_post = apply_rotary_pos_emb(q_pre, k_pre, cos, sin)
            if kv_cache is not None:
                kv_cache.append_kv(k_post, v_new, k_pre=k_pre if use_tree else None, is_decode=is_decode)
            else:
                shared_kv = (k_post, v_new, *(_complete_summaries(k_pre, cfg.block_size) if use_tree else (None, None)))
        else:
            q_post = apply_rotary_pos_emb(q_pre, q_pre, cos, sin)[0]
        k_full, v_full, mu_k, vr_k = (*kv_cache.get_kv(), *(kv_cache.get_summaries() if use_tree else (None, None))) if kv_cache is not None else shared_kv  # type: ignore[misc]
        cached_lvls: TreeLevels | None = kv_cache.get_tree_levels(cfg.tree_fanout) if (kv_cache is not None and use_tree) else None
        k_attn, v_attn, total_k = _repeat_kv(k_full, self.n_rep), _repeat_kv(v_full, self.n_rep), k_full.shape[2]
        kappa = (cfg.top_k_blocks + cfg.local_window_blocks + int(cfg.pin_sink_block)) * cfg.block_size
        if not use_tree or (sq == 1 and start_offset == total_k - 1 and total_k <= kappa):
            attn_out = F.scaled_dot_product_attention(q_post, k_attn, v_attn, is_causal=(sq > 1)) if ((sq == 1 and start_offset == total_k - 1) or (start_offset == 0 and sq == total_k)) else F.scaled_dot_product_attention(q_post, k_attn, v_attn, attn_mask=(torch.arange(total_k, device=x.device).unsqueeze(0) <= torch.arange(start_offset, start_offset + sq, device=x.device).unsqueeze(1)))
            keys_read = float(total_k)
        else:
            q_pos = torch.arange(start_offset, start_offset + sq, device=x.device)
            attn_out, keys_read = _tree_attend(q_pre, q_post, k_attn, v_attn, mu_k, vr_k, q_pos, cfg.block_size, cfg.top_k_blocks, cfg.local_window_blocks, cfg.pin_sink_block, cfg.tree_fanout, cfg.beta_route, max_q_pos=start_offset + sq - 1, cached_levels=cached_lvls)
        if kv_cache is not None:
            kv_cache.record_read(keys_read, is_decode=is_decode)
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, sq, cfg.d_model)
        x = x + self.o_proj(merged) + (self.o_lora(merged, loop_idx) if self.o_lora is not None else 0.0)
        return x + self.mlp(self.post_attention_layernorm(x)), shared_kv
class LoopedSSACore(nn.Module):
    """Weight-tied Looped Tree-SSA top-level encoder with Loop-0 shared KV caches."""
    def __init__(self, cfg: PHOTONHybridConfig, max_seq_len: int) -> None:
        super().__init__()
        self.cfg, self.rope = cfg, RotaryEmbedding(cfg.head_dim, max_seq_len=max_seq_len, theta=cfg.rope_theta)
        self.loop_emb = nn.Embedding(cfg.num_loops, cfg.d_model)
        self.layers = nn.ModuleList([LoopedSSABlock(cfg) for _ in range(cfg.core_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    def create_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> StackKVCache:
        return StackKVCache([SparseLayerKVCache(batch_size, self.cfg.n_kv_heads, self.cfg.head_dim, max_len, device, dtype, self.cfg.block_size) for _ in range(self.cfg.core_layers)])
    def forward(self, x: Tensor, cache: StackKVCache | None = None, is_decode: bool = False) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D [B, S, D], got {tuple(x.shape)}")
        start_offset = cache.seq_len if cache is not None else 0
        cos, sin = self.rope.get_cos_sin(x.shape[1], offset=start_offset, device=x.device, dtype=x.dtype)
        h, shared_kvs = x, [None] * len(self.layers)
        early_stag = self.cfg.top_attn_mask_mode == "early_staggered" and self.cfg.num_loops >= 2
        for r in range(self.cfg.num_loops):
            h = h + self.loop_emb.weight[r].to(dtype=h.dtype)
            for l_idx, layer in enumerate(self.layers):
                run_attn = not (early_stag and r == (l_idx % 2))
                first_r = (1 if (early_stag and l_idx % 2 == 0) else 0)
                write_kv = run_attn and (r == first_r)
                lc = cache.layers[l_idx] if cache is not None else None
                assert lc is None or isinstance(lc, SparseLayerKVCache)
                h, kv_out = layer(h, cos, sin, r, start_offset, kv_cache=lc, shared_kv=None if (cache is not None or write_kv) else shared_kvs[l_idx], is_decode=is_decode, write_kv=write_kv, run_attn=run_attn)
                if cache is None and write_kv:
                    shared_kvs[l_idx] = kv_out
        return self.norm(h)
    def prefill(self, x: Tensor, max_cache_len: int | None = None) -> tuple[Tensor, StackKVCache]:
        cache = self.create_cache(x.shape[0], max(x.shape[1], max_cache_len or x.shape[1]), x.device, x.dtype)
        return self.forward(x, cache=cache, is_decode=False), cache
    def step(self, x_step: Tensor, cache: StackKVCache) -> Tensor: return self.forward(x_step, cache=cache, is_decode=True)
class SparseTokenBypass(nn.Module):
    """Shifted causal exact-token Tree-SSA bypass (optional causal Conv1d induction keys)."""
    def __init__(self, cfg: PHOTONHybridConfig) -> None:
        super().__init__()
        self.cfg, self.b_dim, self.n_heads = cfg, cfg.effective_bypass_dim, cfg.bypass_n_heads
        self.h_dim = self.b_dim // self.n_heads
        self.conv_k = cfg.bypass_conv_kernel
        self.q_norm, self.kv_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps), RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.k_conv = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=self.conv_k, groups=cfg.d_model, bias=True) if self.conv_k > 1 else None
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = nn.Linear(cfg.d_model, self.b_dim, bias=False), nn.Linear(cfg.d_model, self.b_dim, bias=False), nn.Linear(cfg.d_model, self.b_dim, bias=False), nn.Linear(self.b_dim, cfg.d_model, bias=False)
        self.rope, self.out_gate = RotaryEmbedding(self.h_dim, max_seq_len=cfg.max_seq_len + 2, theta=cfg.rope_theta), nn.Parameter(torch.zeros(cfg.d_model))
    def _apply_k_conv(self, h: Tensor, cache_lc: SparseLayerKVCache | None = None) -> Tensor:
        if self.k_conv is None:
            return h
        pad_len = self.conv_k - 1
        if cache_lc is None:
            h_pad = F.pad(h.transpose(1, 2), (pad_len, 0))
        else:
            prev = cache_lc.conv_hist if cache_lc.conv_hist is not None else torch.zeros((h.shape[0], pad_len, h.shape[2]), device=h.device, dtype=h.dtype)
            cat = torch.cat([prev, h], dim=1)
            cache_lc.conv_hist = cat[:, -pad_len:, :].detach()
            h_pad = cat.transpose(1, 2)
        return self.k_conv(h_pad).transpose(1, 2)
    def _proj_kv(self, tok_emb: Tensor, offset: int, cache_lc: SparseLayerKVCache | None = None) -> tuple[Tensor, Tensor, Tensor]:
        h = self.kv_norm(tok_emb)
        h_k = self._apply_k_conv(h, cache_lc=cache_lc)
        k_pre, v_new = _to_heads(self.k_proj(h_k), self.n_heads, self.h_dim), _to_heads(self.v_proj(h), self.n_heads, self.h_dim)
        cos_k, sin_k = self.rope.get_cos_sin(tok_emb.shape[1], offset=offset, device=tok_emb.device, dtype=tok_emb.dtype)
        return k_pre, apply_rotary_pos_emb(k_pre, k_pre, cos_k, sin_k)[1], v_new
    def _attend(self, q_src: Tensor, q_offset: int, k_post: Tensor, v_full: Tensor, mu_k: Tensor | None, vr_k: Tensor | None, q_h: Tensor, cached_lvls: TreeLevels | None = None) -> tuple[Tensor, float]:
        q_pre = _to_heads(self.q_proj(self.q_norm(q_src)), self.n_heads, self.h_dim)
        cos_q, sin_q = self.rope.get_cos_sin(q_src.shape[1], offset=q_offset, device=q_src.device, dtype=q_src.dtype)
        q_post = apply_rotary_pos_emb(q_pre, q_pre, cos_q, sin_q)[0]
        attn_out, keys_read = _tree_attend(q_pre, q_post, k_post, v_full, mu_k, vr_k, q_h, self.cfg.bypass_block_size, self.cfg.bypass_top_k, self.cfg.bypass_local_window, self.cfg.bypass_pin_sink, self.cfg.tree_fanout, self.cfg.beta_route, max_q_pos=q_offset + q_src.shape[1] - 2 if q_offset > 0 else None, cached_levels=cached_lvls)
        return self.o_proj(attn_out.transpose(1, 2).contiguous().view(q_src.shape[0], q_src.shape[1], self.b_dim)) * self.out_gate.to(dtype=q_src.dtype), keys_read
    def create_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> StackKVCache:
        return StackKVCache([SparseLayerKVCache(batch_size, self.n_heads, self.h_dim, max(1, max_len), device, dtype, self.cfg.bypass_block_size)])
    def append_kv(self, tok_emb: Tensor, cache: StackKVCache, is_decode: bool = True) -> None:
        lc = cache.layers[0]
        assert isinstance(lc, SparseLayerKVCache)
        k_pre, k_post, v_new = self._proj_kv(tok_emb, lc.seq_len, cache_lc=lc)
        lc.append_kv(k_post, v_new, k_pre=k_pre, is_decode=is_decode)
    def query_step(self, x_hat: Tensor, cache: StackKVCache, is_decode: bool = True) -> Tensor:
        lc = cache.layers[0]
        assert isinstance(lc, SparseLayerKVCache)
        if lc.seq_len == 0: return x_hat
        delta, keys_read = self._attend(x_hat, lc.seq_len, *lc.get_kv(), *lc.get_summaries(), torch.tensor([lc.seq_len - 1], device=x_hat.device, dtype=torch.long), cached_lvls=lc.get_tree_levels(self.cfg.tree_fanout))
        lc.record_read(keys_read, is_decode=is_decode)
        return x_hat + delta
    def forward(self, x_hat_0: Tensor, dec_tok_emb: Tensor) -> Tensor:
        s = x_hat_0.shape[1] - 1
        if s <= 0: return x_hat_0
        k_pre, k_post, v_full = self._proj_kv(dec_tok_emb[:, :-1, :], offset=0)
        delta_tail = self._attend(x_hat_0[:, 1:, :], 1, k_post, v_full, *_complete_summaries(k_pre, self.cfg.bypass_block_size), torch.arange(s, device=x_hat_0.device, dtype=torch.long))[0]
        return x_hat_0 + torch.cat([torch.zeros_like(x_hat_0[:, :1, :]), delta_tail], dim=1)

class PHOTONLoopedSSAModel(PHOTONModel):
    """PHOTON hierarchy with a Weight-Tied Looped Tree-SSA top-level encoder core."""
    config: PHOTONHybridConfig
    def __init__(self, config: PHOTONHybridConfig) -> None:
        super().__init__(config.to_untied_photon_config(top_layers=1))
        self.config = config
        self.encoders[-1] = LoopedSSACore(config, max_seq_len=max(16, (config.max_seq_len + config.meta_context_len - 1) // config.meta_context_len))
        self.token_bypass: SparseTokenBypass | None = None
        self._init_weights()
    @property
    def top_core(self) -> LoopedSSACore:
        assert isinstance(self.encoders[-1], LoopedSSACore)
        return self.encoders[-1]
    def _init_weights(self) -> None:
        super()._init_weights()
        for mod in self.modules():
            if isinstance(mod, _LoopLoRA): mod.reset_parameters()
        if getattr(self, "token_bypass", None) is not None:
            assert self.token_bypass is not None
            nn.init.zeros_(self.token_bypass.out_gate)

class PHOTONBypassSSAModel(PHOTONLoopedSSAModel):
    """PHOTONLoopedSSAModel augmented with SparseTokenBypass exact-token cross-retrieval."""
    def __init__(self, config: PHOTONHybridConfig) -> None:
        super().__init__(replace(config, use_token_bypass=True))
        self.token_bypass = SparseTokenBypass(self.config)
        self._init_weights()
    def forward(self, input_ids: Tensor, compute_loss: bool = False, alpha_rec: float | None = None, return_states: bool = False) -> PHOTONOutput:
        base = super().forward(input_ids, compute_loss=False, return_states=True)
        assert self.token_bypass is not None and base.encoder_states is not None and base.decoder_reconstructions is not None
        dec_tok_emb = self.dec_embedder(input_ids)
        x_hat_0 = self.token_bypass(base.decoder_reconstructions[0], dec_tok_emb)
        base.decoder_reconstructions[0], logits = x_hat_0, self.lm_head(x_hat_0)
        tok_loss = rec_loss = bn_loss = tot_loss = None
        if compute_loss:
            if input_ids.shape[1] < 2: raise ValueError("compute_loss requires seq_len >= 2")
            tok_loss = F.cross_entropy(logits[:, 1:, :].reshape(-1, self.config.vocab_size), input_ids[:, 1:].reshape(-1))
            terms = [(1.0 - F.cosine_similarity(base.decoder_reconstructions[i], base.encoder_states[i - 1], dim=-1)).mean() for i in range(1, self.config.n_levels)]
            bn_loss = terms[-1] if terms else logits.new_zeros(())
            if self.config.include_level0_rec_loss and self.config.n_levels >= 2: terms.append((1.0 - F.cosine_similarity(x_hat_0, dec_tok_emb, dim=-1)).mean())
            rec_loss = sum(terms[1:], terms[0]) if terms else logits.new_zeros(())
            alpha = self.config.alpha_rec if alpha_rec is None else alpha_rec
            tot_loss = tok_loss + alpha * rec_loss if alpha > 0.0 else tok_loss
        return PHOTONOutput(logits, tok_loss, rec_loss, bn_loss, tot_loss, base.encoder_states if return_states else None, base.decoder_reconstructions if return_states else None)
    def parameter_breakdown(self) -> dict[str, int]:
        assert self.token_bypass is not None
        return {**super().parameter_breakdown(), "token_bypass": sum(p.numel() for p in self.token_bypass.parameters())}

def _step_dec(model: PHOTONLoopedSSAModel, lvl: int, inp: Tensor, lc: StackKVCache, g_caches: list[StackKVCache], tracker: KVTrafficTracker) -> Tensor:
    out = model.decoders[lvl].step(inp, cache=lc)
    tracker.observe(g_caches)
    return out


def _bypass_decode_level(model: PHOTONLoopedSSAModel, lvl: int, cond: Tensor, enc_c: list[StackKVCache], g_caches: list[StackKVCache], bypass_c: StackKVCache, tracker: KVTrafficTracker, rec_mode: bool, greedy: bool, temperature: float, return_logits: bool, meta_idx: int, hook: Callable[[int, int, Tensor, Tensor], Tensor] | None) -> tuple[Tensor | None, Tensor, list[Tensor]]:
    cfg, bypass = model.config, model.token_bypass
    assert bypass is not None
    c_l, r_l = cfg.chunk_sizes[lvl], cfg.converter_prefix_len
    lc = model.decoders[lvl].create_cache(cond.shape[0], r_l + max(c_l - 1, 0), cond.device, cond.dtype)
    tracker.push_local(lc)
    pred = model.decoders[lvl].forward(model.converters[lvl].convert_single(cond), cache=lc, is_decode=True)[:, -1:, :]
    tracker.observe(g_caches)
    toks_l, lgs_l, states = [], [], []
    if lvl == 0:
        for j in range(c_l):
            logits_j = model.lm_head(bypass.query_step(pred, bypass_c, is_decode=True)[:, 0, :])
            tok_j = _sample_token(logits_j, greedy=greedy, temperature=temperature)
            toks_l.append(tok_j)
            if return_logits: lgs_l.append(logits_j)
            tok_emb = model.dec_embedder(tok_j).unsqueeze(1)
            bypass.append_kv(tok_emb, bypass_c, is_decode=True)
            tracker.observe(g_caches)
            if j + 1 < c_l: pred = _step_dec(model, 0, tok_emb, lc, g_caches, tracker)
        tracker.pop_local(lc)
        t_cat = torch.stack(toks_l, dim=1)
        x1 = None if rec_mode else model.encoders[0].step(model.chunkers[0](model.base_embedder(t_cat)), cache=enc_c[0])
        tracker.observe(g_caches)
        return x1, t_cat, lgs_l
    if rec_mode:
        states = [pred]
        for _ in range(1, c_l):
            pred = _step_dec(model, lvl, pred, lc, g_caches, tracker)
            states.append(pred)
        tracker.pop_local(lc)
        for p_j in states:
            _, st, sl = _bypass_decode_level(model, lvl - 1, p_j, enc_c, g_caches, bypass_c, tracker, True, greedy, temperature, return_logits, meta_idx, hook)
            toks_l.append(st)
            lgs_l.extend(sl)
        xl = model.top_core.step(model.chunkers[lvl](torch.cat(states, dim=1)), cache=enc_c[-1]) if lvl == cfg.n_levels - 1 else None
    else:
        for j in range(c_l):
            lx, st, sl = _bypass_decode_level(model, lvl - 1, pred, enc_c, g_caches, bypass_c, tracker, False, greedy, temperature, return_logits, meta_idx, hook)
            assert lx is not None
            states.append(hook(meta_idx, j, pred, lx) if (lvl == cfg.n_levels - 1 and hook is not None) else lx)
            toks_l.append(st)
            lgs_l.extend(sl)
            if j + 1 < c_l: pred = _step_dec(model, lvl, states[-1], lc, g_caches, tracker)
        tracker.pop_local(lc)
        xl = model.encoders[lvl].step(model.chunkers[lvl](torch.cat(states, dim=1)), cache=enc_c[lvl])
    tracker.observe(g_caches)
    return xl, torch.cat(toks_l, dim=1), lgs_l


@torch.inference_mode()
def _bypass_generate(model: PHOTONLoopedSSAModel, prompt_ids: Tensor, max_new_tokens: int, rec_mode: bool, greedy: bool, temperature: float, return_logits: bool, hook: Callable[[int, int, Tensor, Tensor], Tensor] | None = None) -> GenerationMetrics:
    _validate_gen_args(prompt_ids, max_new_tokens)
    cfg, bypass = model.config, model.token_bypass
    assert bypass is not None
    bsz, p_len, meta, top_idx = prompt_ids.shape[0], prompt_ids.shape[1], cfg.meta_context_len, cfg.n_levels - 1
    if p_len % meta != 0: raise ValueError(f"prompt_len ({p_len}) must be divisible by C_{{<=L}} ({meta})")
    dev, dtype, n_meta, tracker = prompt_ids.device, model.top_start_latent.dtype, math.ceil(max_new_tokens / meta), KVTrafficTracker()
    tot_pad, top_max = p_len + n_meta * meta, max(1, (p_len // meta) + n_meta)
    _sync_device(dev)
    t0, bypass_c = time.perf_counter(), bypass.create_cache(bsz, tot_pad, dev, dtype)
    if p_len > 0:
        max_lens = ([max(1, p_len // cfg.cumulative_chunk_len(l)) for l in range(1, cfg.n_levels)] + [top_max]) if rec_mode else [max(1, tot_pad // cfg.cumulative_chunk_len(l)) for l in range(1, cfg.n_levels + 1)]
        states, enc_c = model.encode_hierarchy(prompt_ids, max_cache_lens=max_lens)
        bypass.append_kv(model.dec_embedder(prompt_ids), bypass_c, is_decode=False)
        tracker.observe(enc_c + [bypass_c])
        cur_top = states[-1][:, -1:, :]
        if rec_mode:
            for low_c in enc_c[:-1]: tracker.absorb_discarded(low_c)
            enc_c = [enc_c[top_idx]]
    else:
        enc_c = [model.top_core.create_cache(bsz, top_max, dev, dtype)] if rec_mode else [model.encoders[i].create_cache(bsz, max(1, tot_pad // cfg.cumulative_chunk_len(i + 1)), dev, dtype) for i in range(cfg.n_levels)]
        cur_top = model.top_start_latent.expand(bsz, 1, cfg.d_model).to(device=dev, dtype=dtype)
    g_caches = enc_c + [bypass_c]
    _sync_device(dev)
    prefill_s, gen_chunks, lg_chunks = time.perf_counter() - t0, [], []
    tracker.observe(g_caches)
    _sync_device(dev)
    t1 = time.perf_counter()
    for g in range(n_meta):
        nxt, mt, ml = _bypass_decode_level(model, top_idx, cur_top, enc_c, g_caches, bypass_c, tracker, rec_mode, greedy, temperature, return_logits, g, hook)
        assert nxt is not None
        cur_top = nxt
        gen_chunks.append(mt)
        lg_chunks.extend(ml)
    _sync_device(dev)
    tot_r, dec_r, tot_w, dec_w = tracker.finalize_traffic(g_caches)
    return build_generation_metrics(prompt_ids=prompt_ids, gen_ids=torch.cat(gen_chunks, dim=1)[:, :max_new_tokens], prefill_s=prefill_s, decode_s=time.perf_counter() - t1, peak_kv_bytes=tracker.peak_kv_bytes, decode_end_kv_bytes=sum(c.kv_memory_bytes() for c in g_caches), kv_read_bytes=tot_r, decode_kv_read_bytes=dec_r, kv_write_bytes=tot_w, decode_kv_write_bytes=dec_w, logits_trace=torch.stack(lg_chunks[:max_new_tokens], dim=1) if return_logits else None, top_state_final=cur_top, top_kv_seq_len=enc_c[-1].seq_len)


@torch.inference_mode()
def hybrid_hier_generate(model: PHOTONLoopedSSAModel, prompt_ids: Tensor, max_new_tokens: int, greedy: bool = True, temperature: float = 1.0, return_logits: bool = False, bottleneck_consistency_hook: Callable[[int, int, Tensor, Tensor], Tensor] | None = None) -> GenerationMetrics:
    """Hierarchical Generation (HierGen) for PHOTONLoopedSSAModel and PHOTONBypassSSAModel."""
    return hier_generate(model, prompt_ids, max_new_tokens, greedy, temperature, return_logits, bottleneck_consistency_hook) if model.token_bypass is None else _bypass_generate(model, prompt_ids, max_new_tokens, False, greedy, temperature, return_logits, bottleneck_consistency_hook)


@torch.inference_mode()
def hybrid_rec_generate(model: PHOTONLoopedSSAModel, prompt_ids: Tensor, max_new_tokens: int, greedy: bool = True, temperature: float = 1.0, return_logits: bool = False) -> GenerationMetrics:
    """Recursive Generation (RecGen) retaining ONLY n_core_layers Loop-0 top KV (+ compact bypass KV)."""
    return rec_generate(model, prompt_ids, max_new_tokens, greedy, temperature, return_logits) if model.token_bypass is None else _bypass_generate(model, prompt_ids, max_new_tokens, model.config.n_levels > 1, greedy, temperature, return_logits)
