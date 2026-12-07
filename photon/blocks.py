"""LLaMA-style causal Transformer primitives with exact KV-cache memory & traffic accounting.

Provides:
  - RMSNorm, RotaryEmbedding, SwiGLUMLP, CausalAttention, TransformerBlock, TransformerStack
  - LayerKVCache and StackKVCache tracking both active/peak KV tensor bytes AND
    cumulative KV read/write traffic bytes (distinguishing prefill vs decode traffic).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA style, weight-only)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings (RoPE) supporting arbitrary start offsets."""

    inv_freq: torch.Tensor
    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self._max_cached = seq_len

    def get_cos_sin(
        self,
        seq_len: int,
        offset: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        target_device = device if device is not None else self.inv_freq.device
        if needed > self._max_cached or self.cos_cached.device != target_device:
            self._build_cache(max(needed, self._max_cached, 64), device=target_device)
        cos = self.cos_cached[offset:needed].to(dtype=dtype)
        sin = self.sin_cached[offset:needed].to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query/key tensors of shape [B, H, S, head_dim]."""
    cos_u = cos.unsqueeze(0).unsqueeze(0)
    sin_u = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


class LayerKVCache:
    """Single-layer KV cache with pre-allocated storage and exact byte traffic counters."""

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if batch_size <= 0 or n_kv_heads <= 0 or head_dim <= 0 or max_len <= 0:
            raise ValueError("All KV cache dimensions must be positive")
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self.device = device
        self.dtype = dtype

        self.k_buf = torch.empty((batch_size, n_kv_heads, max_len, head_dim), device=device, dtype=dtype)
        self.v_buf = torch.empty((batch_size, n_kv_heads, max_len, head_dim), device=device, dtype=dtype)
        self.seq_len: int = 0
        self.peak_seq_len: int = 0

        self.kv_write_bytes: int = 0
        self.kv_read_bytes: int = 0
        self.prefill_kv_read_bytes: int = 0
        self.decode_kv_read_bytes: int = 0
        self.prefill_kv_write_bytes: int = 0
        self.decode_kv_write_bytes: int = 0

    def _grow(self, needed: int) -> None:
        new_max = max(needed, self.max_len * 2)
        new_k = torch.empty(
            (self.batch_size, self.n_kv_heads, new_max, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        new_v = torch.empty_like(new_k)
        if self.seq_len > 0:
            new_k[:, :, : self.seq_len, :] = self.k_buf[:, :, : self.seq_len, :]
            new_v[:, :, : self.seq_len, :] = self.v_buf[:, :, : self.seq_len, :]
        self.k_buf = new_k
        self.v_buf = new_v
        self.max_len = new_max

    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        is_decode: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append k_new, v_new of shape [B, H_kv, S_new, head_dim] and return full prefix K, V."""
        s_new = k_new.shape[2]
        end = self.seq_len + s_new
        if end > self.max_len:
            self._grow(end)
        self.k_buf[:, :, self.seq_len : end, :] = k_new
        self.v_buf[:, :, self.seq_len : end, :] = v_new
        self.seq_len = end
        if end > self.peak_seq_len:
            self.peak_seq_len = end

        elem_bytes = k_new.element_size()
        written = 2 * self.batch_size * self.n_kv_heads * s_new * self.head_dim * elem_bytes
        read = 2 * self.batch_size * self.n_kv_heads * end * self.head_dim * elem_bytes
        self.kv_write_bytes += written
        self.kv_read_bytes += read
        if is_decode:
            self.decode_kv_write_bytes += written
            self.decode_kv_read_bytes += read
        else:
            self.prefill_kv_write_bytes += written
            self.prefill_kv_read_bytes += read

        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :]

    def active_kv_bytes(self) -> int:
        """Exact byte size of the currently populated KV entries (K + V)."""
        elem_bytes = self.k_buf.element_size()
        return 2 * self.batch_size * self.n_kv_heads * self.seq_len * self.head_dim * elem_bytes

    def peak_kv_bytes(self) -> int:
        """Exact peak active KV byte size reached over this cache's lifetime."""
        elem_bytes = self.k_buf.element_size()
        return 2 * self.batch_size * self.n_kv_heads * self.peak_seq_len * self.head_dim * elem_bytes

    def allocated_kv_bytes(self) -> int:
        """Physical backing buffer bytes allocated for K + V."""
        return (self.k_buf.numel() + self.v_buf.numel()) * self.k_buf.element_size()

    def clear(self) -> None:
        """Reset active sequence position to 0 without losing cumulative traffic counters."""
        self.seq_len = 0


class StackKVCache:
    """Multi-layer KV cache for a TransformerStack with aggregated memory & traffic queries."""

    def __init__(self, layers: list[LayerKVCache]) -> None:
        self.layers = layers

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len if self.layers else 0

    def kv_memory_bytes(self) -> int:
        """Current active KV memory in bytes across all layers."""
        return sum(layer.active_kv_bytes() for layer in self.layers)

    def peak_kv_memory_bytes(self) -> int:
        """Peak active KV memory in bytes across all layers."""
        return sum(layer.peak_kv_bytes() for layer in self.layers)

    def allocated_kv_bytes(self) -> int:
        """Physical allocated KV tensor bytes across all layers."""
        return sum(layer.allocated_kv_bytes() for layer in self.layers)

    @property
    def kv_read_bytes(self) -> int:
        return sum(layer.kv_read_bytes for layer in self.layers)

    @property
    def kv_write_bytes(self) -> int:
        return sum(layer.kv_write_bytes for layer in self.layers)

    @property
    def decode_kv_read_bytes(self) -> int:
        return sum(layer.decode_kv_read_bytes for layer in self.layers)

    @property
    def decode_kv_write_bytes(self) -> int:
        return sum(layer.decode_kv_write_bytes for layer in self.layers)

    @property
    def prefill_kv_read_bytes(self) -> int:
        return sum(layer.prefill_kv_read_bytes for layer in self.layers)

    def clear(self) -> None:
        for layer in self.layers:
            layer.clear()


class SwiGLUMLP(nn.Module):
    """LLaMA SwiGLU feed-forward network (no biases)."""

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CausalAttention(nn.Module):
    """Multi-head / Grouped-Query causal self-attention with RoPE and KV caching."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, hdim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, hdim)
            .reshape(bsz, n_kv * self.n_rep, seq_len, hdim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        is_decode: bool = True,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        past_len = 0
        if kv_cache is not None:
            past_len = kv_cache.seq_len
            k, v = kv_cache.update(k, v, is_decode=is_decode)

        k_attn = self._repeat_kv(k)
        v_attn = self._repeat_kv(v)

        if past_len == 0 and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
        else:
            # Multi-token append onto an existing prefix: position i attends to [0 .. past_len + i].
            total_len = past_len + seq_len
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=causal_mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(attn_out)


class TransformerBlock(nn.Module):
    """Pre-norm LLaMA causal Transformer block (RMSNorm + CausalAttention + SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        n_heads: int,
        n_kv_heads: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.self_attn = CausalAttention(d_model, n_heads, n_kv_heads)
        self.post_attention_layernorm = RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLUMLP(d_model, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        is_decode: bool = True,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache, is_decode=is_decode)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TransformerStack(nn.Module):
    """Stack of LLaMA TransformerBlocks + final RMSNorm + RoPE + KV-cache helpers."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        intermediate_size: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, theta=rope_theta)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    intermediate_size=intermediate_size,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model, eps=rms_norm_eps)

    def create_cache(
        self,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> StackKVCache:
        return StackKVCache(
            [
                LayerKVCache(
                    batch_size=batch_size,
                    n_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    max_len=max_len,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.n_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: StackKVCache | None = None,
        is_decode: bool = False,
    ) -> torch.Tensor:
        """Run full or incremental forward pass through all blocks and final RMSNorm."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, S, D], got shape {tuple(x.shape)}")
        seq_len = x.shape[1]
        offset = cache.seq_len if cache is not None else 0
        cos, sin = self.rope.get_cos_sin(seq_len, offset=offset, device=x.device, dtype=x.dtype)
        h = x
        for idx, layer in enumerate(self.layers):
            layer_cache = cache.layers[idx] if cache is not None else None
            h = layer(h, cos, sin, kv_cache=layer_cache, is_decode=is_decode)
        return self.norm(h)

    def prefill(
        self,
        x: torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, StackKVCache]:
        """Prefill a sequence x [B, S, D] and return (output [B, S, D], populated StackKVCache)."""
        bsz, seq_len, _ = x.shape
        alloc_len = max(seq_len, max_cache_len if max_cache_len is not None else seq_len)
        cache = self.create_cache(bsz, max_len=alloc_len, device=x.device, dtype=x.dtype)
        out = self.forward(x, cache=cache, is_decode=False)
        return out, cache

    def step(
        self,
        x_step: torch.Tensor,
        cache: StackKVCache,
    ) -> torch.Tensor:
        """Advance the stack by one (or more) decoding step(s) updating cache in place."""
        return self.forward(x_step, cache=cache, is_decode=True)
