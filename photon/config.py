"""Configuration dataclasses and paper/local presets for Fujitsu PHOTON (arXiv:2512.20687v2).

Faithfully encodes the architectural parameters from Tables 4–12 of:
  Ichikawa et al., "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed
  and Memory-Efficient Language Generation" (arXiv:2512.20687v2, Jan 2026).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_transformer_dims(
    vocab_size: int,
    d_model: int,
    intermediate_size: int,
    n_heads: int,
    n_kv_heads: int,
    max_seq_len: int,
    rope_theta: float,
    rms_norm_eps: float,
) -> None:
    _validate_positive_int("vocab_size", vocab_size)
    _validate_positive_int("d_model", d_model)
    _validate_positive_int("intermediate_size", intermediate_size)
    _validate_positive_int("n_heads", n_heads)
    _validate_positive_int("n_kv_heads", n_kv_heads)
    _validate_positive_int("max_seq_len", max_seq_len)
    if d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
    head_dim = d_model // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    if rope_theta <= 0.0:
        raise ValueError(f"rope_theta must be positive, got {rope_theta}")
    if rms_norm_eps <= 0.0:
        raise ValueError(f"rms_norm_eps must be positive, got {rms_norm_eps}")


@dataclass(frozen=True)
class PHOTONConfig:
    """Configuration for an L-level PHOTON hierarchical autoregressive model."""

    vocab_size: int = 256
    d_model: int = 192
    intermediate_size: int = 512
    n_heads: int = 6
    n_kv_heads: int = 6
    chunk_sizes: tuple[int, ...] = (4, 4)
    enc_layers_per_level: tuple[int, ...] = (2, 2)
    dec_layers_per_level: tuple[int, ...] = (2, 2)
    converter_prefix_len: int = 2
    alpha_rec: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 4096
    include_level0_rec_loss: bool = True

    def __post_init__(self) -> None:
        _validate_transformer_dims(
            self.vocab_size,
            self.d_model,
            self.intermediate_size,
            self.n_heads,
            self.n_kv_heads,
            self.max_seq_len,
            self.rope_theta,
            self.rms_norm_eps,
        )
        if not self.chunk_sizes:
            raise ValueError("chunk_sizes must be non-empty (L >= 1)")
        n_levels = len(self.chunk_sizes)
        if len(self.enc_layers_per_level) != n_levels:
            raise ValueError(
                f"enc_layers_per_level length ({len(self.enc_layers_per_level)}) "
                f"must match chunk_sizes length ({n_levels})"
            )
        if len(self.dec_layers_per_level) != n_levels:
            raise ValueError(
                f"dec_layers_per_level length ({len(self.dec_layers_per_level)}) "
                f"must match chunk_sizes length ({n_levels})"
            )
        for idx, c in enumerate(self.chunk_sizes, start=1):
            _validate_positive_int(f"chunk_sizes[{idx - 1}]", c)
        for idx, nl in enumerate(self.enc_layers_per_level, start=1):
            _validate_positive_int(f"enc_layers_per_level[{idx - 1}]", nl)
        for idx, nl in enumerate(self.dec_layers_per_level, start=1):
            _validate_positive_int(f"dec_layers_per_level[{idx - 1}]", nl)
        if self.d_model % self.chunk_sizes[0] != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by C_1 ({self.chunk_sizes[0]}) "
                "so base_embed_dim = d_model // C_1 is exact"
            )
        _validate_positive_int("converter_prefix_len", self.converter_prefix_len)
        if self.alpha_rec < 0.0:
            raise ValueError(f"alpha_rec must be non-negative, got {self.alpha_rec}")

    @property
    def n_levels(self) -> int:
        return len(self.chunk_sizes)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def base_embed_dim(self) -> int:
        return self.d_model // self.chunk_sizes[0]

    @property
    def meta_context_len(self) -> int:
        """Cumulative chunk product C_{<=L} = prod_{l=1}^L C_l."""
        return math.prod(self.chunk_sizes)

    def cumulative_chunk_len(self, level: int) -> int:
        """Return C_{<=level} for 1-indexed level in [1, L] (0 returns 1)."""
        if level < 0 or level > self.n_levels:
            raise ValueError(f"level must be in [0, {self.n_levels}], got {level}")
        return math.prod(self.chunk_sizes[:level]) if level > 0 else 1

    # --- Fujitsu Paper Presets (Tables 10, 11, 12 of arXiv:2512.20687v2) ---

    @classmethod
    def paper_600m(
        cls,
        chunk_sizes: tuple[int, ...] = (4, 4),
        alpha_rec: float = 0.0,
    ) -> PHOTONConfig:
        """Table 10: PHOTON 600M (~646.4M params, d=1664, int=4096, 4 layers/module)."""
        return cls(
            vocab_size=32000,
            d_model=1664,
            intermediate_size=4096,
            n_heads=32,
            n_kv_heads=32,
            chunk_sizes=chunk_sizes,
            enc_layers_per_level=(4, 4),
            dec_layers_per_level=(4, 4),
            converter_prefix_len=2,
            alpha_rec=alpha_rec,
            max_seq_len=4096,
        )

    @classmethod
    def paper_900m(
        cls,
        chunk_sizes: tuple[int, ...] = (4, 4),
        alpha_rec: float = 0.0,
    ) -> PHOTONConfig:
        """Table 11: PHOTON 900M (~907.2M params, d=1792, int=4608, 5 layers/module)."""
        return cls(
            vocab_size=32000,
            d_model=1792,
            intermediate_size=4608,
            n_heads=32,
            n_kv_heads=32,
            chunk_sizes=chunk_sizes,
            enc_layers_per_level=(5, 5),
            dec_layers_per_level=(5, 5),
            converter_prefix_len=2,
            alpha_rec=alpha_rec,
            max_seq_len=4096,
        )

    @classmethod
    def paper_1_2b(
        cls,
        chunk_sizes: tuple[int, ...] = (4, 4),
        alpha_rec: float = 0.0,
    ) -> PHOTONConfig:
        """Table 12: PHOTON 1.2B (~1,229.5M params, d=1920, int=5120, 6 layers/module)."""
        return cls(
            vocab_size=32000,
            d_model=1920,
            intermediate_size=5120,
            n_heads=32,
            n_kv_heads=32,
            chunk_sizes=chunk_sizes,
            enc_layers_per_level=(6, 6),
            dec_layers_per_level=(6, 6),
            converter_prefix_len=2,
            alpha_rec=alpha_rec,
            max_seq_len=4096,
        )

    @classmethod
    def local_small(
        cls,
        chunk_sizes: tuple[int, ...] = (4, 4),
        alpha_rec: float = 0.0,
        d_model: int = 192,
        intermediate_size: int = 512,
        n_heads: int = 6,
        layers_per_level: int = 2,
        vocab_size: int = 256,
    ) -> PHOTONConfig:
        """Apple M3 Pro local preset matching config/experiments.json photon_local."""
        n_levels = len(chunk_sizes)
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            intermediate_size=intermediate_size,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            chunk_sizes=chunk_sizes,
            enc_layers_per_level=(layers_per_level,) * n_levels,
            dec_layers_per_level=(layers_per_level,) * n_levels,
            converter_prefix_len=2,
            alpha_rec=alpha_rec,
            max_seq_len=2048,
        )

    @classmethod
    def from_experiments_json(
        cls,
        path: str | Path,
        chunk_sizes: tuple[int, ...] = (4, 4),
        alpha_rec: float = 0.0,
    ) -> PHOTONConfig:
        """Load local PHOTON preset from config/experiments.json."""
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = data["photon_local"]
        n_levels = len(chunk_sizes)
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            d_model=int(cfg["d_model"]),
            intermediate_size=int(cfg["intermediate_size"]),
            n_heads=int(cfg["n_heads"]),
            n_kv_heads=int(cfg["n_heads"]),
            chunk_sizes=tuple(int(c) for c in chunk_sizes),
            enc_layers_per_level=(int(cfg["enc_layers_per_level"]),) * n_levels,
            dec_layers_per_level=(int(cfg["dec_layers_per_level"]),) * n_levels,
            converter_prefix_len=int(cfg["converter_prefix_len"]),
            alpha_rec=alpha_rec,
            max_seq_len=2048,
        )


@dataclass(frozen=True)
class VanillaTransformerConfig:
    """Configuration for standard horizontal LLaMA-style causal Transformer (Tables 4–6)."""

    vocab_size: int = 256
    d_model: int = 192
    intermediate_size: int = 512
    n_heads: int = 6
    n_kv_heads: int = 6
    n_layers: int = 8
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 4096

    def __post_init__(self) -> None:
        _validate_transformer_dims(
            self.vocab_size,
            self.d_model,
            self.intermediate_size,
            self.n_heads,
            self.n_kv_heads,
            self.max_seq_len,
            self.rope_theta,
            self.rms_norm_eps,
        )
        _validate_positive_int("n_layers", self.n_layers)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def paper_600m(cls) -> VanillaTransformerConfig:
        """Table 4: Vanilla Transformer 600M (610,915,968 params)."""
        return cls(
            vocab_size=32000,
            d_model=1664,
            intermediate_size=4096,
            n_heads=32,
            n_kv_heads=32,
            n_layers=16,
            max_seq_len=4096,
        )

    @classmethod
    def paper_900m(cls) -> VanillaTransformerConfig:
        """Table 5: Vanilla Transformer 900M (867,114,752 params)."""
        return cls(
            vocab_size=32000,
            d_model=1792,
            intermediate_size=4608,
            n_heads=32,
            n_kv_heads=32,
            n_layers=20,
            max_seq_len=4096,
        )

    @classmethod
    def paper_1_2b(cls) -> VanillaTransformerConfig:
        """Table 6: Vanilla Transformer 1.2B (1,184,657,280 params)."""
        return cls(
            vocab_size=32000,
            d_model=1920,
            intermediate_size=5120,
            n_heads=32,
            n_kv_heads=32,
            n_layers=24,
            max_seq_len=4096,
        )


@dataclass(frozen=True)
class BlockTransformerConfig:
    """Configuration for single-level Block Transformer (Ho et al. 2024; Tables 7–9)."""

    vocab_size: int = 256
    d_model: int = 192
    intermediate_size: int = 512
    n_heads: int = 6
    n_kv_heads: int = 6
    block_size: int = 4
    block_layers: int = 4
    token_layers: int = 4
    converter_prefix_len: int = 2
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 4096

    def __post_init__(self) -> None:
        _validate_transformer_dims(
            self.vocab_size,
            self.d_model,
            self.intermediate_size,
            self.n_heads,
            self.n_kv_heads,
            self.max_seq_len,
            self.rope_theta,
            self.rms_norm_eps,
        )
        _validate_positive_int("block_size", self.block_size)
        _validate_positive_int("block_layers", self.block_layers)
        _validate_positive_int("token_layers", self.token_layers)
        _validate_positive_int("converter_prefix_len", self.converter_prefix_len)
        if self.d_model % self.block_size != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by block_size ({self.block_size})"
            )

    def to_photon_config(self) -> PHOTONConfig:
        """Represent Block Transformer as an L=1 PHOTONConfig."""
        return PHOTONConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            intermediate_size=self.intermediate_size,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            chunk_sizes=(self.block_size,),
            enc_layers_per_level=(self.block_layers,),
            dec_layers_per_level=(self.token_layers,),
            converter_prefix_len=self.converter_prefix_len,
            alpha_rec=0.0,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            max_seq_len=self.max_seq_len,
            include_level0_rec_loss=False,
        )

    @classmethod
    def paper_600m(cls) -> BlockTransformerConfig:
        """Table 7: Block Transformer 600M (~629.8M params)."""
        return cls(
            vocab_size=32000,
            d_model=1664,
            intermediate_size=4096,
            n_heads=32,
            n_kv_heads=32,
            block_size=4,
            block_layers=8,
            token_layers=8,
            converter_prefix_len=2,
            max_seq_len=4096,
        )

    @classmethod
    def paper_900m(cls) -> BlockTransformerConfig:
        """Table 8: Block Transformer 900M (~887.9M params)."""
        return cls(
            vocab_size=32000,
            d_model=1792,
            intermediate_size=4608,
            n_heads=32,
            n_kv_heads=32,
            block_size=4,
            block_layers=10,
            token_layers=10,
            converter_prefix_len=2,
            max_seq_len=4096,
        )

    @classmethod
    def paper_1_2b(cls) -> BlockTransformerConfig:
        """Table 9: Block Transformer 1.2B (~1,207.4M params)."""
        return cls(
            vocab_size=32000,
            d_model=1920,
            intermediate_size=5120,
            n_heads=32,
            n_kv_heads=32,
            block_size=4,
            block_layers=12,
            token_layers=12,
            converter_prefix_len=2,
            max_seq_len=4096,
        )
