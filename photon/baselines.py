"""Baseline models (Vanilla LLaMA Transformer and Block Transformer) + parameter-matched builder.

Provides:
  - VanillaLLaMAModel: Horizontal token-by-token causal LLaMA Transformer (Tables 4–6)
  - BlockTransformerModel: Single-level (L=1) Block Transformer (Ho et al. 2024; Tables 7–9)
  - build_matched_models: Builds Vanilla, Block, PHOTON (2,2), and PHOTON (4,4) within +/-5% params
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from photon.blocks import StackKVCache, TransformerStack
from photon.config import BlockTransformerConfig, PHOTONConfig, VanillaTransformerConfig
from photon.model import PHOTONModel


@dataclass
class VanillaOutput:
    """Structured output of VanillaLLaMAModel.forward()."""

    logits: torch.Tensor
    token_loss: torch.Tensor | None = None


class VanillaLLaMAModel(nn.Module):
    """Standard horizontal token-by-token LLaMA Transformer baseline (Tables 4–6)."""

    def __init__(self, config: VanillaTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.transformer = TransformerStack(
            n_layers=config.n_layers,
            d_model=config.d_model,
            intermediate_size=config.intermediate_size,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / (2.0 * max(self.config.n_layers, 1)) ** 0.5
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("down_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, compute_loss: bool = False) -> VanillaOutput:
        """Full causal forward pass. `logits[:, i]` predicts `input_ids[:, i + 1]`."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        h = self.transformer(h)
        logits = self.lm_head(h)
        token_loss: torch.Tensor | None = None
        if compute_loss:
            if input_ids.shape[1] < 2:
                raise ValueError("compute_loss requires seq_len >= 2")
            token_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                input_ids[:, 1:].reshape(-1),
            )
        return VanillaOutput(logits=logits, token_loss=token_loss)

    def prefill(
        self,
        input_ids: torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, StackKVCache]:
        """Prefill prompt tokens and return (logits [B, T, V], populated StackKVCache)."""
        h = self.embed_tokens(input_ids)
        h_out, cache = self.transformer.prefill(h, max_cache_len=max_cache_len)
        return self.lm_head(h_out), cache

    def step(self, next_token_ids: torch.Tensor, cache: StackKVCache) -> torch.Tensor:
        """Single-token incremental decoding step returning logits [B, 1, V]."""
        if next_token_ids.ndim == 1:
            next_token_ids = next_token_ids.unsqueeze(1)
        h = self.embed_tokens(next_token_ids)
        h_out = self.transformer.step(h, cache=cache)
        return self.lm_head(h_out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        return {
            "embed_tokens": sum(p.numel() for p in self.embed_tokens.parameters()),
            "transformer_blocks": sum(p.numel() for p in self.transformer.layers.parameters()),
            "final_norm": sum(p.numel() for p in self.transformer.norm.parameters()),
            "lm_head": sum(p.numel() for p in self.lm_head.parameters()),
            "total": self.count_parameters(),
        }


class BlockTransformerModel(PHOTONModel):
    """Single-level (L=1) Block Transformer baseline (Ho et al. 2024; Tables 7–9)."""

    def __init__(self, config: BlockTransformerConfig) -> None:
        self.block_config = config
        super().__init__(config.to_photon_config())


def _match_intermediate_size(
    target_params: int,
    base_params_without_mlp: int,
    total_layers: int,
    d_model: int,
    round_to: int = 8,
) -> int:
    """Compute intermediate_size (rounded to `round_to`) matching target_params closely."""
    denom = 3 * total_layers * d_model
    raw_int = max(round_to, round((target_params - base_params_without_mlp) / denom / round_to) * round_to)
    return int(raw_int)


def _approx_transformer_non_mlp_params(
    n_layers: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
) -> int:
    head_dim = d_model // n_heads
    kv_dim = n_kv_heads * head_dim
    per_layer_attn_norm = 2 * d_model * d_model + 2 * d_model * kv_dim + 2 * d_model
    return n_layers * per_layer_attn_norm


def build_matched_models(
    vocab_size: int = 256,
    d_model: int = 192,
    intermediate_size: int = 512,
    n_heads: int = 6,
    enc_layers_per_level: int = 2,
    dec_layers_per_level: int = 2,
    converter_prefix_len: int = 2,
    alpha_rec: float = 0.0,
    max_seq_len: int = 2048,
    device: torch.device | str | None = None,
) -> dict[str, nn.Module]:
    """Construct Vanilla, Block (C=4), PHOTON (2,2), and PHOTON (4,4) matched within +/-5% params.

    Uses PHOTON (4,4) as the reference parameter budget and tunes intermediate_size
    (preserving identical d_model, n_heads, and total Transformer depth) so all models
    sit within ~1–2% of the reference parameter count.
    """
    total_layers = 2 * (enc_layers_per_level + dec_layers_per_level)
    block_layers = total_layers // 2
    token_layers = total_layers - block_layers

    photon_4x4_cfg = PHOTONConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        intermediate_size=intermediate_size,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        chunk_sizes=(4, 4),
        enc_layers_per_level=(enc_layers_per_level, enc_layers_per_level),
        dec_layers_per_level=(dec_layers_per_level, dec_layers_per_level),
        converter_prefix_len=converter_prefix_len,
        alpha_rec=alpha_rec,
        max_seq_len=max_seq_len,
    )
    photon_4x4 = PHOTONModel(photon_4x4_cfg)
    target_params = photon_4x4.count_parameters()

    non_mlp = _approx_transformer_non_mlp_params(total_layers, d_model, n_heads, n_heads)

    # Vanilla non-MLP params: emb + lm_head + 1 final norm + non_mlp
    vanilla_base = 2 * vocab_size * d_model + d_model + non_mlp
    vanilla_int = _match_intermediate_size(target_params, vanilla_base, total_layers, d_model)
    vanilla = VanillaLLaMAModel(
        VanillaTransformerConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            intermediate_size=vanilla_int,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            n_layers=total_layers,
            max_seq_len=max_seq_len,
        )
    )

    # Block (C=4) non-MLP params: base_emb + dec_emb + lm_head + converter + start + 2 norms + non_mlp
    block_base = (
        vocab_size * (d_model // 4)
        + 2 * vocab_size * d_model
        + (converter_prefix_len * d_model * d_model + converter_prefix_len * d_model)
        + 3 * d_model
        + non_mlp
    )
    block_int = _match_intermediate_size(target_params, block_base, total_layers, d_model)
    block = BlockTransformerModel(
        BlockTransformerConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            intermediate_size=block_int,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            block_size=4,
            block_layers=block_layers,
            token_layers=token_layers,
            converter_prefix_len=converter_prefix_len,
            max_seq_len=max_seq_len,
        )
    )

    # PHOTON (2,2) non-MLP params: base_emb(d/2) + chunker_l2(2) + 2 converters + dec_emb + lm_head + 5*d + non_mlp
    p22_base = (
        vocab_size * (d_model // 2)
        + (2 * d_model * d_model + 3 * d_model)
        + 2 * (converter_prefix_len * d_model * d_model + converter_prefix_len * d_model)
        + 2 * vocab_size * d_model
        + 5 * d_model
        + non_mlp
    )
    p22_int = _match_intermediate_size(target_params, p22_base, total_layers, d_model)
    photon_2x2 = PHOTONModel(
        PHOTONConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            intermediate_size=p22_int,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            chunk_sizes=(2, 2),
            enc_layers_per_level=(enc_layers_per_level, enc_layers_per_level),
            dec_layers_per_level=(dec_layers_per_level, dec_layers_per_level),
            converter_prefix_len=converter_prefix_len,
            alpha_rec=alpha_rec,
            max_seq_len=max_seq_len,
        )
    )

    models: dict[str, nn.Module] = {
        "vanilla": vanilla,
        "block": block,
        "photon_2x2": photon_2x2,
        "photon_4x4": photon_4x4,
    }
    if device is not None:
        dev = torch.device(device)
        for model in models.values():
            model.to(dev)
    return models
