"""Faithful PyTorch implementation of Fujitsu PHOTON (arXiv:2512.20687v2).

Implements Section 2 & Tables 10–12 of Ichikawa et al. (2026):
  - Base Embedder (d_0 = d_model // C_1)
  - Multi-level Bottom-Up Hierarchical Encoder (ContextChunker + causal ContextEncoder)
  - Multi-level Top-Down Hierarchical Decoder (ContextConverter + chunk-local ContextDecoder)
  - Dual Learning Objective: L_PHOTON = L_token + alpha * L_rec (cosine distance)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from photon.blocks import RMSNorm, StackKVCache, TransformerStack
from photon.config import PHOTONConfig


class ContextChunker(nn.Module):
    """Aggregates C_l contiguous level-(l-1) states into a single level-l chunk vector.

    Level 1 uses pure concatenation (C_1 * (D // C_1) = D, zero parameters).
    Levels l > 1 concatenate C_l states (C_l * D) and apply RMSNorm + Linear(C_l * D -> D),
    matching Tables 10–12 parameter counts exactly: C_l * D^2 + (C_l + 1) * D.
    """

    def __init__(
        self,
        chunk_size: int,
        in_dim: int,
        out_dim: int,
        use_projection: bool,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.chunk_size = chunk_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_projection = use_projection
        concat_dim = chunk_size * in_dim
        if use_projection:
            self.norm: nn.Module | None = RMSNorm(concat_dim, eps=rms_norm_eps)
            self.proj: nn.Linear | None = nn.Linear(concat_dim, out_dim, bias=True)
        else:
            if concat_dim != out_dim:
                raise ValueError(
                    f"Concatenation chunker requires chunk_size * in_dim ({concat_dim}) == out_dim ({out_dim})"
                )
            self.norm = None
            self.proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Chunk [B, M_{l-1}, D_{l-1}] into [B, M_{l-1} // C_l, D_l]."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, S, D], got shape {tuple(x.shape)}")
        bsz, seq_len, dim = x.shape
        if seq_len % self.chunk_size != 0:
            raise ValueError(
                f"Sequence length ({seq_len}) must be divisible by chunk_size ({self.chunk_size})"
            )
        if dim != self.in_dim:
            raise ValueError(f"Expected input dim {self.in_dim}, got {dim}")
        n_chunks = seq_len // self.chunk_size
        grouped = x.reshape(bsz, n_chunks, self.chunk_size * dim)
        if self.use_projection and self.norm is not None and self.proj is not None:
            return self.proj(self.norm(grouped))
        return grouped


class ContextConverter(nn.Module):
    """Expands a single level-l latent vector into R_l conditioning prefix vectors via 1D conv.

    Matches Section 2.1.2 & Tables 7–12 parameter counts exactly: R_l * D^2 + R_l * D.
    """

    def __init__(self, d_model: int, prefix_len: int = 2) -> None:
        super().__init__()
        if d_model <= 0 or prefix_len <= 0:
            raise ValueError("d_model and prefix_len must be positive")
        self.d_model = d_model
        self.prefix_len = prefix_len
        self.conv = nn.Conv1d(d_model, prefix_len * d_model, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expand [B, M_l, D] -> [B, M_l, R_l, D]."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, M_l, D], got shape {tuple(x.shape)}")
        bsz, n_chunks, dim = x.shape
        out = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return out.reshape(bsz, n_chunks, self.prefix_len, dim)

    def convert_single(self, x_single: torch.Tensor) -> torch.Tensor:
        """Expand a single latent [B, 1, D] or [B, D] into [B, R_l, D]."""
        if x_single.ndim == 2:
            x_single = x_single.unsqueeze(1)
        return self.forward(x_single).squeeze(1)


@dataclass
class PHOTONOutput:
    """Structured output of PHOTONModel.forward()."""

    logits: torch.Tensor
    token_loss: torch.Tensor | None = None
    rec_loss: torch.Tensor | None = None
    bottleneck_rec_loss: torch.Tensor | None = None
    total_loss: torch.Tensor | None = None
    encoder_states: list[torch.Tensor] | None = None
    decoder_reconstructions: dict[int, torch.Tensor] | None = None


class PHOTONModel(nn.Module):
    """L-level Parallel Hierarchical Operation for Top-Down Networks (PHOTON)."""

    def __init__(self, config: PHOTONConfig) -> None:
        super().__init__()
        self.config = config
        d_model = config.d_model
        n_levels = config.n_levels

        # Base token embedder: d_0 = d_model // C_1
        self.base_embedder = nn.Embedding(config.vocab_size, config.base_embed_dim)

        # Bottom-up encoder hierarchy (levels 1..L stored at indices 0..L-1)
        chunkers: list[ContextChunker] = []
        encoders: list[TransformerStack] = []
        for idx in range(n_levels):
            c_l = config.chunk_sizes[idx]
            in_dim = config.base_embed_dim if idx == 0 else d_model
            chunkers.append(
                ContextChunker(
                    chunk_size=c_l,
                    in_dim=in_dim,
                    out_dim=d_model,
                    use_projection=(idx > 0),
                    rms_norm_eps=config.rms_norm_eps,
                )
            )
            cum_c = config.cumulative_chunk_len(idx + 1)
            enc_max_len = max(16, (config.max_seq_len + cum_c - 1) // cum_c)
            encoders.append(
                TransformerStack(
                    n_layers=config.enc_layers_per_level[idx],
                    d_model=d_model,
                    intermediate_size=config.intermediate_size,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    max_seq_len=enc_max_len,
                    rope_theta=config.rope_theta,
                    rms_norm_eps=config.rms_norm_eps,
                )
            )
        self.chunkers = nn.ModuleList(chunkers)
        self.encoders = nn.ModuleList(encoders)

        # Learned starting latent X_hat^(L)_0 for causal shift at the coarsest level
        self.top_start_latent = nn.Parameter(torch.empty(1, 1, d_model))

        # Top-down decoder hierarchy (levels 1..L stored at indices 0..L-1)
        converters: list[ContextConverter] = []
        decoders: list[TransformerStack] = []
        for idx in range(n_levels):
            c_l = config.chunk_sizes[idx]
            converters.append(ContextConverter(d_model, prefix_len=config.converter_prefix_len))
            dec_max_len = config.converter_prefix_len + c_l + 2
            decoders.append(
                TransformerStack(
                    n_layers=config.dec_layers_per_level[idx],
                    d_model=d_model,
                    intermediate_size=config.intermediate_size,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    max_seq_len=dec_max_len,
                    rope_theta=config.rope_theta,
                    rms_norm_eps=config.rms_norm_eps,
                )
            )
        self.converters = nn.ModuleList(converters)
        self.decoders = nn.ModuleList(decoders)

        # Level-1 decoder token embedder and output LM head (untied, matching Tables 10–12)
        self.dec_embedder = nn.Embedding(config.vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        total_layers = sum(self.config.enc_layers_per_level) + sum(self.config.dec_layers_per_level)
        resid_std = 0.02 / (2.0 * max(total_layers, 1)) ** 0.5
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = resid_std if (name.endswith("o_proj") or name.endswith("down_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.top_start_latent, mean=0.0, std=0.02)

    def encode_hierarchy(
        self,
        input_ids: torch.Tensor,
        max_cache_lens: list[int] | None = None,
    ) -> tuple[list[torch.Tensor], list[StackKVCache]]:
        """Run bottom-up hierarchical prefill returning (encoder_states, encoder_caches)."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
        seq_len = input_ids.shape[1]
        meta_len = self.config.meta_context_len
        if seq_len == 0 or seq_len % meta_len != 0:
            raise ValueError(
                f"Prompt length ({seq_len}) must be a positive multiple of C_{{<=L}} ({meta_len})"
            )

        h = self.base_embedder(input_ids)
        states: list[torch.Tensor] = []
        caches: list[StackKVCache] = []
        for idx in range(self.config.n_levels):
            a_l = self.chunkers[idx](h)
            max_len = max_cache_lens[idx] if max_cache_lens is not None else a_l.shape[1]
            x_l, cache_l = self.encoders[idx].prefill(a_l, max_cache_len=max_len)
            states.append(x_l)
            caches.append(cache_l)
            h = x_l
        return states, caches

    def forward(
        self,
        input_ids: torch.Tensor,
        compute_loss: bool = False,
        alpha_rec: float | None = None,
        return_states: bool = False,
    ) -> PHOTONOutput:
        """Full parallel training/evaluation forward pass with strict autoregressive causality.

        Output `logits[:, i]` depends strictly on `input_ids[:, :i]` (zero leakage of `>= i`)
        and predicts `input_ids[:, i]`. For exact parity with standard LM next-token loss
        Eq. (10), `token_loss` evaluates cross-entropy on `logits[:, 1:]` vs `input_ids[:, 1:]`.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
        bsz, seq_len = input_ids.shape
        meta_len = self.config.meta_context_len
        if seq_len == 0 or seq_len % meta_len != 0:
            raise ValueError(
                f"Sequence length ({seq_len}) must be a positive multiple of C_{{<=L}} ({meta_len})"
            )

        d_model = self.config.d_model
        n_levels = self.config.n_levels
        r_l = self.config.converter_prefix_len

        # 1. Bottom-Up Hierarchical Encoder (l = 1 .. L)
        h = self.base_embedder(input_ids)
        encoder_states: list[torch.Tensor] = []
        for idx in range(n_levels):
            a_l = self.chunkers[idx](h)
            x_l = self.encoders[idx](a_l)
            encoder_states.append(x_l)
            h = x_l

        # 2. Top-Down Hierarchical Decoder (l = L .. 1)
        # Apply causal shift once at the top level L: chunk g sees X^(L)_{g-1} (and start latent for g=0).
        x_top = encoder_states[n_levels - 1]
        start = self.top_start_latent.expand(bsz, 1, d_model).to(dtype=x_top.dtype)
        cond = torch.cat([start, x_top[:, :-1, :]], dim=1)

        dec_tok_emb: torch.Tensor | None = None
        decoder_reconstructions: dict[int, torch.Tensor] = {}

        for idx in range(n_levels - 1, -1, -1):
            c_l = self.config.chunk_sizes[idx]
            m_l = cond.shape[1]
            prefix = self.converters[idx](cond)  # [B, m_l, r_l, D]

            if idx > 0:
                lower_targets = encoder_states[idx - 1]  # [B, m_l * c_l, D]
                lower_chunks = lower_targets.view(bsz, m_l, c_l, d_model)
            else:
                dec_tok_emb = self.dec_embedder(input_ids)  # [B, T, D]
                lower_chunks = dec_tok_emb.view(bsz, m_l, c_l, d_model)

            if c_l > 1:
                dec_in = torch.cat([prefix, lower_chunks[:, :, :-1, :]], dim=2)
            else:
                dec_in = prefix

            local_len = r_l + c_l - 1
            dec_out = self.decoders[idx](dec_in.reshape(bsz * m_l, local_len, d_model))
            recon = dec_out[:, r_l - 1 : local_len, :].reshape(bsz, m_l * c_l, d_model)
            decoder_reconstructions[idx] = recon
            cond = recon

        x_hat_0 = decoder_reconstructions[0]
        logits = self.lm_head(x_hat_0)

        token_loss: torch.Tensor | None = None
        rec_loss: torch.Tensor | None = None
        bottleneck_rec_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None

        if compute_loss:
            if seq_len < 2:
                raise ValueError("compute_loss requires seq_len >= 2")
            token_loss = F.cross_entropy(
                logits[:, 1:, :].reshape(-1, self.config.vocab_size),
                input_ids[:, 1:].reshape(-1),
            )

            # Recursive consistency cosine distance loss (Eq. 11)
            rec_terms: list[torch.Tensor] = []
            for idx in range(1, n_levels):
                # Level l = idx + 1 predicts encoder state X^(l-1) = encoder_states[idx - 1]
                cos_dist = (1.0 - F.cosine_similarity(decoder_reconstructions[idx], encoder_states[idx - 1], dim=-1)).mean()
                rec_terms.append(cos_dist)
                if idx == n_levels - 1:
                    bottleneck_rec_loss = cos_dist

            if self.config.include_level0_rec_loss and dec_tok_emb is not None and n_levels >= 2:
                cos_dist_0 = (1.0 - F.cosine_similarity(x_hat_0, dec_tok_emb, dim=-1)).mean()
                rec_terms.append(cos_dist_0)

            if rec_terms:
                rec_loss = sum(rec_terms[1:], rec_terms[0])
            else:
                rec_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
            if bottleneck_rec_loss is None:
                bottleneck_rec_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

            alpha = self.config.alpha_rec if alpha_rec is None else alpha_rec
            if alpha > 0.0:
                total_loss = token_loss + alpha * rec_loss
            else:
                total_loss = token_loss

        return PHOTONOutput(
            logits=logits,
            token_loss=token_loss,
            rec_loss=rec_loss,
            bottleneck_rec_loss=bottleneck_rec_loss,
            total_loss=total_loss,
            encoder_states=encoder_states if return_states else None,
            decoder_reconstructions=decoder_reconstructions if return_states else None,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        """Return module-by-module parameter breakdown matching Tables 10–12."""
        breakdown: dict[str, int] = {
            "base_embedder": sum(p.numel() for p in self.base_embedder.parameters()),
        }
        for idx in range(self.config.n_levels):
            lvl = idx + 1
            breakdown[f"enc_l{lvl}_chunker"] = sum(p.numel() for p in self.chunkers[idx].parameters())
            breakdown[f"enc_l{lvl}_encoder"] = sum(p.numel() for p in self.encoders[idx].parameters())
        breakdown["top_start_latent"] = self.top_start_latent.numel()
        for idx in range(self.config.n_levels - 1, -1, -1):
            lvl = idx + 1
            breakdown[f"dec_l{lvl}_converter"] = sum(p.numel() for p in self.converters[idx].parameters())
            if lvl == 1:
                breakdown["dec_l1_embedder"] = sum(p.numel() for p in self.dec_embedder.parameters())
            breakdown[f"dec_l{lvl}_decoder"] = sum(p.numel() for p in self.decoders[idx].parameters())
        breakdown["lm_head"] = sum(p.numel() for p in self.lm_head.parameters())
        breakdown["total"] = self.count_parameters()
        return breakdown
