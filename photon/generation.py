"""Inference schedules for Fujitsu PHOTON (HierGen, RecGen) & Transformer baselines.

Implements Section 2.3 and Appendix A.2 of arXiv:2512.20687v2:
  - hier_generate: Hierarchical Generation (HierGen) with bottom-up re-encoding
  - rec_generate: Recursive Generation (RecGen) retaining only top-level KV^(L)
    and parallelizing sub-chunk decoding across meta-contexts
  - vanilla_generate: Standard horizontal token-by-token KV-cached decoding
  - block_generate: Single-level Block Transformer decoding
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch

from photon.baselines import BlockTransformerModel, VanillaLLaMAModel
from photon.blocks import StackKVCache
from photon.metrics import GenerationMetrics, KVTrafficTracker, build_generation_metrics
from photon.model import PHOTONModel


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _sample_token(logits: torch.Tensor, greedy: bool = True, temperature: float = 1.0) -> torch.Tensor:
    if greedy:
        return torch.argmax(logits, dim=-1)
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive when greedy=False, got {temperature}")
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _validate_gen_args(prompt_ids: torch.Tensor, max_new_tokens: int) -> None:
    if prompt_ids.ndim != 2:
        raise ValueError(f"prompt_ids must be 2D [B, T], got shape {tuple(prompt_ids.shape)}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")


@torch.inference_mode()
def vanilla_generate(
    model: VanillaLLaMAModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    greedy: bool = True,
    temperature: float = 1.0,
    return_logits: bool = False,
) -> GenerationMetrics:
    """Horizontal token-by-token KV-cached decoding for VanillaLLaMAModel."""
    _validate_gen_args(prompt_ids, max_new_tokens)
    _, prompt_len = prompt_ids.shape
    if prompt_len == 0:
        raise ValueError("VanillaLLaMAModel requires prompt_len >= 1")
    device = prompt_ids.device

    _sync_device(device)
    t_pre0 = time.perf_counter()
    logits_pre, kv_cache = model.prefill(prompt_ids, max_cache_len=prompt_len + max_new_tokens)
    _sync_device(device)
    prefill_s = time.perf_counter() - t_pre0

    peak_kv = kv_cache.kv_memory_bytes()
    generated: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []

    _sync_device(device)
    t_dec0 = time.perf_counter()
    cur_logits = logits_pre[:, -1, :]
    for step_idx in range(max_new_tokens):
        if return_logits:
            logits_list.append(cur_logits)
        next_tok = _sample_token(cur_logits, greedy=greedy, temperature=temperature)
        generated.append(next_tok)
        if step_idx + 1 < max_new_tokens:
            step_out = model.step(next_tok, cache=kv_cache)
            cur_logits = step_out[:, -1, :]
            peak_kv = max(peak_kv, kv_cache.kv_memory_bytes())
    _sync_device(device)
    decode_s = time.perf_counter() - t_dec0

    gen_ids = torch.stack(generated, dim=1)
    logits_trace = torch.stack(logits_list, dim=1) if return_logits else None
    return build_generation_metrics(
        prompt_ids=prompt_ids,
        gen_ids=gen_ids,
        prefill_s=prefill_s,
        decode_s=decode_s,
        peak_kv_bytes=peak_kv,
        decode_end_kv_bytes=kv_cache.kv_memory_bytes(),
        kv_read_bytes=kv_cache.kv_read_bytes,
        decode_kv_read_bytes=kv_cache.decode_kv_read_bytes,
        kv_write_bytes=kv_cache.kv_write_bytes,
        decode_kv_write_bytes=kv_cache.decode_kv_write_bytes,
        logits_trace=logits_trace,
        top_kv_seq_len=kv_cache.seq_len,
    )


def _hier_decode_level(
    model: PHOTONModel,
    level_idx: int,
    cond_state: torch.Tensor,
    enc_caches: list[StackKVCache],
    tracker: KVTrafficTracker,
    greedy: bool,
    temperature: float,
    return_logits: bool,
    meta_step_idx: int,
    bottleneck_consistency_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Recursive top-down chunk decoding + bottom-up re-encoding for HierGen."""
    cfg = model.config
    c_l = cfg.chunk_sizes[level_idx]
    r_l = cfg.converter_prefix_len
    bsz = cond_state.shape[0]
    device = cond_state.device
    dtype = cond_state.dtype

    prefix = model.converters[level_idx].convert_single(cond_state)
    local_max_len = r_l + max(c_l - 1, 0)
    local_cache = model.decoders[level_idx].create_cache(bsz, local_max_len, device, dtype)
    tracker.push_local(local_cache)

    h_pref = model.decoders[level_idx].forward(prefix, cache=local_cache, is_decode=True)
    tracker.observe(enc_caches)
    pred = h_pref[:, -1:, :]

    if level_idx == 0:
        chunk_tokens: list[torch.Tensor] = []
        chunk_logits: list[torch.Tensor] = []
        for j in range(c_l):
            logits_j = model.lm_head(pred[:, 0, :])
            tok_j = _sample_token(logits_j, greedy=greedy, temperature=temperature)
            chunk_tokens.append(tok_j)
            if return_logits:
                chunk_logits.append(logits_j)
            if j + 1 < c_l:
                tok_emb = model.dec_embedder(tok_j).unsqueeze(1)
                pred = model.decoders[0].step(tok_emb, cache=local_cache)
                tracker.observe(enc_caches)
        tracker.pop_local(local_cache)

        tokens_cat = torch.stack(chunk_tokens, dim=1)
        a_1 = model.chunkers[0](model.base_embedder(tokens_cat))
        x_1 = model.encoders[0].step(a_1, cache=enc_caches[0])
        tracker.observe(enc_caches)
        return x_1, tokens_cat, chunk_logits

    lower_enc_states: list[torch.Tensor] = []
    all_tokens: list[torch.Tensor] = []
    all_logits: list[torch.Tensor] = []
    is_bottleneck_level = level_idx == (cfg.n_levels - 1)

    for j in range(c_l):
        lower_x, sub_tokens, sub_logits = _hier_decode_level(
            model=model,
            level_idx=level_idx - 1,
            cond_state=pred,
            enc_caches=enc_caches,
            tracker=tracker,
            greedy=greedy,
            temperature=temperature,
            return_logits=return_logits,
            meta_step_idx=meta_step_idx,
            bottleneck_consistency_hook=bottleneck_consistency_hook,
        )
        if is_bottleneck_level and bottleneck_consistency_hook is not None:
            lower_x = bottleneck_consistency_hook(meta_step_idx, j, pred, lower_x)
        lower_enc_states.append(lower_x)
        all_tokens.append(sub_tokens)
        if return_logits:
            all_logits.extend(sub_logits)
        if j + 1 < c_l:
            pred = model.decoders[level_idx].step(lower_x, cache=local_cache)
            tracker.observe(enc_caches)

    tracker.pop_local(local_cache)
    a_l = model.chunkers[level_idx](torch.cat(lower_enc_states, dim=1))
    x_l = model.encoders[level_idx].step(a_l, cache=enc_caches[level_idx])
    tracker.observe(enc_caches)
    return x_l, torch.cat(all_tokens, dim=1), all_logits


@torch.inference_mode()
def hier_generate(
    model: PHOTONModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    greedy: bool = True,
    temperature: float = 1.0,
    return_logits: bool = False,
    bottleneck_consistency_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> GenerationMetrics:
    """Hierarchical Generation (HierGen, Definition A.2) with bottom-up re-encoding."""
    _validate_gen_args(prompt_ids, max_new_tokens)
    cfg = model.config
    bsz, prompt_len = prompt_ids.shape
    meta_len = cfg.meta_context_len
    if prompt_len % meta_len != 0:
        raise ValueError(f"prompt_len ({prompt_len}) must be divisible by C_{{<=L}} ({meta_len})")

    device = prompt_ids.device
    dtype = model.top_start_latent.dtype
    n_meta_steps = math.ceil(max_new_tokens / meta_len)
    total_tokens_padded = prompt_len + n_meta_steps * meta_len
    max_cache_lens = [
        max(1, total_tokens_padded // cfg.cumulative_chunk_len(lvl))
        for lvl in range(1, cfg.n_levels + 1)
    ]

    tracker = KVTrafficTracker()
    _sync_device(device)
    t_pre0 = time.perf_counter()
    if prompt_len > 0:
        enc_states, enc_caches = model.encode_hierarchy(prompt_ids, max_cache_lens=max_cache_lens)
        current_top = enc_states[-1][:, -1:, :]
    else:
        enc_caches = [
            model.encoders[idx].create_cache(bsz, max_cache_lens[idx], device, dtype)
            for idx in range(cfg.n_levels)
        ]
        current_top = model.top_start_latent.expand(bsz, 1, cfg.d_model).to(device=device, dtype=dtype)
    _sync_device(device)
    prefill_s = time.perf_counter() - t_pre0
    tracker.observe(enc_caches)

    gen_chunks: list[torch.Tensor] = []
    logits_chunks: list[torch.Tensor] = []

    _sync_device(device)
    t_dec0 = time.perf_counter()
    for g in range(n_meta_steps):
        current_top, meta_tokens, meta_logits = _hier_decode_level(
            model=model,
            level_idx=cfg.n_levels - 1,
            cond_state=current_top,
            enc_caches=enc_caches,
            tracker=tracker,
            greedy=greedy,
            temperature=temperature,
            return_logits=return_logits,
            meta_step_idx=g,
            bottleneck_consistency_hook=bottleneck_consistency_hook,
        )
        gen_chunks.append(meta_tokens)
        if return_logits:
            logits_chunks.extend(meta_logits)
    _sync_device(device)
    decode_s = time.perf_counter() - t_dec0

    gen_ids = torch.cat(gen_chunks, dim=1)[:, :max_new_tokens]
    logits_trace = torch.stack(logits_chunks[:max_new_tokens], dim=1) if return_logits else None
    end_kv = sum(c.kv_memory_bytes() for c in enc_caches)
    tot_r, dec_r, tot_w, dec_w = tracker.finalize_traffic(enc_caches)
    return build_generation_metrics(
        prompt_ids=prompt_ids,
        gen_ids=gen_ids,
        prefill_s=prefill_s,
        decode_s=decode_s,
        peak_kv_bytes=tracker.peak_kv_bytes,
        decode_end_kv_bytes=end_kv,
        kv_read_bytes=tot_r,
        decode_kv_read_bytes=dec_r,
        kv_write_bytes=tot_w,
        decode_kv_write_bytes=dec_w,
        logits_trace=logits_trace,
        top_state_final=current_top,
        top_kv_seq_len=enc_caches[-1].seq_len,
    )


@torch.inference_mode()
def rec_generate(
    model: PHOTONModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    greedy: bool = True,
    temperature: float = 1.0,
    return_logits: bool = False,
) -> GenerationMetrics:
    """Recursive Generation (RecGen, Section 2.3.3 & Definition A.3).

    After one-time hierarchical prefill, discards encoder caches at levels 1..L-1 and
    retains ONLY the coarsest cache KV^(L). Each meta-context (C_{<=L} tokens) is decoded
    top-down in parallel across lower chunks, and KV^(L) advances via C^(L)(X_hat^(L-1)).
    """
    _validate_gen_args(prompt_ids, max_new_tokens)
    cfg = model.config
    if cfg.n_levels == 1:
        return hier_generate(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            greedy=greedy,
            temperature=temperature,
            return_logits=return_logits,
        )

    bsz, prompt_len = prompt_ids.shape
    meta_len = cfg.meta_context_len
    if prompt_len % meta_len != 0:
        raise ValueError(f"prompt_len ({prompt_len}) must be divisible by C_{{<=L}} ({meta_len})")

    device = prompt_ids.device
    dtype = model.top_start_latent.dtype
    n_meta_steps = math.ceil(max_new_tokens / meta_len)
    n_levels = cfg.n_levels
    top_idx = n_levels - 1
    top_max_len = max(1, (prompt_len // meta_len) + n_meta_steps)

    tracker = KVTrafficTracker()
    _sync_device(device)
    t_pre0 = time.perf_counter()
    if prompt_len > 0:
        pre_max_lens = [
            max(1, prompt_len // cfg.cumulative_chunk_len(lvl)) for lvl in range(1, n_levels)
        ] + [top_max_len]
        enc_states, enc_caches = model.encode_hierarchy(prompt_ids, max_cache_lens=pre_max_lens)
        tracker.observe(enc_caches)
        for low_cache in enc_caches[:-1]:
            tracker.absorb_discarded(low_cache)
        top_cache = enc_caches[top_idx]
        current_top = enc_states[top_idx][:, -1:, :]
        del enc_caches, enc_states
    else:
        top_cache = model.encoders[top_idx].create_cache(bsz, top_max_len, device, dtype)
        current_top = model.top_start_latent.expand(bsz, 1, cfg.d_model).to(device=device, dtype=dtype)
    _sync_device(device)
    prefill_s = time.perf_counter() - t_pre0

    global_only = [top_cache]
    tracker.observe(global_only)
    r_l = cfg.converter_prefix_len

    gen_chunks: list[torch.Tensor] = []
    logits_chunks: list[torch.Tensor] = []

    _sync_device(device)
    t_dec0 = time.perf_counter()
    for _ in range(n_meta_steps):
        cond = current_top
        bottleneck_recon: torch.Tensor | None = None

        for level_idx in range(top_idx, 0, -1):
            c_l = cfg.chunk_sizes[level_idx]
            b_cur = cond.shape[0]
            prefix = model.converters[level_idx].convert_single(cond)
            local_cache = model.decoders[level_idx].create_cache(
                b_cur, r_l + max(c_l - 1, 0), device, dtype
            )
            tracker.push_local(local_cache)
            h_pref = model.decoders[level_idx].forward(prefix, cache=local_cache, is_decode=True)
            tracker.observe(global_only)
            pred = h_pref[:, -1:, :]

            recons = [pred]
            for _j in range(1, c_l):
                pred = model.decoders[level_idx].step(pred, cache=local_cache)
                tracker.observe(global_only)
                recons.append(pred)
            tracker.pop_local(local_cache)

            recon_block = torch.cat(recons, dim=1)
            if level_idx == top_idx:
                bottleneck_recon = recon_block
            cond = recon_block.reshape(b_cur * c_l, 1, cfg.d_model)

        # Parallel token-level decoding across all (meta_len // C_1) sub-chunks at level 1
        c_1 = cfg.chunk_sizes[0]
        b_chunks = cond.shape[0]
        prefix_0 = model.converters[0].convert_single(cond)
        local_cache_0 = model.decoders[0].create_cache(
            b_chunks, r_l + max(c_1 - 1, 0), device, dtype
        )
        tracker.push_local(local_cache_0)
        h_pref_0 = model.decoders[0].forward(prefix_0, cache=local_cache_0, is_decode=True)
        tracker.observe(global_only)
        pred_0 = h_pref_0[:, -1:, :]

        step_toks: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []
        for j in range(c_1):
            logits_j = model.lm_head(pred_0[:, 0, :])
            tok_j = _sample_token(logits_j, greedy=greedy, temperature=temperature)
            step_toks.append(tok_j)
            if return_logits:
                step_logits.append(logits_j)
            if j + 1 < c_1:
                tok_emb = model.dec_embedder(tok_j).unsqueeze(1)
                pred_0 = model.decoders[0].step(tok_emb, cache=local_cache_0)
                tracker.observe(global_only)
        tracker.pop_local(local_cache_0)

        gen_chunks.append(torch.stack(step_toks, dim=1).reshape(bsz, meta_len))
        if return_logits:
            logits_chunks.append(torch.stack(step_logits, dim=1).reshape(bsz, meta_len, cfg.vocab_size))

        # Recursive update of coarsest stream ONLY (Eq. 13)
        assert bottleneck_recon is not None
        a_top_hat = model.chunkers[top_idx](bottleneck_recon)
        current_top = model.encoders[top_idx].step(a_top_hat, cache=top_cache)
        tracker.observe(global_only)

    _sync_device(device)
    decode_s = time.perf_counter() - t_dec0

    gen_ids = torch.cat(gen_chunks, dim=1)[:, :max_new_tokens]
    logits_trace = torch.cat(logits_chunks, dim=1)[:, :max_new_tokens, :] if return_logits else None
    tot_r, dec_r, tot_w, dec_w = tracker.finalize_traffic(global_only)
    return build_generation_metrics(
        prompt_ids=prompt_ids,
        gen_ids=gen_ids,
        prefill_s=prefill_s,
        decode_s=decode_s,
        peak_kv_bytes=tracker.peak_kv_bytes,
        decode_end_kv_bytes=top_cache.kv_memory_bytes(),
        kv_read_bytes=tot_r,
        decode_kv_read_bytes=dec_r,
        kv_write_bytes=tot_w,
        decode_kv_write_bytes=dec_w,
        logits_trace=logits_trace,
        top_state_final=current_top,
        top_kv_seq_len=top_cache.seq_len,
    )


@torch.inference_mode()
def block_generate(
    model: BlockTransformerModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    greedy: bool = True,
    temperature: float = 1.0,
    return_logits: bool = False,
) -> GenerationMetrics:
    """Single-level Block Transformer decoding (L=1 HierGen)."""
    return hier_generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
        temperature=temperature,
        return_logits=return_logits,
    )
