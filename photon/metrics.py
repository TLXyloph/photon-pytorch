"""Inference metrics and KV-cache traffic tracking for PHOTON and baseline decoders."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from photon.blocks import StackKVCache


@dataclass
class GenerationMetrics:
    """Complete latency, throughput, KV memory, KV traffic, and TPM measurements."""

    tokens: torch.Tensor
    generated_tokens: torch.Tensor
    prompt_len: int
    generated_len: int
    batch_size: int
    elapsed_s: float
    prefill_s: float
    decode_s: float
    tok_per_s: float
    decode_tok_per_s: float
    peak_kv_bytes: int
    peak_kv_bytes_per_sample: float
    decode_end_kv_bytes: int
    decode_end_kv_bytes_per_sample: float
    kv_read_bytes: int
    decode_kv_read_bytes: int
    kv_write_bytes: int
    decode_kv_write_bytes: int
    tpm_ktok_s_gib: float
    decode_tpm_ktok_s_gib: float
    logits_trace: torch.Tensor | None = None
    top_state_final: torch.Tensor | None = None
    top_kv_seq_len: int = 0

    def to_summary_dict(self) -> dict[str, float | int]:
        return {
            "prompt_len": self.prompt_len,
            "generated_len": self.generated_len,
            "batch_size": self.batch_size,
            "elapsed_s": self.elapsed_s,
            "prefill_s": self.prefill_s,
            "decode_s": self.decode_s,
            "tok_per_s": self.tok_per_s,
            "decode_tok_per_s": self.decode_tok_per_s,
            "peak_kv_bytes": self.peak_kv_bytes,
            "peak_kv_bytes_per_sample": self.peak_kv_bytes_per_sample,
            "peak_kv_mib_per_sample": self.peak_kv_bytes_per_sample / (1024.0 ** 2),
            "decode_end_kv_bytes": self.decode_end_kv_bytes,
            "decode_end_kv_bytes_per_sample": self.decode_end_kv_bytes_per_sample,
            "decode_end_kv_mib_per_sample": self.decode_end_kv_bytes_per_sample / (1024.0 ** 2),
            "kv_read_bytes": self.kv_read_bytes,
            "decode_kv_read_bytes": self.decode_kv_read_bytes,
            "kv_write_bytes": self.kv_write_bytes,
            "decode_kv_write_bytes": self.decode_kv_write_bytes,
            "tpm_ktok_s_gib": self.tpm_ktok_s_gib,
            "decode_tpm_ktok_s_gib": self.decode_tpm_ktok_s_gib,
            "top_kv_seq_len": self.top_kv_seq_len,
        }


class KVTrafficTracker:
    """Tracks live KV footprint, peak KV footprint, and cumulative read/write bytes."""

    def __init__(self) -> None:
        self.peak_kv_bytes: int = 0
        self.extra_kv_read_bytes: int = 0
        self.extra_decode_kv_read_bytes: int = 0
        self.extra_kv_write_bytes: int = 0
        self.extra_decode_kv_write_bytes: int = 0
        self._active_local_caches: list[StackKVCache] = []

    def push_local(self, cache: StackKVCache) -> None:
        self._active_local_caches.append(cache)

    def pop_local(self, cache: StackKVCache) -> None:
        self.extra_kv_read_bytes += cache.kv_read_bytes
        self.extra_decode_kv_read_bytes += cache.decode_kv_read_bytes
        self.extra_kv_write_bytes += cache.kv_write_bytes
        self.extra_decode_kv_write_bytes += cache.decode_kv_write_bytes
        self._active_local_caches.remove(cache)

    def absorb_discarded(self, cache: StackKVCache) -> None:
        self.extra_kv_read_bytes += cache.kv_read_bytes
        self.extra_decode_kv_read_bytes += cache.decode_kv_read_bytes
        self.extra_kv_write_bytes += cache.kv_write_bytes
        self.extra_decode_kv_write_bytes += cache.decode_kv_write_bytes

    def observe(self, global_caches: list[StackKVCache]) -> int:
        live = sum(c.kv_memory_bytes() for c in global_caches) + sum(
            c.kv_memory_bytes() for c in self._active_local_caches
        )
        if live > self.peak_kv_bytes:
            self.peak_kv_bytes = live
        return live

    def finalize_traffic(self, global_caches: list[StackKVCache]) -> tuple[int, int, int, int]:
        total_read = self.extra_kv_read_bytes + sum(c.kv_read_bytes for c in global_caches)
        dec_read = self.extra_decode_kv_read_bytes + sum(c.decode_kv_read_bytes for c in global_caches)
        total_write = self.extra_kv_write_bytes + sum(c.kv_write_bytes for c in global_caches)
        dec_write = self.extra_decode_kv_write_bytes + sum(c.decode_kv_write_bytes for c in global_caches)
        return total_read, dec_read, total_write, dec_write


def build_generation_metrics(
    prompt_ids: torch.Tensor,
    gen_ids: torch.Tensor,
    prefill_s: float,
    decode_s: float,
    peak_kv_bytes: int,
    decode_end_kv_bytes: int,
    kv_read_bytes: int,
    decode_kv_read_bytes: int,
    kv_write_bytes: int,
    decode_kv_write_bytes: int,
    logits_trace: torch.Tensor | None = None,
    top_state_final: torch.Tensor | None = None,
    top_kv_seq_len: int = 0,
) -> GenerationMetrics:
    """Compute throughput, per-sample KV memory, and TPM (K tok/s/GiB) metrics."""
    bsz, prompt_len = prompt_ids.shape
    gen_len = gen_ids.shape[1]
    elapsed_s = max(prefill_s + decode_s, 1e-9)
    decode_s_safe = max(decode_s, 1e-9)

    total_gen_tokens = bsz * gen_len
    tok_per_s = total_gen_tokens / elapsed_s
    decode_tok_per_s = total_gen_tokens / decode_s_safe

    peak_per_sample = peak_kv_bytes / bsz
    end_per_sample = max(decode_end_kv_bytes / bsz, 1.0)
    peak_gib = max(peak_per_sample, 1.0) / (1024.0 ** 3)
    end_gib = end_per_sample / (1024.0 ** 3)

    tpm = (tok_per_s / 1000.0) / peak_gib
    decode_tpm = (decode_tok_per_s / 1000.0) / end_gib

    full_tokens = torch.cat([prompt_ids, gen_ids], dim=1) if prompt_len > 0 else gen_ids
    return GenerationMetrics(
        tokens=full_tokens,
        generated_tokens=gen_ids,
        prompt_len=prompt_len,
        generated_len=gen_len,
        batch_size=bsz,
        elapsed_s=elapsed_s,
        prefill_s=prefill_s,
        decode_s=decode_s,
        tok_per_s=tok_per_s,
        decode_tok_per_s=decode_tok_per_s,
        peak_kv_bytes=peak_kv_bytes,
        peak_kv_bytes_per_sample=peak_per_sample,
        decode_end_kv_bytes=decode_end_kv_bytes,
        decode_end_kv_bytes_per_sample=decode_end_kv_bytes / bsz,
        kv_read_bytes=kv_read_bytes,
        decode_kv_read_bytes=decode_kv_read_bytes,
        kv_write_bytes=kv_write_bytes,
        decode_kv_write_bytes=decode_kv_write_bytes,
        tpm_ktok_s_gib=tpm,
        decode_tpm_ktok_s_gib=decode_tpm,
        logits_trace=logits_trace,
        top_state_final=top_state_final,
        top_kv_seq_len=top_kv_seq_len,
    )
