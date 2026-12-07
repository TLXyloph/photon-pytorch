"""Local TPM, KV-cache footprint, and KV-traffic benchmark for Fujitsu PHOTON.

Measures real wall-clock throughput, peak/steady-state KV cache footprint, cumulative
KV read/write memory traffic, and Throughput-per-Memory (TPM, K tok/s/GiB) for:
  - Vanilla LLaMA Transformer
  - Block Transformer (L=1, C=4)
  - PHOTON (2,2) HierGen
  - PHOTON (4,4) HierGen
  - PHOTON (4,4) RecGen

Across prefill-heavy (PF: 512 in / 32 out) and decode-heavy (DE: 32 in / 256 out)
regimes and multi-query batch sizes B in {1, 8, 32}, plus exact analytical comparison
against Fujitsu Paper Tables 1–3 (600M, 900M, 1.2B).
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import torch

from photon import (
    BlockTransformerConfig,
    BlockTransformerModel,
    GenerationMetrics,
    PHOTONConfig,
    PHOTONModel,
    VanillaLLaMAModel,
    VanillaTransformerConfig,
    block_generate,
    build_matched_models,
    hier_generate,
    rec_generate,
    vanilla_generate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "experiments.json"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_timed_median(
    fn: Any,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, float | int]:
    for _ in range(warmup):
        fn()
    runs: list[GenerationMetrics] = [fn() for _ in range(repeats)]
    runs_sorted = sorted(runs, key=lambda m: m.elapsed_s)
    med = runs_sorted[len(runs_sorted) // 2]
    summary = med.to_summary_dict()
    summary["repeats"] = repeats
    summary["elapsed_min_s"] = min(m.elapsed_s for m in runs)
    summary["elapsed_max_s"] = max(m.elapsed_s for m in runs)
    return summary


def _analytical_kv_stats(
    d_model: int,
    n_layers_total: int,
    prompt_len: int,
    gen_len: int,
    dtype_bytes: int = 2,
    converter_r: int = 2,
) -> dict[str, dict[str, float]]:
    """Exact analytical per-sample KV cache footprint (GiB) and decode KV read traffic (GiB)."""
    total_len = prompt_len + gen_len
    gib = float(1024 ** 3)
    kv_per_layer_pos = 2 * d_model * dtype_bytes

    def _sum_arith(start_incl: int, end_incl: int) -> int:
        if end_incl < start_incl:
            return 0
        n = end_incl - start_incl + 1
        return n * (start_incl + end_incl) // 2

    # 1. Vanilla: n_layers_total global layers at full resolution
    van_kv = n_layers_total * kv_per_layer_pos * total_len
    van_dec_read = n_layers_total * kv_per_layer_pos * _sum_arith(prompt_len + 1, total_len)

    # 2. Block (C=4): half global (T/4), half local (R+C-1)
    l_half = n_layers_total // 2
    m1_p, m1_tot = prompt_len // 4, total_len // 4
    m1_g = gen_len // 4
    blk_kv = l_half * kv_per_layer_pos * m1_tot + l_half * kv_per_layer_pos * (converter_r + 3)
    blk_dec_read = (
        l_half * kv_per_layer_pos * _sum_arith(m1_p + 1, m1_tot)
        + l_half * kv_per_layer_pos * m1_g * _sum_arith(converter_r, converter_r + 3)
    )

    # 3. PHOTON (2,2) HierGen: quarter layers per module (Enc1 T/2, Enc2 T/4, Dec2, Dec1)
    l_q = n_layers_total // 4
    p22_m1_p, p22_m1_tot = prompt_len // 2, total_len // 2
    p22_m2_p, p22_m2_tot = prompt_len // 4, total_len // 4
    p22_kv = l_q * kv_per_layer_pos * (p22_m1_tot + p22_m2_tot + 2 * (converter_r + 1))
    p22_dec_read = l_q * kv_per_layer_pos * (
        _sum_arith(p22_m1_p + 1, p22_m1_tot)
        + _sum_arith(p22_m2_p + 1, p22_m2_tot)
        + (gen_len // 4) * _sum_arith(converter_r, converter_r + 1)
        + (gen_len // 2) * _sum_arith(converter_r, converter_r + 1)
    )

    # 4. PHOTON (4,4) HierGen: Enc1 T/4, Enc2 T/16, Dec2, Dec1
    m2_p, m2_tot = prompt_len // 16, total_len // 16
    m2_g = gen_len // 16
    p44_h_kv = l_q * kv_per_layer_pos * (m1_tot + m2_tot + 2 * (converter_r + 3))
    p44_h_dec_read = l_q * kv_per_layer_pos * (
        _sum_arith(m1_p + 1, m1_tot)
        + _sum_arith(m2_p + 1, m2_tot)
        + m2_g * _sum_arith(converter_r, converter_r + 3)
        + m1_g * _sum_arith(converter_r, converter_r + 3)
    )

    # 5. PHOTON (4,4) RecGen: drops Enc1 after prefill -> decode global KV is ONLY Enc2 (T/16)!
    p44_r_prefill_kv = l_q * kv_per_layer_pos * (m1_p + m2_p)
    p44_r_decode_kv = l_q * kv_per_layer_pos * (m2_tot + 4 * (converter_r + 3))
    p44_r_peak_kv = max(p44_r_prefill_kv, p44_r_decode_kv)
    p44_r_dec_read = l_q * kv_per_layer_pos * (
        _sum_arith(m2_p + 1, m2_tot)
        + m2_g * _sum_arith(converter_r, converter_r + 3)
        + m1_g * _sum_arith(converter_r, converter_r + 3)
    )

    entries = {
        "vanilla": (van_kv, van_kv, van_dec_read),
        "block": (blk_kv, blk_kv, blk_dec_read),
        "photon_2x2_hier": (p22_kv, p22_kv, p22_dec_read),
        "photon_4x4_hier": (p44_h_kv, p44_h_kv, p44_h_dec_read),
        "photon_4x4_rec": (p44_r_peak_kv, p44_r_decode_kv, p44_r_dec_read),
    }
    return {
        k: {
            "peak_kv_gib": peak / gib,
            "decode_end_kv_gib": end / gib,
            "decode_kv_read_gib": rd / gib,
            "kv_memory_reduction_vs_vanilla": van_kv / max(peak, 1),
            "decode_kv_traffic_reduction_vs_vanilla": van_dec_read / max(rd, 1),
        }
        for k, (peak, end, rd) in entries.items()
    }


def _collect_paper_scale_analysis() -> dict[str, Any]:
    """Verify paper Tables 4–12 parameter counts on meta device + analytical Table 1–3 scaling."""
    paper_ref_tables = {
        "600m": {
            "paper_params": {"vanilla": 610_915_968, "block": 629_770_752, "photon": 646_399_104},
            "paper_table1_de": {
                "vanilla": {"tpm": 7.35, "mem_gib": 0.230, "throughput_ktok_s": 1.69, "ppl": 22.38},
                "block": {"tpm": 1528.71, "mem_gib": 0.031, "throughput_ktok_s": 47.39, "ppl": 27.25},
                "photon_2x2_hier": {"tpm": 418.30, "mem_gib": 0.053, "throughput_ktok_s": 22.17, "ppl": 24.28},
                "photon_4x4_hier": {"tpm": 3062.17, "mem_gib": 0.023, "throughput_ktok_s": 70.43, "ppl": 29.91},
                "photon_4x4_rec": {"tpm": 13642.50, "mem_gib": 0.012, "throughput_ktok_s": 163.71, "ppl": 29.91},
            },
            "d_model": 1664,
            "n_layers": 16,
            "builders": (
                lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_600m()),
                lambda: BlockTransformerModel(BlockTransformerConfig.paper_600m()),
                lambda: PHOTONModel(PHOTONConfig.paper_600m()),
            ),
        },
        "900m": {
            "paper_params": {"vanilla": 867_114_752, "block": 887_878_656, "photon": 907_162_368},
            "paper_table1_de": {
                "vanilla": {"tpm": 6.61, "mem_gib": 0.354, "throughput_ktok_s": 2.34, "ppl": 20.41},
                "block": {"tpm": 1386.05, "mem_gib": 0.038, "throughput_ktok_s": 52.67, "ppl": 26.37},
                "photon_4x4_hier": {"tpm": 2797.04, "mem_gib": 0.027, "throughput_ktok_s": 75.52, "ppl": 26.23},
            },
            "d_model": 1792,
            "n_layers": 20,
            "builders": (
                lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_900m()),
                lambda: BlockTransformerModel(BlockTransformerConfig.paper_900m()),
                lambda: PHOTONModel(PHOTONConfig.paper_900m()),
            ),
        },
        "1.2b": {
            "paper_params": {"vanilla": 1_184_657_280, "block": 1_207_395_840, "photon": 1_229_531_520},
            "paper_table1_de": {
                "vanilla": {"tpm": 2.56, "mem_gib": 0.390, "throughput_ktok_s": 1.00, "ppl": 19.68},
                "block": {"tpm": 540.20, "mem_gib": 0.051, "throughput_ktok_s": 27.55, "ppl": 22.84},
                "photon_4x4_hier": {"tpm": 1216.67, "mem_gib": 0.036, "throughput_ktok_s": 43.80, "ppl": 23.79},
            },
            "d_model": 1920,
            "n_layers": 24,
            "builders": (
                lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_1_2b()),
                lambda: BlockTransformerModel(BlockTransformerConfig.paper_1_2b()),
                lambda: PHOTONModel(PHOTONConfig.paper_1_2b()),
            ),
        },
    }

    out: dict[str, Any] = {}
    for scale, spec in paper_ref_tables.items():
        b_van, b_blk, b_pho = spec["builders"]
        with torch.device("meta"):
            actual = {
                "vanilla": b_van().count_parameters(),
                "block": b_blk().count_parameters(),
                "photon": b_pho().count_parameters(),
            }
        rel_err = {
            k: abs(actual[k] - spec["paper_params"][k]) / spec["paper_params"][k]
            for k in actual
        }
        out[scale] = {
            "actual_meta_params": actual,
            "paper_table_params": spec["paper_params"],
            "param_rel_error": rel_err,
            "analytical_pf_2048_128_bf16": _analytical_kv_stats(
                spec["d_model"], spec["n_layers"], prompt_len=2048, gen_len=128, dtype_bytes=2
            ),
            "analytical_de_128_2048_bf16": _analytical_kv_stats(
                spec["d_model"], spec["n_layers"], prompt_len=128, gen_len=2048, dtype_bytes=2
            ),
            "paper_table1_de_reference": spec["paper_table1_de"],
        }
    return out


def merge_into_master_results(section_key: str, section_data: Any, metadata_extra: dict[str, Any] | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    master_path = RESULTS_DIR / "photon_results.json"
    if master_path.exists():
        master: dict[str, Any] = json.loads(master_path.read_text(encoding="utf-8"))
    else:
        master = {"metadata": {}}
    master.setdefault("metadata", {}).update(metadata_extra or {})
    master[section_key] = section_data
    master_path.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    return master_path


def run_benchmark() -> dict[str, Any]:
    cfg_all = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    p_cfg = cfg_all["photon_local"]
    device = _select_device()
    torch.manual_seed(42)

    models = build_matched_models(
        vocab_size=int(p_cfg["vocab_size"]),
        d_model=int(p_cfg["d_model"]),
        intermediate_size=int(p_cfg["intermediate_size"]),
        n_heads=int(p_cfg["n_heads"]),
        enc_layers_per_level=int(p_cfg["enc_layers_per_level"]),
        dec_layers_per_level=int(p_cfg["dec_layers_per_level"]),
        converter_prefix_len=int(p_cfg["converter_prefix_len"]),
        max_seq_len=2048,
        device=device,
    )
    for m in models.values():
        m.eval()

    model_params = {k: m.count_parameters() for k, m in models.items()}  # type: ignore[operator]
    print(f"[bench_tpm] Device={device} | Matched params: {model_params}")

    regimes = {
        "PF": (int(p_cfg["pf_prompt_len"]), int(p_cfg["pf_gen_len"])),
        "DE": (int(p_cfg["de_prompt_len"]), int(p_cfg["de_gen_len"])),
    }
    batch_sizes: list[int] = [int(b) for b in p_cfg["batch_sizes"]]

    bench_results: dict[str, Any] = {}
    for regime_name, (prompt_len, gen_len) in regimes.items():
        bench_results[regime_name] = {
            "prompt_len": prompt_len,
            "gen_len": gen_len,
            "by_batch_size": {},
        }
        for bsz in batch_sizes:
            torch.manual_seed(100 + bsz)
            prompt = torch.randint(0, int(p_cfg["vocab_size"]), (bsz, prompt_len), device=device)
            repeats = 3 if bsz <= 8 else 2

            runners = {
                "vanilla": lambda: vanilla_generate(models["vanilla"], prompt, gen_len, greedy=True),  # type: ignore[arg-type]
                "block": lambda: block_generate(models["block"], prompt, gen_len, greedy=True),  # type: ignore[arg-type]
                "photon_2x2_hier": lambda: hier_generate(models["photon_2x2"], prompt, gen_len, greedy=True),  # type: ignore[arg-type]
                "photon_4x4_hier": lambda: hier_generate(models["photon_4x4"], prompt, gen_len, greedy=True),  # type: ignore[arg-type]
                "photon_4x4_rec": lambda: rec_generate(models["photon_4x4"], prompt, gen_len, greedy=True),  # type: ignore[arg-type]
            }

            row: dict[str, Any] = {}
            for variant, runner in runners.items():
                row[variant] = _run_timed_median(runner, repeats=repeats, warmup=1)

            van_row = row["vanilla"]
            for variant, stats in row.items():
                stats["speedup_vs_vanilla"] = stats["tok_per_s"] / max(van_row["tok_per_s"], 1e-9)
                stats["decode_speedup_vs_vanilla"] = stats["decode_tok_per_s"] / max(van_row["decode_tok_per_s"], 1e-9)
                stats["kv_mem_reduction_vs_vanilla"] = van_row["peak_kv_bytes"] / max(stats["peak_kv_bytes"], 1)
                stats["decode_kv_mem_reduction_vs_vanilla"] = van_row["decode_end_kv_bytes"] / max(
                    stats["decode_end_kv_bytes"], 1
                )
                stats["decode_kv_traffic_reduction_vs_vanilla"] = van_row["decode_kv_read_bytes"] / max(
                    stats["decode_kv_read_bytes"], 1
                )
                stats["tpm_gain_vs_vanilla"] = stats["tpm_ktok_s_gib"] / max(van_row["tpm_ktok_s_gib"], 1e-9)
                stats["decode_tpm_gain_vs_vanilla"] = stats["decode_tpm_ktok_s_gib"] / max(
                    van_row["decode_tpm_ktok_s_gib"], 1e-9
                )

            bench_results[regime_name]["by_batch_size"][str(bsz)] = row
            print(
                f"  [{regime_name} {prompt_len}/{gen_len} B={bsz:2d}] "
                f"Van={van_row['tok_per_s']:7.0f} tok/s (TPM={van_row['tpm_ktok_s_gib']:7.1f}) | "
                f"Blk={row['block']['tok_per_s']:7.0f} ({row['block']['tpm_gain_vs_vanilla']:5.1f}x TPM) | "
                f"P44-H={row['photon_4x4_hier']['tok_per_s']:7.0f} ({row['photon_4x4_hier']['tpm_gain_vs_vanilla']:6.1f}x TPM) | "
                f"P44-R={row['photon_4x4_rec']['tok_per_s']:7.0f} ({row['photon_4x4_rec']['tpm_gain_vs_vanilla']:6.1f}x TPM, "
                f"decTPM={row['photon_4x4_rec']['decode_tpm_gain_vs_vanilla']:6.1f}x)"
            )

    paper_scale = _collect_paper_scale_analysis()
    payload = {
        "device": str(device),
        "dtype": "float32",
        "local_matched_params": model_params,
        "local_benchmarks": bench_results,
        "paper_scale_analysis": paper_scale,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "bench_tpm.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    merge_into_master_results(
        "efficiency",
        payload,
        metadata_extra={
            "hardware": platform.platform(),
            "torch_version": torch.__version__,
            "efficiency_device": str(device),
            "efficiency_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "photon_local_config": p_cfg,
        },
    )
    print(f"[bench_tpm] Saved results to {RESULTS_DIR / 'photon_results.json'}")
    return payload


if __name__ == "__main__":
    run_benchmark()
