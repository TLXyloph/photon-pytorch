"""Quality & Pareto frontier comparison for Vanilla, Block, and PHOTON variants.

Trains parameter-matched (~3.95M param) byte-level language models on a deterministic,
zero-internet real English technical prose corpus harvested from Python's stdlib
docstrings (strict document-level train/val split):
  - Vanilla LLaMA Transformer
  - Block Transformer (L=1, C=4)
  - PHOTON (2,2) with alpha_rec = 0.0
  - PHOTON (4,4) with alpha_rec in {0.0, 0.1, 0.3}

Records:
  - Validation NLL, Perplexity (PPL), and Bits-Per-Byte (BPC)
  - Recursive cosine-distance loss trajectories (total & bottleneck L -> L-1)
  - Empirical HierGen vs RecGen consistency on held-out validation prompts
  - Combined TPM-vs-PPL Pareto frontier merged into photon/results/photon_results.json
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import random
import sysconfig
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from photon import (
    PHOTONModel,
    build_matched_models,
    hier_generate,
    rec_generate,
)
from photon.experiments.bench_tpm import CONFIG_PATH, RESULTS_DIR, merge_into_master_results


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_stdlib_english_corpus(val_fraction: float = 0.1, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Harvest real English technical docstrings from Python stdlib with document-level split."""
    stdlib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    skip_dirs = {"test", "tests", "site-packages", "__pycache__", "idlelib", "turtledemo", "lib2to3"}

    documents: list[str] = []
    for py_path in sorted(stdlib.rglob("*.py")):
        rel_parts = py_path.relative_to(stdlib).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        chunks: list[str] = []
        mod_doc = ast.get_docstring(tree)
        if mod_doc and len(mod_doc.strip()) >= 60:
            chunks.append(f"Module {py_path.stem}:\n{mod_doc.strip()}\n")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc and len(doc.strip()) >= 40:
                    chunks.append(f"{node.name}: {doc.strip()}\n")
        if chunks:
            documents.append("\n".join(chunks) + "\n\n")

    if len(documents) < 20:
        raise RuntimeError(f"Expected >= 20 stdlib documents, found only {len(documents)}")

    rng = random.Random(seed)
    indices = list(range(len(documents)))
    rng.shuffle(indices)
    n_val = max(1, int(len(documents) * val_fraction))
    val_idx = set(indices[:n_val])

    train_bytes = bytearray()
    val_bytes = bytearray()
    for idx, doc in enumerate(documents):
        raw = doc.encode("utf-8", errors="ignore")
        if idx in val_idx:
            val_bytes.extend(raw)
        else:
            train_bytes.extend(raw)

    train_t = torch.tensor(list(train_bytes), dtype=torch.long)
    val_t = torch.tensor(list(val_bytes), dtype=torch.long)
    info = {
        "source": "python_stdlib_english_docstrings_utf8_bytes",
        "num_source_files": len(documents),
        "val_files": n_val,
        "train_files": len(documents) - n_val,
        "train_bytes": int(train_t.numel()),
        "val_bytes": int(val_t.numel()),
        "vocab_size": 256,
    }
    return train_t, val_t, info


def _sample_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    max_start = data.numel() - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len, dtype=torch.long)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    return data[idx].to(device=device, non_blocking=False)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    val_data: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 32,
) -> dict[str, float]:
    """Evaluate exact next-token NLL/PPL/BPC and recursive consistency on held-out val split."""
    model.eval()
    n_avail = (val_data.numel() // seq_len) // batch_size
    n_batches = max(1, min(max_batches, n_avail))
    total_tok_loss = 0.0
    total_rec_loss = 0.0
    total_bn_loss = 0.0
    is_photon = isinstance(model, PHOTONModel)

    for b_idx in range(n_batches):
        start = b_idx * batch_size * seq_len
        chunk = val_data[start : start + batch_size * seq_len].view(batch_size, seq_len).to(device)
        out = model(chunk, compute_loss=True)
        total_tok_loss += float(out.token_loss.item())
        if is_photon and out.rec_loss is not None and out.bottleneck_rec_loss is not None:
            total_rec_loss += float(out.rec_loss.item())
            total_bn_loss += float(out.bottleneck_rec_loss.item())

    avg_nll = total_tok_loss / n_batches
    avg_rec = total_rec_loss / n_batches
    avg_bn = total_bn_loss / n_batches
    return {
        "val_loss": avg_nll,
        "val_ppl": math.exp(min(avg_nll, 20.0)),
        "val_bpc": avg_nll / math.log(2.0),
        "val_rec_loss": avg_rec,
        "val_bottleneck_rec_loss": avg_bn,
        "val_bottleneck_cos_sim": (1.0 - avg_bn) if is_photon and model.config.n_levels >= 2 else 0.0,
    }


@torch.inference_mode()
def measure_recgen_consistency(
    model: PHOTONModel,
    val_data: torch.Tensor,
    device: torch.device,
    n_prompts: int = 16,
    prompt_len: int = 32,
    gen_len: int = 48,
) -> dict[str, float]:
    """Measure empirical agreement between unmodified HierGen and RecGen on val prompts."""
    model.eval()
    stride = prompt_len + gen_len
    prompts = torch.stack(
        [val_data[i * stride : i * stride + prompt_len] for i in range(n_prompts)], dim=0
    ).to(device)

    h_out = hier_generate(model, prompts, max_new_tokens=gen_len, greedy=True, return_logits=True)
    r_out = rec_generate(model, prompts, max_new_tokens=gen_len, greedy=True, return_logits=True)
    assert h_out.logits_trace is not None and r_out.logits_trace is not None

    meta = model.config.meta_context_len
    tok_match_all = (h_out.generated_tokens == r_out.generated_tokens).float().mean().item()
    tok_match_first_meta = (h_out.generated_tokens[:, :meta] == r_out.generated_tokens[:, :meta]).float().mean().item()
    tok_match_first_chunk = (
        h_out.generated_tokens[:, : model.config.chunk_sizes[0]]
        == r_out.generated_tokens[:, : model.config.chunk_sizes[0]]
    ).float().mean().item()

    p_hier = F.softmax(h_out.logits_trace, dim=-1)
    log_p_hier = F.log_softmax(h_out.logits_trace, dim=-1)
    log_p_rec = F.log_softmax(r_out.logits_trace, dim=-1)
    kl_hier_rec = (p_hier * (log_p_hier - log_p_rec)).sum(dim=-1).mean().item()
    logit_cos = F.cosine_similarity(h_out.logits_trace, r_out.logits_trace, dim=-1).mean().item()

    # Exact cosine similarity between encoder bottleneck X^(L-1) and decoder reconstruction X_hat^(L-1)
    full_eval = torch.stack(
        [val_data[i * stride : i * stride + prompt_len + gen_len] for i in range(n_prompts)], dim=0
    ).to(device)
    fwd = model(full_eval, compute_loss=True)
    bn_cos = 1.0 - float(fwd.bottleneck_rec_loss.item()) if fwd.bottleneck_rec_loss is not None else 0.0

    return {
        "n_prompts": n_prompts,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "first_chunk_token_match_rate": tok_match_first_chunk,
        "first_meta_token_match_rate": tok_match_first_meta,
        "all_tokens_match_rate": tok_match_all,
        "mean_logit_kl_hier_to_rec": kl_hier_rec,
        "mean_logit_cos_sim": logit_cos,
        "val_bottleneck_cos_sim": bn_cos,
    }


def train_single_model(
    name: str,
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: torch.device,
    train_steps: int = 500,
    batch_size: int = 24,
    seq_len: int = 128,
    base_lr: float = 1.2e-3,
    eval_every: int = 50,
    seed: int = 1234,
) -> dict[str, Any]:
    """Train one model with cosine LR schedule, AdamW, and periodic validation snapshots."""
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)
    warmup_steps = max(20, train_steps // 10)
    gen = torch.Generator().manual_seed(seed)

    is_photon = isinstance(model, PHOTONModel)
    history: list[dict[str, float | int]] = []

    init_eval = evaluate_model(model, val_data, seq_len, batch_size, device)
    history.append({"step": 0, "train_loss": init_eval["val_loss"], **init_eval})
    model.train()

    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    running_loss = 0.0
    running_n = 0
    for step in range(1, train_steps + 1):
        # Cosine schedule with linear warmup
        if step <= warmup_steps:
            lr = base_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, train_steps - warmup_steps)
            lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = _sample_batch(train_data, batch_size, seq_len, gen, device)
        opt.zero_grad(set_to_none=True)
        out = model(batch, compute_loss=True)
        loss = out.total_loss if is_photon else out.token_loss
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += float(out.token_loss.item())
        running_n += 1

        if step % eval_every == 0 or step == train_steps:
            ev = evaluate_model(model, val_data, seq_len, batch_size, device)
            history.append(
                {
                    "step": step,
                    "train_loss": running_loss / max(1, running_n),
                    **ev,
                }
            )
            running_loss = 0.0
            running_n = 0
            model.train()

    if device.type == "mps":
        torch.mps.synchronize()
    train_time_s = time.perf_counter() - t0

    final_ev = history[-1]
    result: dict[str, Any] = {
        "name": name,
        "params": model.count_parameters(),  # type: ignore[operator]
        "train_steps": train_steps,
        "tokens_seen": train_steps * batch_size * seq_len,
        "train_time_s": train_time_s,
        "train_tok_per_s": (train_steps * batch_size * seq_len) / max(train_time_s, 1e-9),
        "final_val_loss": final_ev["val_loss"],
        "final_val_ppl": final_ev["val_ppl"],
        "final_val_bpc": final_ev["val_bpc"],
        "final_val_rec_loss": final_ev["val_rec_loss"],
        "final_val_bottleneck_rec_loss": final_ev["val_bottleneck_rec_loss"],
        "final_val_bottleneck_cos_sim": final_ev["val_bottleneck_cos_sim"],
        "history": history,
    }
    if is_photon and model.config.n_levels >= 2:
        result["chunk_sizes"] = list(model.config.chunk_sizes)
        result["alpha_rec"] = model.config.alpha_rec
        result["recgen_consistency"] = measure_recgen_consistency(model, val_data, device)

    print(
        f"  [{name:18s}] params={result['params']:,d} | time={train_time_s:5.1f}s | "
        f"val_PPL={result['final_val_ppl']:6.3f} (BPC={result['final_val_bpc']:.3f}) | "
        f"bn_rec={result['final_val_bottleneck_rec_loss']:.4f} "
        f"(cos={result['final_val_bottleneck_cos_sim']:.4f})"
    )
    return result


def _compute_pareto_frontier(
    eff_data: dict[str, Any],
    quality_runs: dict[str, Any],
    batch_key: str = "32",
) -> dict[str, list[dict[str, Any]]]:
    """Join TPM efficiency (at batch_key) with validation PPL and flag Pareto-optimal points."""
    mapping = [
        ("vanilla", "vanilla", "Vanilla Transformer"),
        ("block", "block", "Block Transformer (C=4)"),
        ("photon_2x2_hier", "photon_2x2_a0.0", "PHOTON (2,2) HierGen"),
        ("photon_4x4_hier", "photon_4x4_a0.0", "PHOTON (4,4) HierGen"),
        ("photon_4x4_rec", "photon_4x4_a0.3", "PHOTON (4,4) RecGen (a=0.3)"),
    ]
    out: dict[str, list[dict[str, Any]]] = {}
    for regime in ("PF", "DE"):
        row = eff_data["local_benchmarks"][regime]["by_batch_size"][batch_key]
        pts: list[dict[str, Any]] = []
        for eff_key, qual_key, label in mapping:
            if eff_key not in row or qual_key not in quality_runs:
                continue
            pts.append(
                {
                    "id": eff_key,
                    "label": label,
                    "tpm_ktok_s_gib": float(row[eff_key]["tpm_ktok_s_gib"]),
                    "decode_tpm_ktok_s_gib": float(row[eff_key]["decode_tpm_ktok_s_gib"]),
                    "tok_per_s": float(row[eff_key]["tok_per_s"]),
                    "peak_kv_mib_per_sample": float(row[eff_key]["peak_kv_mib_per_sample"]),
                    "val_ppl": float(quality_runs[qual_key]["final_val_ppl"]),
                    "val_bpc": float(quality_runs[qual_key]["final_val_bpc"]),
                }
            )
        # Pareto-optimal for (maximize TPM, minimize val_ppl)
        for p in pts:
            dominated = any(
                (q["tpm_ktok_s_gib"] >= p["tpm_ktok_s_gib"] and q["val_ppl"] <= p["val_ppl"])
                and (q["tpm_ktok_s_gib"] > p["tpm_ktok_s_gib"] or q["val_ppl"] < p["val_ppl"])
                for q in pts
            )
            p["is_pareto_optimal"] = not dominated
        out[regime] = sorted(pts, key=lambda d: d["tpm_ktok_s_gib"])
    return out


def run_training_comparison(train_steps: int = 500, batch_size: int = 24, seq_len: int = 128) -> dict[str, Any]:
    cfg_all = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    p_cfg = cfg_all["photon_local"]
    device = _select_device()
    train_data, val_data, corpus_info = build_stdlib_english_corpus(val_fraction=0.1, seed=42)
    print(
        f"[train_compare] Device={device} | Corpus={corpus_info['train_bytes']:,d} train / "
        f"{corpus_info['val_bytes']:,d} val bytes | steps={train_steps}, B={batch_size}, T={seq_len}"
    )

    def _make_base(alpha_rec: float = 0.0) -> dict[str, nn.Module]:
        torch.manual_seed(42)
        return build_matched_models(
            vocab_size=int(p_cfg["vocab_size"]),
            d_model=int(p_cfg["d_model"]),
            intermediate_size=int(p_cfg["intermediate_size"]),
            n_heads=int(p_cfg["n_heads"]),
            enc_layers_per_level=int(p_cfg["enc_layers_per_level"]),
            dec_layers_per_level=int(p_cfg["dec_layers_per_level"]),
            converter_prefix_len=int(p_cfg["converter_prefix_len"]),
            alpha_rec=alpha_rec,
            max_seq_len=1024,
        )

    base_a0 = _make_base(alpha_rec=0.0)
    run_specs: list[tuple[str, nn.Module]] = [
        ("vanilla", base_a0["vanilla"]),
        ("block", base_a0["block"]),
        ("photon_2x2_a0.0", base_a0["photon_2x2"]),
        ("photon_4x4_a0.0", base_a0["photon_4x4"]),
    ]
    for alpha in p_cfg["alpha_values"]:
        a_val = float(alpha)
        if a_val == 0.0:
            continue
        run_specs.append((f"photon_4x4_a{a_val:.1f}", _make_base(alpha_rec=a_val)["photon_4x4"]))

    runs: dict[str, Any] = {}
    for run_name, model in run_specs:
        runs[run_name] = train_single_model(
            name=run_name,
            model=model,
            train_data=train_data,
            val_data=val_data,
            device=device,
            train_steps=train_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            base_lr=1.2e-3,
            eval_every=50,
            seed=2026,
        )

    quality_payload = {
        "device": str(device),
        "corpus": corpus_info,
        "training_hparams": {
            "train_steps": train_steps,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "base_lr": 1.2e-3,
            "optimizer": "AdamW(betas=(0.9, 0.95), wd=0.05)",
            "schedule": "10% linear warmup + cosine decay to 0.1*lr",
        },
        "runs": runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "train_compare.json").write_text(json.dumps(quality_payload, indent=2) + "\n", encoding="utf-8")
    master_path = merge_into_master_results(
        "quality",
        quality_payload,
        metadata_extra={
            "training_device": str(device),
            "training_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    # Compute Pareto frontier if efficiency data is already present
    master = json.loads(master_path.read_text(encoding="utf-8"))
    if "efficiency" in master:
        pareto = {
            "batch_32": _compute_pareto_frontier(master["efficiency"], runs, batch_key="32"),
            "batch_8": _compute_pareto_frontier(master["efficiency"], runs, batch_key="8"),
        }
        merge_into_master_results("pareto_frontier", pareto)
        print(f"[train_compare] Updated Pareto frontier in {master_path}")

    return quality_payload


if __name__ == "__main__":
    run_training_comparison()
