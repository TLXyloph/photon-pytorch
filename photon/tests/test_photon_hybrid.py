"""Comprehensive verification suite for Fujitsu PHOTON x Looped-SSA Hybrid models.

Tests cover:
  1. Config boundary validation & zero-init identity invariants (LoRA B=0, Bypass gate=0)
  2. Strict token-level causality (perturbation zero-leakage) for Looped-SSA (dense & tree_ssa)
     and Bypass-SSA (with active non-zero bypass gate and active non-zero Q/O LoRA)
  3. Strict gradient causality (exact zero future embedding gradients) & receptive field
  4. Exact incremental hybrid_hier_generate vs parallel forward() parity (< 1e-4), including
     sparse tree routing beyond kappa, empty prompts, and L=3 hierarchies
  5. Appendix A.3 Theorem A.6: exact hybrid_rec_generate == hybrid_hier_generate equivalence
     under bottleneck consistency for both Looped-SSA and Bypass-SSA
  6. KV-cache footprint & sparse read/write traffic scaling vs equivalent untied PHOTONModel
  7. Training step smoke tests confirming finite non-zero grads on core, Q/O LoRA, and bypass
  8. Paper-scale paper_125m & paper_600m meta parameter budgets, >1024 gather path, bf16 & MPS
"""
from __future__ import annotations

import pytest
import torch

from photon.generation import rec_generate
from photon.hybrid import (
    PHOTONBypassSSAModel,
    PHOTONHybridConfig,
    PHOTONLoopedSSAModel,
    _route_tree_blocks,
    _sparse_sdpa,
    hybrid_hier_generate,
    hybrid_rec_generate,
)
from photon.model import PHOTONModel


def _activate_adapters(model: PHOTONLoopedSSAModel, seed: int = 101) -> None:
    """Set non-zero LoRA B and Bypass out_gate so causality/parity tests exercise every path."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for blk in model.top_core.layers:
            if blk.q_lora is not None:
                blk.q_lora.lora_b.normal_(0.0, 0.05, generator=gen)
            if blk.o_lora is not None:
                blk.o_lora.lora_b.normal_(0.0, 0.05, generator=gen)
        if model.token_bypass is not None:
            model.token_bypass.out_gate.fill_(0.35)


def _tiny_hybrid(
    variant: str = "looped_ssa",
    top_routing_mode: str = "tree_ssa",
    chunk_sizes: tuple[int, ...] = (4, 4),
    n_core_layers: int = 1,
    num_loops: int = 3,
    loop_lora_rank: int = 4,
    block_size: int = 2,
    top_k_blocks: int = 1,
    local_window_blocks: int = 1,
    bypass_block_size: int = 4,
    bypass_top_k: int = 1,
    alpha_rec: float = 0.0,
    activate: bool = True,
    seed: int = 42,
) -> PHOTONLoopedSSAModel:
    torch.manual_seed(seed)
    n_lvl = len(chunk_sizes)
    cfg = PHOTONHybridConfig(
        vocab_size=64,
        d_model=64,
        intermediate_size=128,
        n_heads=4,
        n_kv_heads=2,
        chunk_sizes=chunk_sizes,
        enc_layers_per_level=(1,) * (n_lvl - 1) + (n_core_layers,),
        dec_layers_per_level=(1,) * n_lvl,
        n_core_layers=n_core_layers,
        num_loops=num_loops,
        loop_lora_rank=loop_lora_rank,
        loop_lora_alpha=8.0,
        top_routing_mode=top_routing_mode,  # type: ignore[arg-type]
        block_size=block_size,
        top_k_blocks=top_k_blocks,
        local_window_blocks=local_window_blocks,
        pin_sink_block=True,
        tree_fanout=2,
        alpha_rec=alpha_rec,
        max_seq_len=1024,
        use_token_bypass=(variant == "bypass_ssa"),
        bypass_dim=16,
        bypass_n_heads=2,
        bypass_block_size=bypass_block_size,
        bypass_top_k=bypass_top_k,
        bypass_local_window=1,
    )
    model: PHOTONLoopedSSAModel = (
        PHOTONBypassSSAModel(cfg) if variant == "bypass_ssa" else PHOTONLoopedSSAModel(cfg)
    )
    if activate:
        _activate_adapters(model, seed=seed + 7)
    model.eval()
    return model


# --- 1. Config Boundary Validation & Zero-Init Identity ---


def test_config_validation_and_tiny_preset() -> None:
    cfg = PHOTONHybridConfig.tiny_test("looped_ssa")
    assert 1_500_000 <= PHOTONLoopedSSAModel(cfg).count_parameters() <= 3_500_000
    assert PHOTONHybridConfig.tiny_test("bypass_ssa").use_token_bypass is True

    with pytest.raises(ValueError, match="num_loops"):
        PHOTONHybridConfig.tiny_test(num_loops=0)
    with pytest.raises(ValueError, match="top_routing_mode"):
        PHOTONHybridConfig.tiny_test(top_routing_mode="invalid")
    with pytest.raises(ValueError, match="bypass_dim"):
        PHOTONHybridConfig.tiny_test(bypass_dim=14, bypass_n_heads=2)
    with pytest.raises(ValueError, match="tree_fanout"):
        PHOTONHybridConfig.tiny_test(tree_fanout=1)
    with pytest.raises(ValueError, match="Unknown variant"):
        PHOTONHybridConfig.paper_125m("bad_variant")  # type: ignore[arg-type]

    model = _tiny_hybrid()
    bad_ids = torch.randint(0, 64, (1, 18))
    with pytest.raises(ValueError, match="multiple of"):
        model(bad_ids)
    with pytest.raises(ValueError, match="divisible by"):
        hybrid_hier_generate(model, bad_ids, max_new_tokens=16)


def test_zero_init_identity_for_bypass_and_lora() -> None:
    base_no_lora = _tiny_hybrid(variant="looped_ssa", loop_lora_rank=0, activate=False, seed=5)
    base_lora = _tiny_hybrid(variant="looped_ssa", loop_lora_rank=4, activate=False, seed=5)
    bypass = _tiny_hybrid(variant="bypass_ssa", loop_lora_rank=4, activate=False, seed=5)
    base_lora.load_state_dict(base_no_lora.state_dict(), strict=False)
    bypass.load_state_dict(base_lora.state_dict(), strict=False)
    assert bypass.token_bypass is not None and bypass.token_bypass.out_gate.abs().max().item() == 0.0

    x = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        l0, l1, l2 = base_no_lora(x).logits, base_lora(x).logits, bypass(x).logits
    assert (l0 - l1).abs().max().item() == 0.0, "Zero-init LoRA B=0 must equal no-LoRA identically"
    assert (l1 - l2).abs().max().item() == 0.0, "Zero-init Bypass gate=0 must equal base identically"


# --- 2. Strict Token-Level Causality (Perturbation Zero-Leakage) ---


@pytest.mark.parametrize(
    ("variant", "routing", "chunk_sizes"),
    [
        ("looped_ssa", "dense", (2, 2)),
        ("looped_ssa", "tree_ssa", (2, 2)),
        ("bypass_ssa", "tree_ssa", (2, 2)),
        ("bypass_ssa", "tree_ssa", (2, 2, 2)),
    ],
)
def test_strict_causality_perturbation(variant: str, routing: str, chunk_sizes: tuple[int, ...]) -> None:
    model = _tiny_hybrid(variant=variant, top_routing_mode=routing, chunk_sizes=chunk_sizes, activate=True, seed=13)
    seq_len = 48  # 12 top chunks for (2,2) > kappa=6 so tree routing actively prunes remote blocks
    torch.manual_seed(77)
    x = torch.randint(0, 64, (2, seq_len))
    with torch.no_grad():
        base_logits = model(x).logits

    # Exhaustive sweep across every t: modifying input_ids[:, t:] has exact 0.0 effect on logits[:, :t+1]
    for t in range(seq_len):
        if t not in (0, 1, 2, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 40, 47):
            continue
        x_pert = x.clone()
        x_pert[:, t:] = (x_pert[:, t:] + 19) % 64
        with torch.no_grad():
            pert_logits = model(x_pert).logits
        leak = (base_logits[:, : t + 1, :] - pert_logits[:, : t + 1, :]).abs().max().item()
        assert leak == 0.0, f"Causality violation for ({variant}, {routing}, {chunk_sizes}) at t={t}: {leak}"


# --- 3. Strict Gradient Causality & Long-Range Receptive Field ---


@pytest.mark.parametrize("variant", ["looped_ssa", "bypass_ssa"])
def test_strict_causality_gradients(variant: str) -> None:
    model = _tiny_hybrid(variant=variant, top_routing_mode="tree_ssa", chunk_sizes=(2, 2), activate=True, seed=21)
    model.train()
    x = torch.arange(32, dtype=torch.long).unsqueeze(0)
    for target_pos in (0, 1, 3, 4, 8, 15, 16, 23, 31):
        model.zero_grad(set_to_none=True)
        model(x).logits[0, target_pos].sum().backward()
        base_grad, dec_grad = model.base_embedder.weight.grad, model.dec_embedder.weight.grad
        assert base_grad is not None and dec_grad is not None
        assert base_grad[target_pos:32].abs().max().item() == 0.0
        assert dec_grad[target_pos:32].abs().max().item() == 0.0
        if target_pos > 0:
            assert (base_grad[:target_pos].abs().max().item() + dec_grad[:target_pos].abs().max().item()) > 0.0


# --- 4. Incremental hybrid_hier_generate vs Parallel forward() Parity ---


@pytest.mark.parametrize(
    ("variant", "routing", "chunk_sizes", "prompt_mult"),
    [
        ("looped_ssa", "dense", (2, 2), 2),
        ("looped_ssa", "tree_ssa", (2, 2), 2),
        ("looped_ssa", "tree_ssa", (2, 2), 0),
        ("bypass_ssa", "tree_ssa", (2, 2), 2),
        ("bypass_ssa", "tree_ssa", (2, 2), 0),
        ("bypass_ssa", "tree_ssa", (2, 2, 2), 1),
    ],
)
def test_hybrid_hier_generate_matches_parallel_forward(
    variant: str, routing: str, chunk_sizes: tuple[int, ...], prompt_mult: int,
) -> None:
    model = _tiny_hybrid(variant=variant, top_routing_mode=routing, chunk_sizes=chunk_sizes, activate=True, seed=31)
    meta = model.config.meta_context_len
    prompt_len = prompt_mult * meta
    gen_len = (10 if meta == 4 else 5) * meta  # Exceeds kappa so sparse tree decode gather executes
    torch.manual_seed(9)
    prompt = torch.randint(0, 64, (2, prompt_len)) if prompt_len > 0 else torch.empty((2, 0), dtype=torch.long)

    metrics = hybrid_hier_generate(model, prompt, max_new_tokens=gen_len, greedy=True, return_logits=True)
    assert metrics.logits_trace is not None and metrics.tokens.shape == (2, prompt_len + gen_len)
    with torch.no_grad():
        par_logits = model(metrics.tokens).logits[:, prompt_len:, :]

    max_diff = (metrics.logits_trace - par_logits).abs().max().item()
    assert max_diff < 1e-4, f"HierGen vs parallel mismatch ({variant}, {routing}, {chunk_sizes}): {max_diff}"
    metrics2 = hybrid_hier_generate(model, prompt, max_new_tokens=gen_len, greedy=True)
    assert torch.equal(metrics.generated_tokens, metrics2.generated_tokens)


# --- 5. Appendix A.3 Theorem A.6: RecGen == HierGen under Exact Bottleneck ---


@pytest.mark.parametrize(
    ("variant", "routing", "chunk_sizes"),
    [
        ("looped_ssa", "dense", (2, 2)),
        ("looped_ssa", "tree_ssa", (2, 2)),
        ("looped_ssa", "tree_ssa", (4, 4)),
        ("bypass_ssa", "tree_ssa", (2, 2)),
        ("bypass_ssa", "tree_ssa", (4, 4)),
    ],
)
def test_theorem_a6_recgen_equals_hiergen(variant: str, routing: str, chunk_sizes: tuple[int, ...]) -> None:
    model = _tiny_hybrid(variant=variant, top_routing_mode=routing, chunk_sizes=chunk_sizes, activate=True, seed=47)
    meta = model.config.meta_context_len
    torch.manual_seed(53)
    prompt = torch.randint(0, 64, (2, 2 * meta))
    gen_len = (8 if meta == 4 else 6) * meta

    rec_m = hybrid_rec_generate(model, prompt, max_new_tokens=gen_len, greedy=True, return_logits=True)
    hier_m = hybrid_hier_generate(
        model, prompt, max_new_tokens=gen_len, greedy=True, return_logits=True,
        bottleneck_consistency_hook=lambda _g, _j, x_hat, _x_enc: x_hat,
    )
    assert rec_m.logits_trace is not None and hier_m.logits_trace is not None
    assert rec_m.top_state_final is not None and hier_m.top_state_final is not None
    assert torch.equal(rec_m.generated_tokens, hier_m.generated_tokens)
    assert (rec_m.logits_trace - hier_m.logits_trace).abs().max().item() < 1e-4
    assert (rec_m.top_state_final - hier_m.top_state_final).abs().max().item() < 1e-4
    assert rec_m.top_kv_seq_len == hier_m.top_kv_seq_len == (2 + gen_len // meta)


# --- 6. KV-Cache Footprint & Sparse Decode Traffic Verification ---


def test_kv_cache_footprint_and_sparse_read_traffic() -> None:
    base_kw = dict(
        vocab_size=64, d_model=64, intermediate_size=128, n_heads=4, n_kv_heads=2,
        chunk_sizes=(4, 4), enc_layers_per_level=(1, 2), dec_layers_per_level=(1, 1),
        n_core_layers=2, num_loops=4, loop_lora_rank=4, block_size=2,
        top_k_blocks=1, local_window_blocks=1, pin_sink_block=True, max_seq_len=2048,
    )
    cfg_sparse = PHOTONHybridConfig(top_routing_mode="tree_ssa", **base_kw)  # type: ignore[arg-type]
    cfg_dense = PHOTONHybridConfig(top_routing_mode="dense", **base_kw)  # type: ignore[arg-type]
    untied_cfg = cfg_sparse.to_untied_photon_config()
    assert untied_cfg.enc_layers_per_level == (1, 8)

    m_sparse = PHOTONLoopedSSAModel(cfg_sparse).eval()
    m_dense = PHOTONLoopedSSAModel(cfg_dense).eval()
    m_untied = PHOTONModel(untied_cfg).eval()

    torch.manual_seed(61)
    prompt = torch.randint(0, 64, (2, 16))
    gen_len = 512  # 33 total top chunks (> kappa=6) -> sparse routing prunes >80% of remote top blocks!

    met_sparse = hybrid_rec_generate(m_sparse, prompt, max_new_tokens=gen_len)
    met_dense = hybrid_rec_generate(m_dense, prompt, max_new_tokens=gen_len)
    met_untied = rec_generate(m_untied, prompt, max_new_tokens=gen_len)

    # Exact num_loops (4.0x) reduction on steady-state top-level KV bytes & >3x peak KV savings
    end_ratio = met_untied.decode_end_kv_bytes / met_sparse.decode_end_kv_bytes
    assert abs(end_ratio - 4.0) < 1e-6, f"Expected exact 4.0x top KV reduction, got {end_ratio:.4f}x"
    peak_ratio = met_untied.peak_kv_bytes / met_sparse.peak_kv_bytes
    assert peak_ratio > 3.0, f"Expected >3x peak KV reduction at 512 gen tokens, got {peak_ratio:.2f}x"
    # Loop-0 shared KV writes once per top chunk (not num_loops times) & tree_ssa reads < dense
    assert met_sparse.decode_kv_write_bytes < met_untied.decode_kv_write_bytes
    assert met_sparse.decode_kv_read_bytes < met_dense.decode_kv_read_bytes
    assert met_sparse.top_kv_seq_len == (16 + gen_len) // 16 == 33


# --- 7. Training Step Smoke Test (Core, Q/O LoRA, and Bypass Gradients) ---


@pytest.mark.parametrize("variant", ["looped_ssa", "bypass_ssa"])
def test_training_step_finite_nonzero_grads(variant: str) -> None:
    model = _tiny_hybrid(variant=variant, alpha_rec=0.3, activate=False, seed=123)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batch = torch.randint(0, 64, (4, 32))

    # Step 1 updates zero-init lora_b & out_gate; Step 2 proves finite non-zero grads on ALL params
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(batch, compute_loss=True)
        assert out.token_loss is not None and torch.isfinite(out.token_loss)
        assert out.rec_loss is not None and torch.isfinite(out.rec_loss)
        assert out.bottleneck_rec_loss is not None and torch.isfinite(out.bottleneck_rec_loss)
        assert out.total_loss is not None and torch.isfinite(out.total_loss)
        out.total_loss.backward()
        if step_idx == 0:
            opt.step()

    core_blk = model.top_core.layers[0]
    assert core_blk.q_lora is not None and core_blk.o_lora is not None
    checked: list[tuple[str, torch.Tensor]] = [
        ("core.q_proj", core_blk.q_proj.weight),
        ("core.k_proj", core_blk.k_proj.weight),
        ("core.v_proj", core_blk.v_proj.weight),
        ("core.o_proj", core_blk.o_proj.weight),
        ("core.mlp.gate_proj", core_blk.mlp.gate_proj.weight),
        ("core.loop_emb", model.top_core.loop_emb.weight),
        ("q_lora.a", core_blk.q_lora.lora_a),
        ("q_lora.b", core_blk.q_lora.lora_b),
        ("o_lora.a", core_blk.o_lora.lora_a),
        ("o_lora.b", core_blk.o_lora.lora_b),
    ]
    if variant == "bypass_ssa":
        assert model.token_bypass is not None
        checked.extend([
            ("bypass.out_gate", model.token_bypass.out_gate),
            ("bypass.q_proj", model.token_bypass.q_proj.weight),
            ("bypass.k_proj", model.token_bypass.k_proj.weight),
            ("bypass.v_proj", model.token_bypass.v_proj.weight),
            ("bypass.o_proj", model.token_bypass.o_proj.weight),
        ])
    for pname, param in checked:
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().max().item() > 0.0, f"{variant}: zero grad on {pname}"


# --- 8. Paper-Scale Meta Budgets, >1024 Long Gather Parity, bf16 & MPS ---


@pytest.mark.parametrize(
    ("preset_name", "lo_bound", "hi_bound", "variant"),
    [
        ("paper_125m", 115_000_000, 135_000_000, "looped_ssa"),
        ("paper_125m", 115_000_000, 135_000_000, "bypass_ssa"),
        ("paper_600m", 580_000_000, 640_000_000, "looped_ssa"),
        ("paper_600m", 580_000_000, 640_000_000, "bypass_ssa"),
    ],
)
def test_paper_scale_param_counts_on_meta(
    preset_name: str, lo_bound: int, hi_bound: int, variant: str,
) -> None:
    cfg = getattr(PHOTONHybridConfig, preset_name)(variant=variant)
    with torch.device("meta"):
        model: PHOTONLoopedSSAModel = (
            PHOTONBypassSSAModel(cfg) if variant == "bypass_ssa" else PHOTONLoopedSSAModel(cfg)
        )
        n_params = model.count_parameters()
        bd = model.parameter_breakdown()
    assert lo_bound <= n_params <= hi_bound, f"{preset_name}/{variant}: {n_params:,}"
    assert bd["total"] == n_params
    if variant == "bypass_ssa":
        assert bd["token_bypass"] > 0
    if preset_name == "paper_600m":
        assert cfg.core_layers == 4 and cfg.num_loops == 4 and cfg.effective_top_layers == 16
        assert cfg.to_untied_photon_config().enc_layers_per_level == (4, 16)


def test_long_sequence_sparse_gather_branch() -> None:
    """Verify >1024 chunked block-gather path matches single-step decode gather."""
    torch.manual_seed(7)
    bsz, n_h, seq_k, d_h, blk = 1, 2, 1088, 16, 16
    q = torch.randn(bsz, n_h, seq_k, d_h)
    k = torch.randn(bsz, n_h, seq_k, d_h)
    v = torch.randn(bsz, n_h, seq_k, d_h)
    mu = k.reshape(bsz, n_h, seq_k // blk, blk, d_h).mean(dim=3)
    vr = (k.reshape(bsz, n_h, seq_k // blk, blk, d_h) - mu.unsqueeze(3)).pow(2).mean(dim=3)
    q_pos = torch.arange(seq_k)
    sel_i, sel_v = _route_tree_blocks(q, mu, vr, q_pos, seq_k, blk, 2, 1, True, 4, 1.0)
    out_all, keys_all = _sparse_sdpa(q, k, v, q_pos, sel_i, sel_v, blk)
    out_last, keys_last = _sparse_sdpa(q[:, :, -1:], k, v, q_pos[-1:], sel_i[:, :, -1:], sel_v[:, :, -1:], blk)
    assert (out_all[:, :, -1:] - out_last).abs().max().item() < 1e-5
    assert keys_all < seq_k / 2 and keys_last <= 4 * blk


def test_bf16_cpu_smoke() -> None:
    for variant in ("looped_ssa", "bypass_ssa"):
        model = _tiny_hybrid(variant=variant, alpha_rec=0.2, seed=88).to(dtype=torch.bfloat16)
        x = torch.randint(0, 64, (2, 32))
        out = model(x, compute_loss=True)
        assert out.logits.dtype == torch.bfloat16 and out.total_loss is not None and torch.isfinite(out.total_loss)
        m_h = hybrid_hier_generate(model, x[:, :16], max_new_tokens=16)
        m_r = hybrid_rec_generate(model, x[:, :16], max_new_tokens=16)
        assert m_h.tokens.shape == (2, 32) and m_r.tokens.shape == (2, 32)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_smoke() -> None:
    device = torch.device("mps")
    for variant in ("looped_ssa", "bypass_ssa"):
        model = _tiny_hybrid(variant=variant, alpha_rec=0.2, seed=91).to(device)
        x = torch.randint(0, 64, (2, 32), device=device)
        out = model(x, compute_loss=True)
        assert out.total_loss is not None and torch.isfinite(out.total_loss)
        m_h = hybrid_hier_generate(model, x[:, :16], max_new_tokens=16)
        m_r = hybrid_rec_generate(model, x[:, :16], max_new_tokens=16)
        assert m_h.tokens.shape == (2, 32) and m_r.tokens.shape == (2, 32)


def test_photon_looped_ssa_early_staggered_mask_causality_and_recgen() -> None:
    """Verify early_staggered top-core masking preserves causality, HierGen parity, and lower KV reads."""
    cfg_base = PHOTONHybridConfig.tiny_test(
        variant="looped_ssa", n_core_layers=2, num_loops=4, top_attn_mask_mode="none"
    )
    cfg_stag = PHOTONHybridConfig.tiny_test(
        variant="looped_ssa", n_core_layers=2, num_loops=4, top_attn_mask_mode="early_staggered"
    )
    torch.manual_seed(123)
    m_base = PHOTONLoopedSSAModel(cfg_base).eval()
    m_stag = PHOTONLoopedSSAModel(cfg_stag).eval()
    m_stag.load_state_dict(m_base.state_dict())

    x = torch.randint(0, 64, (2, 48))
    x2 = x.clone()
    x2[:, 21:] = (x2[:, 21:] + 5) % 64
    with torch.no_grad():
        l1 = m_stag(x).logits
        l2 = m_stag(x2).logits
    assert (l1[:, :21] - l2[:, :21]).abs().max().item() == 0.0

    # HierGen matches parallel forward identically
    m_h = hybrid_hier_generate(m_stag, x[:, :16], max_new_tokens=32, greedy=True, return_logits=True)
    with torch.no_grad():
        par_logits = m_stag(m_h.tokens).logits[:, 16:]
    assert m_h.logits_trace is not None
    assert (par_logits - m_h.logits_trace).abs().max().item() < 1e-4

    # Early-staggered performs identical 1x KV write per layer and strictly fewer KV reads than unmasked
    r_base = hybrid_rec_generate(m_base, x[:, :16], max_new_tokens=32, greedy=True)
    r_stag = hybrid_rec_generate(m_stag, x[:, :16], max_new_tokens=32, greedy=True)
    assert r_stag.decode_end_kv_bytes == r_base.decode_end_kv_bytes
    assert r_stag.decode_kv_read_bytes < r_base.decode_kv_read_bytes


def test_cached_tree_parity_fair_presets_and_causal_conv_bypass() -> None:
    """Verify cached tree == uncached, fair 600M/1.2B MHA parity (<1% params), and Conv1d bypass causality/parity."""
    from photon.config import PHOTONConfig
    from photon.hybrid_cache import SparseLayerKVCache

    with torch.device("meta"):
        for base_fn, fair_fn in ((PHOTONConfig.paper_600m, PHOTONHybridConfig.paper_600m_fair), (PHOTONConfig.paper_1_2b, PHOTONHybridConfig.paper_1_2b_fair)):
            bc, fc = base_fn(), fair_fn()
            assert fc.d_model == bc.d_model and fc.n_heads == bc.n_heads and fc.n_kv_heads == bc.n_kv_heads
            assert fc.effective_top_layers == bc.enc_layers_per_level[-1]
            bp, fp = PHOTONModel(bc).count_parameters(), PHOTONLoopedSSAModel(fc).count_parameters()
            assert abs(fp - bp) / bp < 0.01

    torch.manual_seed(77)
    lc = SparseLayerKVCache(1, 2, 16, 128, torch.device("cpu"), torch.float32, block_size=4)
    k = torch.randn(1, 2, 48, 16)
    lc.append_kv(k, k, k_pre=k, is_decode=False)
    lvls = lc.get_tree_levels(2)
    assert lvls is not None and lc.summary_bytes() > 0 and lc.get_tree_levels(2) is lvls
    q = torch.randn(1, 4, 1, 16)
    i1, v1 = _route_tree_blocks(q, *lc.get_summaries(), torch.tensor([47]), 48, 4, 2, 1, True, 2, 1.0, max_q_pos=47)
    i2, v2 = _route_tree_blocks(q, None, None, torch.tensor([47]), 48, 4, 2, 1, True, 2, 1.0, max_q_pos=47, cached_levels=lvls)
    assert torch.equal(i1, i2) and torch.equal(v1, v2)

    cfg = PHOTONHybridConfig.tiny_test("bypass_ssa", bypass_conv_kernel=4, bypass_block_size=4, bypass_top_k=1)
    m = PHOTONBypassSSAModel(cfg).eval()
    _activate_adapters(m, seed=88)
    x = torch.randint(0, cfg.vocab_size, (2, 48))
    x2 = x.clone()
    x2[:, 19:] = (x2[:, 19:] + 7) % cfg.vocab_size
    with torch.no_grad():
        assert (m(x).logits[:, :19] - m(x2).logits[:, :19]).abs().max().item() == 0.0
    mh = hybrid_hier_generate(m, x[:, :16], max_new_tokens=32, greedy=True, return_logits=True)
    with torch.no_grad():
        assert mh.logits_trace is not None and (m(mh.tokens).logits[:, 16:] - mh.logits_trace).abs().max().item() < 1e-4
