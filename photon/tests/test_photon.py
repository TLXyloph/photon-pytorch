"""Comprehensive verification suite for Fujitsu PHOTON (arXiv:2512.20687v2).

Tests cover:
  1. Configuration validation and paper parameter budgets (Tables 4–12 on meta device)
  2. Matched-parameter baseline builder (+/-5% budget)
  3. Strict autoregressive token causality (perturbation + gradient zero-leakage)
  4. Full long-range receptive field across chunk and meta-context boundaries
  5. Exact equivalence between incremental HierGen / Vanilla generation and parallel forward()
  6. Appendix A.3 Theorem A.6: exact RecGen == HierGen equivalence under bottleneck consistency
  7. KV-cache footprint and decode KV-read traffic scaling hierarchy
  8. Joint next-token + recursive cosine loss optimization convergence
  9. Apple Silicon MPS smoke check (when available)
"""

from __future__ import annotations

import pytest
import torch

from photon import (
    BlockTransformerConfig,
    BlockTransformerModel,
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


def _tiny_photon(
    chunk_sizes: tuple[int, ...] = (4, 4),
    alpha_rec: float = 0.0,
    seed: int = 42,
) -> PHOTONModel:
    torch.manual_seed(seed)
    n_levels = len(chunk_sizes)
    cfg = PHOTONConfig(
        vocab_size=64,
        d_model=64,
        intermediate_size=128,
        n_heads=4,
        n_kv_heads=4,
        chunk_sizes=chunk_sizes,
        enc_layers_per_level=(1,) * n_levels,
        dec_layers_per_level=(1,) * n_levels,
        converter_prefix_len=2,
        alpha_rec=alpha_rec,
        max_seq_len=512,
    )
    model = PHOTONModel(cfg)
    model.eval()
    return model


# --- 1. Config Validation & Paper Parameter Counts (Tables 4–12) ---


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="head_dim"):
        PHOTONConfig(d_model=66, n_heads=6, n_kv_heads=6, chunk_sizes=(4, 4))
    with pytest.raises(ValueError, match="divisible by C_1"):
        PHOTONConfig(d_model=60, n_heads=6, n_kv_heads=6, chunk_sizes=(8, 4))
    with pytest.raises(ValueError, match="enc_layers_per_level"):
        PHOTONConfig(d_model=64, n_heads=4, n_kv_heads=4, chunk_sizes=(4, 4), enc_layers_per_level=(2,))
    with pytest.raises(ValueError, match="alpha_rec"):
        PHOTONConfig(d_model=64, n_heads=4, n_kv_heads=4, alpha_rec=-0.1)

    model = _tiny_photon((4, 4))
    bad_ids = torch.randint(0, 64, (1, 18))
    with pytest.raises(ValueError, match="multiple of"):
        model(bad_ids)
    with pytest.raises(ValueError, match="divisible by"):
        hier_generate(model, bad_ids, max_new_tokens=16)


@pytest.mark.parametrize(
    ("name", "expected_params", "builder"),
    [
        # Tables 4–6: Vanilla Transformer
        ("vanilla_600m", 610_915_968, lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_600m())),
        ("vanilla_900m", 867_114_752, lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_900m())),
        ("vanilla_1_2b", 1_184_657_280, lambda: VanillaLLaMAModel(VanillaTransformerConfig.paper_1_2b())),
        # Tables 7–9: Block Transformer
        ("block_600m", 629_770_752, lambda: BlockTransformerModel(BlockTransformerConfig.paper_600m())),
        ("block_900m", 887_878_656, lambda: BlockTransformerModel(BlockTransformerConfig.paper_900m())),
        ("block_1_2b", 1_207_395_840, lambda: BlockTransformerModel(BlockTransformerConfig.paper_1_2b())),
        # Tables 10–12: PHOTON
        ("photon_600m", 646_399_104, lambda: PHOTONModel(PHOTONConfig.paper_600m())),
        ("photon_900m", 907_162_368, lambda: PHOTONModel(PHOTONConfig.paper_900m())),
        ("photon_1_2b", 1_229_531_520, lambda: PHOTONModel(PHOTONConfig.paper_1_2b())),
    ],
)
def test_paper_parameter_budgets_on_meta(
    name: str,
    expected_params: int,
    builder: object,
) -> None:
    with torch.device("meta"):
        model = builder()  # type: ignore[operator]
        actual = model.count_parameters()
    rel_err = abs(actual - expected_params) / expected_params
    assert rel_err < 0.001, f"{name}: actual={actual:,}, expected={expected_params:,}, rel_err={rel_err:.5f}"

    if name == "photon_600m":
        bd = model.parameter_breakdown()
        assert bd["base_embedder"] == 13_312_000
        assert bd["enc_l1_chunker"] == 0
        assert bd["enc_l1_encoder"] == 126_106_240
        assert bd["enc_l2_chunker"] == 11_083_904
        assert bd["enc_l2_encoder"] == 126_106_240
        assert bd["dec_l2_converter"] == 5_541_120
        assert bd["dec_l2_decoder"] == 126_106_240
        assert bd["dec_l1_converter"] == 5_541_120
        assert bd["dec_l1_embedder"] == 53_248_000
        assert bd["dec_l1_decoder"] == 126_106_240
        assert bd["lm_head"] == 53_248_000


def test_build_matched_models_within_5_percent() -> None:
    models = build_matched_models(
        vocab_size=256,
        d_model=192,
        intermediate_size=512,
        n_heads=6,
        enc_layers_per_level=2,
        dec_layers_per_level=2,
    )
    ref = models["photon_4x4"].count_parameters()  # type: ignore[operator]
    for key, m in models.items():
        cnt = m.count_parameters()  # type: ignore[operator]
        rel = abs(cnt - ref) / ref
        assert rel <= 0.05, f"{key} params {cnt:,} deviates {rel:.2%} from PHOTON (4,4) {ref:,}"


# --- 2. Strict Causality & Full Receptive Field ---


@pytest.mark.parametrize("chunk_sizes", [(4,), (2, 2), (4, 4), (2, 2, 2)])
def test_strict_causality_perturbation(chunk_sizes: tuple[int, ...]) -> None:
    model = _tiny_photon(chunk_sizes=chunk_sizes)
    meta = model.config.meta_context_len
    seq_len = 2 * meta
    torch.manual_seed(123)
    x = torch.randint(0, 64, (2, seq_len))

    with torch.no_grad():
        base_logits = model(x).logits

    c1 = chunk_sizes[0]
    probe_positions = sorted({0, max(c1 - 1, 0), min(c1, seq_len - 1), meta - 1, meta, seq_len - 1})
    for pos in probe_positions:
        x_pert = x.clone()
        x_pert[:, pos] = (x_pert[:, pos] + 17) % 64
        with torch.no_grad():
            pert_logits = model(x_pert).logits
        # logits[:, :pos+1] predict tokens [0..pos] and MUST NOT see token at index `pos`
        leak = (base_logits[:, : pos + 1, :] - pert_logits[:, : pos + 1, :]).abs().max().item()
        assert leak == 0.0, f"Causality violation for {chunk_sizes} at pos={pos}: max leak={leak}"


def test_strict_causality_gradients() -> None:
    model = _tiny_photon((4, 4))
    model.train()
    # Use unique token IDs 0..31 so every embedding row corresponds to exactly one sequence position
    x = torch.arange(32, dtype=torch.long).unsqueeze(0)
    for target_pos in (0, 3, 4, 15, 16, 21, 31):
        model.zero_grad(set_to_none=True)
        out = model(x)
        out.logits[0, target_pos].sum().backward()
        base_grad = model.base_embedder.weight.grad
        dec_grad = model.dec_embedder.weight.grad
        assert base_grad is not None and dec_grad is not None
        # Tokens at positions >= target_pos MUST have exact zero gradient!
        future_base = base_grad[target_pos:32].abs().max().item()
        future_dec = dec_grad[target_pos:32].abs().max().item()
        assert future_base == 0.0, f"Base embedder future grad leak at pos={target_pos}: {future_base}"
        assert future_dec == 0.0, f"Dec embedder future grad leak at pos={target_pos}: {future_dec}"


@pytest.mark.parametrize("chunk_sizes", [(4,), (2, 2), (4, 4), (2, 2, 2)])
def test_full_receptive_field_across_meta_contexts(chunk_sizes: tuple[int, ...]) -> None:
    model = _tiny_photon(chunk_sizes=chunk_sizes)
    meta = model.config.meta_context_len
    seq_len = 2 * meta
    torch.manual_seed(99)
    x = torch.randint(0, 64, (1, seq_len))
    x_pert = x.clone()
    x_pert[0, 0] = (x_pert[0, 0] + 13) % 64

    with torch.no_grad():
        logits_a = model(x).logits
        logits_b = model(x_pert).logits

    diff = (logits_a - logits_b).abs().max(dim=-1).values[0]
    assert diff[0].item() == 0.0, "Position 0 must not depend on token 0"
    for check_pos in sorted({1, chunk_sizes[0], meta, seq_len - 1}):
        assert diff[check_pos].item() > 1e-5, (
            f"Broken receptive field for {chunk_sizes}: token 0 did not influence pos={check_pos} "
            f"(diff={diff[check_pos].item()})"
        )


# --- 3. Exact Incremental vs Parallel Forward Equivalence ---


@pytest.mark.parametrize("chunk_sizes", [(4,), (2, 2), (4, 4), (2, 2, 2)])
def test_hiergen_matches_parallel_forward(chunk_sizes: tuple[int, ...]) -> None:
    model = _tiny_photon(chunk_sizes=chunk_sizes)
    meta = model.config.meta_context_len
    torch.manual_seed(7)
    prompt = torch.randint(0, 64, (2, meta))
    gen_len = 2 * meta

    metrics = hier_generate(model, prompt, max_new_tokens=gen_len, greedy=True, return_logits=True)
    assert metrics.logits_trace is not None
    assert metrics.tokens.shape == (2, meta + gen_len)

    with torch.no_grad():
        par_logits = model(metrics.tokens).logits[:, meta:, :]

    max_diff = (metrics.logits_trace - par_logits).abs().max().item()
    assert max_diff < 1e-4, f"HierGen vs parallel forward mismatch for {chunk_sizes}: {max_diff}"


def test_hiergen_empty_prompt_matches_parallel_forward() -> None:
    model = _tiny_photon((4, 4))
    empty_prompt = torch.empty((2, 0), dtype=torch.long)
    metrics = hier_generate(model, empty_prompt, max_new_tokens=32, greedy=True, return_logits=True)
    assert metrics.logits_trace is not None
    with torch.no_grad():
        par_logits = model(metrics.tokens).logits
    max_diff = (metrics.logits_trace - par_logits).abs().max().item()
    assert max_diff < 1e-4, f"Empty-prompt HierGen mismatch: {max_diff}"


def test_vanilla_generate_matches_parallel_forward() -> None:
    torch.manual_seed(11)
    cfg = VanillaTransformerConfig(
        vocab_size=64,
        d_model=64,
        intermediate_size=128,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        max_seq_len=256,
    )
    model = VanillaLLaMAModel(cfg).eval()
    prompt = torch.randint(0, 64, (2, 16))
    metrics = vanilla_generate(model, prompt, max_new_tokens=20, greedy=True, return_logits=True)
    assert metrics.logits_trace is not None

    with torch.no_grad():
        # Full sequence without final generated token predicts positions 16..35 at indices 15..34
        par_logits = model(metrics.tokens[:, :-1]).logits[:, 15:, :]
    max_diff = (metrics.logits_trace - par_logits).abs().max().item()
    assert max_diff < 1e-4, f"Vanilla incremental vs parallel mismatch: {max_diff}"


# --- 4. Appendix A.3 Theorem A.6: RecGen == HierGen Equivalence ---


@pytest.mark.parametrize("chunk_sizes", [(2, 2), (4, 4)])
def test_recgen_equals_hiergen_theorem_a6(chunk_sizes: tuple[int, ...]) -> None:
    """Verify Theorem A.6: when bottleneck reconstruction equals encoder state
    (X^(L-1)_{I^(L)_g} == X_hat^(L-1)_{I^(L)_g}), unmodified RecGen produces the
    EXACT same logits, tokens, top-level state X^(L), and KV^(L) length as HierGen.
    """
    model = _tiny_photon(chunk_sizes=chunk_sizes, seed=17)
    meta = model.config.meta_context_len
    torch.manual_seed(29)
    prompt = torch.randint(0, 64, (2, meta))
    gen_len = 3 * meta

    rec_metrics = rec_generate(model, prompt, max_new_tokens=gen_len, greedy=True, return_logits=True)
    hier_consistent = hier_generate(
        model,
        prompt,
        max_new_tokens=gen_len,
        greedy=True,
        return_logits=True,
        bottleneck_consistency_hook=lambda _g, _j, x_hat, _x_enc: x_hat,
    )

    assert rec_metrics.logits_trace is not None and hier_consistent.logits_trace is not None
    assert rec_metrics.top_state_final is not None and hier_consistent.top_state_final is not None

    assert torch.equal(rec_metrics.generated_tokens, hier_consistent.generated_tokens)
    logit_diff = (rec_metrics.logits_trace - hier_consistent.logits_trace).abs().max().item()
    top_diff = (rec_metrics.top_state_final - hier_consistent.top_state_final).abs().max().item()
    assert logit_diff < 1e-5, f"Theorem A.6 logit mismatch for {chunk_sizes}: {logit_diff}"
    assert top_diff < 1e-5, f"Theorem A.6 top-state mismatch for {chunk_sizes}: {top_diff}"
    assert rec_metrics.top_kv_seq_len == hier_consistent.top_kv_seq_len == 4


# --- 5. KV Cache Footprint & Traffic Scaling Verification ---


def test_kv_cache_footprint_and_traffic_hierarchy() -> None:
    models = build_matched_models(
        vocab_size=64,
        d_model=64,
        intermediate_size=128,
        n_heads=4,
        enc_layers_per_level=2,
        dec_layers_per_level=2,
        max_seq_len=512,
    )
    for m in models.values():
        m.eval()

    prompt = torch.randint(0, 64, (2, 32))
    gen_len = 128

    m_van = vanilla_generate(models["vanilla"], prompt, gen_len)  # type: ignore[arg-type]
    m_blk = block_generate(models["block"], prompt, gen_len)  # type: ignore[arg-type]
    m_p22 = hier_generate(models["photon_2x2"], prompt, gen_len)  # type: ignore[arg-type]
    m_p44_h = hier_generate(models["photon_4x4"], prompt, gen_len)  # type: ignore[arg-type]
    m_p44_r = rec_generate(models["photon_4x4"], prompt, gen_len)  # type: ignore[arg-type]

    # Steady-state decode KV footprint strictly collapses down the hierarchy
    assert m_van.decode_end_kv_bytes > m_blk.decode_end_kv_bytes
    assert m_blk.decode_end_kv_bytes > m_p44_h.decode_end_kv_bytes
    assert m_p22.decode_end_kv_bytes > m_p44_h.decode_end_kv_bytes
    assert m_p44_h.decode_end_kv_bytes > m_p44_r.decode_end_kv_bytes

    # Exact 5.0x ratio between HierGen (T/4 + T/16) and RecGen (T/16) with equal enc layers
    ratio_h_r = m_p44_h.decode_end_kv_bytes / m_p44_r.decode_end_kv_bytes
    assert abs(ratio_h_r - 5.0) < 1e-6, f"Expected exact 5.0x global KV ratio, got {ratio_h_r}"
    assert m_p44_r.top_kv_seq_len == (32 + 128) // 16

    # Cumulative decode KV-read traffic strictly collapses down the hierarchy
    assert m_van.decode_kv_read_bytes > m_blk.decode_kv_read_bytes
    assert m_blk.decode_kv_read_bytes > m_p44_h.decode_kv_read_bytes
    assert m_p44_h.decode_kv_read_bytes > m_p44_r.decode_kv_read_bytes


# --- 6. Training Convergence (Token + Recursive Cosine Loss) ---


def test_training_step_decreases_token_and_recursive_loss() -> None:
    torch.manual_seed(0)
    model = _tiny_photon((4, 4), alpha_rec=0.3)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Repeating structured pattern of length 32
    pattern = torch.tensor([i % 16 for i in range(32)], dtype=torch.long)
    batch = pattern.unsqueeze(0).repeat(8, 1)

    init_out = model(batch, compute_loss=True)
    assert init_out.token_loss is not None
    assert init_out.rec_loss is not None
    assert init_out.bottleneck_rec_loss is not None
    assert init_out.total_loss is not None
    init_tok = init_out.token_loss.item()
    init_rec = init_out.rec_loss.item()
    init_bn = init_out.bottleneck_rec_loss.item()

    for _ in range(30):
        opt.zero_grad()
        out = model(batch, compute_loss=True)
        assert out.total_loss is not None
        out.total_loss.backward()
        opt.step()

    final_out = model(batch, compute_loss=True)
    assert final_out.token_loss is not None
    assert final_out.rec_loss is not None
    assert final_out.bottleneck_rec_loss is not None
    assert final_out.token_loss.item() < init_tok * 0.5
    assert final_out.rec_loss.item() < init_rec * 0.7
    assert final_out.bottleneck_rec_loss.item() < init_bn * 0.7


# --- 7. MPS Smoke Test ---


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_smoke() -> None:
    device = torch.device("mps")
    model = _tiny_photon((4, 4), alpha_rec=0.3).to(device)
    x = torch.randint(0, 64, (2, 32), device=device)
    out = model(x, compute_loss=True)
    assert out.total_loss is not None and torch.isfinite(out.total_loss)

    m_h = hier_generate(model, x[:, :16], max_new_tokens=16)
    m_r = rec_generate(model, x[:, :16], max_new_tokens=16)
    assert m_h.tokens.shape == (2, 32)
    assert m_r.tokens.shape == (2, 32)
