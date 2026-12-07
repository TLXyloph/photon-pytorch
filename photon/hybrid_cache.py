"""Incremental cached hierarchical KV tree & fast sparse SDPA for PHOTON-Looped-SSA."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from photon.blocks import LayerKVCache

TreeLevels = list[tuple[Tensor, Tensor, int]]


def _to_heads(x: Tensor, h: int, d: int) -> Tensor:
    return x.view(x.shape[0], x.shape[1], h, d).transpose(1, 2)


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(x.shape[0], x.shape[1], n_rep, x.shape[2], x.shape[3])
        .reshape(x.shape[0], x.shape[1] * n_rep, x.shape[2], x.shape[3])
    )


@torch.no_grad()
def _complete_summaries(k_pre: Tensor, block_size: int) -> tuple[Tensor | None, Tensor | None]:
    m_full = k_pre.shape[2] // block_size
    if m_full == 0:
        return None, None
    blk = (
        k_pre[:, :, : m_full * block_size, :]
        .float()
        .reshape(k_pre.shape[0], k_pre.shape[1], m_full, block_size, k_pre.shape[3])
    )
    mu = blk.mean(dim=3)
    return mu, (blk - mu.unsqueeze(3)).pow(2).mean(dim=3)


@torch.no_grad()
def _build_tree_levels(mean_k: Tensor, var_k: Tensor, fanout: int) -> TreeLevels:
    """Build multi-level hierarchical bounding-ball tree at KV-head granularity."""
    bsz, n_kv, m_full, hdim = mean_k.shape
    mu_l, vr_l = mean_k, var_k
    cnt_l = torch.ones((1, 1, m_full, 1), device=mean_k.device, dtype=torch.float32)
    levels: TreeLevels = [(mu_l, vr_l, 1)]
    stride = 1
    while mu_l.shape[2] > fanout:
        pad = (-mu_l.shape[2]) % fanout
        n_par = (mu_l.shape[2] + pad) // fanout
        mu_p = F.pad(mu_l, (0, 0, 0, pad)).reshape(bsz, n_kv, n_par, fanout, hdim)
        vr_p = F.pad(vr_l, (0, 0, 0, pad)).reshape(bsz, n_kv, n_par, fanout, hdim)
        cn_p = F.pad(cnt_l, (0, 0, 0, pad)).reshape(1, 1, n_par, fanout, 1)
        cn_sum = cn_p.sum(dim=3, keepdim=True).clamp_min(1.0)
        w = cn_p / cn_sum
        mu_l = (w * mu_p).sum(dim=3)
        vr_l = (w * (vr_p + (mu_p - mu_l.unsqueeze(3)).pow(2))).sum(dim=3)
        cnt_l = cn_sum.squeeze(3)
        stride *= fanout
        levels.append((mu_l, vr_l, stride))
    return levels


class SparseLayerKVCache(LayerKVCache):
    """LayerKVCache with Loop-0 shared reads, incremental cached tree, and summary telemetry."""

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        block_size: int = 16,
    ) -> None:
        super().__init__(batch_size, n_kv_heads, head_dim, max_len, device, dtype)
        self.block_size = block_size
        self._rem_k_pre: Tensor | None = None
        self.mean_blocks: list[Tensor] = []
        self.var_blocks: list[Tensor] = []
        self._cached_levels: TreeLevels | None = None
        self._cached_fanout: int = 0
        self._cached_m_full: int = 0
        self.conv_hist: Tensor | None = None

    def append_kv(
        self,
        k_post: Tensor,
        v_new: Tensor,
        k_pre: Tensor | None = None,
        is_decode: bool = True,
    ) -> None:
        s_new, end = k_post.shape[2], self.seq_len + k_post.shape[2]
        if end > self.max_len:
            self._grow(end)
        self.k_buf[:, :, self.seq_len : end, :] = k_post
        self.v_buf[:, :, self.seq_len : end, :] = v_new
        self.seq_len = end
        self.peak_seq_len = max(self.peak_seq_len, end)
        written = 2 * self.batch_size * self.n_kv_heads * s_new * self.head_dim * k_post.element_size()
        self.kv_write_bytes += written
        self.decode_kv_write_bytes += written if is_decode else 0
        self.prefill_kv_write_bytes += 0 if is_decode else written
        if k_pre is not None:
            buf = (
                k_pre.detach().float()
                if self._rem_k_pre is None
                else torch.cat([self._rem_k_pre, k_pre.detach().float()], dim=2)
            )
            mu, vr = _complete_summaries(buf, self.block_size)
            if mu is not None and vr is not None:
                self.mean_blocks.append(mu)
                self.var_blocks.append(vr)
                self._cached_levels = None
            rem = buf.shape[2] % self.block_size
            self._rem_k_pre = buf[:, :, -rem:, :] if rem > 0 else None

    def get_kv(self) -> tuple[Tensor, Tensor]:
        return self.k_buf[:, :, : self.seq_len, :], self.v_buf[:, :, : self.seq_len, :]

    def get_summaries(self) -> tuple[Tensor | None, Tensor | None]:
        if not self.mean_blocks:
            return None, None
        if len(self.mean_blocks) > 1:
            self.mean_blocks = [torch.cat(self.mean_blocks, dim=2)]
            self.var_blocks = [torch.cat(self.var_blocks, dim=2)]
        return self.mean_blocks[0], self.var_blocks[0]

    def get_tree_levels(self, fanout: int) -> TreeLevels | None:
        """Return cached hierarchical tree levels; rebuilds ONLY when a new full block finishes."""
        mu, vr = self.get_summaries()
        if mu is None or vr is None:
            return None
        m_full = mu.shape[2]
        if (
            self._cached_levels is not None
            and self._cached_fanout == fanout
            and self._cached_m_full == m_full
        ):
            return self._cached_levels
        self._cached_levels = _build_tree_levels(mu, vr, fanout)
        self._cached_fanout = fanout
        self._cached_m_full = m_full
        return self._cached_levels

    def summary_bytes(self) -> int:
        """Total memory (bytes) held by pre-RoPE block summaries, cached tree levels, and buffers."""
        total = 0
        for t in self.mean_blocks:
            total += t.numel() * t.element_size()
        for t in self.var_blocks:
            total += t.numel() * t.element_size()
        if self._rem_k_pre is not None:
            total += self._rem_k_pre.numel() * self._rem_k_pre.element_size()
        if self._cached_levels is not None:
            for mu_l, vr_l, st in self._cached_levels:
                if st > 1:
                    total += (mu_l.numel() + vr_l.numel()) * mu_l.element_size()
        if self.conv_hist is not None:
            total += self.conv_hist.numel() * self.conv_hist.element_size()
        return total

    def record_read(self, keys_read: float, is_decode: bool = True) -> None:
        read = int(round(2 * self.batch_size * self.n_kv_heads * keys_read * self.head_dim * self.k_buf.element_size()))
        self.kv_read_bytes += read
        self.decode_kv_read_bytes += read if is_decode else 0
        self.prefill_kv_read_bytes += 0 if is_decode else read

    def clear(self) -> None:
        super().clear()
        self._rem_k_pre, self.mean_blocks, self.var_blocks = None, [], []
        self._cached_levels, self._cached_fanout, self._cached_m_full = None, 0, 0
        self.conv_hist = None


@torch.no_grad()
def _score_candidates(
    q_s: Tensor,
    q_sq: Tensor,
    mu_c: Tensor,
    vr_c: Tensor,
    safe: Tensor,
    beta_route: float,
) -> Tensor:
    """Score ONLY active candidate tree nodes (true O(beam * fanout) without full-level matmul)."""
    bsz, n_heads, sq, c_w = safe.shape
    hdim = q_s.shape[-1]
    n_kv = mu_c.shape[1]
    n_rep = n_heads // n_kv
    if sq == 1:
        # Ultra-fast decode path: gather [B, H, c_w, D] directly from KV-head table.
        mu_exp = mu_c if n_rep == 1 else _repeat_kv(mu_c, n_rep)
        vr_exp = vr_c if n_rep == 1 else _repeat_kv(vr_c, n_rep)
        idx = safe.squeeze(2).unsqueeze(-1).expand(bsz, n_heads, c_w, hdim)
        g_mu = torch.gather(mu_exp, 2, idx)
        g_vr = torch.gather(vr_exp, 2, idx)
        mean_dot = torch.matmul(g_mu, q_s.squeeze(2).unsqueeze(-1)).squeeze(-1).unsqueeze(2)
        var_dot = torch.matmul(g_vr, q_sq.squeeze(2).unsqueeze(-1)).squeeze(-1).unsqueeze(2)
        return mean_dot + 0.5 * beta_route * var_dot
    # Prefill path: gather candidates cleanly when tree width exceeds candidate width.
    n_nodes = mu_c.shape[2]
    mu_exp = mu_c if n_rep == 1 else _repeat_kv(mu_c, n_rep)
    vr_exp = vr_c if n_rep == 1 else _repeat_kv(vr_c, n_rep)
    if n_nodes <= c_w * 2:
        full_sc = torch.matmul(q_s, mu_exp.transpose(-1, -2)) + 0.5 * beta_route * torch.matmul(
            q_sq, vr_exp.transpose(-1, -2)
        )
        return torch.gather(full_sc, -1, safe)
    flat_idx = safe.reshape(bsz * n_heads, sq * c_w, 1).expand(-1, -1, hdim)
    g_mu = torch.gather(mu_exp.reshape(bsz * n_heads, n_nodes, hdim), 1, flat_idx).reshape(
        bsz, n_heads, sq, c_w, hdim
    )
    g_vr = torch.gather(vr_exp.reshape(bsz * n_heads, n_nodes, hdim), 1, flat_idx).reshape(
        bsz, n_heads, sq, c_w, hdim
    )
    mean_dot = (g_mu * q_s.unsqueeze(3)).sum(dim=-1)
    var_dot = (g_vr * q_sq.unsqueeze(3)).sum(dim=-1)
    return mean_dot + 0.5 * beta_route * var_dot


@torch.no_grad()
def _route_tree_blocks(
    q_pre: Tensor,
    mean_k: Tensor | None,
    var_k: Tensor | None,
    q_pos: Tensor,
    total_k: int,
    block_size: int,
    top_k: int,
    local_window: int,
    pin_sink: bool,
    fanout: int,
    beta_route: float,
    max_q_pos: int | None = None,
    cached_levels: TreeLevels | None = None,
) -> tuple[Tensor, Tensor]:
    """Causal aligned-spine Center-Radius Tree routing (bit-exact across cached & uncached)."""
    bsz, n_heads, sq, hdim = q_pre.shape
    dev = q_pre.device
    num_blocks = (total_k + block_size - 1) // block_size
    own_blk = q_pos // block_size
    loc_raw = own_blk[:, None] - torch.arange(local_window, device=dev)[None, :]
    parts_i = [loc_raw.clamp(0, max(num_blocks - 1, 0)).view(1, 1, sq, local_window).expand(bsz, n_heads, sq, local_window)]
    parts_v = [(loc_raw >= 0).view(1, 1, sq, local_window).expand(bsz, n_heads, sq, local_window)]
    if pin_sink:
        parts_i.append(torch.zeros((bsz, n_heads, sq, 1), device=dev, dtype=torch.long))
        parts_v.append((own_blk >= 0).view(1, 1, sq, 1).expand(bsz, n_heads, sq, 1))
    min_rem = 1 if pin_sink else 0
    max_rem = own_blk - local_window
    m_full = cached_levels[0][0].shape[2] if cached_levels is not None else (0 if mean_k is None else mean_k.shape[2])
    max_rem_int = ((max_q_pos // block_size) - local_window) if max_q_pos is not None else int(max_rem.max().item())
    if top_k > 0 and m_full > min_rem and max_rem_int >= min_rem:
        levels = cached_levels if cached_levels is not None else _build_tree_levels(mean_k, var_k, fanout)  # type: ignore[arg-type]
        q_s = q_pre.float() * (hdim**-0.5)
        q_sq = q_s * q_s
        own_c, max_rem_c = own_blk.view(1, 1, sq, 1), max_rem.view(1, 1, sq, 1)
        f_off = torch.arange(fanout, device=dev)
        top_n = levels[-1][0].shape[2]
        act_ids = torch.arange(top_n, device=dev).view(1, 1, 1, top_n).expand(bsz, n_heads, sq, top_n)
        act_val = (max_rem_c >= min_rem).expand(bsz, n_heads, sq, top_n)
        for lvl_idx in range(len(levels) - 1, -1, -1):
            mu_c, vr_c, st = levels[lvl_idx]
            safe = act_ids.clamp(0, mu_c.shape[2] - 1)
            in_b = act_val & (act_ids < mu_c.shape[2])
            own_g = own_c // st
            score_m = in_b & (safe < own_g) & ((safe + 1) * st - 1 >= min_rem) & (safe * st <= max_rem_c)
            sc = _score_candidates(q_s, q_sq, mu_c, vr_c, safe, beta_route).masked_fill(~score_m, float("-inf"))
            if lvl_idx > 0:
                b_val, b_pos = torch.topk(sc, k=min(max(top_k, 4), safe.shape[-1]), dim=-1)
                has_sp, sp_pos = (in_b & (safe == own_g) & (safe * st <= max_rem_c)).to(torch.int8).max(dim=-1, keepdim=True)
                par_i = torch.cat([torch.gather(safe, -1, b_pos), torch.gather(safe, -1, sp_pos)], dim=-1)
                par_v = torch.cat([torch.isfinite(b_val), has_sp.to(torch.bool)], dim=-1)
                act_ids = (par_i.unsqueeze(-1) * fanout + f_off).reshape(bsz, n_heads, sq, -1)
                act_val = par_v.unsqueeze(-1).expand(-1, -1, -1, -1, fanout).reshape(bsz, n_heads, sq, -1)
            else:
                lv, lp = torch.topk(sc, k=min(top_k, safe.shape[-1]), dim=-1)
                parts_i.append(torch.gather(safe, -1, lp))
                parts_v.append(torch.isfinite(lv))
    all_i = torch.cat(parts_i, dim=-1).clamp(0, max(num_blocks - 1, 0))
    all_v = torch.cat(parts_v, dim=-1)
    dup = ((all_i.unsqueeze(-1) == all_i.unsqueeze(-2)) & all_v.unsqueeze(-2)).tril(diagonal=-1).any(dim=-1)
    return all_i, all_v & (~dup)


def _sparse_sdpa(
    q_post: Tensor,
    k_attn: Tensor,
    v_attn: Tensor,
    q_pos: Tensor,
    sel_i: Tensor,
    sel_v: Tensor,
    block_size: int,
    max_q_pos: int | None = None,
) -> tuple[Tensor, float]:
    bsz, n_heads, sq, hdim = q_post.shape
    total_k, dev = k_attn.shape[2], q_post.device
    if sq == 1 and total_k <= sel_i.shape[-1] * block_size:
        if max_q_pos is not None and total_k - 1 <= max_q_pos:
            return F.scaled_dot_product_attention(q_post, k_attn, v_attn, is_causal=False), float(total_k)
        mask = torch.arange(total_k, device=dev) <= q_pos[0]
        return F.scaled_dot_product_attention(q_post, k_attn, v_attn, attn_mask=mask.view(1, 1, 1, total_k)), float(mask.sum().item())
    if sq > 1 and total_k <= 1024:
        blk_m = torch.zeros((bsz, n_heads, sq, (total_k + block_size - 1) // block_size), device=dev, dtype=torch.int8).scatter_add_(
            -1, sel_i, sel_v.to(torch.int8)
        )
        mask = blk_m.gt(0).unsqueeze(-1).expand(-1, -1, -1, -1, block_size).reshape(bsz, n_heads, sq, -1)[..., :total_k] & (
            torch.arange(total_k, device=dev).view(1, 1, 1, total_k) <= q_pos.view(1, 1, sq, 1)
        )
        return F.scaled_dot_product_attention(q_post, k_attn, v_attn, attn_mask=mask), float(mask.float().sum(dim=-1).mean().item())
    offs, chunks, tot_keys = torch.arange(block_size, device=dev), [], 0.0
    for q0 in range(0, sq, 256):
        q1 = min(q0 + 256, sq)
        qc = q1 - q0
        t_pos = (sel_i[:, :, q0:q1, :].unsqueeze(-1) * block_size + offs).reshape(bsz, n_heads, qc, -1)
        t_ok = (
            sel_v[:, :, q0:q1, :].unsqueeze(-1).expand(-1, -1, -1, -1, block_size).reshape(bsz, n_heads, qc, -1)
            & (t_pos < total_k)
            & (t_pos <= q_pos[q0:q1].view(1, 1, qc, 1))
        )
        idx = t_pos.clamp(0, total_k - 1).reshape(bsz * n_heads, -1).unsqueeze(-1).expand(-1, -1, hdim)
        k_g = torch.gather(k_attn.reshape(bsz * n_heads, total_k, hdim), 1, idx).reshape(bsz, n_heads, qc, -1, hdim)
        v_g = torch.gather(v_attn.reshape(bsz * n_heads, total_k, hdim), 1, idx).reshape(bsz, n_heads, qc, -1, hdim)
        if qc == 1:
            out_c = F.scaled_dot_product_attention(q_post[:, :, q0:q1], k_g.squeeze(2), v_g.squeeze(2), attn_mask=t_ok)
            tot_keys += float(min(total_k, sel_i.shape[-1] * block_size))
        else:
            sc = ((q_post[:, :, q0:q1].unsqueeze(-2).float() * k_g.float()).sum(dim=-1) * (hdim**-0.5)).masked_fill(
                ~t_ok, float("-inf")
            )
            out_c = (torch.softmax(sc, dim=-1).to(v_g.dtype).unsqueeze(-1) * v_g).sum(dim=-2)
            tot_keys += float(t_ok.float().sum(dim=-1).mean().item()) * qc
        chunks.append(out_c)
    return torch.cat(chunks, dim=2), tot_keys / max(sq, 1)


def _tree_attend(
    q_pre: Tensor,
    q_post: Tensor,
    k_attn: Tensor,
    v_attn: Tensor,
    mu_k: Tensor | None,
    vr_k: Tensor | None,
    q_pos: Tensor,
    block_size: int,
    top_k: int,
    local_win: int,
    pin_sink: bool,
    fanout: int,
    beta: float,
    max_q_pos: int | None = None,
    cached_levels: TreeLevels | None = None,
) -> tuple[Tensor, float]:
    sel_i, sel_v = _route_tree_blocks(
        q_pre, mu_k, vr_k, q_pos, k_attn.shape[2], block_size, top_k, local_win,
        pin_sink, fanout, beta, max_q_pos=max_q_pos, cached_levels=cached_levels,
    )
    return _sparse_sdpa(q_post, k_attn, v_attn, q_pos, sel_i, sel_v, block_size, max_q_pos=max_q_pos)
