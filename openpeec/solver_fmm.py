"""
OpenPEEC GPU 2.5D ML-bbFMM v2.0 Solver Integration (`solve_mesh_fmm_gpu` & `solve_fullchip_fmm`).

FMM v2.0 Upgrades over v1.0:
  1. Two-Level Cell-Schur + Near-Field P2P Inner Smoother + Flexible Shared-Subspace
     Block-GMRES (`_batched_block_gmres_fp64` with `flexible=True`), solving tightly
     coupled multi-scale full-chip layouts (`X1`) and multi-port mmWave LNAs (6p..30p+)
     in a fraction of the iterations with strict passivity & reciprocity.
  2. 2-Stage Cross-Layer Tucker + Canonical Half-Plane M2L SVD (`m2l_svd_tol=1e-5`),
     compressing 9-layer M2L VRAM & compute by 10x-60x while preserving ||A - A^T|| ~ 1e-15.
  3. Full v6.31 compatibility: arbitrary port count (NRHS_TILE=8, zero MAX_NRHS limit),
     smooth 3-segment `rho_grid` (zero spline ringing), single-thread OpenBLAS + GPU dense
     nodal LU (`_build_nodal_lu`), and auto `use_half_skin` for thick RF metals.
  4. Native decoupled Passive AFS integration (`afs=True`) reusing static FMM trees once
     across adaptive frequency solves (2.5x-3.5x end-to-end speedup with 201 dense freqs).
"""
from __future__ import annotations

import gc
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._xp import cp, cpsp, HAS_CUPY, FMM_GPU_REQUIRED_MSG
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from .afs import (
    adaptive_frequency_sweep,
    enforce_strict_passivity_reciprocity,
    _pack_sym_s,
    _unpack_sym_s,
    _fit_conjsym_vector_aaa,
    _select_dual_models,
)
from .discovery import discover_from_gds
from .fmm import (
    FMMOperatorGPU,
    StaticPaugFMM,
    StaticZGroupFMM,
    _FMMPartView,
    compute_fmm_kh_max,
    select_fmm_p_ord_for_kh,
)
from .green import EPS0, MU0, NLayerGreen, batch_eval_green_tables, build_cubic_spline_coeffs, compute_required_rho_max, build_green_rho_grid
from .mbf import solve_unit_cell_gpu
from .mesher import _rot_matrix_3d, build_global_background_mesh, prepare_panel_arrays
from .solver_dense import build_port_merge_and_excitation, compute_skin_impedance_delta
from .solver_haca import (
    _SingleThreadBLAS,
    _apply_bdiag_gpu,
    _apply_bdiag_indexed_gpu,
    _batched_block_gmres_fp64,
    _batched_right_gmres_fp64,
    _build_bdiag_inv_from_hmat,
    _build_nodal_lu,
    _build_p_cell_schur_precond,
    _detect_rf_net_groups,
    _fast_splu,
    _precompute_cell_schur_hits,
    _resolve_and_solve_rf_mom_substructures,
    _resolve_and_solve_bypass_mom_substructures,
)


def _build_smooth_rho_grid(rho_max: float) -> np.ndarray:
    """
    Smooth 3-segment radial grid matching OpenPEEC v7.00 / v6.33 (0.5 nm near start + dense far
    spacing <= 8 um, exact parity with solver_haca.py & solver_dense.py).
    """
    return build_green_rho_grid(max(float(rho_max), 10.0e-6), r_start=0.0005e-6)


def _compute_skin_r_eff(
    freq: float, w: float,
    R_vec: np.ndarray, sigma_arr: np.ndarray, w_arr: np.ndarray, t_arr: np.ndarray,
    is_via_arr: np.ndarray, is_tb_arr: np.ndarray, is_side_arr: np.ndarray,
    skin_xi_thresh: float = 1.0,
    use_half_skin: bool = False,
    apply_dowell: bool = False,
) -> np.ndarray:
    R_eff = R_vec.copy()
    if freq <= 1e6:
        return R_eff
    if use_half_skin:
        delta = np.sqrt(2.0 / (w * MU0 * np.maximum(sigma_arr, 1.0)))

        def _hs(d_arr):
            x = 0.5 * d_arr / np.maximum(delta, 1e-12)
            u = (1.0 + 1j) * x
            e2 = np.exp(-2.0 * u)
            return np.where(x > 0.15, np.real(u * (1.0 + e2) / np.where(x > 0.15, 1.0 - e2, 1.0)), 1.0)

        ft_raw = _hs(t_arr)
        fw_raw = _hs(w_arr)
        # Exact 2D parallel surface-skin area conductance (v6.32-uhf parity with solver_dense & solver_haca)
        nv = ~is_via_arr
        tb_v = nv & is_tb_arr
        sd_v = nv & is_side_arr & (w_arr <= 4.0 * t_arr)
        a_crn = (1.0 / ft_raw) + (1.0 / fw_raw) - (1.0 / (ft_raw * fw_raw))
        f_crn = 1.0 / np.maximum(a_crn, 1e-6)
        f_eff = np.where(tb_v & sd_v, f_crn, np.where(tb_v, ft_raw, np.where(sd_v, fw_raw, 1.0)))
        return np.ascontiguousarray(R_vec * f_eff, dtype=np.float64)
    if not apply_dowell:
        return R_eff
    surf_mask = (~is_via_arr) & (is_tb_arr | is_side_arr)
    if not np.any(surf_mask):
        return R_eff
    idx_s = np.where(surf_mask)[0]
    delta_m = np.sqrt(2.0 / (w * MU0 * np.maximum(sigma_arr[idx_s], 1.0)))
    both = is_tb_arr[idx_s] & is_side_arr[idx_s]
    tb_only = is_tb_arr[idx_s] & (~is_side_arr[idx_s])
    d_eff = np.where(
        both,
        (w_arr[idx_s] * t_arr[idx_s]) / np.maximum(w_arr[idx_s] + t_arr[idx_s], 1e-12),
        np.where(tb_only, t_arr[idx_s], w_arr[idx_s]),
    )
    xi = d_eff / np.maximum(delta_m, 1e-12)
    fac = np.ones_like(xi)
    m_hi = xi > 15.0
    m_mid = (xi > skin_xi_thresh) & (~m_hi)
    fac[m_hi] = xi[m_hi]
    if np.any(m_mid):
        x2 = 2.0 * xi[m_mid]
        fac[m_mid] = xi[m_mid] * (np.sinh(x2) + np.sin(x2)) / np.maximum(np.cosh(x2) - np.cos(x2), 1e-15)
    R_eff[idx_s] = R_vec[idx_s] * np.maximum(1.0, fac)
    return R_eff


def _right_gmres_trace_fp64(
    matvec_batch: Callable[[cp.ndarray], cp.ndarray],
    precond_batch: Callable[[cp.ndarray], cp.ndarray],
    B_g: cp.ndarray,
    tol: float = 2e-6,
    restart: int = 50,
    max_restarts: int = 6,
    X0_g: Optional[cp.ndarray] = None,
    flexible: bool = True,
) -> Tuple[cp.ndarray, int, float, List[float]]:
    """
    Lightweight trace-recording FP64 right/flexible GMRES (used only when
    `record_convergence=True` to capture exact per-iteration residual history).
    """
    N, nrhs = B_g.shape
    X = cp.zeros((N, nrhs), dtype=cp.complex128) if X0_g is None else X0_g.copy()
    b_norms = cp.maximum(cp.linalg.norm(B_g, axis=0), 1e-30)
    b_norms_cpu = cp.asnumpy(b_norms)
    V_T = cp.empty((nrhs, restart + 1, N), dtype=cp.complex128)
    Z_T = cp.empty((nrhs, restart, N), dtype=cp.complex128) if flexible else None
    hist: List[float] = []
    total_iters = 0
    max_rel = 1.0

    for _cycle in range(max_restarts):
        R = B_g - matvec_batch(X) if (X0_g is not None or _cycle > 0) else B_g.copy()
        betas = cp.linalg.norm(R, axis=0)
        max_rel = float(cp.max(betas / b_norms))
        if _cycle == 0:
            hist.append(max_rel)
        if max_rel <= tol:
            return X, total_iters, max_rel, hist
        safe_b = cp.where(betas > 1e-30, betas, 1.0)
        V_T[:, 0, :] = (R / safe_b[None, :]).T
        H = np.zeros((nrhs, restart + 1, restart), dtype=np.complex128)
        g = np.zeros((nrhs, restart + 1), dtype=np.complex128)
        g[:, 0] = cp.asnumpy(betas)
        k_done = 0
        for j in range(restart):
            k_done = j + 1
            total_iters += 1
            Vj = cp.ascontiguousarray(V_T[:, j, :].T)
            Zj = precond_batch(Vj)
            if flexible:
                Z_T[:, j, :] = Zj.T
            W = matvec_batch(Zj)
            WT = W.T
            V_cur = V_T[:, :j + 1, :]
            h_col = cp.einsum("rkn,rn->rk", cp.conj(V_cur), WT)
            WT -= cp.einsum("rk,rkn->rn", h_col, V_cur)
            h_col2 = cp.einsum("rkn,rn->rk", cp.conj(V_cur), WT)
            WT -= cp.einsum("rk,rkn->rn", h_col2, V_cur)
            H[:, :j + 1, j] = cp.asnumpy(h_col + h_col2)
            wn = cp.linalg.norm(WT, axis=1)
            wn_cpu = cp.asnumpy(wn)
            H[:, j + 1, j] = wn_cpu
            safe_w = cp.where(wn > 1e-30, wn, 1.0)
            V_T[:, j + 1, :] = WT / safe_w[:, None]

            # Exact least-squares residual per RHS
            cur_rels = []
            for r in range(nrhs):
                y_r, _, _, _ = np.linalg.lstsq(H[r, :j + 2, :j + 1], g[r, :j + 2], rcond=None)
                res_r = float(np.linalg.norm(g[r, :j + 2] - H[r, :j + 2, :j + 1] @ y_r))
                cur_rels.append(res_r / b_norms_cpu[r])
            max_rel = max(cur_rels)
            hist.append(max_rel)
            if max_rel <= tol:
                break

        B_upd = Z_T[:, :k_done, :] if flexible else V_T[:, :k_done, :]
        Y_all = np.zeros((nrhs, k_done), dtype=np.complex128)
        for r in range(nrhs):
            Y_all[r], _, _, _ = np.linalg.lstsq(H[r, :k_done + 1, :k_done], g[r, :k_done + 1], rcond=None)
        Y_g = cp.asarray(Y_all)
        delta_x = cp.einsum("rk,rkn->nr", Y_g, B_upd)
        if not flexible:
            delta_x = precond_batch(delta_x)
        X += delta_x
        if max_rel <= tol:
            return X, total_iters, max_rel, hist

    R_fin = B_g - matvec_batch(X)
    max_rel = float(cp.max(cp.linalg.norm(R_fin, axis=0) / b_norms))
    return X, total_iters, max_rel, hist


def _build_rf_exact_from_fmm(
    fmm_op: FMMOperatorGPU,
    orig_global_map: np.ndarray,
    dof_net_id: np.ndarray,
    rf_group_list: List[List[int]],
    inc_sp: sp.csc_matrix,
    max_sub: int = 64,
    max_rf_dofs: int = 5000,
) -> Tuple[List[Tuple], Optional[Dict], List[Tuple], List[Tuple], List[np.ndarray]]:
    """Build exact GPU RF-net inverses + PDN leaf bdiag pack from FMMOperatorGPU."""
    p = fmm_op.part
    diag_mags = []
    for bi in p.diag_near_indices:
        m = int(p.n_m[bi]); off = int(p.n_data_off[bi])
        diag_mags.append(np.abs(np.diag(fmm_op._near_cpu_ref[off:off + m * m].reshape(m, m))))

    n_h = p.n
    nets_loc = dof_net_id[orig_global_map]
    is_rf_loc = np.zeros(n_h, dtype=bool)
    rf_inv_gpu_blocks = []
    rf_Y_triplets = []

    for grp in rf_group_list:
        loc_idx = np.where(np.isin(nets_loc, grp))[0].astype(np.int32)
        n_sub = len(loc_idx)
        if n_sub < 24 or n_sub > max_rf_dofs:
            continue
        is_rf_loc[loc_idx] = True
        B_rf = fmm_op.extract_submatrix_cpu(loc_idx, batch_cols=32)
        d = np.sqrt(np.maximum(np.abs(np.diag(B_rf)), 1e-30))
        inv_d = 1.0 / d
        B_s = B_rf * inv_d[:, None] * inv_d[None, :]
        use_fp32 = (n_sub > 5000)
        B_s_g = cp.asarray(B_s.astype(np.complex64 if use_fp32 else np.complex128))
        try:
            inv_s_g = cp.linalg.inv(B_s_g)
        except Exception:
            inv_s_g = cp.linalg.pinv(B_s_g)
        if use_fp32:
            inv_d_f = cp.asarray(inv_d.astype(np.float32))
            inv_s_g *= inv_d_f[:, None]; inv_s_g *= inv_d_f[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_f
            inv_rf_cpu = cp.asnumpy(inv_rf_gpu).astype(np.complex128)
        else:
            inv_d_g = cp.asarray(inv_d)
            inv_s_g *= inv_d_g[:, None]; inv_s_g *= inv_d_g[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_g
            inv_rf_cpu = cp.asnumpy(inv_rf_gpu)

        g_rf_idx = orig_global_map[loc_idx].astype(np.int32)
        rf_inv_gpu_blocks.append((cp.asarray(g_rf_idx), inv_rf_gpu, use_fp32))

        A_rf = inc_sp[:, g_rf_idx].tocsc()
        act = np.unique(A_rf.indices)
        if len(act) > 0:
            As = A_rf[act, :].toarray()
            with _SingleThreadBLAS():
                Ys = As @ inv_rf_cpu @ As.T
            rr, cc = np.meshgrid(act, act, indexing="ij")
            rf_Y_triplets.append((rr.ravel(), cc.ravel(), Ys.ravel()))

    pdn_inv_triplets = []
    blk_offs, blk_ms, doffs, inv_chunks = [], [], [], []
    pdn_gidx_list = []
    cur_off = 0
    for bi in p.diag_near_indices:
        r0 = int(p.n_row_off[bi]); m = int(p.n_m[bi]); off = int(p.n_data_off[bi])
        loc_bi = p.perm[r0:r0 + m]
        keep = np.where(~is_rf_loc[loc_bi])[0]
        if len(keep) == 0:
            continue
        full_sub = fmm_op._near_cpu_ref[off:off + m * m].reshape(m, m)[np.ix_(keep, keep)]
        n_k = len(keep)
        pos = 0
        while pos < n_k:
            sz = min(max_sub, n_k - pos)
            sub = full_sub[pos:pos + sz, pos:pos + sz]
            d = np.sqrt(np.maximum(np.abs(np.diag(sub)), 1e-30)); inv_d = 1.0 / d
            sub_s = sub * inv_d[:, None] * inv_d[None, :]
            with _SingleThreadBLAS():
                try:
                    inv_s = np.linalg.inv(sub_s)
                except np.linalg.LinAlgError:
                    inv_s = np.linalg.pinv(sub_s)
            inv_sub = inv_s * inv_d[:, None] * inv_d[None, :]
            inv_sub = 0.5 * (inv_sub + inv_sub.T)
            g_idx = orig_global_map[loc_bi[keep[pos:pos + sz]]]
            rr, cc = np.meshgrid(g_idx, g_idx, indexing="ij")
            pdn_inv_triplets.append((rr.ravel(), cc.ravel(), inv_sub.ravel()))
            p_start = len(pdn_gidx_list)
            pdn_gidx_list.extend(g_idx.tolist())
            blk_offs.append(p_start); blk_ms.append(sz); doffs.append(cur_off)
            inv_chunks.append(inv_sub.astype(np.complex128).ravel())
            cur_off += sz * sz
            pos += sz

    pdn_pack = None
    if blk_offs:
        pdn_pack = {
            "n_blks": len(blk_offs),
            "blk_off_g": cp.asarray(np.array(blk_offs, dtype=np.int32)),
            "blk_m_g": cp.asarray(np.array(blk_ms, dtype=np.int32)),
            "doff_g": cp.asarray(np.array(doffs, dtype=np.int64)),
            "invB_g": cp.asarray(np.concatenate(inv_chunks)),
            "g_idx_g": cp.asarray(np.array(pdn_gidx_list, dtype=np.int32)),
        }
    return rf_inv_gpu_blocks, pdn_pack, rf_Y_triplets, pdn_inv_triplets, diag_mags


def _invert_scaled_sym_block(sub_b: np.ndarray) -> np.ndarray:
    """Diagonally equilibrated symmetric dense block inverse with pinv fallback."""
    d = np.sqrt(np.maximum(np.abs(np.diag(sub_b)), 1e-30))
    inv_d = 1.0 / d
    sub_s = sub_b * inv_d[:, None] * inv_d[None, :]
    with _SingleThreadBLAS():
        try:
            inv_s = np.linalg.inv(sub_s)
        except np.linalg.LinAlgError:
            inv_s = np.linalg.pinv(sub_s)
    inv_b = inv_s * inv_d[:, None] * inv_d[None, :]
    return 0.5 * (inv_b + inv_b.T)


def _pack_owned_blocks_gpu(
    inv_blocks: List[np.ndarray],
    g_lists: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """Pack disjoint global-indexed inverse blocks into GPU bdiag format + sparse triplets."""
    zr, zc, zv = [], [], []
    n_own = sum(len(g) for g in g_lists)
    inv_m = np.array([len(g) for g in g_lists], dtype=np.int32)
    inv_off = np.zeros(len(inv_blocks), dtype=np.int32)
    inv_doff = np.zeros(len(inv_blocks), dtype=np.int64)
    if len(inv_blocks) > 1:
        inv_off[1:] = np.cumsum(inv_m[:-1])
        inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
    inv_data = np.concatenate([b.ravel() for b in inv_blocks]).astype(np.complex128)
    own_g_concat = np.concatenate(g_lists).astype(np.int32)
    for b_inv, g_sl in zip(inv_blocks, g_lists):
        rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
        zr.append(rg.ravel()); zc.append(cg.ravel()); zv.append(b_inv.ravel())
    gpack = {
        "n_blks": len(inv_blocks),
        "orig_map_g": cp.asarray(own_g_concat),
        "inv_perm_g": cp.arange(n_own, dtype=cp.int32),
        "perm_g": cp.arange(n_own, dtype=cp.int32),
        "blk_off_g": cp.asarray(inv_off),
        "blk_m_g": cp.asarray(inv_m),
        "doff_g": cp.asarray(inv_doff),
        "invB_g": cp.asarray(inv_data),
    }
    return zr, zc, zv, gpack


def _build_coalesced_bdiag_inv_from_fmm(
    fmm_op: FMMOperatorGPU,
    orig_global_map: np.ndarray,
    max_sub: int = 96,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any], List[np.ndarray]]:
    """
    Invert exact sibling/parent-coalesced P2P spatial diagonal blocks (size <= max_sub)
    from FMMOperatorGPU, eliminating tiny quadtree leaf fragmentation and coupling non-leaf
    direct elements directly into the Schur preconditioner!
    """
    blocks, perm_idx_list = fmm_op.tree.assemble_coalesced_diag_blocks(fmm_op._near_cpu_ref, target_size=max_sub)
    perm = fmm_op.part.perm
    n_loc = fmm_op.part.n
    zr, zc, zv = [], [], []
    blk_offs, blk_ms, doffs, inv_chunks, loc_perm_chunks, diag_mags = [], [], [], [], [], []
    cur_blk_off = 0
    cur_doff = 0
    for blk, p_idx in zip(blocks, perm_idx_list):
        sz = int(len(p_idx))
        if sz == 0:
            continue
        diag_mags.append(np.abs(np.diag(blk)))
        inv_b = _invert_scaled_sym_block(blk)
        loc_ids = perm[p_idx].astype(np.int32)
        g_ids = orig_global_map[loc_ids].astype(np.int32)
        rr, cc = np.meshgrid(g_ids, g_ids, indexing="ij")
        zr.append(rr.ravel()); zc.append(cc.ravel()); zv.append(inv_b.ravel())
        loc_perm_chunks.append(loc_ids)
        blk_offs.append(cur_blk_off)
        blk_ms.append(sz)
        doffs.append(cur_doff)
        inv_chunks.append(inv_b.astype(np.complex128).ravel())
        cur_blk_off += sz
        cur_doff += sz * sz
    if loc_perm_chunks:
        loc_perm = np.concatenate(loc_perm_chunks).astype(np.int32)
        loc_inv_perm = np.empty(n_loc, dtype=np.int32)
        loc_inv_perm[loc_perm] = np.arange(n_loc, dtype=np.int32)
        rows = np.concatenate(zr)
        cols = np.concatenate(zc)
        vals = np.concatenate(zv)
        inv_data = np.concatenate(inv_chunks)
    else:
        loc_perm = np.zeros(0, dtype=np.int32)
        loc_inv_perm = np.zeros(0, dtype=np.int32)
        rows = np.zeros(0, dtype=np.int32)
        cols = np.zeros(0, dtype=np.int32)
        vals = np.zeros(0, dtype=np.complex128)
        inv_data = np.zeros(0, dtype=np.complex128)
    gpack = {
        "n_blks": len(blk_offs),
        "blk_off_g": cp.asarray(np.array(blk_offs, dtype=np.int32)),
        "blk_m_g": cp.asarray(np.array(blk_ms, dtype=np.int32)),
        "doff_g": cp.asarray(np.array(doffs, dtype=np.int64)),
        "invB_g": cp.asarray(inv_data),
        "perm_g": cp.asarray(loc_perm),
        "inv_perm_g": cp.asarray(loc_inv_perm),
        "orig_map_g": cp.asarray(orig_global_map.astype(np.int32)),
    }
    return (rows, cols, vals), gpack, diag_mags


def _build_disjoint_z_bdiag_from_fmm(
    Fz_list: List[Tuple[StaticZGroupFMM, FMMOperatorGPU, cp.ndarray]],
    i_rem_h: np.ndarray,
    nf: int,
    eff_sub: int,
    exclude_global_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Dict[str, Any]], List[np.ndarray]]:
    """
    Build mutually disjoint coalesced block-diagonal Z preconditioner for projected HX + HY + Z + O3D:
      - Coalesces sibling/parent P2P leaves up to `eff_sub` (eliminating quadtree leaf fragmentation!)
      - Pure X spatial blocks inverted from HX, pure Y spatial blocks from HY
      - Oblique horizontal filaments `i_rem_h` sorted spatially (HX Morton order) and summed (HX + HY)
        BEFORE block inversion so adjacent 45-deg turns stay tightly coupled in the preconditioner!
      - Optional `exclude_global_mask` skips RF filaments handled by exact RF blocks
    """
    is_oblique_mask = np.zeros(nf, dtype=bool)
    if len(i_rem_h) > 0:
        is_oblique_mask[i_rem_h] = True
    if exclude_global_mask is not None:
        ob_keep_g = i_rem_h[~exclude_global_mask[i_rem_h]] if len(i_rem_h) > 0 else np.empty(0, dtype=np.int32)
    else:
        ob_keep_g = i_rem_h

    # Spatially order oblique filaments by HX quadtree DFS/Morton permutation so 45-deg turns invert together!
    if len(ob_keep_g) > 1:
        for zg, fz, _ in Fz_list:
            if zg.name == "HX" and zg.n > 0:
                g_to_morton = np.full(nf, nf + 1, dtype=np.int32)
                g_to_morton[zg.orig_indices[fz.part.perm]] = np.arange(zg.n, dtype=np.int32)
                ob_keep_g = ob_keep_g[np.argsort(g_to_morton[ob_keep_g], kind="mergesort")]
                break

    oblique_pos = np.full(nf, -1, dtype=np.int32)
    n_oh = len(ob_keep_g)
    if n_oh > 0:
        oblique_pos[ob_keep_g] = np.arange(n_oh, dtype=np.int32)

    zr, zc, zv = [], [], []
    z_bdiag_packs: List[Dict[str, Any]] = []
    z_diag_mags: List[np.ndarray] = []
    oh_r, oh_c, oh_v = [], [], []

    for zg, fz, _ in Fz_list:
        part = fz.part
        g_map = zg.orig_indices
        blocks, perm_idx_list = fz.tree.assemble_coalesced_diag_blocks(fz._near_cpu_ref, target_size=eff_sub)
        if zg.name in ("HX", "HY"):
            own_blocks, own_g_list = [], []
            for blk, p_idx in zip(blocks, perm_idx_list):
                g_ids = g_map[part.perm[p_idx]]
                valid = (~exclude_global_mask[g_ids]) if exclude_global_mask is not None else np.ones(len(g_ids), dtype=bool)
                ax_loc = np.where(valid & (~is_oblique_mask[g_ids]))[0]
                ob_loc = np.where(valid & is_oblique_mask[g_ids])[0]
                if len(ax_loc) > 0:
                    sub_ax = blk[np.ix_(ax_loc, ax_loc)]
                    z_diag_mags.append(np.abs(np.diag(sub_ax)))
                    own_blocks.append(_invert_scaled_sym_block(sub_ax))
                    own_g_list.append(g_ids[ax_loc])
                if len(ob_loc) > 0:
                    g_ob = oblique_pos[g_ids[ob_loc]]
                    sub_o = blk[np.ix_(ob_loc, ob_loc)]
                    rr_o, cc_o = np.meshgrid(g_ob, g_ob, indexing="ij")
                    oh_r.append(rr_o.ravel()); oh_c.append(cc_o.ravel()); oh_v.append(sub_o.ravel())
            fz.release_cpu_buffers()
            if own_blocks:
                r_p, c_p, v_p, gpack = _pack_owned_blocks_gpu(own_blocks, own_g_list)
                zr.extend(r_p); zc.extend(c_p); zv.extend(v_p)
                z_bdiag_packs.append(gpack)
        else:
            own_blocks, own_g_list = [], []
            for blk, p_idx in zip(blocks, perm_idx_list):
                g_ids = g_map[part.perm[p_idx]]
                keep = np.where(~exclude_global_mask[g_ids])[0] if exclude_global_mask is not None else np.arange(len(g_ids))
                if len(keep) == 0:
                    continue
                sub_k = blk[np.ix_(keep, keep)] if len(keep) < len(g_ids) else blk
                z_diag_mags.append(np.abs(np.diag(sub_k)))
                own_blocks.append(_invert_scaled_sym_block(sub_k))
                own_g_list.append(g_ids[keep])
            fz.release_cpu_buffers()
            if own_blocks:
                r_p, c_p, v_p, gpack = _pack_owned_blocks_gpu(own_blocks, own_g_list)
                zr.extend(r_p); zc.extend(c_p); zv.extend(v_p)
                z_bdiag_packs.append(gpack)

    if n_oh > 0 and oh_v:
        Z_oh_sp = sp.csc_matrix(
            (np.concatenate(oh_v), (np.concatenate(oh_r), np.concatenate(oh_c))),
            shape=(n_oh, n_oh),
        )
        z_diag_mags.append(np.abs(Z_oh_sp.diagonal()))
        oh_blocks, oh_g_list = [], []
        for s0 in range(0, n_oh, eff_sub):
            s1 = min(n_oh, s0 + eff_sub)
            oh_blocks.append(_invert_scaled_sym_block(Z_oh_sp[s0:s1, s0:s1].toarray()))
            oh_g_list.append(ob_keep_g[s0:s1])
        r_p, c_p, v_p, gpack = _pack_owned_blocks_gpu(oh_blocks, oh_g_list)
        zr.extend(r_p); zc.extend(c_p); zv.extend(v_p)
        z_bdiag_packs.append(gpack)

    return zr, zc, zv, z_bdiag_packs, z_diag_mags


def _build_rf_exact_hx_hy_from_fmm(
    Fz_list: List[Tuple[StaticZGroupFMM, FMMOperatorGPU, cp.ndarray]],
    i_rem_h: np.ndarray,
    fil_net_id: np.ndarray,
    rf_group_list: List[List[int]],
    inc_sp: sp.csc_matrix,
    nf: int,
    max_sub: int = 64,
    max_rf_dofs: int = 9000,
) -> Tuple[List[Tuple], List[Dict[str, Any]], List[Tuple], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Build exact coupled RF horizontal blocks from projected HX+HY FMM + disjoint PDN leaf blocks."""
    hx_hy = [(zg, fz) for zg, fz, _ in Fz_list if zg.name in ("HX", "HY")]
    horiz_mask = np.zeros(nf, dtype=bool)
    for zg, _ in hx_hy:
        horiz_mask[zg.orig_indices] = True

    is_rf_global = np.zeros(nf, dtype=bool)
    rf_inv_gpu_blocks: List[Tuple] = []
    rf_Y_triplets: List[Tuple] = []
    z_diag_mags: List[np.ndarray] = []

    for grp in rf_group_list:
        g_rf_idx = np.where(horiz_mask & np.isin(fil_net_id, grp))[0].astype(np.int32)
        n_sub = len(g_rf_idx)
        if n_sub < 24 or n_sub > max_rf_dofs:
            continue
        is_rf_global[g_rf_idx] = True
        g_to_sub = {int(g): k for k, g in enumerate(g_rf_idx)}
        B_rf = np.zeros((n_sub, n_sub), dtype=np.complex128)
        for zg, fz in hx_hy:
            loc_idx = np.where(np.isin(zg.orig_indices, g_rf_idx))[0].astype(np.int32)
            if len(loc_idx) == 0:
                continue
            B_part = fz.extract_submatrix_cpu(loc_idx, batch_cols=32)
            sub_pos = np.array([g_to_sub[int(zg.orig_indices[l])] for l in loc_idx], dtype=np.int32)
            B_rf[np.ix_(sub_pos, sub_pos)] += B_part
        B_rf = 0.5 * (B_rf + B_rf.T)
        z_diag_mags.append(np.abs(np.diag(B_rf)))

        d = np.sqrt(np.maximum(np.abs(np.diag(B_rf)), 1e-30))
        inv_d = 1.0 / d
        B_s = B_rf * inv_d[:, None] * inv_d[None, :]
        use_fp32 = (n_sub > 5000)
        B_s_g = cp.asarray(B_s.astype(np.complex64 if use_fp32 else np.complex128))
        try:
            inv_s_g = cp.linalg.inv(B_s_g)
        except Exception:
            inv_s_g = cp.linalg.pinv(B_s_g)
        if use_fp32:
            inv_d_f = cp.asarray(inv_d.astype(np.float32))
            inv_s_g *= inv_d_f[:, None]; inv_s_g *= inv_d_f[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_f
            inv_rf_cpu = cp.asnumpy(inv_rf_gpu).astype(np.complex128)
        else:
            inv_d_g = cp.asarray(inv_d)
            inv_s_g *= inv_d_g[:, None]; inv_s_g *= inv_d_g[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_g
            inv_rf_cpu = cp.asnumpy(inv_rf_gpu)
        rf_inv_gpu_blocks.append((cp.asarray(g_rf_idx), inv_rf_gpu, use_fp32))

        A_rf = inc_sp[:, g_rf_idx].tocsc()
        act = np.unique(A_rf.indices)
        if len(act) > 0:
            As = A_rf[act, :].toarray()
            with _SingleThreadBLAS():
                Ys = As @ inv_rf_cpu @ As.T
            rr, cc = np.meshgrid(act, act, indexing="ij")
            rf_Y_triplets.append((rr.ravel(), cc.ravel(), Ys.ravel()))

    zr, zc, zv, z_bdiag_packs, pdn_dm = _build_disjoint_z_bdiag_from_fmm(
        Fz_list, i_rem_h, nf, max_sub, exclude_global_mask=is_rf_global
    )
    z_diag_mags.extend(pdn_dm)
    return rf_inv_gpu_blocks, z_bdiag_packs, rf_Y_triplets, zr, zc, zv, z_diag_mags


# ============================================================================
# 1) Pure GPU 2.5D ML-bbFMM v2.0 Solver for Arbitrary PEEC Meshes
# ============================================================================

def _project_passive_reciprocal_y2(Y_in: np.ndarray) -> np.ndarray:
    """Enforce exact symmetry and Re(Y) >= 0 (strict passivity) on a 2x2 admittance matrix."""
    Yf = 0.5 * (Y_in + Y_in.T)
    G_re = np.real(Yf)
    w_eig, v_eig = np.linalg.eigh(G_re)
    if float(np.min(w_eig)) < 0.0:
        G_re = (v_eig * np.maximum(w_eig, 0.0)) @ v_eig.T
        G_re = 0.5 * (G_re + G_re.T)
        Yf = G_re + 1j * np.imag(Yf)
    return Yf


def _build_mom_afs_models(
    stamps_cheb: List[Dict],
    cheb_freqs_hz: np.ndarray,
    eval_freqs_hz: np.ndarray,
) -> Tuple[List[Dict], float]:
    """
    Build strictly-passive, exact-reciprocal Vector-AAA rational lookup tables for all
    RF/Bypass MOM MBF stamps from a single Chebyshev-Lobatto unit-cell GPU sweep.
    Deduplicates identical Y_schur arrays (e.g. 201 bypass instances sharing 1 archetype!).
    """
    if not stamps_cheb:
        return [], 0.0
    I2 = np.eye(2, dtype=np.complex128)
    eval_freqs_hz = np.asarray(eval_freqs_hz, dtype=np.float64)
    f_scale = max(float(np.max(eval_freqs_hz)), float(np.max(cheb_freqs_hz)), 1.0)
    ac_mask = eval_freqs_hz > 0.0
    f_eval_ac = eval_freqs_hz[ac_mask]

    # Deduplicate by id(Y_schur) so 201 bypass MOM instances only fit ONCE!
    fit_cache: Dict[int, Tuple[Dict[float, np.ndarray], float]] = {}
    max_aaa_err = 0.0
    out_stamps: List[Dict] = []

    for st in stamps_cheb:
        Y_src = st["Y_schur"]
        yid = id(Y_src)
        if yid not in fit_cache:
            nc = len(cheb_freqs_hz)
            S_cheb = np.empty((nc, 2, 2), dtype=np.complex128)
            for k in range(nc):
                Yk = _project_passive_reciprocal_y2(Y_src[k])
                Sk = np.linalg.solve(I2 + 50.0 * Yk, I2 - 50.0 * Yk)
                S_cheb[k] = 0.5 * (Sk + Sk.T)

            V_s, iu, ju, w_pack = _pack_sym_s(S_cheb)
            models = _fit_conjsym_vector_aaa(cheb_freqs_hz, V_s, f_scale)
            best, second = _select_dual_models(models, f_eval_ac, 2, w_pack, f_scale)
            V_best = best[6]
            V_sec = second[6]
            est_err = float(np.max(np.linalg.norm(V_best - V_sec, axis=1)) / 2.0)
            S_ev = _unpack_sym_s(V_best, 2, iu, ju, w_pack)
            S_ev, _, _, _ = enforce_strict_passivity_reciprocity(
                S_ev, max_sv=1.0 - 1e-9, enforce_reciprocity=True, enforce_passivity=True
            )
            freq_map: Dict[float, np.ndarray] = {}
            for kf, fv in enumerate(f_eval_ac):
                Sk = S_ev[kf]
                Yk = (1.0 / 50.0) * np.linalg.solve(I2 + Sk, I2 - Sk)
                freq_map[float(fv)] = _project_passive_reciprocal_y2(Yk)
            # Also store exact Chebyshev points directly
            for kc, fc in enumerate(cheb_freqs_hz):
                freq_map[float(fc)] = _project_passive_reciprocal_y2(Y_src[kc])
            fit_cache[yid] = (freq_map, est_err)
            max_aaa_err = max(max_aaa_err, est_err)

        fmap, _ = fit_cache[yid]
        out_stamps.append({
            "nodes_a": st["nodes_a"],
            "nodes_b": st["nodes_b"],
            "Y_by_freq": fmap,
            "info": st["info"],
        })
    return out_stamps, max_aaa_err


def _assemble_mom_stamp_sp(
    all_mom_stamps: List[Dict],
    nn_eff: int,
    k_ac: int,
    freq_hz: float,
) -> sp.csc_matrix:
    """Assemble passive symmetric sparse nodal admittance stamp E @ Y_schur(f) @ E^T."""
    sr_m, sc_m, sv_m = [], [], []
    for st in all_mom_stamps:
        na_list = st["nodes_a"]
        nb_list = st["nodes_b"]
        if "Y_by_freq" in st:
            fmap = st["Y_by_freq"]
            if float(freq_hz) in fmap:
                Yf = fmap[float(freq_hz)]
            else:
                k_near = min(fmap.keys(), key=lambda x: abs(x - float(freq_hz)))
                Yf = fmap[k_near]
        else:
            Yf = st["Y_schur"][k_ac]
        wa = 1.0 / len(na_list)
        wb = 1.0 / len(nb_list)
        y00, y01, y10, y11 = complex(Yf[0, 0]), complex(Yf[0, 1]), complex(Yf[1, 0]), complex(Yf[1, 1])
        for r_a in na_list:
            for c_a in na_list:
                sr_m.append(r_a); sc_m.append(c_a); sv_m.append(y00 * wa * wa)
            for c_b in nb_list:
                sr_m.append(r_a); sc_m.append(c_b); sv_m.append(y01 * wa * wb)
        for r_b in nb_list:
            for c_a in na_list:
                sr_m.append(r_b); sc_m.append(c_a); sv_m.append(y10 * wb * wa)
            for c_b in nb_list:
                sr_m.append(r_b); sc_m.append(c_b); sv_m.append(y11 * wb * wb)
    return sp.csc_matrix(
        (np.asarray(sv_m, dtype=np.complex128), (np.asarray(sr_m, dtype=np.int32), np.asarray(sc_m, dtype=np.int32))),
        shape=(nn_eff, nn_eff),
    )


def solve_mesh_fmm_gpu(
    mesh: dict,
    pp,
    freqs_hz: np.ndarray,
    port_defs: Optional[List[str]] = None,
    n_threads: int = 4,
    p_ord: int = 4,
    auto_p_ord: bool = True,
    z_leaf_size: int = 64,
    p_leaf_size: int = 96,
    max_level: int = 10,
    galerkin_quad: bool = True,
    bochner_rad: bool = True,
    use_half_skin: Optional[bool] = None,
    m2l_svd_tol: float = 1e-5,
    use_near_smooth: bool = True,
    force_near_smooth: bool = False,
    smooth_steps: int = 4,
    use_block_gmres: bool = True,
    gmres_tol: float = 2e-6,
    gmres_restart: int = 60,
    max_krylov_mb: float = 850.0,
    max_restarts: int = 4,
    skin_xi_thresh: float = 1.0,
    afs: bool = False,
    afs_kw: Optional[Dict[str, Any]] = None,
    record_convergence: bool = False,
    z0: float = 50.0,
    verbose: bool = False,
    raise_on_nonconvergence: bool = False,
) -> Dict:
    """
    Zero-dense GPU 2.5D ML-bbFMM v2.0 + Block-LDU / Near-Field Smoothed Nodal-Schur
    Flexible Block-GMRES for ANY arbitrary PEEC mesh (`build_gds_mesh` output).
    Supports arbitrary port counts (1..30+ ports), M2L SVD compression, smooth 3-segment
    `rho_grid`, and decoupled strictly-passive Adaptive Frequency Sweep (`afs=True`).
    """
    if not HAS_CUPY:
        raise RuntimeError(FMM_GPU_REQUIRED_MSG)
    t_tot0 = time.perf_counter()
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    n_f = len(freqs_hz)
    mempool = cp.get_default_memory_pool()
    peak_vram = 0

    def _poll():
        nonlocal peak_vram
        peak_vram = max(peak_vram, int(mempool.used_bytes()), int(mempool.total_bytes()))

    # P1-6: Per-filament half-skin enabled by default across all PDKs (no thick-metal cutoff bug)
    if use_half_skin is None:
        use_half_skin = True

    fils = mesh["filaments"]
    panels = mesh["panels"]
    nn = int(mesh["n_nodes"])
    nf = len(fils)
    np_g = len(panels)
    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)

    nn_eff, node_map, E_ports, port_names = build_port_merge_and_excitation(nn, mesh["port_nodes"], port_defs, port_weights=mesh.get("port_weights"))
    n_ports = E_ports.shape[1]
    E_ports_sp = sp.csc_matrix(E_ports)
    z0 = float(z0)
    Y_port_term_sp = (1.0 / z0) * (E_ports_sp @ E_ports_sp.T)
    I_p = np.eye(n_ports, dtype=np.complex128)

    p0_arr = np.ascontiguousarray([f.p0 for f in fils], dtype=np.float64)
    p1_arr = np.ascontiguousarray([f.p1 for f in fils], dtype=np.float64)
    u_arr = np.ascontiguousarray([f.u_vec for f in fils], dtype=np.float64)
    v_arr = np.ascontiguousarray([f.v_vec for f in fils], dtype=np.float64)
    l_arr = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
    w_arr = np.ascontiguousarray([f.width for f in fils], dtype=np.float64)
    t_arr = np.ascontiguousarray([f.thickness for f in fils], dtype=np.float64)
    R_vec = np.ascontiguousarray([f.resistance for f in fils], dtype=np.float64)
    sigma_arr = np.ascontiguousarray([f.sigma for f in fils], dtype=np.float64)
    is_via_arr = np.array([f.is_via for f in fils], dtype=bool)
    is_tb_arr = np.array([f.is_tb_surf for f in fils], dtype=bool)
    is_side_arr = np.array([f.is_side_surf for f in fils], dtype=bool)
    horiz_mask = ~is_via_arr
    fil_mid = 0.5 * (p0_arr + p1_arr)
    z_fil = np.round(fil_mid[:, 2], 12)
    fil_z_unique = sorted(set(z_fil[horiz_mask]))
    fz_map = {z: i for i, z in enumerate(fil_z_unique)}
    fil_zid = np.array([fz_map[z] if horiz_mask[k] else -1 for k, z in enumerate(z_fil)], dtype=np.int32)

    p_centers, p_uvec, p_vvec, p_lu, p_lv = prepare_panel_arrays(panels)
    p_z = np.round(np.array([p.z_level for p in panels], dtype=np.float64), 12)
    pan_z_unique = sorted(set(p_z))
    pz_map = {z: i for i, z in enumerate(pan_z_unique)}
    pan_zid = np.array([pz_map[z] for z in p_z], dtype=np.int32)

    a_rows = np.empty(2 * nf, dtype=np.int32)
    a_cols = np.empty(2 * nf, dtype=np.int32)
    a_vals = np.empty(2 * nf, dtype=np.float64)
    for k, fl in enumerate(fils):
        a_rows[2 * k] = int(node_map[fl.n0]); a_cols[2 * k] = k; a_vals[2 * k] = 1.0
        a_rows[2 * k + 1] = int(node_map[fl.n1]); a_cols[2 * k + 1] = k; a_vals[2 * k + 1] = -1.0
    A_sp = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(nn_eff, nf))
    S_sp = sp.csc_matrix(
        (np.ones(np_g, dtype=np.float64), (np.array([int(node_map[p.node_idx]) for p in panels], dtype=np.int32), np.arange(np_g, dtype=np.int32))),
        shape=(nn_eff, np_g),
    )
    A_gpu = cpsp.csr_matrix(A_sp.astype(np.complex128))
    AT_gpu = cpsp.csr_matrix(A_sp.T.tocsr().astype(np.complex128))
    S_gpu = cpsp.csr_matrix(S_sp.astype(np.complex128))
    ST_gpu = cpsp.csr_matrix(S_sp.T.tocsr().astype(np.complex128))
    Y_port_term_gpu = cpsp.csr_matrix(Y_port_term_sp.astype(np.complex128))

    # P1-17: Electrical box size k*h check -> auto-upgrade Chebyshev order p_ord if oscillatory
    all_xy = np.vstack([fil_mid[:, :2], p_centers[:, :2]])
    span_est = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 1.0e-6)
    L0_est = span_est * 1.02
    f_max_req = float(np.max(freqs_hz)) if n_f > 0 else 0.0
    eps_max = max((float(getattr(lay, "eps_r", 1.0)) for lay in getattr(pp, "dielectric_layers", [])), default=11.7)
    eff_p_ord, _kh_est = select_fmm_p_ord_for_kh(p_ord, L0_est, f_max_req, eps_max=eps_max, auto_p_ord=auto_p_ord)

    # Build static FMM quadtrees + static P2P caches ONCE per mesh (reused across all AFS solves!)
    # Track B #1: Use 1-channel axis-projected HX + HY decomposition whenever oblique horizontal
    # filaments exist (preserving exact 45-deg symmetry while halving P2P VRAM & restoring pure-X/Y leaves!)
    t_tree0 = time.perf_counter()
    ix = np.where((~is_via_arr) & (np.abs(u_arr[:, 0]) > 0.9999))[0].astype(np.int32)
    iy = np.where((~is_via_arr) & (np.abs(u_arr[:, 1]) > 0.9999))[0].astype(np.int32)
    iz = np.where(is_via_arr | (np.abs(u_arr[:, 2]) > 0.9999))[0].astype(np.int32)
    used = np.zeros(nf, dtype=bool); used[ix] = True; used[iy] = True; used[iz] = True
    i_rem = np.where(~used)[0].astype(np.int32)
    i_rem_h = i_rem[np.abs(u_arr[i_rem, 2]) < 1e-4] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
    i_rem_3d = i_rem[np.abs(u_arr[i_rem, 2]) >= 1e-4] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
    has_oblique_h = len(i_rem_h) > 0

    build_slot = not (m2l_svd_tol is not None and float(m2l_svd_tol) > 0.0)
    fil_bundle_id = np.array([min(f.n0, f.n1) * (nn + 1) + max(f.n0, f.n1) for f in fils], dtype=np.int64)
    if has_oblique_h:
        i_hx = np.sort(np.concatenate([ix, i_rem_h])).astype(np.int32)
        i_hy = np.sort(np.concatenate([iy, i_rem_h])).astype(np.int32)
        group_specs = (("HX", i_hx, 0), ("HY", i_hy, 1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))
    else:
        group_specs = (("X", ix, -1), ("Y", iy, -1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))

    z_groups: List[StaticZGroupFMM] = []
    for name, idx_grp, pax in group_specs:
        if len(idx_grp) > 0:
            z_groups.append(StaticZGroupFMM(
                name, idx_grp, p0_arr, p1_arr, u_arr, v_arr, l_arr, w_arr, t_arr,
                fil_zid, fil_z_unique, atomic_id=fil_bundle_id[idx_grp],
                p_ord=eff_p_ord, leaf_size=z_leaf_size, max_level=max_level,
                galerkin_quad=galerkin_quad, n_threads=n_threads, build_slot_m2l=build_slot,
                proj_axis=pax,
            ))

    pan_atomic_id = np.array([p.node_idx for p in panels], dtype=np.int64)
    p_fmm = StaticPaugFMM(
        p_centers, p_uvec, p_vvec, p_lu, p_lv, pan_zid, pan_z_unique,
        atomic_id=pan_atomic_id, p_ord=eff_p_ord, leaf_size=p_leaf_size,
        max_level=max_level, galerkin_quad=False, n_threads=n_threads, build_slot_m2l=build_slot,
    )
    time_tree_s = time.perf_counter() - t_tree0

    kh_max = max(
        [compute_fmm_kh_max(zg.tree, f_max_req, eps_max=eps_max) for zg in z_groups]
        + [compute_fmm_kh_max(p_fmm.tree, f_max_req, eps_max=eps_max)]
    )
    max_cheb_u = max([zg.max_cheb_u for zg in z_groups] + [p_fmm.max_cheb_u])
    if kh_max > 4.0:
        warnings.warn(
            f"solve_mesh_fmm_gpu: high electrical box size k*h_max={kh_max:.2f} > 4.0 "
            f"(p_ord={eff_p_ord}, f_max={f_max_req/1e9:.1f} GHz); Chebyshev M2L accuracy may degrade.",
            RuntimeWarning,
            stacklevel=2,
        )

    rho_max_fmm = compute_required_rho_max(
        p_centers=p_centers, p_lu=p_lu, p_lv=p_lv,
        fil_p0=p0_arr, fil_p1=p1_arr,
        min_rho_max=max(p_fmm.tree.L0 * 1.45, 10.0e-6),
        safety_factor=1.15,
    )
    rho_grid = _build_smooth_rho_grid(rho_max_fmm)

    # Mutable metrics accumulated across all solved frequency batches
    gmres_iters: List[int] = []
    gmres_res: List[float] = []
    raw_rec_rel_list: List[float] = []
    raw_rec_abs_list: List[float] = []
    raw_sv_list: List[float] = []
    gmres_histories: Dict[float, List[float]] = {}
    fmm_vram_peak = 0
    p2p_vram_peak = 0
    far_vram_peak = 0
    m2l_svd_last_stats: Dict[str, Any] = {}
    op_err_est_max = 0.0
    _probe_f_max_done = -1.0
    n_x_clamped_tot = 0
    time_green_s = 0.0
    time_asm_s = 0.0
    time_pre_s = 0.0
    time_gmres_s = 0.0
    t_rf_mom = 0.0
    t_bypass_mom = 0.0
    rf_mom_stamps_meta: List[Dict] = []
    bypass_mom_stamps_meta: List[Dict] = []
    precomputed_mom_stamps: Optional[List[Dict]] = None
    mom_afs_max_err = 0.0
    # Frequency-keyed warm-start cache (picks nearest previously solved frequency for AFS!)
    warm_cache: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    has_mom_subs = bool(mesh.get("rf_mom_substructures") or mesh.get("bypass_mom_substructures"))
    if has_mom_subs and afs and n_f > 6:
        ac_all = freqs_hz[freqs_hz > 0.0]
        if len(ac_all) > 0:
            f_lo_m, f_hi_m = float(np.min(ac_all)), float(np.max(ac_all))
            # 15-point Chebyshev-Lobatto grid (plus low-freq anchors) for <1e-6 rational MOM Y_schur(f)
            cheb_u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 11)))
            cheb_f = f_lo_m + cheb_u * (f_hi_m - f_lo_m)
            # Ensure exact endpoints & 1 GHz / 55 GHz anchors if inside band
            extra = [f_lo_m, f_hi_m]
            for f_anc in (1.0e9, 55.0e9):
                if f_lo_m < f_anc < f_hi_m:
                    extra.append(f_anc)
            cheb_freqs = np.unique(np.concatenate([cheb_f, np.array(extra, dtype=np.float64)]))
            rf_c, dt_rf = _resolve_and_solve_rf_mom_substructures(
                mesh, pp, cheb_freqs, node_map, n_threads=n_threads, verbose=verbose
            )
            byp_c, dt_byp = _resolve_and_solve_bypass_mom_substructures(
                mesh, pp, cheb_freqs, node_map, n_threads=n_threads, verbose=verbose
            )
            t_rf_mom += dt_rf
            t_bypass_mom += dt_byp
            rf_mom_stamps_meta = [st["info"] for st in rf_c]
            bypass_mom_stamps_meta = [st["info"] for st in byp_c]
            precomputed_mom_stamps, mom_afs_max_err = _build_mom_afs_models(
                rf_c + byp_c, cheb_freqs, freqs_hz
            )
            if verbose:
                print(
                    f"  [FMM-v2 MOM-AFS Cache] Pre-solved {len(rf_c)} RF + {len(byp_c)} Bypass MOMs on "
                    f"{len(cheb_freqs)} Cheb pts (RF={dt_rf:.2f}s, BYP={dt_byp:.2f}s) | "
                    f"AAA dual-model max err={mom_afs_max_err:.2e}",
                    flush=True,
                )
            _poll()

    def _solve_freq_batch(f_batch: np.ndarray) -> np.ndarray:
        nonlocal fmm_vram_peak, p2p_vram_peak, far_vram_peak, m2l_svd_last_stats
        nonlocal time_green_s, time_asm_s, time_pre_s, time_gmres_s
        nonlocal t_rf_mom, t_bypass_mom, rf_mom_stamps_meta, bypass_mom_stamps_meta
        nonlocal op_err_est_max, _probe_f_max_done, n_x_clamped_tot
        f_batch = np.asarray(f_batch, dtype=np.float64)
        nb = len(f_batch)
        S_batch = np.zeros((nb, n_ports, n_ports), dtype=np.complex128)

        t_gr0 = time.perf_counter()
        ac_indices = [fi for fi in range(nb) if f_batch[fi] > 0.0]
        if ac_indices:
            gtabs = batch_eval_green_tables(
                green, f_batch[ac_indices], fil_z_unique, pan_z_unique, rho_grid, n_threads=n_threads
            )
            ga_re_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dga_re"])
            ga_im_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dga_im"])
            gp_re_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_re"])
            gp_im_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_im"])
            ac_pos = {fi: k for k, fi in enumerate(ac_indices)}
            if precomputed_mom_stamps is not None:
                batch_mom_stamps = precomputed_mom_stamps
            elif has_mom_subs:
                rf_b, dt_rf = _resolve_and_solve_rf_mom_substructures(
                    mesh, pp, f_batch[ac_indices], node_map, n_threads=n_threads, verbose=verbose
                )
                byp_b, dt_byp = _resolve_and_solve_bypass_mom_substructures(
                    mesh, pp, f_batch[ac_indices], node_map, n_threads=n_threads, verbose=verbose
                )
                t_rf_mom += dt_rf
                t_bypass_mom += dt_byp
                rf_mom_stamps_meta = [st["info"] for st in rf_b]
                bypass_mom_stamps_meta = [st["info"] for st in byp_b]
                batch_mom_stamps = rf_b + byp_b
                _poll()
                mempool.free_all_blocks()
            else:
                batch_mom_stamps = []
        else:
            gtabs = ga_re_cs = ga_im_cs = gp_re_cs = gp_im_cs = None
            ac_pos = {}
            batch_mom_stamps = []
        time_green_s += time.perf_counter() - t_gr0

        for fi in range(nb):
            freq = float(f_batch[fi])
            if freq == 0.0:
                Y_dc = A_sp @ sp.diags(1.0 / R_vec) @ A_sp.T + Y_port_term_sp + 1e-12 * sp.eye(nn_eff, format="csc")
                V_dc = _fast_splu(Y_dc.tocsc()).solve((2.0 / z0) * E_ports)
                Sp = E_ports.T @ V_dc - I_p
                if not bool(np.all(np.isfinite(Sp))):
                    raise FloatingPointError("FMM DC solve produced non-finite S-matrix.")
                S_batch[fi] = 0.5 * (Sp + Sp.T)
                gmres_iters.append(0); gmres_res.append(0.0)
                continue

            k_ac = ac_pos[fi]
            f_eff = max(freq, 1e3)
            w = 2.0 * np.pi * f_eff
            k0 = w * math.sqrt(MU0 * EPS0)
            rad_coeff = w * MU0 * k0 / (4.0 * np.pi)

            R_eff, X_eff = compute_skin_impedance_delta(
                freq, R_vec, sigma_arr, w_arr, t_arr,
                is_via_arr, is_tb_arr, is_side_arr,
                use_half_skin=bool(use_half_skin), apply_dowell=False, skin_xi_thresh=skin_xi_thresh,
            )

            t0 = time.perf_counter()
            Fz_list: List[Tuple[StaticZGroupFMM, FMMOperatorGPU, cp.ndarray]] = []
            z_vram = z_p2p = z_far = 0
            clamped_f_ids: List[np.ndarray] = []
            do_probe = (_probe_f_max_done < 0.0) or (freq > _probe_f_max_done * 1.25)
            for zg in z_groups:
                fz = zg.build_freq_gpu(
                    w, k0, rad_coeff, R_eff, len(fil_z_unique), rho_grid,
                    gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    ga_re_cs=ga_re_cs[k_ac], ga_im_cs=ga_im_cs[k_ac],
                    bochner_rad=bochner_rad, m2l_svd_tol=m2l_svd_tol, n_threads=n_threads,
                    x_eff_all=X_eff,
                )
                if len(getattr(fz, "clamped_orig_indices", ())) > 0:
                    clamped_f_ids.append(fz.clamped_orig_indices)
                if do_probe:
                    pe_z = zg.probe_far_error(
                        fz, w, k0, len(fil_z_unique), rho_grid,
                        gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    )
                    op_err_est_max = max(op_err_est_max, pe_z)
                Fz_list.append((zg, fz, cp.asarray(zg.orig_indices)))
                z_vram += fz.vram_bytes
                z_p2p += fz.p2p_vram_bytes
                z_far += fz.fmm_vram_bytes
            if clamped_f_ids:
                n_x_clamped_tot += int(len(np.unique(np.concatenate(clamped_f_ids))))

            c_inf_re_f = gtabs["c_inf_re"][k_ac] if "c_inf_re" in gtabs else gtabs["c_inf_mat"]
            c_inf_im_f = gtabs["c_inf_im"][k_ac] if "c_inf_im" in gtabs else None
            Fp = p_fmm.build_freq_gpu(
                np.zeros(np_g, dtype=np.complex128), len(pan_z_unique), rho_grid,
                gtabs["dgp_re"][k_ac], gtabs["dgp_im"][k_ac], c_inf_re_f,
                gp_re_cs=gp_re_cs[k_ac], gp_im_cs=gp_im_cs[k_ac],
                use_cubic_spline=True, m2l_svd_tol=m2l_svd_tol, n_threads=n_threads,
                c_inf_im_mat=c_inf_im_f,
            )
            if do_probe:
                pe_p = p_fmm.probe_far_error(
                    Fp, rho_grid, gtabs["dgp_re"][k_ac], gtabs["dgp_im"][k_ac],
                    c_inf_re_f, c_inf_im_mat=c_inf_im_f,
                )
                op_err_est_max = max(op_err_est_max, pe_p)
                _probe_f_max_done = max(_probe_f_max_done, freq)
            cp.cuda.Stream.null.synchronize()
            t_asm_f = time.perf_counter() - t0
            time_asm_s += t_asm_f

            fmm_vram_peak = max(fmm_vram_peak, z_vram + Fp.vram_bytes)
            p2p_vram_peak = max(p2p_vram_peak, z_p2p + Fp.p2p_vram_bytes)
            far_vram_peak = max(far_vram_peak, z_far + Fp.fmm_vram_bytes)
            m2l_svd_last_stats = Fp.m2l_svd_stats
            _poll()

            t0 = time.perf_counter()
            eff_sub_z = max(112, z_leaf_size + 48)
            eff_sub_p = max(144, p_leaf_size + 48)
            if not has_oblique_h:
                z_bdiag_packs, z_diag_mags = [], []
                zr, zc, zv = [], [], []
                for zg, fz, _ in Fz_list:
                    (rr, cc, vv), gpack, dm_z = _build_coalesced_bdiag_inv_from_fmm(fz, zg.orig_indices, max_sub=eff_sub_z)
                    fz.release_cpu_buffers()
                    zr.append(rr); zc.append(cc); zv.append(vv)
                    z_bdiag_packs.append(gpack)
                    z_diag_mags.extend(dm_z)
            else:
                zr, zc, zv, z_bdiag_packs, z_diag_mags = _build_disjoint_z_bdiag_from_fmm(
                    Fz_list, i_rem_h, nf, eff_sub_z
                )
            Z_inv_sp = sp.csc_matrix((np.concatenate(zv), (np.concatenate(zr), np.concatenate(zc))), shape=(nf, nf))
            Y_Z_sp = (A_sp @ Z_inv_sp @ A_sp.T).tocsc()

            (pr, pc, pv), p_bdiag_pack, p_diag_mags = _build_coalesced_bdiag_inv_from_fmm(
                Fp, np.arange(np_g, dtype=np.int32), max_sub=eff_sub_p
            )
            Fp.release_cpu_buffers()
            P_inv_sp = sp.csc_matrix((pv, (pr, pc)), shape=(np_g, np_g))
            Y_P_sp = (S_sp @ P_inv_sp @ S_sp.T).tocsc()

            if batch_mom_stamps:
                Y_mom_sp = _assemble_mom_stamp_sp(batch_mom_stamps, nn_eff, k_ac, freq)
                Y_stamp_f_sp = (Y_port_term_sp + Y_mom_sp).tocsc()
                Y_stamp_gpu = cpsp.csr_matrix(Y_stamp_f_sp)
            else:
                Y_stamp_f_sp = Y_port_term_sp
                Y_stamp_gpu = Y_port_term_gpu
            Y_tilde_sp = (Y_Z_sp + (1j * w) * Y_P_sp + Y_stamp_f_sp + 1e-12 * sp.eye(nn_eff, format="csc")).tocsc()
            lu_Y = _build_nodal_lu(Y_tilde_sp, gpu_dense_max_n=4500)
            t_pre_f = time.perf_counter() - t0
            time_pre_s += t_pre_f

            s_Z = float(np.median(np.concatenate(z_diag_mags))) if z_diag_mags else 1.0
            s_P = float(np.median(np.concatenate(p_diag_mags))) if p_diag_mags else 1e14
            a_I = math.sqrt(z0 / max(s_Z, 1e-12))
            a_Q = math.sqrt((w * z0) / max(s_P, 1.0))
            c_I = a_I / z0; inv_cI = 1.0 / c_I
            c_Q = a_Q / (w * z0); inv_cQ = 1.0 / c_Q
            off_Q = nf; off_V = nf + np_g; N_tot = nf + np_g + nn_eff

            # Activate near-field P2P inner smoother only when a meaningful multi-scale fraction
            # (>= 3% of DOFs) stays in non-leaf parent boxes (or when explicitly forced)
            p_nl_thresh = max(64, int(0.03 * np_g))
            z_nl_thresh = max(64, int(0.03 * nf))
            z_nl_tot = sum(fz.tree.n_nonleaf_direct for _, fz, _ in Fz_list)
            do_smooth_p = bool(use_near_smooth and smooth_steps > 0 and (force_near_smooth or Fp.tree.n_nonleaf_direct >= p_nl_thresh))
            do_smooth_z = bool(use_near_smooth and smooth_steps > 0 and (force_near_smooth or z_nl_tot >= z_nl_thresh))
            eff_flexible = do_smooth_p or do_smooth_z

            def _apply_Z_pre(R_I: cp.ndarray) -> cp.ndarray:
                k_c = R_I.shape[1]
                out = cp.empty((nf, k_c), dtype=cp.complex128)
                for gpack in z_bdiag_packs:
                    idx_g = gpack["orig_map_g"]
                    out[idx_g] = _apply_bdiag_gpu(gpack, cp.ascontiguousarray(R_I[idx_g]))
                return out

            def _apply_Z_near(I_g: cp.ndarray) -> cp.ndarray:
                k_c = I_g.shape[1]
                out = cp.zeros((nf, k_c), dtype=cp.complex128)
                for _, fz, idx_g in Fz_list:
                    out[idx_g] += fz.near_matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                return out

            def _apply_P_pre(R_Q: cp.ndarray) -> cp.ndarray:
                return _apply_bdiag_gpu(p_bdiag_pack, R_Q)

            def _apply_P_smooth(R_Q: cp.ndarray) -> cp.ndarray:
                sol, _, _ = _batched_right_gmres_fp64(
                    Fp.near_matvec_orig, _apply_P_pre, R_Q,
                    tol=2e-2, restart=int(smooth_steps), max_restarts=1, flexible=False,
                )
                return sol

            def _apply_Z_smooth(R_I: cp.ndarray) -> cp.ndarray:
                sol, _, _ = _batched_right_gmres_fp64(
                    _apply_Z_near, _apply_Z_pre, R_I,
                    tol=5e-2, restart=max(2, int(smooth_steps) - 1), max_restarts=1, flexible=False,
                )
                return sol

            _tight_vram_fmm = bool(N_tot > 100000 and n_ports >= 8)

            def _mv(X_s: cp.ndarray) -> cp.ndarray:
                k_c = X_s.shape[1]
                I_g = X_s[:off_Q] * c_I; Q_g = X_s[off_Q:off_V] * c_Q; V_g = X_s[off_V:]
                Y_out = cp.empty_like(X_s)
                ZI = cp.zeros((nf, k_c), dtype=cp.complex128)
                for _, fz, idx_g in Fz_list:
                    ZI[idx_g] += fz.matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                    if _tight_vram_fmm:
                        _poll()
                        fz.release_work_buffers()
                        mempool.free_all_blocks()
                Y_out[:off_Q] = (ZI - AT_gpu @ V_g) * a_I
                del ZI
                Y_out[off_Q:off_V] = (Fp.matvec_orig(Q_g) - ST_gpu @ V_g) * a_Q
                if _tight_vram_fmm:
                    _poll()
                    Fp.release_work_buffers()
                    mempool.free_all_blocks()
                Y_out[off_V:] = z0 * (A_gpu @ I_g + (1j * w) * (S_gpu @ Q_g) + Y_stamp_gpu @ V_g)
                return Y_out

            def _pre(R_s: cp.ndarray) -> cp.ndarray:
                R_I = R_s[:off_Q] * (1.0 / a_I)
                R_Q = R_s[off_Q:off_V] * (1.0 / a_Q)
                R_V = R_s[off_V:] * (1.0 / z0)
                I0 = _apply_Z_pre(R_I)
                Q0 = _apply_P_pre(R_Q)
                rhs_V_g = R_V - A_gpu @ I0 - (1j * w) * (S_gpu @ Q0)
                V_g = lu_Y.solve_gpu(rhs_V_g)
                if do_smooth_z:
                    I_sol = _apply_Z_smooth(R_I + AT_gpu @ V_g)
                else:
                    I_sol = I0 + _apply_Z_pre(AT_gpu @ V_g)
                if do_smooth_p:
                    Q_sol = _apply_P_smooth(R_Q + ST_gpu @ V_g)
                else:
                    Q_sol = Q0 + _apply_P_pre(ST_gpu @ V_g)
                X_out = cp.empty_like(R_s)
                X_out[:off_Q] = I_sol * inv_cI
                X_out[off_Q:off_V] = Q_sol * inv_cQ
                X_out[off_V:] = V_g
                return X_out

            B_g = cp.zeros((N_tot, n_ports), dtype=cp.complex128)
            B_g[off_V:] = cp.asarray(2.0 * E_ports)
            X0_g = None
            if warm_cache:
                wf, wI, wQ, wV = min(warm_cache, key=lambda rec: abs(rec[0] - freq))
                ratio_f = max(wf, freq) / max(min(wf, freq), 1.0)
                if ratio_f <= 2.5 and abs(wf - freq) <= 20e9:
                    X0_g = cp.empty((N_tot, n_ports), dtype=cp.complex128)
                    X0_g[:off_Q] = cp.asarray(wI) * inv_cI
                    X0_g[off_Q:off_V] = cp.asarray(wQ) * inv_cQ
                    X0_g[off_V:] = cp.asarray(wV)

            eff_krylov_mb = float(max_krylov_mb)
            mempool.free_all_blocks()
            if N_tot > 100000 and n_ports >= 8:
                try:
                    free_mb = (cp.cuda.Device().mem_info[0] + mempool.free_bytes()) / 1e6
                except Exception:
                    free_mb = 8000.0
                # Keep Block-GMRES cycle deep enough (~39 steps) for fast 55 GHz convergence while capping peak VRAM <= 8.5 GiB
                eff_krylov_mb = min(eff_krylov_mb, max(3200.0, min(4350.0, free_mb * 0.28)))

            t0 = time.perf_counter()
            if record_convergence:
                X_sol, nit, frel, hist = _right_gmres_trace_fp64(
                    _mv, _pre, B_g, tol=gmres_tol, restart=gmres_restart, max_restarts=6,
                    X0_g=X0_g, flexible=eff_flexible,
                )
                gmres_histories[round(freq / 1e9, 4)] = hist
            elif use_block_gmres and n_ports >= 2:
                _conv_thr_fmm = max(float(gmres_tol), 1e-12)
                X_sol, nit, frel = _batched_block_gmres_fp64(
                    _mv, _pre, B_g, tol=gmres_tol,
                    max_block_steps=max(85, gmres_restart), max_restarts=max(5, int(max_restarts)),
                    max_krylov_mb=eff_krylov_mb, X0_g=X0_g, flexible=eff_flexible, check_every=5,
                )
                if (not math.isfinite(float(frel))) or float(frel) > _conv_thr_fmm or (not bool(cp.all(cp.isfinite(X_sol)))):
                    _x0_fb = X_sol if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol)))) else X0_g
                    if n_ports >= 4 and math.isfinite(float(frel)) and float(frel) < 0.05:
                        X_sol, nit_c, frel = _batched_block_gmres_fp64(
                            _mv, _pre, B_g, tol=gmres_tol,
                            max_block_steps=max(85, gmres_restart), max_restarts=max(6, int(max_restarts)),
                            max_krylov_mb=eff_krylov_mb, X0_g=_x0_fb, flexible=eff_flexible, check_every=5,
                        )
                        nit += int(nit_c)
                    if (not math.isfinite(float(frel))) or float(frel) > _conv_thr_fmm or (not bool(cp.all(cp.isfinite(X_sol)))):
                        _x0_fb2 = X_sol if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol)))) else X0_g
                        # P1-21: Release FMM transient work buffers and cap Krylov VRAM before fallback!
                        for _, fz, _ in Fz_list:
                            fz.release_work_buffers()
                        Fp.release_work_buffers()
                        mempool.free_all_blocks()
                        X_sol, nit_r, frel = _batched_right_gmres_fp64(
                            _mv, _pre, B_g, tol=gmres_tol, restart=max(60, gmres_restart),
                            max_restarts=10, X0_g=_x0_fb2, flexible=eff_flexible,
                            max_krylov_mb=min(1800.0, eff_krylov_mb),
                        )
                        nit += int(nit_r)
            else:
                X_sol, nit, frel = _batched_right_gmres_fp64(
                    _mv, _pre, B_g, tol=gmres_tol, restart=gmres_restart,
                    max_restarts=8, X0_g=X0_g, flexible=eff_flexible,
                    max_krylov_mb=min(1800.0, eff_krylov_mb),
                )
            cp.cuda.Stream.null.synchronize()
            t_gmres_f = time.perf_counter() - t0
            time_gmres_s += t_gmres_f

            sol_I = cp.asnumpy(X_sol[:off_Q]) * c_I
            sol_Q = cp.asnumpy(X_sol[off_Q:off_V]) * c_Q
            sol_V = cp.asnumpy(X_sol[off_V:])
            if math.isfinite(float(frel)) and float(frel) < 1e-2 and np.all(np.isfinite(sol_V)):
                warm_cache.append((freq, sol_I, sol_Q, sol_V))
                if len(warm_cache) > 4:
                    warm_cache.pop(0)
            Sp = E_ports.T @ sol_V - I_p
            if not bool(np.all(np.isfinite(Sp))):
                raise FloatingPointError(f"FMM solve produced non-finite S-matrix at f={freq/1e9:.3f} GHz (res={frel}).")
            if (not math.isfinite(float(frel))) or float(frel) > max(float(gmres_tol), 1e-12):
                _msg_fmm = (
                    f"solve_mesh_fmm_gpu: GMRES did not reach target tolerance at f={freq/1e9:.3f} GHz "
                    f"(res={frel:.3e}, tol={gmres_tol:.1e}, iters={nit})."
                )
                if raise_on_nonconvergence:
                    raise RuntimeError(_msg_fmm)
                warnings.warn(_msg_fmm, RuntimeWarning, stacklevel=2)
            from .postprocess import compute_raw_sparam_metrics
            rm_f = compute_raw_sparam_metrics(Sp)
            raw_rec_rel_list.append(rm_f["rec_raw_max"])
            raw_rec_abs_list.append(rm_f["rec_raw_abs"])
            raw_sv_list.append(rm_f["sv_raw_max"])
            # P0-13: Pass unmodified raw Sp into AFS; symmetrize at output when direct
            S_batch[fi] = Sp if (afs and n_f > 6) else (0.5 * (Sp + Sp.T))
            gmres_iters.append(int(nit)); gmres_res.append(float(frel))
            _poll()
            if verbose:
                sv_f = float(np.max(np.linalg.svd(S_batch[fi], compute_uv=False)))
                print(
                    f"  [FMM-v2] f={freq/1e9:6.2f} GHz | it={nit:3d} res={frel:.2e} | "
                    f"asm={t_asm_f:.2f}s pre={t_pre_f:.2f}s gmres={t_gmres_f:.2f}s | "
                    f"op_vram={(z_vram+Fp.vram_bytes)/1e6:.1f}MB (p2p={(z_p2p+Fp.p2p_vram_bytes)/1e6:.1f} far={(z_far+Fp.fmm_vram_bytes)/1e6:.1f}) | "
                    f"pool_peak={peak_vram/1e6:.1f}MB | smooth=(Z:{int(do_smooth_z)},P:{int(do_smooth_p)}) | sv={sv_f:.6f}",
                    flush=True,
                )
            _poll()
            del _mv, _pre, _apply_Z_pre, _apply_Z_near, _apply_P_pre, _apply_P_smooth, _apply_Z_smooth
            del Fz_list, Fp, z_bdiag_packs, p_bdiag_pack, lu_Y, X_sol, B_g, X0_g
            gc.collect()
            mempool.free_all_blocks()
        return S_batch

    afs_info: Optional[Dict[str, Any]] = None
    if afs and n_f > 6:
        akw = dict(afs_kw or {})
        akw.setdefault("tol", 1e-3)
        akw.setdefault("min_samples", 6)
        akw.setdefault("max_samples", 24)
        akw.setdefault("verbose", verbose)
        afs_res = adaptive_frequency_sweep(
            lambda f_hz: _solve_freq_batch(np.array([f_hz], dtype=np.float64))[0],
            freqs_hz,
            solve_batch_freq=_solve_freq_batch,
            **akw,
        )
        S_out = afs_res["S"]
        afs_info = {k: v for k, v in afs_res.items() if k not in ("S", "sampled_S", "est_err_curve", "poles_hz", "freqs_hz")}
        afs_info["sampled_freqs_ghz"] = [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]]
    else:
        S_out = _solve_freq_batch(freqs_hz)

    sv_max = max(float(np.max(np.linalg.svd(S_out[k], compute_uv=False))) for k in range(n_f))
    sv_raw_max = max(raw_sv_list) if raw_sv_list else sv_max
    rec_raw_max = max(raw_rec_rel_list) if raw_rec_rel_list else 0.0
    rec_raw_abs = max(raw_rec_abs_list) if raw_rec_abs_list else 0.0
    if afs_info is not None:
        sv_raw_max = float(afs_info.get("sv_raw_max", sv_raw_max))
        rec_raw_max = max(rec_raw_max, float(afs_info.get("rec_raw_max", 0.0)))
        rec_raw_abs = max(rec_raw_abs, float(afs_info.get("rec_raw_abs", 0.0)))
    gmres_converged = all(
        math.isfinite(float(r)) and float(r) <= max(float(gmres_tol), 1e-12)
        for r in gmres_res
    )
    out: Dict[str, Any] = {
        "S": S_out, "freqs_hz": freqs_hz, "port_names": port_names,
        "n_nodes": nn_eff, "n_filaments": nf, "n_panels": np_g, "n_ports": n_ports,
        "p_ord": int(eff_p_ord), "p_ord_used": int(eff_p_ord),
        "kh_max": round(float(kh_max), 4),
        "max_cheb_u": round(float(max_cheb_u), 4),
        "op_err_est": float(op_err_est_max),
        "n_x_clamped": int(n_x_clamped_tot),
        "gmres_tol": float(gmres_tol),
        "gmres_converged": bool(gmres_converged),
        "nf_diag": int(len(i_rem)),
        "m2l_svd_tol": float(m2l_svd_tol),
        "m2l_svd_stats": m2l_svd_last_stats,
        "n_exact_freqs": len(gmres_iters),
        "gmres_iters": gmres_iters,
        "gmres_res_list": gmres_res,
        "gmres_avg_iter": round(float(np.mean([x for x in gmres_iters if x > 0] or [0])), 2),
        "gmres_max_iter": max(gmres_iters) if gmres_iters else 0,
        "gmres_max_res": max(gmres_res) if gmres_res else 0.0,
        "fmm_vram_mb": round(fmm_vram_peak / 1e6, 2),
        "p2p_vram_mb": round(p2p_vram_peak / 1e6, 2),
        "far_fmm_vram_mb": round(far_vram_peak / 1e6, 2),
        "peak_vram_gb": round(peak_vram / (1024.0 ** 3), 4),
        "time_tree_s": round(time_tree_s, 3),
        "time_green_s": round(time_green_s, 3),
        "time_asm_s": round(time_asm_s, 3),
        "time_precond_s": round(time_pre_s, 3),
        "time_gmres_s": round(time_gmres_s, 3),
        "n_rf_moms_stamped": len(rf_mom_stamps_meta),
        "rf_mom_summary": rf_mom_stamps_meta,
        "time_rf_mom_s": round(t_rf_mom, 3),
        "n_bypass_moms_stamped": len(bypass_mom_stamps_meta),
        "bypass_mom_summary": bypass_mom_stamps_meta[0] if bypass_mom_stamps_meta else None,
        "time_bypass_mom_s": round(t_bypass_mom, 3),
        "mom_afs_max_err": float(mom_afs_max_err),
        "sv_max": float(sv_max),
        "sv_raw_max": float(sv_raw_max),
        "rec_max": float(rec_raw_max),
        "rec_raw_max": float(rec_raw_max),
        "rec_raw_abs": float(rec_raw_abs),
        "max_reciprocity": float(rec_raw_max),
        "n_clamped": int(afs_info.get("n_clamped", 0)) if afs_info else 0,
        "wall_s": round(time.perf_counter() - t_tot0, 3),
    }
    if afs_info is not None:
        out["sv_interp_raw_max"] = float(afs_info.get("sv_interp_raw_max", sv_raw_max))
        out["afs_info"] = afs_info
    if record_convergence:
        out["gmres_res_history"] = gmres_histories
    return out


# ============================================================================
# 2) Full-Chip GPU MBF + 2.5D ML-bbFMM v2.0 Solver (T1, T2, T3, X1)
# ============================================================================
def solve_fullchip_fmm(
    gds_path: str,
    port_defs: List[str],
    pp,
    freqs_hz: np.ndarray,
    mode: str = "mbf",
    force_flattened: bool = False,
    n_seg_unit_finger: int = 4,
    n_lanes_unit_pan: int = 2,
    max_seg_pdn_um: float = 28.0,
    max_seg_rf_um: float = 12.0,
    n_lanes_rf: int = 3,
    nt_thick_rf: int = 4,
    nl_pan_rf: int = 2,
    n_lanes_pdn_m8: int = 3,
    nl_pan_pdn: Optional[int] = None,
    use_2d_rf_corners: bool = True,
    compact_pdn_panels: Optional[bool] = None,
    r_near_eddy_um: float = 110.0,
    r_near_mag_um: float = 38.0,
    skin_xi_thresh: float = 1.0,
    n_threads: int = 4,
    arch_cache: Optional[Dict] = None,
    p_ord: int = 4,
    auto_p_ord: bool = True,
    use_half_skin: Optional[bool] = None,
    z_leaf_size: Optional[int] = None,
    p_leaf_size: Optional[int] = None,
    max_level: int = 10,
    precond_sub_size: int = 64,
    m2l_svd_tol: float = 1e-5,
    use_cell_schur_smooth: bool = True,
    p_smooth_steps: int = 5,
    z_smooth_steps: int = 3,
    use_block_gmres: bool = True,
    gmres_tol: float = 2e-6,
    gmres_restart: int = 45,
    use_two_level: bool = True,
    afs: bool = False,
    afs_kw: Optional[Dict[str, Any]] = None,
    record_convergence: bool = False,
    arch_solver_fn: Callable = solve_unit_cell_gpu,
    global_mesh_fn: Callable = build_global_background_mesh,
    verbose: bool = False,
    prediscovered=None,
    gds_lib=None,
    z0: float = 50.0,
    raise_on_nonconvergence: bool = False,
) -> Dict:
    """
    Zero-dense Full-Chip GPU EM Solver powered by 2.5D ML-bbFMM v2.0 + 3D MBF +
    Two-Level Cell-Schur Inner-Smoothed Flexible Block-GMRES + optional Passive AFS.
    """
    if not HAS_CUPY:
        raise RuntimeError(FMM_GPU_REQUIRED_MSG)
    t_total = time.perf_counter()
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    n_f = len(freqs_hz)

    mempool = cp.get_default_memory_pool()
    mempool.free_all_blocks()
    peak_vram_bytes = 0

    def _poll_vram():
        nonlocal peak_vram_bytes
        peak_vram_bytes = max(peak_vram_bytes, int(mempool.used_bytes()), int(mempool.total_bytes()))

    # P1-6: Unify full-chip FMM skin model with Dense/H-ACA (per-filament half-skin default);
    # honor legacy skin_xi_thresh >= 1e6 callers requesting skin-free verification.
    if use_half_skin is None:
        use_half_skin = bool(float(skin_xi_thresh) < 1e6)

    disc = (
        prediscovered
        if prediscovered is not None
        else discover_from_gds(gds_path, pp, force_flattened=force_flattened, gds_lib=gds_lib)
    )
    n_cells = len(disc.instances)
    n_archs = len(disc.archetypes)

    t0 = time.perf_counter()
    arch_models_by_freq: Dict[Tuple[str, float], Dict] = {}
    arch_static_info: Dict[str, Dict] = {}

    def _ensure_arch_freqs(f_batch: np.ndarray):
        missing = [float(f) for f in f_batch if any((aid, float(f)) not in arch_models_by_freq for aid in disc.archetypes)]
        if not missing:
            return
        f_req = np.array(sorted(set(missing)), dtype=np.float64)
        for aid, arch in disc.archetypes.items():
            if arch_cache is not None and aid in arch_cache and not afs:
                mod = arch_cache[aid]
                f_mod = np.asarray(mod.get("freqs_hz", freqs_hz), dtype=np.float64)
                for k_m, fm in enumerate(f_mod):
                    arch_models_by_freq[(aid, float(fm))] = {
                        "Y_schur": mod["Y_schur"][k_m],
                        "mbf": mod["mbf"][k_m],
                    }
                if aid not in arch_static_info:
                    arch_static_info[aid] = {
                        k: mod[k] for k in ("fil_mid", "fil_lvec", "U_eddy") if k in mod
                    }
                    arch_static_info[aid]["z_q"] = float(mod["mbf"][0]["z_q"])
                    arch_static_info[aid]["z_m"] = float(mod["mbf"][0]["z_m"])
            else:
                mod = arch_solver_fn(
                    arch, pp, f_req,
                    n_seg_finger=n_seg_unit_finger, add_m8_pads=False,
                    n_threads_green=n_threads, extract_mbf=True, n_lanes_pan=n_lanes_unit_pan,
                )
                for k_m, fm in enumerate(f_req):
                    arch_models_by_freq[(aid, float(fm))] = {
                        "Y_schur": mod["Y_schur"][k_m],
                        "mbf": mod["mbf"][k_m],
                    }
                if aid not in arch_static_info:
                    arch_static_info[aid] = {
                        k: mod[k] for k in ("fil_mid", "fil_lvec", "U_eddy") if k in mod
                    }
                    arch_static_info[aid]["z_q"] = float(mod["mbf"][0]["z_q"])
                    arch_static_info[aid]["z_m"] = float(mod["mbf"][0]["z_m"])
                if arch_cache is not None and not afs:
                    arch_cache[aid] = mod

    # Pre-solve unit cell archetypes (all freqs if non-AFS, or single probe freq if AFS so static geometry is ready!)
    if afs and n_f > 6:
        _ensure_arch_freqs(np.array([float(freqs_hz[min(1, n_f - 1)])], dtype=np.float64))
    else:
        _ensure_arch_freqs(freqs_hz)
    t_unit = time.perf_counter() - t0
    _poll_vram()
    mempool.free_all_blocks()
    global_peak_vram_bytes = 0

    t0 = time.perf_counter()
    eff_compact_pdn = (n_cells >= 32) if compact_pdn_panels is None else bool(compact_pdn_panels)
    eff_nl_pan_pdn = (1 if eff_compact_pdn else 2) if nl_pan_pdn is None else int(nl_pan_pdn)
    gmesh = global_mesh_fn(
        disc, pp,
        max_seg_pdn_um=max_seg_pdn_um, max_seg_rf_um=max_seg_rf_um,
        n_lanes_rf=n_lanes_rf, nt_thick_rf=nt_thick_rf, nl_pan_rf=nl_pan_rf,
        n_lanes_pdn_m8=n_lanes_pdn_m8, nl_pan_pdn=eff_nl_pan_pdn,
        use_2d_rf_corners=use_2d_rf_corners, compact_pdn_panels=eff_compact_pdn,
    )
    t_gmesh = time.perf_counter() - t0

    gs = gmesh["geom_scale"]
    nodes_xyz = gmesh["nodes_xyz"]
    fils = gmesh["filaments"]
    panels = gmesh["panels"]
    nn = len(nodes_xyz)
    nf = len(fils)
    np_g = len(panels)
    np_aug = np_g + (n_cells if mode == "mbf" else 0)
    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)

    p0_arr = np.ascontiguousarray([f.p0 for f in fils], dtype=np.float64)
    p1_arr = np.ascontiguousarray([f.p1 for f in fils], dtype=np.float64)
    u_arr = np.ascontiguousarray([f.u_vec for f in fils], dtype=np.float64)
    v_arr = np.ascontiguousarray([f.v_vec for f in fils], dtype=np.float64)
    l_arr = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
    w_arr = np.ascontiguousarray([f.width for f in fils], dtype=np.float64)
    t_arr = np.ascontiguousarray([f.thickness for f in fils], dtype=np.float64)
    R_vec = np.ascontiguousarray([f.resistance for f in fils], dtype=np.float64)
    sigma_arr = np.ascontiguousarray([f.sigma for f in fils], dtype=np.float64)
    is_via_arr = np.array([f.is_via for f in fils], dtype=bool)
    is_tb_arr = np.array([f.is_tb_surf for f in fils], dtype=bool)
    is_side_arr = np.array([f.is_side_surf for f in fils], dtype=bool)
    horiz_mask = ~is_via_arr
    fil_mid = 0.5 * (p0_arr + p1_arr)
    l_vecs = p1_arr - p0_arr

    z_fil = np.round(fil_mid[:, 2], 12)
    fil_z_unique = sorted(set(z_fil[horiz_mask]))
    fz_map = {z: i for i, z in enumerate(fil_z_unique)}
    fil_zid = np.array([fz_map[z] if horiz_mask[k] else -1 for k, z in enumerate(z_fil)], dtype=np.int32)

    p_centers, p_uvec, p_vvec, p_lu, p_lv = prepare_panel_arrays(panels)
    p_z = np.round(np.array([p.z_level for p in panels], dtype=np.float64), 12)
    pan_z_unique = sorted(set(p_z))
    pz_map = {z: i for i, z in enumerate(pan_z_unique)}
    pan_zid = np.array([pz_map[z] for z in p_z], dtype=np.int32)

    a_rows = np.empty(2 * nf, dtype=np.int32)
    a_cols = np.empty(2 * nf, dtype=np.int32)
    a_vals = np.empty(2 * nf, dtype=np.float64)
    for k, fl in enumerate(fils):
        a_rows[2 * k] = fl.n0; a_cols[2 * k] = k; a_vals[2 * k] = 1.0
        a_rows[2 * k + 1] = fl.n1; a_cols[2 * k + 1] = k; a_vals[2 * k + 1] = -1.0
    A_sp_base = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(nn, nf))

    _adj_r = np.concatenate([[f.n0 for f in fils], [f.n1 for f in fils]])
    _adj_c = np.concatenate([[f.n1 for f in fils], [f.n0 for f in fils]])
    _, _node_net = connected_components(
        sp.csr_matrix((np.ones(len(_adj_r), dtype=np.int8), (_adj_r, _adj_c)), shape=(nn, nn)),
        directed=False,
    )
    fil_net_id = np.array([_node_net[f.n0] for f in fils], dtype=np.int32)
    pan_net_id_aug = np.full(np_aug, -1, dtype=np.int32)
    pan_net_id_aug[:np_g] = np.array([_node_net[p.node_idx] for p in panels], dtype=np.int32)
    eff_use_two_level = bool(use_two_level)
    pdn_nets = set()
    for np_id, nn_id in gmesh.get("cell_node_pairs", []):
        pdn_nets.add(int(_node_net[np_id]))
        pdn_nets.add(int(_node_net[nn_id]))
    eff_max_rf_nodes = max(1200, int(0.45 * nn))
    rf_group_list = _detect_rf_net_groups(
        nodes_xyz, _node_net, max_rf_nodes=eff_max_rf_nodes, margin_m=30.0e-6, exclude_nets=pdn_nets,
    )

    s_rows = [p.node_idx for p in panels]
    s_cols = [p.idx for p in panels]
    s_vals = [1.0] * np_g
    if mode == "mbf" and n_cells > 0:
        for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
            s_rows.extend([np_id, nn_id])
            s_cols.extend([np_g + m_i, np_g + m_i])
            s_vals.extend([0.5, 0.5])
    S_sp_aug = sp.csc_matrix(
        (np.array(s_vals, dtype=np.float64), (np.array(s_rows, dtype=np.int32), np.array(s_cols, dtype=np.int32))),
        shape=(nn, np_aug),
    )
    S_gpu_aug = cpsp.csr_matrix(S_sp_aug.astype(np.complex128))
    ST_gpu_aug = cpsp.csr_matrix(S_sp_aug.T.tocsr().astype(np.complex128))

    n_ports = len(port_defs)
    E_ports = np.zeros((nn, n_ports), dtype=np.complex128)
    for pi, pspec in enumerate(port_defs):
        rhs = pspec.split("=", 1)[1] if "=" in pspec else pspec
        if ":" in rhs:
            sig_lbl, ref_lbl = rhs.split(":", 1)
            n_sig = gmesh["label_nodes"][sig_lbl]
            n_ref = gmesh["label_nodes"][ref_lbl]
            # P1-10: Reject shorted/dead ports where positive and reference merged to the same node
            if int(n_sig) == int(n_ref):
                raise ValueError(
                    f"Dead/shorted port '{pspec}': positive label '{sig_lbl}' and reference label '{ref_lbl}' "
                    f"merged onto the same electrical node ({n_sig})."
                )
            E_ports[n_sig, pi] += 1.0
            E_ports[n_ref, pi] -= 1.0
        else:
            E_ports[gmesh["label_nodes"][rhs], pi] += 1.0
        if float(np.linalg.norm(E_ports[:, pi])) == 0.0:
            raise ValueError(f"Dead port '{pspec}': excitation vector column {pi} is identically zero.")
    z0 = float(z0)
    E_ports_sp = sp.csc_matrix(E_ports)
    Y_port_term_sp = (1.0 / z0) * (E_ports_sp @ E_ports_sp.T) + 1e-12 * sp.eye(nn, format="csc")

    cell_centers_m = np.array(
        [[it.center_um[0] * gs * 1e-6, it.center_um[1] * gs * 1e-6] for it in disc.instances],
        dtype=np.float64,
    ) if n_cells > 0 else np.zeros((0, 2), dtype=np.float64)
    cell_rots = [_rot_matrix_3d(it.rot_deg, it.mirror_x) for it in disc.instances]
    cell_r_eq = np.zeros(n_cells, dtype=np.float64)
    for m_i, it in enumerate(disc.instances):
        bb = disc.archetypes[it.arch_id].bbox_um
        w_c = (bb[2] - bb[0]) * gs * 1e-6
        h_c = (bb[3] - bb[1]) * gs * 1e-6
        cell_r_eq[m_i] = 0.5 * math.sqrt(w_c * h_c / math.pi)

    z_q_cell = round(float(np.mean([m["z_q"] for m in arch_static_info.values()])), 12) if arch_static_info else 0.0
    z_m_cell = round(float(np.mean([m["z_m"] for m in arch_static_info.values()])), 12) if arch_static_info else 0.0

    rf_fil_idx = np.where(gmesh["rf_fil_mask"])[0].astype(np.int32)
    rf_pan_idx = np.where(gmesh["rf_pan_mask"])[0].astype(np.int32)
    rf_fil_idx_g = cp.asarray(rf_fil_idx)
    rf_pan_idx_g = cp.asarray(rf_pan_idx)
    near_cells_eddy: List[int] = []
    B_eddy_all = E_eddy_all = None
    if mode == "mbf" and n_cells > 0 and len(rf_fil_idx) > 0:
        rf_tree = cKDTree(fil_mid[rf_fil_idx, :2])
        r_near_m = r_near_eddy_um * gs * 1e-6
        dists, _ = rf_tree.query(cell_centers_m, k=1)
        near_cells_eddy = [int(i) for i in np.where(dists <= r_near_m)[0]]
        if near_cells_eddy:
            dl_rf = l_vecs[rf_fil_idx]
            rmid_rf = fil_mid[rf_fil_idx]
            B_list = []
            for m_i in near_cells_eddy:
                r_m = np.array([cell_centers_m[m_i, 0], cell_centers_m[m_i, 1], z_m_cell])
                dr = r_m[None, :] - rmid_rf
                r3 = np.maximum(np.linalg.norm(dr, axis=1) ** 3, (1.5e-6) ** 3)
                B_list.append(((MU0 / (4.0 * np.pi)) * np.cross(dl_rf, dr) / r3[:, None]).T)
            B_eddy_all = cp.asarray(np.vstack(B_list), dtype=cp.complex128)
            if len(rf_pan_idx) > 0:
                p_rf_xyz = p_centers[rf_pan_idx]
                # P1-20: Use stackup dielectric permittivity at z_q_cell instead of hardcoded 4.1
                eps_r_cell = max(float(green.eps_at(z_q_cell)), 1.0)
                E_list = []
                for m_i in near_cells_eddy:
                    rm_xyz = np.array([cell_centers_m[m_i, 0], cell_centers_m[m_i, 1], z_q_cell])
                    dr = rm_xyz[None, :] - p_rf_xyz
                    r3 = np.maximum(np.linalg.norm(dr, axis=1) ** 3, (4.0e-6) ** 3)
                    E_list.append((dr[:, :2] / (4.0 * np.pi * eps_r_cell * EPS0 * r3[:, None])).T)
                E_eddy_all = cp.asarray(np.vstack(E_list), dtype=cp.complex128)

    near_mag_cells = []
    u_mag_rows, u_mag_cols, u_mag_vals = [], [], []
    col_cursor = 0
    if mode == "mbf" and n_cells > 0:
        horiz_idx = np.where(horiz_mask & (~gmesh["rf_fil_mask"]))[0]
        h_tree = cKDTree(fil_mid[horiz_idx, :2])
        r_mag_m = r_near_mag_um * 1e-6 * gs
        cand_lists = h_tree.query_ball_point(cell_centers_m, r=r_mag_m)
        for m_i, it in enumerate(disc.instances):
            mod = arch_static_info[it.arch_id]
            if "fil_mid" not in mod or "U_eddy" not in mod:
                continue
            loc_hits = cand_lists[m_i]
            if not loc_hits:
                continue
            near_g = horiz_idx[np.sort(np.array(loc_hits, dtype=np.int32))]
            cx_m, cy_m = cell_centers_m[m_i, 0], cell_centers_m[m_i, 1]
            Rm = cell_rots[m_i]
            cmid_g = mod["fil_mid"] @ Rm.T + np.array([cx_m, cy_m, 0.0])
            clvec_g = mod["fil_lvec"] @ Rm.T
            dR = np.maximum(np.linalg.norm(fil_mid[near_g, None, :] - cmid_g[None, :, :], axis=2), 0.45e-6)
            L_gc = (MU0 / (4.0 * np.pi)) * (l_vecs[near_g] @ clvec_g.T) / dR
            L_gc_Ue = L_gc @ mod["U_eddy"]
            r_e = L_gc_Ue.shape[1]
            near_mag_cells.append((m_i, near_g, L_gc.astype(np.float32), col_cursor, r_e))
            u_mag_rows.append(np.repeat(near_g, r_e))
            u_mag_cols.append(np.tile(np.arange(col_cursor, col_cursor + r_e, dtype=np.int32), len(near_g)))
            u_mag_vals.append(L_gc_Ue.ravel())
            col_cursor += r_e
    if u_mag_rows:
        U_mag_sp = sp.csc_matrix(
            (np.concatenate(u_mag_vals), (np.concatenate(u_mag_rows), np.concatenate(u_mag_cols))),
            shape=(nf, col_cursor),
        )
        U_mag_gpu = cpsp.csr_matrix(U_mag_sp.astype(np.complex128))
        UT_mag_gpu = cpsp.csr_matrix(U_mag_sp.T.tocsr().astype(np.complex128))
    else:
        U_mag_gpu = UT_mag_gpu = None

    # P1-17: Estimate level-2 electrical box size k*h and auto-upgrade p_ord if needed
    all_xy = np.vstack([p_centers[:, :2], fil_mid[:, :2]] + ([cell_centers_m] if (mode == "mbf" and n_cells > 0) else []))
    L0_est_fc = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 1.0e-6) * 1.02
    f_max_req_fc = float(np.max(freqs_hz)) if n_f > 0 else 0.0
    eps_max_fc = max((float(getattr(lay, "eps_r", 1.0)) for lay in getattr(pp, "dielectric_layers", [])), default=11.7)
    eff_p_ord, _kh_est_fc = select_fmm_p_ord_for_kh(
        p_ord, L0_est_fc, f_max_req_fc, eps_max=eps_max_fc, auto_p_ord=auto_p_ord
    )

    # Stage 3: Static FMM Quadtrees & Near-Leaf Caches
    # Track B #1: Use 1-channel axis-projected HX + HY decomposition whenever oblique horizontal
    # filaments exist (preserving exact 45-deg symmetry while halving P2P VRAM & restoring pure-X/Y leaves!)
    t0 = time.perf_counter()
    ix = np.where((~is_via_arr) & (np.abs(u_arr[:, 0]) > 0.9999))[0].astype(np.int32)
    iy = np.where((~is_via_arr) & (np.abs(u_arr[:, 1]) > 0.9999))[0].astype(np.int32)
    iz = np.where(is_via_arr | (np.abs(u_arr[:, 2]) > 0.9999))[0].astype(np.int32)
    used_fc = np.zeros(nf, dtype=bool); used_fc[ix] = True; used_fc[iy] = True; used_fc[iz] = True
    i_rem_fc = np.where(~used_fc)[0].astype(np.int32)
    i_rem_h_fc = i_rem_fc[np.abs(u_arr[i_rem_fc, 2]) < 1e-4] if len(i_rem_fc) > 0 else np.empty(0, dtype=np.int32)
    i_rem_3d_fc = i_rem_fc[np.abs(u_arr[i_rem_fc, 2]) >= 1e-4] if len(i_rem_fc) > 0 else np.empty(0, dtype=np.int32)
    has_oblique_h_fc = len(i_rem_h_fc) > 0

    eff_z_leaf = 64 if z_leaf_size is None else int(z_leaf_size)
    eff_p_leaf = 96 if p_leaf_size is None else int(p_leaf_size)
    build_slot = not (m2l_svd_tol is not None and float(m2l_svd_tol) > 0.0)
    fil_bundle_id = np.array([min(f.n0, f.n1) * (nn + 1) + max(f.n0, f.n1) for f in fils], dtype=np.int64)
    z_groups: List[StaticZGroupFMM] = []
    if has_oblique_h_fc:
        # Track B #1: 1-channel axis-projected HX + HY replaces merged 2-channel "H" group,
        # halving P2P VRAM & restoring pure-X/Y leaves while keeping exact 45-deg symmetry.
        i_hx_fc = np.sort(np.concatenate([ix, i_rem_h_fc])).astype(np.int32)
        i_hy_fc = np.sort(np.concatenate([iy, i_rem_h_fc])).astype(np.int32)
        fc_group_specs = (("HX", i_hx_fc, 0), ("HY", i_hy_fc, 1), ("Z", iz, -1), ("O3D", i_rem_3d_fc, -1))
    else:
        fc_group_specs = (("X", ix, -1), ("Y", iy, -1), ("Z", iz, -1), ("O3D", i_rem_3d_fc, -1))
    for name, idx_grp, pax in fc_group_specs:
        if len(idx_grp) > 0:
            z_groups.append(StaticZGroupFMM(
                name, idx_grp, p0_arr, p1_arr, u_arr, v_arr, l_arr, w_arr, t_arr,
                fil_zid, fil_z_unique, atomic_id=fil_bundle_id[idx_grp],
                p_ord=eff_p_ord, leaf_size=eff_z_leaf, max_level=max_level,
                galerkin_quad=True, n_threads=n_threads, build_slot_m2l=build_slot,
                proj_axis=pax,
            ))

    pan_z_all = list(pan_z_unique) + ([z_q_cell] if (mode == "mbf" and n_cells > 0) else [])
    cell_zid = len(pan_z_unique)
    if mode == "mbf" and n_cells > 0:
        centers_aug = np.vstack([p_centers, np.column_stack([cell_centers_m, np.full(n_cells, z_q_cell)])])
        u_aug = np.vstack([p_uvec, np.zeros((n_cells, 3), dtype=np.float64)])
        v_aug = np.vstack([p_vvec, np.zeros((n_cells, 3), dtype=np.float64)])
        lu_aug = np.concatenate([p_lu, np.zeros(n_cells, dtype=np.float64)])
        lv_aug = np.concatenate([p_lv, np.zeros(n_cells, dtype=np.float64)])
        zid_aug = np.concatenate([pan_zid, np.full(n_cells, cell_zid, dtype=np.int32)])
        is_cell_aug = np.concatenate([np.zeros(np_g, dtype=np.uint8), np.ones(n_cells, dtype=np.uint8)])
        creq_aug = np.concatenate([np.zeros(np_g, dtype=np.float64), 0.75 * cell_r_eq])
    else:
        centers_aug, u_aug, v_aug, lu_aug, lv_aug = p_centers, p_uvec, p_vvec, p_lu, p_lv
        zid_aug = pan_zid
        is_cell_aug = np.zeros(np_g, dtype=np.uint8)
        creq_aug = np.zeros(np_g, dtype=np.float64)

    pan_atomic_id = np.empty(np_aug, dtype=np.int64)
    pan_atomic_id[:np_g] = np.array([p.node_idx for p in panels], dtype=np.int64)
    if np_aug > np_g:
        pan_atomic_id[np_g:] = nn + np.arange(np_aug - np_g, dtype=np.int64)

    p_fmm = StaticPaugFMM(
        centers_aug, u_aug, v_aug, lu_aug, lv_aug, zid_aug, pan_z_all,
        is_cell=is_cell_aug, cell_req=creq_aug, atomic_id=pan_atomic_id,
        p_ord=eff_p_ord, leaf_size=eff_p_leaf, max_level=max_level,
        galerkin_quad=False, n_threads=n_threads, build_slot_m2l=build_slot,
    )
    p_part_view = _FMMPartView(p_fmm.tree)
    cell_schur_hits = (
        _precompute_cell_schur_hits(p_part_view, p_fmm.is_cell_p, np_g)
        if (use_two_level and mode == "mbf" and n_cells > 0 and n_cells <= 4096)
        else None
    )
    t_fstatic = time.perf_counter() - t0

    kh_max_fc = max(
        [compute_fmm_kh_max(zg.tree, f_max_req_fc, eps_max=eps_max_fc) for zg in z_groups]
        + [compute_fmm_kh_max(p_fmm.tree, f_max_req_fc, eps_max=eps_max_fc)]
    )
    max_cheb_u_fc = max([zg.max_cheb_u for zg in z_groups] + [p_fmm.max_cheb_u])
    if kh_max_fc > 4.0:
        warnings.warn(
            f"solve_fullchip_fmm: high electrical box size k*h_max={kh_max_fc:.2f} > 4.0 "
            f"(p_ord={eff_p_ord}, f_max={f_max_req_fc/1e9:.1f} GHz); Chebyshev M2L accuracy may degrade.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Smooth 3-segment rho_grid covering centers, panel diagonals, endpoints, cell_req & FMM M2L diameter
    rho_max_fc = compute_required_rho_max(
        p_centers=p_centers, p_lu=p_lu, p_lv=p_lv,
        fil_p0=p0_arr, fil_p1=p1_arr,
        extra_xy=(cell_centers_m if (mode == "mbf" and n_cells > 0) else None),
        cell_req=(creq_aug if (mode == "mbf" and n_cells > 0) else None),
        min_rho_max=max(p_fmm.tree.L0 * 1.45, 10.0e-6),
    )
    rho_grid = _build_smooth_rho_grid(rho_max_fc)

    I_p = np.eye(n_ports, dtype=np.complex128)
    ones2 = np.ones((2, 2), dtype=np.complex128)
    gmres_iters_list: List[int] = []
    gmres_res_list: List[float] = []
    raw_rec_rel_list: List[float] = []
    raw_rec_abs_list: List[float] = []
    raw_sv_list: List[float] = []
    gmres_histories: Dict[float, List[float]] = {}
    t_green = t_fmm_tot = t_precond_tot = t_gmres_tot = 0.0
    fmm_vram_peak = 0
    m2l_svd_last_stats: Dict[str, Any] = {}
    op_err_est_max = 0.0
    _probe_f_max_done = -1.0
    n_x_clamped_tot = 0
    warm_cache: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    def _solve_fc_batch(f_batch: np.ndarray) -> np.ndarray:
        nonlocal t_unit, t_green, t_fmm_tot, t_precond_tot, t_gmres_tot
        nonlocal fmm_vram_peak, global_peak_vram_bytes, m2l_svd_last_stats
        nonlocal op_err_est_max, _probe_f_max_done, n_x_clamped_tot
        f_batch = np.asarray(f_batch, dtype=np.float64)
        nb = len(f_batch)
        S_batch = np.zeros((nb, n_ports, n_ports), dtype=np.complex128)

        t_u0 = time.perf_counter()
        _ensure_arch_freqs(f_batch)
        t_unit += time.perf_counter() - t_u0

        t_g0 = time.perf_counter()
        ac_indices = [fi for fi in range(nb) if f_batch[fi] > 0.0]
        if ac_indices:
            gtabs = batch_eval_green_tables(
                green, f_batch[ac_indices], fil_z_unique, pan_z_all, rho_grid, n_threads=n_threads
            )
            ga_re_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dga_re"])
            ga_im_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dga_im"])
            gp_re_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_re"])
            gp_im_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_im"])
            ac_pos = {fi: k for k, fi in enumerate(ac_indices)}
        else:
            gtabs = ga_re_cs = ga_im_cs = gp_re_cs = gp_im_cs = None
            ac_pos = {}
        t_green += time.perf_counter() - t_g0

        for fi in range(nb):
            freq = float(f_batch[fi])
            if freq == 0.0:
                Y_dc = A_sp_base @ sp.diags(1.0 / R_vec) @ A_sp_base.T + Y_port_term_sp + 1e-12 * sp.eye(nn, format="csc")
                if n_cells > 0:
                    yr, yc, yv = [], [], []
                    for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
                        Yc = arch_models_by_freq[(disc.instances[m_i].arch_id, freq)]["Y_schur"]
                        yr.extend([np_id, np_id, nn_id, nn_id]); yc.extend([np_id, nn_id, np_id, nn_id])
                        yv.extend([Yc[0, 0], Yc[0, 1], Yc[1, 0], Yc[1, 1]])
                    Y_dc = Y_dc + sp.csc_matrix((yv, (yr, yc)), shape=(nn, nn))
                V_dc = _fast_splu(Y_dc.tocsc()).solve((2.0 / z0) * E_ports)
                Sp = E_ports.T @ V_dc - I_p
                if not bool(np.all(np.isfinite(Sp))):
                    raise FloatingPointError("Full-chip FMM DC solve produced non-finite S-matrix.")
                if not bool(np.all(np.isfinite(Sp))):
                    raise FloatingPointError("Full-chip FMM DC solve produced non-finite S-matrix.")
                from .postprocess import compute_raw_sparam_metrics
                rm_dc = compute_raw_sparam_metrics(Sp)
                raw_rec_rel_list.append(rm_dc["rec_raw_max"])
                raw_rec_abs_list.append(rm_dc["rec_raw_abs"])
                raw_sv_list.append(rm_dc["sv_raw_max"])
                S_batch[fi] = Sp if (afs and n_f > 6) else (0.5 * (Sp + Sp.T))
                gmres_iters_list.append(0); gmres_res_list.append(0.0)
                continue

            k_ac = ac_pos[fi]
            f_eff = max(freq, 1e3)
            w = 2.0 * np.pi * f_eff
            k0 = w * math.sqrt(MU0 * EPS0)
            rad_coeff = w * MU0 * k0 / (4.0 * np.pi)
            R_eff, X_eff = compute_skin_impedance_delta(
                freq, R_vec, sigma_arr, w_arr, t_arr,
                is_via_arr, is_tb_arr, is_side_arr,
                use_half_skin=bool(use_half_skin),
                apply_dowell=(not bool(use_half_skin)),
                skin_xi_thresh=skin_xi_thresh,
            )

            arch_cm = {}
            for aid in disc.archetypes:
                Yc = arch_models_by_freq[(aid, freq)]["Y_schur"]
                if mode == "mbf":
                    y_cm_tot = complex(np.sum(Yc))
                    p_cm_self = (1j * w) / y_cm_tot
                    Y_diff_int = Yc - 0.25 * y_cm_tot * ones2
                    arch_cm[aid] = (p_cm_self, Y_diff_int)
                else:
                    arch_cm[aid] = (0.0j, Yc)

            pself_aug = np.zeros(np_aug, dtype=np.complex128)
            if mode == "mbf" and n_cells > 0:
                for m_i, it in enumerate(disc.instances):
                    pself_aug[np_g + m_i] = arch_cm[it.arch_id][0]

            t_f0 = time.perf_counter()
            Fz_list: List[Tuple[StaticZGroupFMM, FMMOperatorGPU, cp.ndarray]] = []
            z_vram = 0
            clamped_f_ids: List[np.ndarray] = []
            do_probe = (_probe_f_max_done < 0.0) or (freq > _probe_f_max_done * 1.25)
            for zg in z_groups:
                fz = zg.build_freq_gpu(
                    w, k0, rad_coeff, R_eff, len(fil_z_unique), rho_grid,
                    gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    ga_re_cs=ga_re_cs[k_ac], ga_im_cs=ga_im_cs[k_ac],
                    bochner_rad=False, m2l_svd_tol=m2l_svd_tol, n_threads=n_threads,
                    x_eff_all=X_eff,
                )
                if len(getattr(fz, "clamped_orig_indices", ())) > 0:
                    clamped_f_ids.append(fz.clamped_orig_indices)
                if do_probe:
                    pe_z = zg.probe_far_error(
                        fz, w, k0, len(fil_z_unique), rho_grid,
                        gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    )
                    op_err_est_max = max(op_err_est_max, pe_z)
                Fz_list.append((zg, fz, cp.asarray(zg.orig_indices)))
                z_vram += fz.vram_bytes
            if clamped_f_ids:
                n_x_clamped_tot += int(len(np.unique(np.concatenate(clamped_f_ids))))

            c_inf_re_f = gtabs["c_inf_re"][k_ac] if "c_inf_re" in gtabs else gtabs["c_inf_mat"]
            c_inf_im_f = gtabs["c_inf_im"][k_ac] if "c_inf_im" in gtabs else None
            Fp = p_fmm.build_freq_gpu(
                pself_aug, len(pan_z_all), rho_grid,
                gtabs["dgp_re"][k_ac], gtabs["dgp_im"][k_ac], c_inf_re_f,
                gp_re_cs=gp_re_cs[k_ac], gp_im_cs=gp_im_cs[k_ac],
                use_cubic_spline=True, m2l_svd_tol=m2l_svd_tol, n_threads=n_threads,
                c_inf_im_mat=c_inf_im_f,
            )
            if do_probe:
                pe_p = p_fmm.probe_far_error(
                    Fp, rho_grid, gtabs["dgp_re"][k_ac], gtabs["dgp_im"][k_ac],
                    c_inf_re_f, c_inf_im_mat=c_inf_im_f,
                )
                op_err_est_max = max(op_err_est_max, pe_p)
                _probe_f_max_done = max(_probe_f_max_done, freq)
            cp.cuda.Stream.null.synchronize()
            t_fmm_tot += time.perf_counter() - t_f0
            fmm_vram_peak = max(fmm_vram_peak, z_vram + Fp.vram_bytes)
            m2l_svd_last_stats = Fp.m2l_svd_stats

            t_p0 = time.perf_counter()
            if mode == "mbf" and near_mag_cells and freq >= 1e6:
                c_rows, c_cols, c_vals = [], [], []
                k_rows, k_cols, k_vals = [], [], []
                for m_i, near_g, L_gc32, c_off, r_e in near_mag_cells:
                    aid = disc.instances[m_i].arch_id
                    mbf_f = arch_models_by_freq[(aid, freq)]["mbf"]
                    K_ed = mbf_f["K_eddy"]
                    K_sym = 0.5 * (K_ed + K_ed.T)
                    kr, kc = np.meshgrid(np.arange(c_off, c_off + r_e, dtype=np.int32), np.arange(c_off, c_off + r_e, dtype=np.int32), indexing="ij")
                    k_rows.append(kr.ravel()); k_cols.append(kc.ravel()); k_vals.append((w * w * K_sym).ravel())
                    I_pf = mbf_f["I_port_fil"].astype(np.complex128)
                    C_gp = (1j * w) * (L_gc32.astype(np.float64) @ I_pf)
                    np_id, nn_id = gmesh["cell_node_pairs"][m_i]
                    c_rows.append(np.full(len(near_g), np_id, dtype=np.int32)); c_cols.append(near_g); c_vals.append(-C_gp[:, 0])
                    c_rows.append(np.full(len(near_g), nn_id, dtype=np.int32)); c_cols.append(near_g); c_vals.append(-C_gp[:, 1])
                A_eff_sp = (A_sp_base.astype(np.complex128) + sp.csc_matrix(
                    (np.concatenate(c_vals), (np.concatenate(c_rows), np.concatenate(c_cols))), shape=(nn, nf),
                )).tocsc()
                K_blk_gpu = cpsp.csr_matrix(sp.csc_matrix((np.concatenate(k_vals), (np.concatenate(k_rows), np.concatenate(k_cols))), shape=(col_cursor, col_cursor)))
            else:
                A_eff_sp = A_sp_base.astype(np.complex128)
                K_blk_gpu = None
            A_eff_gpu = cpsp.csr_matrix(A_eff_sp)
            AT_eff_gpu = cpsp.csr_matrix(A_eff_sp.T.tocsr())

            if mode == "mbf" and near_cells_eddy and freq >= 1e6:
                M_blks = np.empty((len(near_cells_eddy), 3, 3), dtype=np.complex128)
                aE_blks = np.empty((len(near_cells_eddy), 2, 2), dtype=np.complex128)
                for idx_k, m_i in enumerate(near_cells_eddy):
                    aid = disc.instances[m_i].arch_id
                    mbf_f = arch_models_by_freq[(aid, freq)]["mbf"]
                    Rm = cell_rots[m_i]
                    Mg = Rm @ mbf_f["M_eddy"] @ Rm.T
                    M_blks[idx_k] = (-1j * w) * 0.5 * (Mg + Mg.T)
                    aEg = Rm[:2, :2] @ mbf_f["alpha_E"] @ Rm[:2, :2].T
                    aE_blks[idx_k] = -0.5 * (aEg + aEg.T)
                M_blks_g = cp.asarray(M_blks); aE_blks_g = cp.asarray(aE_blks)
            else:
                M_blks_g = aE_blks_g = None

            if n_cells > 0:
                yr = np.empty(4 * n_cells, dtype=np.int32)
                yc = np.empty(4 * n_cells, dtype=np.int32)
                yv = np.empty(4 * n_cells, dtype=np.complex128)
                for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
                    Yd = arch_cm[disc.instances[m_i].arch_id][1]
                    b4 = 4 * m_i
                    yr[b4] = np_id; yc[b4] = np_id; yv[b4] = Yd[0, 0]
                    yr[b4 + 1] = np_id; yc[b4 + 1] = nn_id; yv[b4 + 1] = Yd[0, 1]
                    yr[b4 + 2] = nn_id; yc[b4 + 2] = np_id; yv[b4 + 2] = Yd[1, 0]
                    yr[b4 + 3] = nn_id; yc[b4 + 3] = nn_id; yv[b4 + 3] = Yd[1, 1]
                Y_stamp_sp = (Y_port_term_sp + sp.csc_matrix((yv, (yr, yc)), shape=(nn, nn))).tocsc()
            else:
                Y_stamp_sp = Y_port_term_sp.tocsc()
            Y_stamp_gpu = cpsp.csr_matrix(Y_stamp_sp)

            use_rf_exact_z = eff_use_two_level and bool(rf_group_list) and (freq >= 2.5e9)
            use_cell_schur_p = eff_use_two_level and (mode == "mbf") and (n_cells > 0) and (n_cells <= 4096) and (freq <= 6.5e9)
            use_rf_exact_p = eff_use_two_level and (not use_cell_schur_p) and bool(rf_group_list) and (freq >= 2.5e9) and ((nf + np_aug + nn) > 80000)

            eff_sub = max(precond_sub_size, eff_z_leaf + 24)
            z_bdiag_packs, z_rf_gpu_blocks, z_pdn_packs, z_diag_mags = [], [], [], []
            if use_rf_exact_z and not has_oblique_h_fc:
                pdn_z_r, pdn_z_c, pdn_z_v, rf_y_trips = [], [], [], []
                for zg, fz, _ in Fz_list:
                    if zg.name != "Z":
                        rf_blks, pdn_pk, y_tr, z_tr, dm = _build_rf_exact_from_fmm(
                            fz, zg.orig_indices, fil_net_id, rf_group_list, A_eff_sp, max_sub=eff_sub, max_rf_dofs=9000
                        )
                        fz.release_cpu_buffers()
                        z_rf_gpu_blocks.extend(rf_blks)
                        if pdn_pk is not None:
                            z_pdn_packs.append(pdn_pk)
                        rf_y_trips.extend(y_tr)
                        for rr, cc, vv in z_tr:
                            pdn_z_r.append(rr); pdn_z_c.append(cc); pdn_z_v.append(vv)
                        z_diag_mags.extend(dm)
                    else:
                        for bi in fz.part.diag_near_indices:
                            m = int(fz.part.n_m[bi]); off = int(fz.part.n_data_off[bi])
                            z_diag_mags.append(np.abs(np.diag(fz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                        (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(fz, zg.orig_indices, max_sub=eff_sub)
                        fz.release_cpu_buffers()
                        pdn_z_r.append(rr); pdn_z_c.append(cc); pdn_z_v.append(vv)
                        z_bdiag_packs.append(gpack)
                Y_Z_sp = sp.csc_matrix((nn, nn), dtype=np.complex128)
                if pdn_z_r:
                    Z_inv_pdn_sp = sp.csc_matrix((np.concatenate(pdn_z_v), (np.concatenate(pdn_z_r), np.concatenate(pdn_z_c))), shape=(nf, nf))
                    Y_Z_sp = (A_eff_sp @ Z_inv_pdn_sp @ A_eff_sp.T).tocsc()
                if rf_y_trips:
                    Y_Z_sp = (Y_Z_sp + sp.csc_matrix(
                        (np.concatenate([t[2] for t in rf_y_trips]), (np.concatenate([t[0] for t in rf_y_trips]), np.concatenate([t[1] for t in rf_y_trips]))),
                        shape=(nn, nn),
                    )).tocsc()
            elif use_rf_exact_z and has_oblique_h_fc:
                z_rf_gpu_blocks, z_bdiag_packs, rf_y_trips, pdn_z_r, pdn_z_c, pdn_z_v, z_diag_mags = (
                    _build_rf_exact_hx_hy_from_fmm(
                        Fz_list, i_rem_h_fc, fil_net_id, rf_group_list, A_eff_sp, nf,
                        max_sub=eff_sub, max_rf_dofs=9000,
                    )
                )
                Y_Z_sp = sp.csc_matrix((nn, nn), dtype=np.complex128)
                if pdn_z_r:
                    Z_inv_pdn_sp = sp.csc_matrix((np.concatenate(pdn_z_v), (np.concatenate(pdn_z_r), np.concatenate(pdn_z_c))), shape=(nf, nf))
                    Y_Z_sp = (A_eff_sp @ Z_inv_pdn_sp @ A_eff_sp.T).tocsc()
                if rf_y_trips:
                    Y_Z_sp = (Y_Z_sp + sp.csc_matrix(
                        (np.concatenate([t[2] for t in rf_y_trips]), (np.concatenate([t[0] for t in rf_y_trips]), np.concatenate([t[1] for t in rf_y_trips]))),
                        shape=(nn, nn),
                    )).tocsc()
            elif has_oblique_h_fc:
                z_inv_rows, z_inv_cols, z_inv_vals, z_bdiag_packs, z_diag_mags = _build_disjoint_z_bdiag_from_fmm(
                    Fz_list, i_rem_h_fc, nf, eff_sub
                )
                Z_inv_tilde_sp = sp.csc_matrix((np.concatenate(z_inv_vals), (np.concatenate(z_inv_rows), np.concatenate(z_inv_cols))), shape=(nf, nf))
                Y_Z_sp = (A_eff_sp @ Z_inv_tilde_sp @ A_eff_sp.T).tocsc()
            else:
                z_inv_rows, z_inv_cols, z_inv_vals = [], [], []
                for zg, fz, _ in Fz_list:
                    for bi in fz.part.diag_near_indices:
                        m = int(fz.part.n_m[bi]); off = int(fz.part.n_data_off[bi])
                        z_diag_mags.append(np.abs(np.diag(fz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                    (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(fz, zg.orig_indices, max_sub=eff_sub)
                    fz.release_cpu_buffers()
                    z_inv_rows.append(rr); z_inv_cols.append(cc); z_inv_vals.append(vv)
                    z_bdiag_packs.append(gpack)
                Z_inv_tilde_sp = sp.csc_matrix((np.concatenate(z_inv_vals), (np.concatenate(z_inv_rows), np.concatenate(z_inv_cols))), shape=(nf, nf))
                Y_Z_sp = (A_eff_sp @ Z_inv_tilde_sp @ A_eff_sp.T).tocsc()

            p_bdiag_pack = p_cs_pack = p_pdn_pack = None
            p_rf_gpu_blocks, p_diag_mags = [], []
            if use_cell_schur_p:
                Y_P_sp, p_cs_pack, p_diag_mags = _build_p_cell_schur_precond(
                    Fp, p_fmm.is_cell_p, np_g, n_cells, S_sp_aug, max_sub=max(112, eff_p_leaf + 24), cell_hits=cell_schur_hits
                )
                Fp.release_cpu_buffers()
            elif use_rf_exact_p:
                p_rf_gpu_blocks, p_pdn_pack, py_trips, pp_trips, p_diag_mags = _build_rf_exact_from_fmm(
                    Fp, np.arange(np_aug, dtype=np.int32), pan_net_id_aug, rf_group_list, S_sp_aug, max_sub=eff_sub, max_rf_dofs=9000
                )
                Fp.release_cpu_buffers()
                Y_P_sp = sp.csc_matrix((nn, nn), dtype=np.complex128)
                if pp_trips:
                    P_inv_pdn_sp = sp.csc_matrix((np.concatenate([t[2] for t in pp_trips]), (np.concatenate([t[0] for t in pp_trips]), np.concatenate([t[1] for t in pp_trips]))), shape=(np_aug, np_aug))
                    Y_P_sp = (S_sp_aug @ P_inv_pdn_sp @ S_sp_aug.T).tocsc()
                if py_trips:
                    Y_P_sp = (Y_P_sp + sp.csc_matrix((np.concatenate([t[2] for t in py_trips]), (np.concatenate([t[0] for t in py_trips]), np.concatenate([t[1] for t in py_trips]))), shape=(nn, nn))).tocsc()
            else:
                for bi in Fp.part.diag_near_indices:
                    m = int(Fp.part.n_m[bi]); off = int(Fp.part.n_data_off[bi])
                    p_diag_mags.append(np.abs(np.diag(Fp._near_cpu_ref[off:off + m * m].reshape(m, m))))
                (pr, pc, pv), p_bdiag_pack = _build_bdiag_inv_from_hmat(Fp, np.arange(np_aug, dtype=np.int32), max_sub=max(112, eff_p_leaf + 24))
                Fp.release_cpu_buffers()
                P_inv_tilde_sp = sp.csc_matrix((pv, (pr, pc)), shape=(np_aug, np_aug))
                Y_P_sp = (S_sp_aug @ P_inv_tilde_sp @ S_sp_aug.T).tocsc()

            Y_tilde_sp = (Y_Z_sp + (1j * w) * Y_P_sp + Y_stamp_sp).tocsc()
            lu_Y_tilde = _build_nodal_lu(Y_tilde_sp, gpu_dense_max_n=3500)
            t_precond_tot += time.perf_counter() - t_p0

            s_Z = max(float(np.median(np.concatenate(z_diag_mags))) if z_diag_mags else 1.0, 1e-12)
            s_P = max(float(np.median(np.concatenate(p_diag_mags))) if p_diag_mags else 1e15, 1e-12)
            alpha_I = math.sqrt(z0 / s_Z); alpha_Q = math.sqrt(w * z0 / s_P)
            c_I = alpha_I / z0; c_Q = alpha_Q / (w * z0)
            inv_cI = 1.0 / c_I; inv_cQ = 1.0 / c_Q
            jw = 1j * w
            n_eddy = len(near_cells_eddy)

            # Determine inner smoothing flags:
            #  - Cell-Schur inner smoother for low-freq MOM-cell P_aug (exact H-ACA parity!)
            #  - Cross-level near-field P2P smoother whenever loose-quadtree keeps coarse PDN elements in upper levels (X1!)
            has_nonleaf_p = Fp.tree.n_nonleaf_direct > 0
            has_nonleaf_z = any(fz.tree.n_nonleaf_direct > 0 for _, fz, _ in Fz_list)
            do_smooth_p = bool(use_cell_schur_smooth and p_smooth_steps > 0 and (use_cell_schur_p or has_nonleaf_p))
            do_smooth_z = bool(use_cell_schur_smooth and z_smooth_steps > 0 and has_nonleaf_z)
            eff_flexible = do_smooth_p or do_smooth_z

            def _apply_Zf_batch(I_g: cp.ndarray) -> cp.ndarray:
                out = cp.zeros_like(I_g)
                for _, fz, idx_g in Fz_list:
                    out[idx_g] += fz.matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                if K_blk_gpu is not None and U_mag_gpu is not None:
                    out += U_mag_gpu @ (K_blk_gpu @ (UT_mag_gpu @ I_g))
                if M_blks_g is not None and B_eddy_all is not None:
                    nrhs_cur = I_g.shape[1]
                    t_b = (B_eddy_all @ I_g[rf_fil_idx_g]).reshape(n_eddy, 3, nrhs_cur)
                    mt_b = cp.einsum("eij,ejr->eir", M_blks_g, t_b).reshape(3 * n_eddy, nrhs_cur)
                    out[rf_fil_idx_g] += B_eddy_all.T @ mt_b
                return out

            def _apply_Zf_near_batch(I_g: cp.ndarray) -> cp.ndarray:
                out = cp.zeros_like(I_g)
                for _, fz, idx_g in Fz_list:
                    out[idx_g] += fz.near_matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                return out

            def _apply_Paug_batch(Q_g: cp.ndarray) -> cp.ndarray:
                out = Fp.matvec_orig(Q_g)
                if aE_blks_g is not None and E_eddy_all is not None:
                    nrhs_cur = Q_g.shape[1]
                    t_e = (E_eddy_all @ Q_g[rf_pan_idx_g]).reshape(n_eddy, 2, nrhs_cur)
                    at_e = cp.einsum("eij,ejr->eir", aE_blks_g, t_e).reshape(2 * n_eddy, nrhs_cur)
                    out[rf_pan_idx_g] += E_eddy_all.T @ at_e
                return out

            off_Q = nf; off_V = nf + np_aug; N_tot = nf + np_aug + nn

            def _mna_matvec_batch(U_g: cp.ndarray) -> cp.ndarray:
                I_g = U_g[:off_Q] * c_I; Q_g = U_g[off_Q:off_V] * c_Q; V_g = U_g[off_V:]
                Y = cp.empty_like(U_g)
                Y[:off_Q] = alpha_I * (_apply_Zf_batch(I_g) - AT_eff_gpu @ V_g)
                Y[off_Q:off_V] = alpha_Q * (_apply_Paug_batch(Q_g) - ST_gpu_aug @ V_g)
                Y[off_V:] = z0 * (A_eff_gpu @ I_g + jw * (S_gpu_aug @ Q_g) + Y_stamp_gpu @ V_g)
                return Y

            def _apply_Z_pre_batch(R_I: cp.ndarray) -> cp.ndarray:
                out = cp.zeros_like(R_I)
                if use_rf_exact_z:
                    for g_idx_g, inv_g, is_fp32 in z_rf_gpu_blocks:
                        if is_fp32:
                            out[g_idx_g] = (inv_g @ R_I[g_idx_g].astype(cp.complex64)).astype(cp.complex128)
                        else:
                            out[g_idx_g] = inv_g @ R_I[g_idx_g]
                    for pk in z_pdn_packs:
                        _apply_bdiag_indexed_gpu(pk, R_I, out)
                    for gpack in z_bdiag_packs:
                        idx_g = gpack["orig_map_g"]
                        out[idx_g] = _apply_bdiag_gpu(gpack, cp.ascontiguousarray(R_I[idx_g]))
                else:
                    for gpack in z_bdiag_packs:
                        idx_g = gpack["orig_map_g"]
                        out[idx_g] = _apply_bdiag_gpu(gpack, cp.ascontiguousarray(R_I[idx_g]))
                return out

            def _apply_P_cs_once(X_Q: cp.ndarray) -> cp.ndarray:
                xp = X_Q[:np_g]; xc = X_Q[np_g:]
                yp0 = _apply_bdiag_indexed_gpu(p_cs_pack["ppp_bdiag_pack"], xp)
                yc = p_cs_pack["S_cc_inv_g"] @ (xc - p_cs_pack["WT_pc_g"] @ xp)
                out = cp.empty_like(X_Q)
                out[:np_g] = yp0 - p_cs_pack["W_pc_g"] @ yc
                out[np_g:] = yc
                return out

            def _apply_P_pre_batch(R_Q: cp.ndarray) -> cp.ndarray:
                if use_cell_schur_p:
                    return _apply_P_cs_once(R_Q)
                if use_rf_exact_p:
                    out = cp.zeros_like(R_Q)
                    for g_idx_g, inv_g, is_fp32 in p_rf_gpu_blocks:
                        if is_fp32:
                            out[g_idx_g] = (inv_g @ R_Q[g_idx_g].astype(cp.complex64)).astype(cp.complex128)
                        else:
                            out[g_idx_g] = inv_g @ R_Q[g_idx_g]
                    if p_pdn_pack is not None:
                        _apply_bdiag_indexed_gpu(p_pdn_pack, R_Q, out)
                    return out
                return _apply_bdiag_gpu(p_bdiag_pack, R_Q)

            def _apply_P_smooth(R_Q: cp.ndarray) -> cp.ndarray:
                sol, _, _ = _batched_right_gmres_fp64(
                    Fp.near_matvec_orig, _apply_P_pre_batch, R_Q,
                    tol=2e-2, restart=int(p_smooth_steps), max_restarts=1, flexible=False,
                )
                return sol

            def _apply_Z_smooth(R_I: cp.ndarray) -> cp.ndarray:
                sol, _, _ = _batched_right_gmres_fp64(
                    _apply_Zf_near_batch, _apply_Z_pre_batch, R_I,
                    tol=5e-2, restart=int(z_smooth_steps), max_restarts=1, flexible=False,
                )
                return sol

            def _mna_precond_batch(R_g: cp.ndarray) -> cp.ndarray:
                R_I = R_g[:off_Q] * (1.0 / alpha_I)
                R_Q = R_g[off_Q:off_V] * (1.0 / alpha_Q)
                R_V = R_g[off_V:] * (1.0 / z0)
                I0 = _apply_Z_pre_batch(R_I)
                Q0 = _apply_P_pre_batch(R_Q)
                rhs_V_g = R_V - A_eff_gpu @ I0 - jw * (S_gpu_aug @ Q0)
                V_g = lu_Y_tilde.solve_gpu(rhs_V_g)
                if do_smooth_z:
                    I_sol = _apply_Z_smooth(R_I + AT_eff_gpu @ V_g)
                else:
                    I_sol = I0 + _apply_Z_pre_batch(AT_eff_gpu @ V_g)
                if do_smooth_p:
                    Q_sol = _apply_P_smooth(R_Q + ST_gpu_aug @ V_g)
                else:
                    Q_sol = Q0 + _apply_P_pre_batch(ST_gpu_aug @ V_g)
                X_out = cp.empty_like(R_g)
                X_out[:off_Q] = I_sol * inv_cI
                X_out[off_Q:off_V] = Q_sol * inv_cQ
                X_out[off_V:] = V_g
                return X_out

            B_g = cp.zeros((N_tot, n_ports), dtype=cp.complex128)
            B_g[off_V:] = cp.asarray(2.0 * E_ports)
            X0_g = None
            if warm_cache:
                _, wI, wQ, wV = min(warm_cache, key=lambda rec: abs(rec[0] - freq))
                X0_g = cp.empty((N_tot, n_ports), dtype=cp.complex128)
                X0_g[:off_Q] = cp.asarray(wI) * inv_cI
                X0_g[off_Q:off_V] = cp.asarray(wQ) * inv_cQ
                X0_g[off_V:] = cp.asarray(wV)

            t_g0 = time.perf_counter()
            if record_convergence:
                X_sol_g, nit, frel, hist = _right_gmres_trace_fp64(
                    _mna_matvec_batch, _mna_precond_batch, B_g,
                    tol=gmres_tol, restart=gmres_restart, max_restarts=8,
                    X0_g=X0_g, flexible=eff_flexible,
                )
                gmres_histories[round(freq / 1e9, 4)] = hist
            elif use_block_gmres and n_ports >= 2:
                fc_max_blk = max(gmres_restart, 90) if N_tot <= 60000 else max(gmres_restart, 60)
                fc_max_mb = 450.0 if N_tot <= 80000 else 1200.0
                X_sol_g, nit, frel = _batched_block_gmres_fp64(
                    _mna_matvec_batch, _mna_precond_batch, B_g,
                    tol=gmres_tol, max_block_steps=fc_max_blk, max_restarts=5,
                    max_krylov_mb=fc_max_mb, X0_g=X0_g, flexible=eff_flexible, check_every=5,
                )
                _conv_thr_fcf = max(float(gmres_tol), 1e-12)
                if (not math.isfinite(float(frel))) or float(frel) > _conv_thr_fcf or (not bool(cp.all(cp.isfinite(X_sol_g)))):
                    _x0_fb = X_sol_g if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol_g)))) else X0_g
                    if n_ports >= 4 and math.isfinite(float(frel)) and float(frel) < 0.05:
                        X_sol_g, nit_c, frel = _batched_block_gmres_fp64(
                            _mna_matvec_batch, _mna_precond_batch, B_g,
                            tol=gmres_tol, max_block_steps=fc_max_blk, max_restarts=6,
                            max_krylov_mb=fc_max_mb, X0_g=_x0_fb, flexible=eff_flexible, check_every=5,
                        )
                        nit += int(nit_c)
                    if (not math.isfinite(float(frel))) or float(frel) > _conv_thr_fcf or (not bool(cp.all(cp.isfinite(X_sol_g)))):
                        _x0_fb2 = X_sol_g if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol_g)))) else X0_g
                        for _, fz, _ in Fz_list:
                            fz.release_work_buffers()
                        Fp.release_work_buffers()
                        mempool.free_all_blocks()
                        X_sol_g, nit_r, frel = _batched_right_gmres_fp64(
                            _mna_matvec_batch, _mna_precond_batch, B_g,
                            tol=gmres_tol, restart=max(50, gmres_restart), max_restarts=10,
                            X0_g=_x0_fb2, flexible=eff_flexible, max_krylov_mb=min(1800.0, fc_max_mb * 1.5),
                        )
                        nit += int(nit_r)
            else:
                X_sol_g, nit, frel = _batched_right_gmres_fp64(
                    _mna_matvec_batch, _mna_precond_batch, B_g,
                    tol=gmres_tol, restart=gmres_restart, max_restarts=10,
                    X0_g=X0_g, flexible=eff_flexible, max_krylov_mb=1500.0,
                )
            cp.cuda.Stream.null.synchronize()
            t_gmres_tot += time.perf_counter() - t_g0
            gmres_iters_list.append(int(nit)); gmres_res_list.append(float(frel))

            sol_I = cp.asnumpy(X_sol_g[:off_Q]) * c_I
            sol_Q = cp.asnumpy(X_sol_g[off_Q:off_V]) * c_Q
            sol_V = cp.asnumpy(X_sol_g[off_V:])
            if math.isfinite(float(frel)) and float(frel) < 1e-2 and np.all(np.isfinite(sol_V)):
                warm_cache.append((freq, sol_I, sol_Q, sol_V))
                if len(warm_cache) > 4:
                    warm_cache.pop(0)
            Sp = E_ports.T @ sol_V - I_p
            if not bool(np.all(np.isfinite(Sp))):
                raise FloatingPointError(f"Full-chip FMM solve produced non-finite S-matrix at f={freq/1e9:.3f} GHz (res={frel}).")
            if (not math.isfinite(float(frel))) or float(frel) > max(float(gmres_tol), 1e-12):
                _msg_fcf = (
                    f"solve_fullchip_fmm: GMRES did not reach target tolerance at f={freq/1e9:.3f} GHz "
                    f"(res={frel:.3e}, tol={gmres_tol:.1e}, iters={nit})."
                )
                if raise_on_nonconvergence:
                    raise RuntimeError(_msg_fcf)
                warnings.warn(_msg_fcf, RuntimeWarning, stacklevel=2)
            from .postprocess import compute_raw_sparam_metrics
            rm_f = compute_raw_sparam_metrics(Sp)
            raw_rec_rel_list.append(rm_f["rec_raw_max"])
            raw_rec_abs_list.append(rm_f["rec_raw_abs"])
            raw_sv_list.append(rm_f["sv_raw_max"])
            S_batch[fi] = Sp if (afs and n_f > 6) else (0.5 * (Sp + Sp.T))

            _poll_vram()
            global_peak_vram_bytes = max(global_peak_vram_bytes, int(mempool.used_bytes()), int(mempool.total_bytes()))
            if verbose:
                sv_f = float(np.max(np.linalg.svd(S_batch[fi], compute_uv=False)))
                print(
                    f"[FullChip-FMM-v2] f={freq/1e9:5.1f} GHz | it={nit:3d} res={frel:.2e} | "
                    f"sm=({int(do_smooth_p)},{int(do_smooth_z)}) | op={(z_vram+Fp.vram_bytes)/1e6:.1f} MB | sv={sv_f:.6f}",
                    flush=True,
                )
            del _mna_matvec_batch, _mna_precond_batch
            del Fz_list, Fp, z_bdiag_packs, z_rf_gpu_blocks, z_pdn_packs, lu_Y_tilde
            del p_bdiag_pack, p_cs_pack, p_rf_gpu_blocks, p_pdn_pack, X_sol_g, B_g, X0_g
            gc.collect()
            mempool.free_all_blocks()
        return S_batch

    afs_info: Optional[Dict[str, Any]] = None
    if afs and n_f > 6:
        akw = dict(afs_kw or {})
        akw.setdefault("tol", 1e-3)
        akw.setdefault("min_samples", 6)
        akw.setdefault("max_samples", 24)
        akw.setdefault("verbose", verbose)
        afs_res = adaptive_frequency_sweep(
            lambda f_hz: _solve_fc_batch(np.array([f_hz], dtype=np.float64))[0],
            freqs_hz,
            solve_batch_freq=_solve_fc_batch,
            **akw,
        )
        S_out = afs_res["S"]
        afs_info = {k: v for k, v in afs_res.items() if k not in ("S", "sampled_S", "est_err_curve", "poles_hz", "freqs_hz")}
        afs_info["sampled_freqs_ghz"] = [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]]
    else:
        S_out = _solve_fc_batch(freqs_hz)

    sv_max = max(float(np.max(np.linalg.svd(S_out[k], compute_uv=False))) for k in range(n_f))
    sv_raw_max = max(raw_sv_list) if raw_sv_list else sv_max
    rec_raw_max = max(raw_rec_rel_list) if raw_rec_rel_list else 0.0
    rec_raw_abs = max(raw_rec_abs_list) if raw_rec_abs_list else 0.0
    if afs_info is not None:
        sv_raw_max = float(afs_info.get("sv_raw_max", sv_raw_max))
        rec_raw_max = max(rec_raw_max, float(afs_info.get("rec_raw_max", 0.0)))
        rec_raw_abs = max(rec_raw_abs, float(afs_info.get("rec_raw_abs", 0.0)))
    gmres_converged_fc = all(
        math.isfinite(float(r)) and float(r) <= max(float(gmres_tol), 1e-12)
        for r in gmres_res_list
    )
    t_all = time.perf_counter() - t_total
    out: Dict[str, Any] = {
        "S": S_out, "freqs_hz": freqs_hz,
        "n_cells": n_cells, "n_archs": n_archs,
        "n_nodes": nn, "n_filaments": nf, "n_panels": np_g, "n_ports": n_ports,
        "p_ord": int(eff_p_ord), "p_ord_used": int(eff_p_ord),
        "kh_max": round(float(kh_max_fc), 4),
        "max_cheb_u": round(float(max_cheb_u_fc), 4),
        "op_err_est": float(op_err_est_max),
        "n_x_clamped": int(n_x_clamped_tot),
        "gmres_tol": float(gmres_tol),
        "gmres_converged": bool(gmres_converged_fc),
        "m2l_svd_tol": float(m2l_svd_tol),
        "m2l_svd_stats": m2l_svd_last_stats,
        "use_cell_schur_smooth": bool(use_cell_schur_smooth),
        "n_exact_freqs": len(gmres_iters_list),
        "gmres_iters": gmres_iters_list,
        "gmres_res_list": gmres_res_list,
        "gmres_avg_iter": round(float(np.mean([x for x in gmres_iters_list if x > 0] or [0])), 2),
        "gmres_max_iter": max(gmres_iters_list) if gmres_iters_list else 0,
        "gmres_max_res": max(gmres_res_list) if gmres_res_list else 0.0,
        "fmm_vram_mb": round(fmm_vram_peak / 1e6, 2),
        "peak_vram_gb": round(peak_vram_bytes / (1024.0 ** 3), 4),
        "global_peak_vram_gb": round(global_peak_vram_bytes / (1024.0 ** 3), 4),
        "sv_max": float(sv_max),
        "sv_raw_max": float(sv_raw_max),
        "rec_max": float(rec_raw_max),
        "rec_raw_max": float(rec_raw_max),
        "rec_raw_abs": float(rec_raw_abs),
        "max_reciprocity": float(rec_raw_max),
        "n_clamped": int(afs_info.get("n_clamped", 0)) if afs_info else 0,
        "time_unit_extract_s": round(t_unit, 3),
        "time_gmesh_s": round(t_gmesh, 3),
        "time_fmm_static_s": round(t_fstatic, 3),
        "time_green_s": round(t_green, 3),
        "time_fmm_asm_s": round(t_fmm_tot, 3),
        "time_precond_s": round(t_precond_tot, 3),
        "time_gmres_s": round(t_gmres_tot, 3),
        "time_total_s": round(t_all, 3),
        "wall_s": round(t_all, 3),
    }
    if afs_info is not None:
        out["sv_interp_raw_max"] = float(afs_info.get("sv_interp_raw_max", sv_raw_max))
        out["afs_info"] = afs_info
    if record_convergence:
        out["gmres_res_history"] = gmres_histories
    return out
