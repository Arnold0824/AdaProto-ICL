r"""DB-Proto: Training-Free Debiased Multi-Prototype Visual Matching (Module 1).

Implements strictly 0-gradient, support-set-only:
  1. Mask-weighted foreground dense feature pooling (`pool_mask_weighted_features`)
  2. Support-only Ledoit-Wolf shrinkage covariance whitening (`\Sigma_S^{-1/2}`)
  3. Per-class multi-prototype spherical k-means (`P_c^+`, auto-capped at K for 1-shot)
  4. Out-of-box high-response hard-negative background bank (`P^-`, IoU < 0.10)
  5. Ternary contrastive visual discrimination score:
       s_vis(b, c) = max_m <f_tilde, p_{c,m}^+>
                   - lambda_bg    * max_j <f_tilde, p_j^->
                   - lambda_inter * max_{c' != c, m} <f_tilde, p_{c',m}^+>

ZERO TEST LEAKAGE GUARANTEE:
  All whitening statistics (\mu_S, \Sigma_S), positive sub-prototypes (P_c^+),
  and hard-negative background vectors (P^-) are fitted EXCLUSIVELY on support set S.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class DBProtoConfig:
    num_sub_prototypes: int = 3
    shrinkage_alpha: float = 0.50
    whitening_mode: str = "within_class"  # "within_class" | "center_only" | "total"
    lambda_bg: float = 0.35
    lambda_inter: float = 0.20
    eig_floor: float = 1e-5
    kmeans_iters: int = 20
    seed: int = 20261215
    # Ablation switches (for A5 sub-ablations)
    use_whitening: bool = True
    use_hard_neg: bool = True
    use_inter_class: bool = True
    use_multi_proto: bool = True
    # Positive-Unlabeled (PU) sparse-annotation guard for K-shot hard-negative mining
    pu_filter_hard_neg: bool = True
    pu_proto_sim_ratio: float = 0.80
    pu_sim_floor: float = 0.25
    pu_sim_ceil: float = 0.85


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norms, eps)


def pool_mask_weighted_features(
    patch_grid: np.ndarray,
    box_xyxy: Sequence[float],
    image_size_wh: Tuple[int, int],
    binary_mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Pool dense ViT patch features [Hp, Wp, D] within box_xyxy, weighted by foreground mask.

    If `binary_mask` [H, W] (or [Hp, Wp]) is provided, pixels inside both the box and the
    foreground mask are weighted heavily, stripping rectangular corner background pollution.
    Falls back cleanly to box-interior bilinear/area pooling if the mask is empty or None.
    """
    grid = np.asarray(patch_grid, dtype=np.float32)
    if grid.ndim != 3:
        raise ValueError(f"Expected patch_grid [Hp, Wp, D], got shape {grid.shape}")
    hp, wp, dim = grid.shape
    img_w, img_h = max(1, int(image_size_wh[0])), max(1, int(image_size_wh[1]))

    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    gx1 = int(np.floor(np.clip(x1 / img_w * wp, 0, wp - 1)))
    gy1 = int(np.floor(np.clip(y1 / img_h * hp, 0, hp - 1)))
    gx2 = int(np.ceil(np.clip(x2 / img_w * wp, gx1 + 1, wp)))
    gy2 = int(np.ceil(np.clip(y2 / img_h * hp, gy1 + 1, hp)))

    roi = grid[gy1:gy2, gx1:gx2, :]  # [rh, rw, D]
    rh, rw, _ = roi.shape

    weights = np.ones((rh, rw), dtype=np.float32)
    if binary_mask is not None:
        mask = np.asarray(binary_mask, dtype=np.float32)
        if mask.shape == (hp, wp):
            sub_mask = mask[gy1:gy2, gx1:gx2]
        else:
            # Downsample full-resolution mask to [Hp, Wp] by block-averaging or nearest resize
            mh, mw = mask.shape[:2]
            ys = np.clip(
                np.round(np.linspace(y1 / img_h * (mh - 1), y2 / img_h * (mh - 1), rh)).astype(int),
                0,
                mh - 1,
            )
            xs = np.clip(
                np.round(np.linspace(x1 / img_w * (mw - 1), x2 / img_w * (mw - 1), rw)).astype(int),
                0,
                mw - 1,
            )
            sub_mask = mask[np.ix_(ys, xs)]
        if float(sub_mask.sum()) > eps:
            weights = np.clip(sub_mask, 0.0, 1.0)

    w_sum = float(weights.sum())
    if w_sum <= eps:
        pooled = roi.reshape(-1, dim).mean(axis=0)
    else:
        pooled = (roi * weights[:, :, None]).reshape(-1, dim).sum(axis=0) / w_sum

    return l2_normalize(pooled, axis=-1).astype(np.float32)


def _spherical_kmeans(
    features: np.ndarray,
    num_clusters: int,
    max_iters: int = 20,
    seed: int = 20261215,
) -> np.ndarray:
    """Deterministic spherical (cosine) k-means clustering returning unit-norm centroids [K, D]."""
    x = l2_normalize(np.asarray(features, dtype=np.float32), axis=-1)
    n, d = x.shape
    if n == 0:
        return np.zeros((0, d), dtype=np.float32)
    k = max(1, min(int(num_clusters), n))
    if k == 1:
        return l2_normalize(x.mean(axis=0, keepdims=True), axis=-1)
    if k == n:
        return x.copy()

    rng = np.random.default_rng(seed)
    # Deterministic k-means++ style farthest-cosine initialization
    centroids = np.empty((k, d), dtype=np.float32)
    first_idx = int(rng.integers(0, n))
    centroids[0] = x[first_idx]
    for c_idx in range(1, k):
        sims = x @ centroids[:c_idx].T  # [N, c_idx]
        max_sim = sims.max(axis=1)
        dists = np.maximum(0.0, 1.0 - max_sim)
        if float(dists.sum()) <= 1e-8:
            pick = int(rng.integers(0, n))
        else:
            pick = int(np.argmax(dists))
        centroids[c_idx] = x[pick]

    for _ in range(max_iters):
        sims = x @ centroids.T  # [N, K]
        assign = np.argmax(sims, axis=1)
        new_centroids = centroids.copy()
        for c_idx in range(k):
            mask = assign == c_idx
            if np.any(mask):
                new_centroids[c_idx] = l2_normalize(x[mask].mean(axis=0), axis=-1)
        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=-1)))
        centroids = new_centroids
        if shift < 1e-5:
            break

    return l2_normalize(centroids, axis=-1)


class DBProtoBank:
    """Support-only Debiased Dense Prototype Bank with Ledoit-Wolf Shrinkage Whitening."""

    def __init__(self, config: Optional[DBProtoConfig] = None) -> None:
        self.cfg = config or DBProtoConfig()
        self.dim: int = 0
        self.mean_: Optional[np.ndarray] = None
        self.whiten_mat_: Optional[np.ndarray] = None  # Sigma_S^{-1/2} [D, D]
        self.class_ids_: List[int] = []
        self.pos_protos_: Dict[int, np.ndarray] = {}  # cid -> [M_c, D] unit vectors
        self.neg_protos_: np.ndarray = np.zeros((0, 1), dtype=np.float32)  # [N_bg, D]
        self.is_fitted_: bool = False

    def _fit_whitening(
        self,
        support_all: np.ndarray,
        centered_residuals: Optional[np.ndarray] = None,
    ) -> None:
        """Fit domain centering + shrinkage covariance whitening strictly on support features F_S.

        Modes:
          - `within_class` (default): subtracts domain mean mu_S and whitens using shrunk
            within-class covariance Sigma_W (Fisher/LDA geometry), suppressing domain-shared
            nuisance directions WITHOUT crushing between-class discriminative separation.
          - `center_only`: subtracts domain mean mu_S and L2-normalizes (zero covariance inversion).
          - `total`: classic ZCA shrinkage whitening on total covariance Sigma_S.
        """
        x = np.asarray(support_all, dtype=np.float64)
        n, d = x.shape
        self.dim = d
        self.mean_ = x.mean(axis=0).astype(np.float64)
        self._whiten_lowrank_ = None
        self.whiten_mat_ = None

        if not self.cfg.use_whitening or n < 2 or self.cfg.whitening_mode == "center_only":
            return

        if centered_residuals is not None and centered_residuals.shape[0] >= 2:
            xc = np.asarray(centered_residuals, dtype=np.float64)
        else:
            xc = x - self.mean_[None, :]
        nw = xc.shape[0]
        alpha = float(np.clip(self.cfg.shrinkage_alpha, 1e-4, 1.0))

        denom = float(max(1, nw - 1))
        trace_cov = float(np.sum(xc * xc) / denom)
        iso_var = max(self.cfg.eig_floor, trace_cov / float(d))

        if nw < d:
            # Exact dual-space formula for Sigma = (1-a) (Xc^T Xc)/(nw-1) + a*iso_var*I_d:
            # Avoids O(D^3) eigendecomposition on D=4096 when support has N=20..300 vectors!
            gram = (xc @ xc.T) / denom  # [nw, nw] symmetric PSD
            evals, evecs = np.linalg.eigh(gram)
            evals = np.maximum(evals, 0.0)
            pos_mask = evals > 1e-10
            if not np.any(pos_mask):
                return
            evals_pos = evals[pos_mask]
            evecs_pos = evecs[:, pos_mask]
            u_basis = (xc.T @ evecs_pos) / np.sqrt(denom * evals_pos)[None, :]  # [D, r]

            base_inv_sqrt = max(alpha * iso_var, self.cfg.eig_floor) ** (-0.5)
            shrunk_evals = (1.0 - alpha) * evals_pos + alpha * iso_var
            shrunk_inv_sqrt = np.maximum(shrunk_evals, self.cfg.eig_floor) ** (-0.5)
            delta = shrunk_inv_sqrt - base_inv_sqrt  # [r]

            self._whiten_lowrank_ = (
                float(base_inv_sqrt),
                u_basis.astype(np.float32),
                delta.astype(np.float32),
            )
            self.whiten_mat_ = None
        else:
            cov = (xc.T @ xc) / denom
            sigma = (1.0 - alpha) * cov + alpha * iso_var * np.eye(d, dtype=np.float64)
            evals, evecs = np.linalg.eigh(sigma)
            evals = np.maximum(evals, self.cfg.eig_floor)
            inv_sqrt = (evecs * (evals ** -0.5)[None, :]) @ evecs.T
            self.whiten_mat_ = inv_sqrt.astype(np.float32)
            self._whiten_lowrank_ = None

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply support-fitted shrinkage whitening and L2 normalization."""
        x = np.asarray(features, dtype=np.float32)
        if x.size == 0:
            return x.reshape(0, self.dim)
        was_1d = x.ndim == 1
        if was_1d:
            x = x[None, :]

        if not self.cfg.use_whitening or self.mean_ is None:
            out = l2_normalize(x, axis=-1)
            return out[0] if was_1d else out

        xc = x - self.mean_.astype(np.float32)[None, :]
        if getattr(self, "_whiten_lowrank_", None) is not None:
            base_s, u_basis, delta = self._whiten_lowrank_
            # (base_s * I + U diag(delta) U^T) xc^T -> base_s * xc + ((xc @ U) * delta) @ U^T
            proj = xc @ u_basis  # [B, r]
            xw = base_s * xc + (proj * delta[None, :]) @ u_basis.T
        elif self.whiten_mat_ is not None:
            xw = xc @ self.whiten_mat_.T
        else:
            xw = xc

        out = l2_normalize(xw, axis=-1).astype(np.float32)
        return out[0] if was_1d else out

    def fit(
        self,
        support_pos_by_class: Dict[int, np.ndarray],
        support_hard_neg: Optional[np.ndarray] = None,
    ) -> "DBProtoBank":
        """Fit DB-Proto bank strictly from support-set foreground and background features."""
        valid_pos: Dict[int, np.ndarray] = {}
        all_blocks: List[np.ndarray] = []

        for cid in sorted(support_pos_by_class.keys()):
            arr = np.asarray(support_pos_by_class[cid], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.shape[0] == 0:
                continue
            arr = l2_normalize(arr, axis=-1)
            valid_pos[int(cid)] = arr
            all_blocks.append(arr)

        if not all_blocks:
            raise ValueError("DBProtoBank.fit() requires at least one support positive feature.")

        neg_arr: Optional[np.ndarray] = None
        if support_hard_neg is not None:
            tmp = np.asarray(support_hard_neg, dtype=np.float32)
            if tmp.ndim == 1 and tmp.size > 0:
                tmp = tmp[None, :]
            if tmp.ndim == 2 and tmp.shape[0] > 0:
                neg_arr = l2_normalize(tmp, axis=-1)
                all_blocks.append(neg_arr)

        support_all = np.concatenate(all_blocks, axis=0)
        within_res: Optional[np.ndarray] = None
        if self.cfg.whitening_mode == "within_class":
            res_blocks: List[np.ndarray] = []
            for p_arr in valid_pos.values():
                if p_arr.shape[0] >= 2:
                    res_blocks.append(p_arr - p_arr.mean(axis=0, keepdims=True))
            if res_blocks:
                within_res = np.concatenate(res_blocks, axis=0)
        self._whiten_lowrank_ = None
        self._fit_whitening(support_all, centered_residuals=within_res)

        # Build whitened per-class sub-prototypes P_c^+
        self.class_ids_ = sorted(valid_pos.keys())
        self.pos_protos_ = {}
        m_cap = self.cfg.num_sub_prototypes if self.cfg.use_multi_proto else 1

        pos_proto_all: List[np.ndarray] = []
        pos_to_proto_sims: List[float] = []
        for idx, cid in enumerate(self.class_ids_):
            w_feats = self.transform(valid_pos[cid])
            protos_c = _spherical_kmeans(
                w_feats,
                num_clusters=m_cap,
                max_iters=self.cfg.kmeans_iters,
                seed=self.cfg.seed + idx,
            )
            self.pos_protos_[cid] = protos_c
            pos_proto_all.append(protos_c)
            if w_feats.shape[0] >= 2:
                # LOO mean-prototype similarity per support positive (noise-averaged & unbiased)
                s_sum = w_feats.sum(axis=0, keepdims=True)
                loo_mean = l2_normalize(s_sum - w_feats, axis=-1)
                loo_sims = np.sum(w_feats * loo_mean, axis=-1)
                pos_to_proto_sims.extend(loo_sims.tolist())

        # Build whitened hard-negative bank P^- with post-whitening Positive-Unlabeled (PU) guard
        self.pu_sim_threshold_: float = float(self.cfg.pu_sim_ceil)
        self.pu_filtered_neg_count_: int = 0
        if self.cfg.use_hard_neg and neg_arr is not None and neg_arr.shape[0] > 0:
            w_neg = self.transform(neg_arr)
            if self.cfg.pu_filter_hard_neg and pos_proto_all:
                all_p = np.concatenate(pos_proto_all, axis=0)
                if pos_to_proto_sims:
                    tau_pu = float(np.median(pos_to_proto_sims)) * float(self.cfg.pu_proto_sim_ratio)
                else:
                    tau_pu = 0.65
                tau_pu = float(np.clip(tau_pu, self.cfg.pu_sim_floor, self.cfg.pu_sim_ceil))
                self.pu_sim_threshold_ = tau_pu
                max_pos_sim = (w_neg @ all_p.T).max(axis=1)
                keep_bg = max_pos_sim < tau_pu
                self.pu_filtered_neg_count_ = int(np.sum(~keep_bg))
                w_neg = w_neg[keep_bg]
            self.neg_protos_ = w_neg if w_neg.shape[0] > 0 else np.zeros((0, self.dim), dtype=np.float32)
        else:
            self.neg_protos_ = np.zeros((0, self.dim), dtype=np.float32)

        self.is_fitted_ = True
        return self

    def score_all_classes(self, query_features: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """Compute ternary contrastive visual scores [N, C] for query candidate features.

        Returns:
            scores: float32 array [N, C] aligned to `class_ids`
            class_ids: sorted list of class IDs of length C
        """
        if not self.is_fitted_:
            raise RuntimeError("DBProtoBank must be fitted before calling score_all_classes().")

        q = self.transform(query_features)
        if q.ndim == 1:
            q = q[None, :]
        n = q.shape[0]
        num_c = len(self.class_ids_)
        if n == 0:
            return np.zeros((0, num_c), dtype=np.float32), list(self.class_ids_)

        # 1) Per-class max positive prototype similarity [N, C]
        pos_sims = np.empty((n, num_c), dtype=np.float32)
        for j, cid in enumerate(self.class_ids_):
            p_c = self.pos_protos_[cid]  # [M_c, D]
            pos_sims[:, j] = (q @ p_c.T).max(axis=1)

        # 2) Hard-negative background penalty [N, 1]
        if self.cfg.use_hard_neg and self.neg_protos_.shape[0] > 0 and self.cfg.lambda_bg > 0.0:
            bg_max = (q @ self.neg_protos_.T).max(axis=1, keepdims=True)
        else:
            bg_max = np.zeros((n, 1), dtype=np.float32)

        # 3) Inter-class confusion penalty: max_{c' != c} pos_sims[:, c']
        if self.cfg.use_inter_class and num_c > 1 and self.cfg.lambda_inter > 0.0:
            inter_max = np.empty((n, num_c), dtype=np.float32)
            for j in range(num_c):
                other_cols = [k for k in range(num_c) if k != j]
                inter_max[:, j] = pos_sims[:, other_cols].max(axis=1)
        else:
            inter_max = np.zeros((n, num_c), dtype=np.float32)

        ternary = (
            pos_sims
            - float(self.cfg.lambda_bg if self.cfg.use_hard_neg else 0.0) * bg_max
            - float(self.cfg.lambda_inter if self.cfg.use_inter_class else 0.0) * inter_max
        )
        return ternary.astype(np.float32), list(self.class_ids_)

    def score_box_class_pairs(
        self,
        query_features: np.ndarray,
        category_ids: Sequence[int],
    ) -> np.ndarray:
        """Compute per-box score for its assigned category_id [N]."""
        all_scores, class_ids = self.score_all_classes(query_features)
        cid2col = {cid: j for j, cid in enumerate(class_ids)}
        out = np.zeros((len(category_ids),), dtype=np.float32)
        for i, cid in enumerate(category_ids):
            col = cid2col.get(int(cid))
            if col is not None:
                out[i] = all_scores[i, col]
            else:
                out[i] = -1.0
        return out
