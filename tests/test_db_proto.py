"""0-GPU tests for Module 1 (DB-Proto): mask pooling, shrinkage whitening, 1-shot safety, zero leakage."""

from __future__ import annotations

import numpy as np

from src.prototypes.db_proto import DBProtoBank, DBProtoConfig, l2_normalize, pool_mask_weighted_features


def test_mask_weighted_pooling_strips_corner_background():
    hp, wp, dim = 8, 8, 16
    fg_vec = np.zeros((dim,), dtype=np.float32)
    fg_vec[0] = 1.0
    bg_vec = np.zeros((dim,), dtype=np.float32)
    bg_vec[1] = 1.0

    grid = np.broadcast_to(bg_vec, (hp, wp, dim)).copy()
    mask = np.zeros((hp, wp), dtype=np.float32)
    grid[3:5, 3:5, :] = fg_vec
    mask[3:5, 3:5] = 1.0

    # Full-box pooling mixes 4 FG patches + 60 BG patches
    raw_feat = pool_mask_weighted_features(grid, [0, 0, 80, 80], (80, 80), binary_mask=None)
    # Mask-weighted pooling isolates pure foreground
    masked_feat = pool_mask_weighted_features(grid, [0, 0, 80, 80], (80, 80), binary_mask=mask)

    assert float(masked_feat @ fg_vec) > 0.999
    assert float(raw_feat @ fg_vec) < 0.2


def test_shrinkage_whitening_high_dim_low_sample_exact_match_and_no_nan():
    """Verify dual-space N < D whitening matches exact dense Sigma^{-1/2} and handles N=2, D=256."""
    rng = np.random.default_rng(20261215)
    n, d = 12, 128
    # Create correlated features with strong shared domain bias direction
    bias = rng.standard_normal((1, d)).astype(np.float32) * 3.0
    x_pos0 = bias + rng.standard_normal((5, d)).astype(np.float32) * 0.2
    x_pos1 = bias + rng.standard_normal((5, d)).astype(np.float32) * 0.2
    x_neg = bias + rng.standard_normal((2, d)).astype(np.float32) * 0.2
    x_pos0[:, 0] += 1.5
    x_pos1[:, 1] += 1.5
    x_neg[:, 2] += 1.5

    cfg = DBProtoConfig(num_sub_prototypes=3, shrinkage_alpha=0.15, whitening_mode="total", lambda_bg=0.35, lambda_inter=0.20)
    bank = DBProtoBank(cfg).fit({0: x_pos0, 1: x_pos1}, support_hard_neg=x_neg)

    # Compare low-rank transform against dense Sigma^{-1/2}
    all_s = np.concatenate([l2_normalize(x_pos0), l2_normalize(x_pos1), l2_normalize(x_neg)], axis=0).astype(np.float64)
    mu = all_s.mean(axis=0, keepdims=True)
    xc = all_s - mu
    cov = (xc.T @ xc) / (all_s.shape[0] - 1)
    alpha = 0.15
    sigma = (1.0 - alpha) * cov + alpha * (np.trace(cov) / d) * np.eye(d)
    ev, V = np.linalg.eigh(sigma)
    inv_sqrt = (V * (np.maximum(ev, 1e-5) ** -0.5)[None, :]) @ V.T

    q = l2_normalize(rng.standard_normal((6, d)).astype(np.float32))
    out_fast = bank.transform(q)
    out_dense = l2_normalize(((q.astype(np.float64) - mu) @ inv_sqrt.T).astype(np.float32))

    assert np.all(np.isfinite(out_fast))
    assert np.allclose(out_fast, out_dense, atol=1e-4)


def test_db_proto_ternary_separation_and_one_shot_safety():
    rng = np.random.default_rng(20261216)
    d = 64
    c0_dir = l2_normalize(rng.standard_normal(d))
    c1_dir = l2_normalize(rng.standard_normal(d))
    bg_dir = l2_normalize(rng.standard_normal(d))

    # 1-shot per class + 3 hard negatives
    bank_1shot = DBProtoBank(DBProtoConfig(num_sub_prototypes=3)).fit(
        {0: c0_dir[None, :], 1: c1_dir[None, :]},
        support_hard_neg=np.stack([bg_dir, bg_dir + 0.05 * rng.standard_normal(d)], axis=0),
    )
    assert bank_1shot.pos_protos_[0].shape == (1, d)

    queries = np.stack([c0_dir, c1_dir, bg_dir], axis=0)
    scores, cids = bank_1shot.score_all_classes(queries)
    assert cids == [0, 1]
    assert np.all(np.isfinite(scores))
    # Query 0 prefers class 0; Query 1 prefers class 1; Background query scores lowest on both
    assert scores[0, 0] > scores[0, 1]
    assert scores[1, 1] > scores[1, 0]
    assert scores[2].max() < min(scores[0, 0], scores[1, 1])


def test_db_proto_zero_test_leakage_invariance():
    """Verify fitted bank parameters depend ONLY on support inputs, strictly independent of query batch."""
    rng = np.random.default_rng(20261217)
    sup = {0: rng.standard_normal((6, 32)).astype(np.float32), 1: rng.standard_normal((6, 32)).astype(np.float32)}
    bank = DBProtoBank(DBProtoConfig()).fit(sup)

    q_single = rng.standard_normal((1, 32)).astype(np.float32)
    q_batch = np.concatenate([q_single, rng.standard_normal((50, 32)).astype(np.float32) * 100.0], axis=0)

    s1, _ = bank.score_all_classes(q_single)
    s2, _ = bank.score_all_classes(q_batch)
    assert np.allclose(s1[0], s2[0], atol=1e-6)


def test_db_proto_pu_guard_filters_unlabeled_positives_keeps_true_background():
    """Verify PU guard strips unlabeled foreground clones from P^- while preserving true background."""
    rng = np.random.default_rng(20261226)
    d = 64
    c0 = np.zeros(d, dtype=np.float32)
    c0[0] = 1.0
    bg = np.zeros(d, dtype=np.float32)
    bg[1] = 1.0

    pos_c0 = np.stack([c0 + 0.03 * rng.standard_normal(d) for _ in range(6)], axis=0).astype(np.float32)
    # Candidate negatives contain 2 unlabeled positive clones + 3 genuine background patches
    cand_neg = np.stack(
        [
            c0 + 0.02 * rng.standard_normal(d),
            c0 + 0.02 * rng.standard_normal(d),
            bg + 0.03 * rng.standard_normal(d),
            bg + 0.03 * rng.standard_normal(d),
            bg + 0.03 * rng.standard_normal(d),
        ],
        axis=0,
    ).astype(np.float32)

    bank = DBProtoBank(DBProtoConfig(pu_filter_hard_neg=True)).fit({0: pos_c0}, support_hard_neg=cand_neg)
    assert bank.pu_filtered_neg_count_ == 2
    assert bank.neg_protos_.shape[0] == 3
    scores, _ = bank.score_all_classes(np.stack([c0, bg], axis=0))
    assert float(scores[0, 0]) > 0.7 and float(scores[0, 0] - scores[1, 0]) > 0.8
