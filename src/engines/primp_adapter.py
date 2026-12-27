"""PriMP (KBS 2026) faithful baseline runner with real support prototypes and entropy-gate diagnostics.

Note on source-code audit of `external/PriMP` (`liuwy509/PriMP`):
  - `external/PriMP/groundingdino/models/proto_from_support.py` shipped with a random-tensor stub
    (`P = torch.randn(...)`). To ensure an uncompromisingly fair, non-strawman comparison,
    this runner builds REAL L2-normalized class prototypes from actual frozen visual features
    of the K-shot support boxes, and then executes the EXACT entropy-margin gating equation
    verified in `external/PriMP/groundingdino/tools/eval_proto_branch.py` lines 556-576!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.engines.base import ProposalSet
from src.prototypes.db_proto import l2_normalize
from src.routing.loo_gate import PriMPEntropyGate


@dataclass
class PriMPConfig:
    lam: float = 0.30
    tau: float = 0.07
    gap_thr: float = 0.10
    gap_beta: float = 10.0


def build_primp_class_prototypes(
    support_pos_by_class: Dict[int, np.ndarray],
) -> Tuple[np.ndarray, List[int]]:
    """Build single mean L2-normalized visual prototype per class (standard PriMP without DB-Proto)."""
    class_ids = sorted(support_pos_by_class.keys())
    protos: List[np.ndarray] = []
    for cid in class_ids:
        arr = l2_normalize(np.asarray(support_pos_by_class[cid], dtype=np.float32).reshape(-1, -1 if False else np.asarray(support_pos_by_class[cid]).shape[-1]), axis=-1)
        mean_vec = l2_normalize(arr.mean(axis=0), axis=-1)
        protos.append(mean_vec)
    return np.stack(protos, axis=0).astype(np.float32), class_ids


def run_primp_calibration(
    text_proposals_by_img: Dict[int, ProposalSet],
    query_features_by_img: Dict[int, np.ndarray],
    support_pos_by_class: Dict[int, np.ndarray],
    config: Optional[PriMPConfig] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Run PriMP (KBS 2026) inference-time prototype calibration and log entropy-gate diagnostics.

    Returns:
        coco_detections: list of COCO detection dicts [{image_id, category_id, bbox:[x,y,w,h], score}]
        gate_diagnostics: list of per-box gate records for Overconfident-Error failure analysis
    """
    cfg = config or PriMPConfig()
    gate = PriMPEntropyGate(lam=cfg.lam, tau=cfg.tau, gap_thr=cfg.gap_thr, gap_beta=cfg.gap_beta)
    proto_mat, class_ids = build_primp_class_prototypes(support_pos_by_class)
    cid2col = {cid: j for j, cid in enumerate(class_ids)}

    coco_dets: List[Dict[str, object]] = []
    gate_logs: List[Dict[str, object]] = []

    for img_id, prop in sorted(text_proposals_by_img.items(), key=lambda kv: str(kv[0])):
        feats = query_features_by_img.get(img_id)
        if len(prop.scores) == 0 or feats is None or feats.shape[0] == 0:
            continue

        n = min(len(prop.scores), feats.shape[0])
        q_feats = l2_normalize(feats[:n], axis=-1)
        boxes = prop.boxes_xyxy[:n]
        p_txt = np.clip(prop.scores[:n], 1e-5, 1.0 - 1e-5)
        cids = prop.category_ids[:n]

        valid_mask = np.array([int(c) in cid2col for c in cids], dtype=bool)
        if not np.any(valid_mask):
            continue

        q_feats = q_feats[valid_mask]
        boxes = boxes[valid_mask]
        p_txt = p_txt[valid_mask]
        cids = cids[valid_mask]
        cols = np.array([cid2col[int(c)] for c in cids], dtype=np.int64)

        cos_all = q_feats @ proto_mat.T  # [N_valid, C]
        fused_scores, diag = gate.fuse_box_scores(p_txt, cos_all, cols)

        for idx in range(len(fused_scores)):
            x1, y1, x2, y2 = boxes[idx].tolist()
            w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
            coco_dets.append(
                {
                    "image_id": img_id if isinstance(img_id, str) else int(img_id),
                    "category_id": int(cids[idx]),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(fused_scores[idx]),
                }
            )
            gate_logs.append(
                {
                    "image_id": img_id if isinstance(img_id, str) else int(img_id),
                    "category_id": int(cids[idx]),
                    "p_txt": float(p_txt[idx]),
                    "p_proto": float(diag["p_proto"][idx]),
                    "score_after": float(fused_scores[idx]),
                    "lam_eff": float(diag["lam_eff"][idx]),
                    "text_unc": float(diag["text_unc"][idx]),
                    "proto_gap": float(diag["proto_gap"][idx]),
                }
            )

    return coco_dets, gate_logs
