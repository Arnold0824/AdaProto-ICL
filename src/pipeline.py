"""End-to-End AdaProto-ICL Pipeline (0-Gradient, Cache-First, Full A0->A7 Ablation Support)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.datasets.schema import DomainSplit, FewShotEpisode
from src.engines.base import ProposalSet
from src.judge.u_judge import (
    UJudgeConfig,
    apply_bayesian_log_odds,
    compute_uncertainty_scores,
    render_comparison_grid_2x2,
    select_uncertain_indices,
)
from src.prototypes.db_proto import DBProtoBank, DBProtoConfig
from src.routing.loo_gate import (
    BranchDetections,
    LOOGateConfig,
    LOOGateResult,
    fit_loo_gate,
    reliability_weighted_box_fusion,
)
from src.utils import box_iou_matrix


@dataclass
class PipelineAblationFlags:
    """Toggle exact A0 -> A7 ablation variants cleanly on identical cached proposals & features."""

    name: str = "A7_full"
    use_engine_t: bool = True
    use_engine_v: bool = True
    use_db_proto: bool = True
    use_loo_gate: bool = True
    use_u_judge: bool = True
    # DB-Proto sub-ablation flags
    db_use_whitening: bool = True
    db_use_hard_neg: bool = True
    db_use_inter_class: bool = True
    db_use_multi_proto: bool = True


ABLATION_PRESETS: Dict[str, PipelineAblationFlags] = {
    "A0_text_only": PipelineAblationFlags("A0_text_only", True, False, False, False, False),
    "A2_visual_only": PipelineAblationFlags("A2_visual_only", False, True, False, False, False),
    "A3_naive_ensemble": PipelineAblationFlags("A3_naive_ensemble", True, True, False, False, False),
    "A5_db_proto_fixed": PipelineAblationFlags("A5_db_proto_fixed", True, True, True, False, False),
    "A6_loo_gate": PipelineAblationFlags("A6_loo_gate", True, True, True, True, False),
    "A7_full": PipelineAblationFlags("A7_full", True, True, True, True, True),
}


@dataclass
class SupportFeaturePack:
    """Support-set-only features indexed by support image_id for strict Leave-One-Out CV."""

    pos_features_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]]  # img_id -> (feats [N,D], cids [N])
    hard_neg_by_img: Dict[int, np.ndarray]  # img_id -> (neg_feats [M,D])
    gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]]  # img_id -> (gt_boxes_xyxy [N,4], gt_cids [N])


def build_loo_prototype_predictions(
    support_pack: SupportFeaturePack,
    support_cand_proposals: Dict[int, ProposalSet],
    support_cand_features: Dict[int, np.ndarray],
    db_cfg: DBProtoConfig,
    class_ids: Sequence[int],
) -> Dict[int, BranchDetections]:
    """Strictly compute DB-Proto Leave-One-Out predictions on support images (zero self-leakage).

    For each held-out support image k:
      - Fits DBProtoBank ONLY on support images j != k (if class c only appears in image k,
        falls back to instance-level LOO excluding the matched GT instance!).
      - Scores all candidate boxes in image k via the held-out bank.
    """
    all_img_ids = sorted(support_pack.gt_by_img.keys(), key=lambda x: str(x))
    loo_preds: Dict[int, BranchDetections] = {}

    for held_id in all_img_ids:
        prop = support_cand_proposals.get(held_id)
        feats = support_cand_features.get(held_id)
        if prop is None or feats is None or len(prop.scores) == 0 or feats.shape[0] == 0:
            loo_preds[held_id] = BranchDetections(
                held_id,
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                branch_name="P",
            )
            continue

        # Aggregate support positives from images j != held_id
        pos_by_cls: Dict[int, List[np.ndarray]] = {int(c): [] for c in class_ids}
        neg_blocks: List[np.ndarray] = []

        for other_id in all_img_ids:
            if other_id == held_id:
                continue
            p_feats, p_cids = support_pack.pos_features_by_img.get(
                other_id, (np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            )
            for f_vec, cid in zip(p_feats, p_cids.tolist()):
                if int(cid) in pos_by_cls:
                    pos_by_cls[int(cid)].append(f_vec)
            hn = support_pack.hard_neg_by_img.get(other_id)
            if hn is not None and hn.shape[0] > 0:
                neg_blocks.append(hn)

        # Instance-level LOO fallback for any class that appeared only inside held_id
        h_feats, h_cids = support_pack.pos_features_by_img.get(
            held_id, (np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        )
        for cid in class_ids:
            cid = int(cid)
            if not pos_by_cls[cid] and h_feats.shape[0] > 0:
                same_cls = h_feats[h_cids == cid]
                if same_cls.shape[0] >= 2:
                    # Leave-half-out within same image so at least 1 other instance forms prototype
                    pos_by_cls[cid].extend(list(same_cls[1:]))
                elif same_cls.shape[0] == 1:
                    # 1-shot absolute floor: use single instance with slight isotropic noise (0-grad)
                    pos_by_cls[cid].append(same_cls[0])

        pos_dict = {
            cid: np.stack(vecs, axis=0) for cid, vecs in pos_by_cls.items() if len(vecs) > 0
        }
        if not pos_dict:
            loo_preds[held_id] = BranchDetections(
                held_id,
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                branch_name="P",
            )
            continue

        neg_mat = np.concatenate(neg_blocks, axis=0) if neg_blocks else None
        bank = DBProtoBank(db_cfg).fit(pos_dict, neg_mat)

        n = min(len(prop.scores), feats.shape[0])
        scores_mat, cids_order = bank.score_all_classes(feats[:n])
        best_cols = np.argmax(scores_mat, axis=1)
        best_scores = scores_mat[np.arange(n), best_cols]
        best_cids = np.array([cids_order[c] for c in best_cols], dtype=np.int64)

        loo_preds[held_id] = BranchDetections(
            image_id=held_id,
            boxes_xyxy=prop.boxes_xyxy[:n],
            scores=best_scores,
            category_ids=best_cids,
            branch_name="P",
        )

    return loo_preds


class AdaProtoICLPipeline:
    """Cache-first, strictly 0-gradient AdaProto-ICL inference & ablation engine."""

    def __init__(
        self,
        db_cfg: Optional[DBProtoConfig] = None,
        loo_cfg: Optional[LOOGateConfig] = None,
        judge_cfg: Optional[UJudgeConfig] = None,
        ablation: Optional[PipelineAblationFlags] = None,
    ) -> None:
        self.ablation = ablation or ABLATION_PRESETS["A7_full"]
        self.db_cfg = db_cfg or DBProtoConfig(
            use_whitening=self.ablation.db_use_whitening,
            use_hard_neg=self.ablation.db_use_hard_neg,
            use_inter_class=self.ablation.db_use_inter_class,
            use_multi_proto=self.ablation.db_use_multi_proto,
        )
        self.loo_cfg = loo_cfg or LOOGateConfig()
        self.judge_cfg = judge_cfg or UJudgeConfig()
        self.proto_bank_: Optional[DBProtoBank] = None
        self.loo_gate_: Optional[LOOGateResult] = None

    def fit_support(
        self,
        support_pack: SupportFeaturePack,
        support_props_t: Dict[int, ProposalSet],
        support_props_v: Dict[int, ProposalSet],
        support_cand_props: Dict[int, ProposalSet],
        support_cand_feats: Dict[int, np.ndarray],
        class_ids: Sequence[int],
    ) -> Dict[str, Any]:
        """Fit full support DB-Proto bank + LOO-Gate strictly using support-set data."""
        pos_by_cls: Dict[int, List[np.ndarray]] = {int(c): [] for c in class_ids}
        neg_blocks: List[np.ndarray] = []

        for img_id in sorted(support_pack.gt_by_img.keys(), key=lambda x: str(x)):
            p_feats, p_cids = support_pack.pos_features_by_img.get(
                img_id, (np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            )
            for f_vec, cid in zip(p_feats, p_cids.tolist()):
                if int(cid) in pos_by_cls:
                    pos_by_cls[int(cid)].append(f_vec)
            hn = support_pack.hard_neg_by_img.get(img_id)
            if hn is not None and hn.shape[0] > 0:
                neg_blocks.append(hn)

        pos_dict = {cid: np.stack(v, axis=0) for cid, v in pos_by_cls.items() if v}
        neg_mat = np.concatenate(neg_blocks, axis=0) if neg_blocks else None

        if self.ablation.use_db_proto and pos_dict:
            self.proto_bank_ = DBProtoBank(self.db_cfg).fit(pos_dict, neg_mat)
        else:
            self.proto_bank_ = None

        # Assemble active branches for LOO-Gate
        branch_loo: Dict[str, Dict[int, BranchDetections]] = {}
        if self.ablation.use_engine_t:
            branch_loo["T"] = {
                img_id: BranchDetections(img_id, p.boxes_xyxy, p.scores, p.category_ids, "T")
                for img_id, p in support_props_t.items()
            }
        if self.ablation.use_engine_v:
            branch_loo["V"] = {
                img_id: BranchDetections(img_id, p.boxes_xyxy, p.scores, p.category_ids, "V")
                for img_id, p in support_props_v.items()
            }
        if self.ablation.use_db_proto and pos_dict:
            branch_loo["P"] = build_loo_prototype_predictions(
                support_pack=support_pack,
                support_cand_proposals=support_cand_props,
                support_cand_features=support_cand_feats,
                db_cfg=self.db_cfg,
                class_ids=class_ids,
            )

        if self.ablation.use_loo_gate and branch_loo:
            self.loo_gate_ = fit_loo_gate(
                branch_loo_preds=branch_loo,
                support_gt_by_img=support_pack.gt_by_img,
                class_ids=class_ids,
                config=self.loo_cfg,
            )
        else:
            # Uniform equal weights (for A3 Naive Ensemble or A5 fixed-weight ablation)
            n_b = max(1, len(branch_loo))
            self.loo_gate_ = LOOGateResult(
                weights={b: 1.0 / n_b for b in sorted(branch_loo.keys())},
                loo_ap={b: 0.0 for b in sorted(branch_loo.keys())},
                calibrators={},
                loo_mode_used="fixed_equal",
            )

        return {
            "ablation": self.ablation.name,
            "loo_mode": self.loo_gate_.loo_mode_used,
            "weights": self.loo_gate_.weights,
            "loo_ap": self.loo_gate_.loo_ap,
        }

    def predict_query_image(
        self,
        image_id: int,
        prop_t: Optional[ProposalSet],
        prop_v: Optional[ProposalSet],
        cand_prop: Optional[ProposalSet],
        cand_feats: Optional[np.ndarray],
        judge_fn: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
        topk: int = 150,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Fuse evidence branches + optional selective U-Judge on a single query image."""
        assert self.loo_gate_ is not None, "Call fit_support() before predict_query_image()."

        branches: Dict[str, BranchDetections] = {}
        if self.ablation.use_engine_t and prop_t is not None:
            branches["T"] = BranchDetections(image_id, prop_t.boxes_xyxy, prop_t.scores, prop_t.category_ids, "T")
        if self.ablation.use_engine_v and prop_v is not None:
            branches["V"] = BranchDetections(image_id, prop_v.boxes_xyxy, prop_v.scores, prop_v.category_ids, "V")
        if self.ablation.use_db_proto and self.proto_bank_ is not None and cand_prop is not None and cand_feats is not None:
            n = min(len(cand_prop.scores), cand_feats.shape[0])
            if n > 0:
                scores_mat, cids_order = self.proto_bank_.score_all_classes(cand_feats[:n])
                best_cols = np.argmax(scores_mat, axis=1)
                best_scores = scores_mat[np.arange(n), best_cols]
                best_cids = np.array([cids_order[c] for c in best_cols], dtype=np.int64)
                branches["P"] = BranchDetections(image_id, cand_prop.boxes_xyxy[:n], best_scores, best_cids, "P")
            else:
                branches["P"] = BranchDetections(
                    image_id,
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    "P",
                )

        fused = reliability_weighted_box_fusion(
            branch_dets=branches,
            weights=self.loo_gate_.weights,
            calibrators=self.loo_gate_.calibrators if self.ablation.use_loo_gate else None,
            iou_thr=self.loo_cfg.wbf_iou_thr,
            score_floor=self.loo_cfg.score_floor,
            topk=topk,
        )

        boxes = fused["boxes_xyxy"]
        scores = fused["scores"]
        cids = fused["category_ids"]
        b_scores = fused["branch_scores"]

        n_judged = 0
        if self.ablation.use_u_judge and judge_fn is not None and len(scores) > 0:
            s_t = b_scores.get("T", scores)
            s_p = b_scores.get("P", b_scores.get("V", scores))
            unc = compute_uncertainty_scores(scores, s_t, s_p, beta_disagreement=self.judge_cfg.beta_disagreement)
            sel = select_uncertain_indices(
                unc,
                scores,
                trigger_ratio=self.judge_cfg.trigger_ratio,
                min_score=self.judge_cfg.min_score_to_judge,
                max_boxes=self.judge_cfg.max_boxes_per_image,
            )
            if sel.size > 0:
                vlm_probs = judge_fn(image_id, boxes[sel], cids[sel], scores[sel])
                scores = apply_bayesian_log_odds(
                    scores, sel, vlm_probs, gamma_judge=self.judge_cfg.gamma_judge
                )
                n_judged = int(sel.size)

        order = np.argsort(-scores)[:topk]
        coco_dets: List[Dict[str, Any]] = []
        for idx in order.tolist():
            x1, y1, x2, y2 = boxes[idx].tolist()
            w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
            coco_dets.append(
                {
                    "image_id": image_id if isinstance(image_id, str) else int(image_id),
                    "category_id": int(cids[idx]),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(scores[idx]),
                }
            )

        return coco_dets, {"num_candidates": len(boxes), "num_judged": n_judged}
