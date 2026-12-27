"""Unified data schemas for COCO-formatted few-shot object detection benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

ImageId = Union[int, str]
AnnId = Union[int, str]


def preserve_id(raw_id: object) -> ImageId:
    """Preserve native COCO ID type: int stays int, non-numeric str (e.g. ArTaxOr hex) stays str."""
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return int(raw_id)
    return str(raw_id)


@dataclass(frozen=True)
class CategoryInfo:
    id: int
    name: str
    supercategory: str = ""


@dataclass
class BoxAnnotation:
    ann_id: AnnId
    image_id: ImageId
    category_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    area: float = 0.0
    iscrowd: int = 0
    segmentation: Optional[List[List[float]]] = None

    @property
    def bbox_xywh(self) -> List[float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]


@dataclass
class ImageRecord:
    image_id: ImageId
    file_name: str
    image_path: Path
    width: int
    height: int
    annotations: List[BoxAnnotation] = field(default_factory=list)
    extra_meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class DomainSplit:
    domain_name: str
    split_name: str
    categories: List[CategoryInfo]
    images: List[ImageRecord]
    annotation_path: Optional[Path] = None

    @property
    def category_id_to_name(self) -> Dict[int, str]:
        return {c.id: c.name for c in self.categories}

    @property
    def sorted_category_ids(self) -> List[int]:
        return sorted(c.id for c in self.categories)

    @property
    def num_annotations(self) -> int:
        return sum(len(img.annotations) for img in self.images)


@dataclass
class FewShotEpisode:
    benchmark: str
    domain_name: str
    shot: int
    seed: int
    support: DomainSplit
    query: DomainSplit
    valid: Optional[DomainSplit] = None
