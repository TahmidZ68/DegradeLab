"""Canonical constants and taxonomy metadata for the ExDark dataset."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

ExDarkMatchType = Literal["exact", "lexical_synonym", "semantic_broadening"]

EXDARK_CLASSES: tuple[tuple[int, str], ...] = (
    (1, "Bicycle"),
    (2, "Boat"),
    (3, "Bottle"),
    (4, "Bus"),
    (5, "Car"),
    (6, "Cat"),
    (7, "Chair"),
    (8, "Cup"),
    (9, "Dog"),
    (10, "Motorbike"),
    (11, "People"),
    (12, "Table"),
)

EXDARK_CLASS_ID_TO_NAME: dict[int, str] = dict(EXDARK_CLASSES)
EXDARK_CLASS_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in EXDARK_CLASSES}
EXDARK_CLASS_NAME_LOWER_TO_CANONICAL: dict[str, str] = {
    name.lower(): name for _, name in EXDARK_CLASSES
}

EXDARK_LIGHTING_CONDITIONS: dict[int, str] = {
    1: "Low",
    2: "Ambient",
    3: "Object",
    4: "Single",
    5: "Weak",
    6: "Strong",
    7: "Screen",
    8: "Window",
    9: "Shadow",
    10: "Twilight",
}

EXDARK_ENVIRONMENTS: dict[int, str] = {
    1: "Indoor",
    2: "Outdoor",
}

EXDARK_OFFICIAL_SPLITS: dict[int, Literal["train", "val", "test"]] = {
    1: "train",
    2: "val",
    3: "test",
}


class ExDarkCocoCategorySpec(BaseModel):
    """Explicit semantic mapping entry between an ExDark class and a COCO category."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    exdark_id: int
    exdark_name: str
    coco_id: int
    coco_name: str
    match_type: ExDarkMatchType
    is_ambiguous: bool
    rationale: str


# Verified against Torchvision FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"]
EXDARK_TO_COCO_SPECS: tuple[ExDarkCocoCategorySpec, ...] = (
    ExDarkCocoCategorySpec(
        exdark_id=1,
        exdark_name="Bicycle",
        coco_id=2,
        coco_name="bicycle",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=2,
        exdark_name="Boat",
        coco_id=9,
        coco_name="boat",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=3,
        exdark_name="Bottle",
        coco_id=44,
        coco_name="bottle",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=4,
        exdark_name="Bus",
        coco_id=6,
        coco_name="bus",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=5,
        exdark_name="Car",
        coco_id=3,
        coco_name="car",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=6,
        exdark_name="Cat",
        coco_id=17,
        coco_name="cat",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=7,
        exdark_name="Chair",
        coco_id=62,
        coco_name="chair",
        match_type="exact",
        is_ambiguous=False,
        rationale=(
            "Direct 1-to-1 category equivalence "
            "(note: ExDark may occasionally include stools)."
        ),
    ),
    ExDarkCocoCategorySpec(
        exdark_id=8,
        exdark_name="Cup",
        coco_id=47,
        coco_name="cup",
        match_type="semantic_broadening",
        is_ambiguous=True,
        rationale=(
            "ExDark 'Cup' groups mugs and drinking glasses, whereas COCO separates "
            "'cup' (47), 'wine glass' (46), and 'bowl' (51)."
        ),
    ),
    ExDarkCocoCategorySpec(
        exdark_id=9,
        exdark_name="Dog",
        coco_id=18,
        coco_name="dog",
        match_type="exact",
        is_ambiguous=False,
        rationale="Direct 1-to-1 category equivalence.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=10,
        exdark_name="Motorbike",
        coco_id=4,
        coco_name="motorcycle",
        match_type="lexical_synonym",
        is_ambiguous=False,
        rationale="PASCAL VOC/ExDark 'Motorbike' is a direct lexical synonym of COCO 'motorcycle'.",
    ),
    ExDarkCocoCategorySpec(
        exdark_id=11,
        exdark_name="People",
        coco_id=1,
        coco_name="person",
        match_type="lexical_synonym",
        is_ambiguous=False,
        rationale=(
            "ExDark plural 'People' labels individual human instances "
            "matching COCO 'person'."
        ),
    ),
    ExDarkCocoCategorySpec(
        exdark_id=12,
        exdark_name="Table",
        coco_id=67,
        coco_name="dining table",
        match_type="semantic_broadening",
        is_ambiguous=True,
        rationale=(
            "ExDark 'Table' includes desks, coffee tables, workbenches, and outdoor tables, "
            "while COCO 'dining table' (67) is semantically narrower (no generic COCO table class)."
        ),
    ),
)

EXDARK_TO_COCO_BY_EXDARK_ID: dict[int, ExDarkCocoCategorySpec] = {
    spec.exdark_id: spec for spec in EXDARK_TO_COCO_SPECS
}
EXDARK_TO_COCO_BY_NAME: dict[str, ExDarkCocoCategorySpec] = {
    spec.exdark_name: spec for spec in EXDARK_TO_COCO_SPECS
}
