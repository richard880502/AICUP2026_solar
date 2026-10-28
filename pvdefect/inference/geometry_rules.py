"""Defines versioned, image-independent rules for IR hotspot geometry.

Example:
    rules = load_rules(pathlib.Path("configs/geometry_rules_v1.json"))

These rules process submitted contours, not hotspot evidence or thresholds.
Uncertain geometry stays unchanged and must appear in the export audit.
"""

import dataclasses
import json
import pathlib
from typing import Any

import shapely


@dataclasses.dataclass(frozen=True)
class GeometryRules:
    """Stores immutable thresholds shared by every image in one export.

    Attributes:
        version: Identifier for this fixed policy.
        reference_iou: Minimum raster overlap for raw-mask matching.
        main_component_fraction: Minimum dominant contour area fraction.
        simplify_ratio: Contour simplification relative to its perimeter.
        dedup_iou: Minimum polygon overlap for duplicate suppression.
    """

    version: str = "ir_hotspot_geometry_v1"
    reference_iou: float = 0.8
    main_component_fraction: float = 0.95
    simplify_ratio: float = 0.02
    dedup_iou: float = 0.85


def load_rules(path: pathlib.Path) -> GeometryRules:
    """Loads explicit fixed rules and rejects invalid parameter ranges."""
    rules = GeometryRules(**json.loads(path.read_text(encoding="utf-8")))
    for name in ("reference_iou", "main_component_fraction", "dedup_iou"):
        if not 0 < getattr(rules, name) <= 1:
            raise ValueError(f"Invalid geometry parameter {name!r}")
    if not 0 <= rules.simplify_ratio <= 0.1:
        raise ValueError("Contour simplification ratio must be in [0, 0.1]")
    if rules.version != "ir_hotspot_geometry_v1":
        raise ValueError(f"Unknown geometry rules version {rules.version!r}")
    return rules


def single_polygon(fixed: Any) -> Any:
    """Extracts one polygon while excluding zero-area line components."""
    if fixed.geom_type == "GeometryCollection":
        polygons = []
        for component in fixed.geoms:
            if component.geom_type == "Polygon":
                polygons.append(component)
            elif component.area != 0:
                return None
        if len(polygons) != 1:
            return None
        fixed = polygons[0]
    if fixed.geom_type != "Polygon":
        return None
    return fixed


def remove_dangling_lines(polygon: Any) -> Any:
    """Removes line-only fragments while preserving a unique polygon."""
    fixed = single_polygon(shapely.make_valid(polygon))
    if fixed is None or not fixed.is_valid or fixed.interiors:
        return None
    if fixed.area <= 0:
        return None
    return fixed
