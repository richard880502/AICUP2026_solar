"""Measures train-to-test shift at the rectified panel level.

The analysis deliberately does not pretend that unlabelled test panels reveal
their true class.  It instead asks whether test panels have representation
support among labelled training hotspots and normal panels.  Training-hotspot
support is calibrated using cross-scene-fold neighbours, which avoids counting
near-duplicate panels from the same scene as evidence of generalisation.

Example:
    python -m scripts.analysis.panel_embedding_shift
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

import numpy as np
import torch

from scripts.pipeline import panel_set_ranker


@dataclasses.dataclass(frozen=True)
class TestMeasurements:
    """Stores flattened test features and set-wise model decisions.

    Attributes:
        features: Flattened panel embeddings.
        row_keys: Image key for every flattened panel.
        panel_indices: Within-image index for every flattened panel.
        margins: Best-panel minus null score for every image.
        best_rows: Flattened row of each image's best panel.
    """

    features: np.ndarray
    row_keys: np.ndarray
    panel_indices: np.ndarray
    margins: np.ndarray
    best_rows: np.ndarray


@dataclasses.dataclass(frozen=True)
class SimilaritySupport:
    """Stores nearest-neighbour support for every test panel.

    Attributes:
        hot: Maximum similarity to a training hotspot.
        normal: Maximum similarity to sampled normal training panels.
        nearest_hot: Index of the nearest training hotspot.
        hot_indices: Training feature rows labelled as hotspot.
    """

    hot: np.ndarray
    normal: np.ndarray
    nearest_hot: np.ndarray
    hot_indices: np.ndarray


def _normalize(features: np.ndarray) -> np.ndarray:
    """L2-normalizes DINO panel embeddings for cosine comparison."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features.astype(np.float32) / np.maximum(norms, 1e-8)


def _maximum_similarity(
    query: np.ndarray,
    reference: np.ndarray,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns each query's maximum cosine similarity and reference index."""
    maxima = []
    indices = []
    for start in range(0, len(query), batch_size):
        similarities = query[start:start + batch_size] @ reference.T
        indices.append(np.argmax(similarities, axis=1))
        maxima.append(np.max(similarities, axis=1))
    return np.concatenate(maxima), np.concatenate(indices)


def _percentiles(values: np.ndarray) -> dict[str, float]:
    """Summarizes a score distribution without assuming normality."""
    return {
        str(percentile): float(np.percentile(values, percentile))
        for percentile in (1, 10, 25, 50, 75, 90, 99)
    }


def _summarize_group(
    indices: np.ndarray,
    hot_similarity: np.ndarray,
    normal_similarity: np.ndarray,
) -> dict[str, object]:
    """Summarizes hotspot and normal representation support for one group."""
    contrast = hot_similarity[indices] - normal_similarity[indices]
    return {
        "count": int(len(indices)),
        "hot_similarity": _percentiles(hot_similarity[indices]),
        "normal_similarity": _percentiles(normal_similarity[indices]),
        "hot_minus_normal": _percentiles(contrast),
    }


def _load_test_embeddings(
    input_path: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads flattened test features and their image-set coordinates."""
    archive = np.load(input_path)
    features = archive["features"].astype(np.float32)
    keys = archive["keys"]
    offsets = archive["offsets"]
    row_keys: np.ndarray = np.repeat(keys, np.diff(offsets))
    panel_indices = np.concatenate(
        [np.arange(count) for count in np.diff(offsets)],
    )
    return features, row_keys, panel_indices


def _score_test_sets(
    features: np.ndarray,
    offsets: np.ndarray,
    checkpoint_path: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduces set-wise model margins and best-panel row indices."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = panel_set_ranker.PanelSetRanker(
        feature_count=int(checkpoint["feature_count"]),
        hidden_size=int(checkpoint.get("hidden_size", 64)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    embedding_transform = str(
        checkpoint.get("embedding_transform", "raw"),
    )
    margins = []
    best_rows = []
    with torch.no_grad():
        for start, stop in zip(offsets[:-1], offsets[1:]):
            transformed = panel_set_ranker.transform_panel_embeddings(
                features[start:stop],
                embedding_transform,
            )
            inputs = torch.from_numpy(transformed)
            panel_logits, null_logit = model(inputs)
            best_index = int(torch.argmax(panel_logits))
            margins.append(float(panel_logits[best_index] - null_logit))
            best_rows.append(start + best_index)
    return np.asarray(margins), np.asarray(best_rows)


def _training_baseline(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
) -> dict[str, object]:
    """Computes cross-scene support for labelled train panels."""
    normalized = _normalize(features)
    hot_indices = np.flatnonzero(labels)
    normal_indices = np.flatnonzero(~labels)
    rng = np.random.default_rng(0)
    sampled_normal = rng.choice(
        normal_indices,
        size=min(4000, len(normal_indices)),
        replace=False,
    )
    query_indices = np.concatenate((hot_indices, sampled_normal))
    hot_support, normal_support = _cross_fold_support(
        normalized,
        labels,
        folds,
        query_indices,
        rng,
    )
    hot_rows = np.arange(len(hot_indices))
    normal_rows = np.arange(len(hot_indices), len(query_indices))
    return {
        "hotspot_cross_scene": _summarize_group(
            hot_rows,
            hot_support,
            normal_support,
        ),
        "normal_cross_scene_sample": _summarize_group(
            normal_rows,
            hot_support,
            normal_support,
        ),
    }


def _cross_fold_support(
    normalized: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    query_indices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Finds hotspot and normal neighbours outside each query's scene fold."""
    hot_support: np.ndarray = np.empty(
        len(query_indices),
        dtype=np.float32,
    )
    normal_support: np.ndarray = np.empty(
        len(query_indices),
        dtype=np.float32,
    )
    for fold in np.unique(folds):
        query_mask = folds[query_indices] == fold
        reference_mask = folds != fold
        hot_reference = normalized[reference_mask & labels]
        normal_reference_indices = np.flatnonzero(reference_mask & ~labels)
        normal_reference_indices = rng.choice(
            normal_reference_indices,
            size=min(4000, len(normal_reference_indices)),
            replace=False,
        )
        normal_reference = normalized[normal_reference_indices]
        hot_support[query_mask], _ = _maximum_similarity(
            normalized[query_indices[query_mask]],
            hot_reference,
        )
        normal_support[query_mask], _ = _maximum_similarity(
            normalized[query_indices[query_mask]],
            normal_reference,
        )
    return hot_support, normal_support


def _test_support(
    train_features: np.ndarray,
    labels: np.ndarray,
    test_features: np.ndarray,
) -> SimilaritySupport:
    """Calculates test similarity to labelled hotspot and normal support."""
    normalized_train = _normalize(train_features)
    normalized_test = _normalize(test_features)
    hot_indices = np.flatnonzero(labels)
    normal_indices = np.flatnonzero(~labels)
    rng = np.random.default_rng(0)
    normal_indices = rng.choice(
        normal_indices,
        size=min(4000, len(normal_indices)),
        replace=False,
    )
    hot_similarity, nearest_hot = _maximum_similarity(
        normalized_test,
        normalized_train[hot_indices],
    )
    normal_similarity, _ = _maximum_similarity(
        normalized_test,
        normalized_train[normal_indices],
    )
    return SimilaritySupport(
        hot=hot_similarity,
        normal=normal_similarity,
        nearest_hot=nearest_hot,
        hot_indices=hot_indices,
    )


def _group_indices(
    row_keys: np.ndarray,
    margins: np.ndarray,
    best_rows: np.ndarray,
    colour_keys: set[str],
    top_k: int,
) -> dict[str, np.ndarray]:
    """Builds test-domain and ranker-decision panel groups."""
    colour_rows = np.asarray([key in colour_keys for key in row_keys])
    direct_rows = best_rows[margins > 0]
    top_rows = best_rows[np.argsort(margins)[-top_k:]]
    return {
        "test_grey_all": np.flatnonzero(~colour_rows),
        "test_converted_all": np.flatnonzero(colour_rows),
        "test_direct_selected": direct_rows,
        "test_prior_selected": top_rows,
        "test_prior_selected_grey": top_rows[~colour_rows[top_rows]],
        "test_prior_selected_converted": top_rows[colour_rows[top_rows]],
    }


def _candidate_records(
    groups: dict[str, np.ndarray],
    test: TestMeasurements,
    support: SimilaritySupport,
    train_images: np.ndarray,
) -> list[dict[str, object]]:
    """Returns the prior-selected candidates most supported as hotspots."""
    top_rows = groups["test_prior_selected"]
    contrast = support.hot[top_rows] - support.normal[top_rows]
    candidate_order = top_rows[np.argsort(contrast)[::-1]]
    return [
        {
            "key": str(test.row_keys[row]),
            "panel_index": int(test.panel_indices[row]),
            "hot_similarity": float(support.hot[row]),
            "hot_minus_normal": float(
                support.hot[row] - support.normal[row],
            ),
            "nearest_train_hotspot_image": str(
                train_images[support.nearest_hot[row]],
            ),
        }
        for row in candidate_order[:40]
    ]


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-embeddings",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/roi_feats_raw_nojitter.npz",
        ),
    )
    parser.add_argument(
        "--test-embeddings",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/panel_set_dino_test_embeddings.npz",
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/panel_set_ranker_dino_all.pt",
        ),
    )
    parser.add_argument(
        "--colour-keys",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/test_IR_false_colour_images.json",
        ),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/panel_embedding_shift.json",
        ),
    )
    parser.add_argument("--top-k", type=int, default=286)
    return parser.parse_args()


def _build_report(
    args: argparse.Namespace,
    train: np.lib.npyio.NpzFile,
    test: TestMeasurements,
) -> dict[str, object]:
    """Builds the representation-support report from loaded measurements."""
    train_features = train["feats"].astype(np.float32)
    labels = train["y"]
    support = _test_support(train_features, labels, test.features)
    colour_keys = set(
        json.loads(args.colour_keys.read_text(encoding="utf-8")),
    )
    groups = _group_indices(
        test.row_keys,
        test.margins,
        test.best_rows,
        colour_keys,
        args.top_k,
    )
    report: dict[str, object] = {
        "interpretation": (
            "Test labels are unavailable. Similarity measures representation "
            "support, not whether a test panel is truly a hotspot."
        ),
        "training_baseline": _training_baseline(
            train_features,
            labels,
            train["fold"],
        ),
        "test_groups": {
            name: _summarize_group(
                indices,
                support.hot,
                support.normal,
            )
            for name, indices in groups.items()
        },
        "set_ranker": {
            "direct_images": int(np.sum(test.margins > 0)),
            "margin_percentiles": _percentiles(test.margins),
        },
    }
    report["most_train_hotspot_like_candidates"] = _candidate_records(
        groups,
        test,
        support,
        train["img"][support.hot_indices],
    )
    return report


def main() -> None:
    """Writes panel-level train/test representation-support measurements."""
    args = _parse_args()
    train = np.load(args.train_embeddings)
    test_features, row_keys, panel_indices = _load_test_embeddings(
        args.test_embeddings,
    )
    archive = np.load(args.test_embeddings)
    offsets = archive["offsets"]
    margins, best_rows = _score_test_sets(
        test_features,
        offsets,
        args.checkpoint,
    )
    test = TestMeasurements(
        features=test_features,
        row_keys=row_keys,
        panel_indices=panel_indices,
        margins=margins,
        best_rows=best_rows,
    )
    report = _build_report(
        args,
        train,
        test,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
