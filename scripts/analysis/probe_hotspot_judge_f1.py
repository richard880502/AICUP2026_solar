"""Probes evidence coverage and small nonlinear hotspot classifiers.

Usage:
    python -m scripts.analysis.probe_hotspot_judge_f1 --output RUN

Uses the scored0.46318 detector's frozen nine statistics. Scene-grouped834
OOF selects candidates; fit636/calibration198 is a secondary check. Historical
final212 is reported as reused development, never as an untouched test. No
test images, new detector training, or submission changes enter this probe.
"""

import argparse
import hashlib
import pathlib
from typing import Any

import joblib
import numpy as np
import sklearn.ensemble
import sklearn.linear_model
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_joint_panel_judge
from scripts.analysis import hotspot_improvement_common


SOURCE = pathlib.Path(
    "outputs/experiments/manual_local_hotspots_20261022/augmented/evaluation",
)
PROTOCOL = pathlib.Path(
    "outputs/experiments/all_sources_joint_20261020/protocol.json",
)
MODELS = ("logistic9", "interaction45", "histogram7")


def make_classifier(name: str) -> Any:
    """Builds one of three predeclared bounded-capacity decision layers."""
    if name == "logistic9":
        return fit_anythermal_panel_judge.make_classifier()
    if name == "interaction45":
        return sklearn.pipeline.Pipeline([
            ("scale", sklearn.preprocessing.StandardScaler()),
            ("products", sklearn.preprocessing.PolynomialFeatures(
                degree=2,
                interaction_only=True,
                include_bias=False,
            )),
            ("product_scale", sklearn.preprocessing.StandardScaler()),
            ("classifier", sklearn.linear_model.LogisticRegression(
                C=0.03,
                class_weight="balanced",
                max_iter=2000,
                random_state=0,
            )),
        ])
    if name == "histogram7":
        return sklearn.ensemble.HistGradientBoostingClassifier(
            max_leaf_nodes=7,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=50,
            l2_regularization=10,
            class_weight="balanced",
            early_stopping=False,
            random_state=20261022,
        )
    raise ValueError(f"Unknown predeclared classifier {name!r}")


def context() -> dict[str, Any]:
    """Pins the scored detector identity and complete official partitions."""
    read = hotspot_improvement_common.read
    features = read(SOURCE / "official_features.json")
    weights = pathlib.Path(features["weights"])
    if hotspot_improvement_common.digest(weights) != features["weights_sha256"]:
        raise ValueError("Frozen detector feature digest differs from weights")
    rows = features["rows"]
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    if not np.isfinite(matrix).all():
        raise ValueError("Official features contain nonfinite values")
    return {
        "rows": rows,
        "x": matrix,
        "y": np.array([row["label"] for row in rows]),
        "present": matrix[:, 1] > 0,
        "strict": fit_anythermal_panel_judge.strict_partition(rows),
        "parts": fit_joint_panel_judge.partition_indices(rows, read(PROTOCOL)),
        "weights_sha256": features["weights_sha256"],
    }


def probability(classifier: Any, source: Any) -> np.ndarray:
    """Rejects panels with no detector evidence for every model equally."""
    scores = classifier.predict_proba(source["x"])[:, 1]
    scores[~source["present"]] = 0
    return scores


def coverage(source: Any) -> dict[str, Any]:
    """Separates upstream missing evidence from downstream decision errors."""
    result = {}
    for name, indices in source["parts"].items():
        positive = source["y"][indices] == 1
        detected = source["present"][indices]
        scenes = {}
        groups = source["strict"]["groups"][indices]
        for group in np.unique(groups):
            selected = groups == group
            scenes[str(group)] = {
                "positives": int(np.sum(positive & selected)),
                "positives_without_evidence": int(np.sum(
                    positive & ~detected & selected,
                )),
            }
        result[name] = {
            "panels": len(indices),
            "positives": int(positive.sum()),
            "positives_with_evidence": int(np.sum(positive & detected)),
            "positives_without_evidence": int(np.sum(positive & ~detected)),
            "evidence_recall_ceiling": float(np.mean(detected[positive])),
            "scenes": scenes,
        }
    return result


def fit_primary(name: str, source: Any) -> tuple[Any, Any]:
    """Fits834 scene OOF with preprocessing learned inside each fold."""
    training = source["strict"]["train"]
    classifier = make_classifier(name)
    oof = sklearn.model_selection.cross_val_predict(
        classifier,
        source["x"][training],
        source["y"][training],
        groups=source["strict"]["groups"][training],
        cv=sklearn.model_selection.GroupKFold(n_splits=5),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    oof[~source["present"][training]] = 0
    threshold = fit_anythermal_panel_judge.choose_threshold(
        source["y"][training],
        oof,
    )
    classifier.fit(source["x"][training], source["y"][training])
    scores = probability(classifier, source)
    metrics = fit_anythermal_panel_judge.classification_metrics
    final = source["strict"]["valid"]
    return classifier, {
        "threshold": threshold,
        "oof": metrics(source["y"][training], oof, threshold),
        "in_sample834": metrics(
            source["y"][training],
            scores[training],
            threshold,
        ),
        "historical212": metrics(source["y"][final], scores[final], threshold),
    }


def fit_held(name: str, source: Any) -> tuple[Any, Any]:
    """Fits636 and calibrates198 under the same nine-feature evidence gate."""
    classifier = make_classifier(name)
    parts = source["parts"]
    classifier.fit(source["x"][parts["fit"]], source["y"][parts["fit"]])
    scores = probability(classifier, source)
    indices = parts["calibration"]
    threshold = fit_joint_panel_judge.calibration_threshold(
        source["y"][indices],
        scores[indices],
    )
    return classifier, {
        "threshold": threshold,
        **fit_joint_panel_judge.partition_metrics(
            source["y"],
            scores,
            parts,
            threshold,
        ),
    }


def select_model(reports: Any) -> str:
    """Requires OOF AP/F1 gains and held-calibration support for promotion."""
    baseline = reports["logistic9"]
    eligible = ["logistic9"]
    for name in MODELS[1:]:
        candidate = reports[name]
        if (
            candidate["primary"]["oof"]["average_precision"]
            >= baseline["primary"]["oof"]["average_precision"] + 0.02
            and candidate["primary"]["oof"]["f1"]
            >= baseline["primary"]["oof"]["f1"] + 0.02
            and candidate["held"]["calibration"]["average_precision"]
            >= baseline["held"]["calibration"]["average_precision"]
            and candidate["held"]["calibration"]["f1"]
            >= baseline["held"]["calibration"]["f1"] - 0.02
        ):
            eligible.append(name)
    return max(
        eligible,
        key=lambda name: reports[name]["primary"]["oof"]["average_precision"],
    )


def main() -> None:
    """Writes the protocol before fitting and preserves the best submission."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    write = hotspot_improvement_common.write
    write(options.output / "protocol.json", {
        "models": list(MODELS),
        "selection": (
            "OOF AP and F1 each>=baseline+.02; calibration AP>=baseline, "
            "F1>=baseline-.02. Historical212 and test counts never select."
        ),
        "scope": "Classifier-only OOF; not upstream-held detector OOF",
        "source_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes())
        .hexdigest(),
        "test_used": False,
    })
    source = context()
    write(options.output / "coverage.json", coverage(source))
    reports = {}
    for name in MODELS:
        print("FITTING", name, flush=True)
        primary, report = fit_primary(name, source)
        held, secondary = fit_held(name, source)
        joblib.dump(primary, options.output / f"{name}_primary.joblib")
        joblib.dump(held, options.output / f"{name}_held.joblib")
        reports[name] = {"primary": report, "held": secondary}
        write(options.output / f"{name}_report.json", reports[name])
        print("FINISHED", name, report["oof"], flush=True)
    write(options.output / "complete.json", {
        "models": reports,
        "selected_model": select_model(reports),
        "detector_sha256": source["weights_sha256"],
        "submission_changed": False,
    })


if __name__ == "__main__":
    main()
