"""Replays the scored submission's frozen VLM answers and sentence bank.

Usage:
    python -m scripts.text.replay_cached_text --help

Requires private local geometry, complete answer cache and sentence bank.
Never calls the VLM or recomputes sentence medoids. The expected output digest
guards exact recovery of the recorded submission, including JSON formatting.
"""

import argparse
import hashlib
import json
import pathlib
from typing import Any


def cache_name(image: str, points: list[Any]) -> str:
    """Uses the original numerical polygon identity without image inference."""
    polygon = tuple(map(tuple, points))
    identifier = abs(hash(polygon)) % 10**9
    return f"test_{image.replace('/', '_')}_{identifier}.json"


def rewrite(
    submission: dict[str, Any],
    cache: pathlib.Path,
    sentences: dict[str, str],
) -> int:
    """Replaces only reasons from complete frozen anomaly answers."""
    answers = 0
    for image, objects in submission.items():
        for obj in objects:
            if obj["label"] not in ("hotspot", "crack"):
                continue
            path = cache / cache_name(image, obj["points"])
            group = json.loads(path.read_text(encoding="utf-8"))["group"]
            if group is None and obj["label"] == "hotspot":
                raise ValueError(f"Unresolved hotspot answer: {path!r}")
            if group is not None:
                obj["reason"] = sentences[group]
            answers += 1
    return answers


def main() -> None:
    """Checks the entire output before writing a new submission file."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "cache", "sentences", "out"):
        parser.add_argument(f"--{option}", type=pathlib.Path, required=True)
    parser.add_argument("--expected-sha", required=True)
    options = parser.parse_args()
    if options.out.exists():
        raise FileExistsError(f"Output already exists: {options.out!r}")
    submission = json.loads(options.base.read_text(encoding="utf-8"))
    sentences = json.loads(options.sentences.read_text(encoding="utf-8"))
    answers = rewrite(submission, options.cache, sentences)
    payload = json.dumps(submission, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != options.expected_sha:
        raise ValueError(f"Submission digest differs: {digest!r}")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_bytes(payload)
    print(f"REPLAY_COMPLETE answers={answers} sha256={digest}")


if __name__ == "__main__":
    main()
