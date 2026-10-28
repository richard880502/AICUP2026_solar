"""Packages fixed model decisions using frozen sentences and visual answers.

Example:
    python -m scripts.text.package_model_reason_text --help

EO content and all model labels/points remain unchanged. Reuse requires the
same polygon, modality-pair crack flag and source selection. Missing hotspot
answers use the scored gray-image prompt; failures never receive a fallback.
The complete answer cache supports exact offline replay.
"""

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import pathlib
from typing import Any

import cv2
import requests

from pvdefect import cli
from pvdefect.models.vlm import thermal_reason
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import review_india_mil_submission
from scripts.text import replay_cached_text


@dataclasses.dataclass
class ReasonServer:
    """Calls the explicitly configured OpenAI-compatible reason endpoint.

    Attributes:
        url: Authorized model API base URL.
        model: Exact served model identifier.
    """

    url: str
    model: str

    def chat(
        self,
        content: list[Any],
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Returns one reason response and closes its HTTP connection."""
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        with requests.post(
            self.url.rstrip("/") + "/chat/completions",
            json=body,
            timeout=300,
        ) as response:
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
        if not isinstance(answer, str):
            raise ValueError("Reason endpoint returned a non-string answer")
        return answer


def hotspot_jobs(submission: Any) -> dict[str, Any]:
    """Indexes exact polygons and the historical same-image crack flag."""
    jobs: dict[str, Any] = {}
    for image, objects in submission.items():
        paired = any(obj["label"] == "crack" for obj in submission.get(
            image.replace("/IR/", "/EO/"), [],
        ))
        for obj in objects:
            if obj["label"] != "hotspot":
                continue
            name = replay_cached_text.cache_name(image, obj["points"])
            job = {"image": image, "points": obj["points"], "paired": paired}
            if name in jobs and jobs[name] != job:
                raise ValueError("Legacy cache identity collision")
            jobs[name] = job
    return jobs


def reuse_answers(options: Any, jobs: Any) -> dict[str, Any]:
    """Reuses only answers with identical polygon and paired EO context."""
    if len(options.reuse_cache) != len(options.reuse_base):
        raise ValueError("Each reuse cache requires its frozen source base")
    answers = {}
    allowed = {group for group, _ in thermal_reason.CATEGORIES}
    for cache, base in zip(options.reuse_cache, options.reuse_base):
        source = hotspot_jobs(hotspot_improvement_common.read(base))
        source_digest = hotspot_improvement_common.digest(base)
        for name, job in jobs.items():
            path = cache / name
            if name in answers or source.get(name) != job or not path.exists():
                continue
            previous = hotspot_improvement_common.read(path)
            if previous.get("group") not in allowed:
                continue
            answers[name] = {
                "group": previous["group"],
                "source": str(path),
                "source_base_sha256": source_digest,
                "paired_crack": job["paired"],
            }
    return answers


def complete_answer(
    name: str,
    job: Any,
    server: Any,
    cache: pathlib.Path,
) -> str:
    """Calls only the visual reason selector, then freezes its parsed answer."""
    path = pathlib.Path("data/processed/test_ir_gray") / job["image"]
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing scored gray reason image: {str(path)!r}")
    group = thermal_reason.choose(server, image, job["points"], job["paired"])
    hotspot_improvement_common.write(cache / name, {
        "group": group,
        "source": "fresh_vlm_8287",
        "paired_crack": job["paired"],
        "image_sha256": hotspot_improvement_common.digest(path),
    })
    return name


def preserve_cracks(base: Any, cache: pathlib.Path) -> None:
    """Keeps scored crack reasons unchanged during offline replay."""
    for image, objects in base.items():
        for obj in objects:
            if obj["label"] == "crack":
                name = replay_cached_text.cache_name(image, obj["points"])
                hotspot_improvement_common.write(cache / name, {
                    "group": None,
                    "source": "preserved scored crack text",
                })


def fill_cache(options: Any, base: Any) -> tuple[int, int]:
    """Preserves successful calls across an interrupted identical run."""
    jobs = hotspot_jobs(base)
    reused = reuse_answers(options, jobs)
    cache = options.workspace / "cache"
    cache.mkdir(exist_ok=True)
    for name, answer in reused.items():
        if not (cache / name).exists():
            hotspot_improvement_common.write(cache / name, answer)
    missing = [name for name in jobs if not (cache / name).exists()]
    server = ReasonServer(options.url, options.model)
    with concurrent.futures.ThreadPoolExecutor(options.workers) as executor:
        futures = [executor.submit(
            complete_answer, name, jobs[name], server, cache,
        ) for name in missing]
        for index, future in enumerate(
            concurrent.futures.as_completed(futures), 1,
        ):
            future.result()
            print("FRESH_REASON_COMPLETED", index, len(missing), flush=True)
    preserve_cracks(base, cache)
    return len(reused), len(missing)


def audit_text_only(before: Any, after: Any) -> None:
    """Requires exact EO and all non-reason fields to remain unchanged."""
    if list(before) != list(after):
        raise ValueError("Text packaging changed image identities or order")
    for image, objects in before.items():
        if "/EO/" in image and objects != after[image]:
            raise ValueError(f"EO content changed for {image!r}")
        if len(objects) != len(after[image]):
            raise ValueError("Text packaging changed object counts")
        for old, new in zip(objects, after[image]):
            clean_old = {
                key: value for key, value in old.items() if key != "reason"
            }
            clean_new = {
                key: value for key, value in new.items() if key != "reason"
            }
            if clean_old != clean_new:
                raise ValueError("Text packaging changed model decisions")


def configuration(options: Any) -> dict[str, Any]:
    """Pins model input, scored reference, bank and visual selector."""
    return {
        "base_sha256": hotspot_improvement_common.digest(options.base),
        "scored_sha256": hotspot_improvement_common.digest(options.scored),
        "sentences_sha256": hotspot_improvement_common.digest(
            options.sentences,
        ),
        "selector_sha256": hotspot_improvement_common.digest(
            pathlib.Path(thermal_reason.__file__),
        ),
        "url": options.url,
        "model": options.model,
        "workers": options.workers,
    }


def run(options: Any) -> None:
    """Writes a complete checkable submission and its offline replay inputs."""
    if options.output.exists():
        raise FileExistsError(options.output)
    read = hotspot_improvement_common.read
    base = read(options.base)
    scored = read(options.scored)
    for image in base:
        if "/EO/" in image and base[image] != scored[image]:
            raise ValueError("Model base did not preserve scored EO")
    options.workspace.mkdir(parents=True, exist_ok=True)
    manifest = options.workspace / "configuration.json"
    current = configuration(options)
    if manifest.exists() and read(manifest) != current:
        raise ValueError("Existing reason workspace configuration differs")
    hotspot_improvement_common.write(manifest, current)
    hotspot_improvement_common.write(options.workspace / "base.json", base)
    sentences = read(options.sentences)
    hotspot_improvement_common.write(
        options.workspace / "sentences.json", sentences,
    )
    reused, fresh = fill_cache(options, base)
    candidate = read(options.workspace / "base.json")
    answers = replay_cached_text.rewrite(
        candidate, options.workspace / "cache", sentences,
    )
    audit_text_only(base, candidate)
    payload = json.dumps(candidate, ensure_ascii=False).encode("utf-8")
    (options.workspace / "candidate.json").write_bytes(payload)
    review_india_mil_submission.format_check(
        options.workspace / "candidate.json", options.workspace / "format.log",
    )
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_bytes(payload)
    hotspot_improvement_common.write(options.workspace / "manifest.json", {
        **current,
        "output": str(options.output),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "answers": answers,
        "reused_hotspots": reused,
        "fresh_calls": fresh,
        "EO_preserved": True,
        "IR_decisions_preserved": True,
        "official_format_exit": 0,
        "official_score": None,
        "status": "research_unscored",
    })
    print("MODEL_REASON_PACKAGE_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Requires explicit source caches and a fixed scored sentence bank."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, (
        "--base", "--scored", "--sentences", "--workspace", "--output",
    ))
    parser.add_argument(
        "--reuse-cache",
        type=pathlib.Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--reuse-base",
        type=pathlib.Path,
        action="append",
        default=[],
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.workers < 1:
        raise ValueError("Reason concurrency must be positive")
    run(arguments)


if __name__ == "__main__":
    main()
