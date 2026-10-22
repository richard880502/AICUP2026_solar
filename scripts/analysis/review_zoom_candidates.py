"""Renders actual red hotspot polygons for fixed zoom diagnostic examples.

Example:
    python -m scripts.analysis.review_zoom_candidates --root EXP --output WEB

These are unscored research decisions, not ground truth. No coordinates or
selection decisions are edited by this renderer. Object numbers are one-based.
"""

import argparse
import html
import pathlib
from typing import Any

import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

from pvdefect import cli
from scripts.analysis import hotspot_improvement_common


def render(key: str, objects: list[Any], path: pathlib.Path) -> int:
    """Draws original polygon vertices and submitted object numbers."""
    with PIL.Image.open(pathlib.Path("data/raw/9_30_test_set") / key) as opened:
        image = opened.convert("RGB")
    draw = PIL.ImageDraw.Draw(image)
    font = PIL.ImageFont.truetype("DejaVuSans.ttf", 14)
    count = 0
    for index, item in enumerate(objects, 1):
        if item["label"] != "hotspot":
            continue
        points = [tuple(point) for point in item["points"]]
        draw.line(points + points[:1], fill="red", width=2)
        draw.text(points[0], str(index), fill="red", font=font)
        count += 1
    image.save(path)
    return count


def build(
    root: pathlib.Path,
    destination: pathlib.Path,
    include_highres: bool = False,
) -> None:
    """Pins candidate hashes and renders a fixed set of difficult examples."""
    paths = {
        "scored_parent": pathlib.Path(
            "outputs/submissions/best/manual_local15_text8287.json",
        ),
        "multiscale": root / "multiscale/evaluation/candidate_model.json",
        "foreground": (
            root / "multiscale_foreground/evaluation/candidate_model.json"
        ),
        "tiles": root / "multiscale_tiles/evaluation/candidate_model.json",
    }
    if include_highres:
        paths["highres"] = (
            root / "diverse_highres/evaluation/candidate_model.json"
        )
    submissions = {
        name: hotspot_improvement_common.read(path)
        for name, path in paths.items()
    }
    destination.mkdir(parents=True, exist_ok=False)
    sections = []
    for identifier in ("063", "114", "130", "137", "155", "225",
                       "255", "262", "432", "309"):
        key = f"test/IR/image/test_{identifier}.jpg"
        cards = []
        for name, submission in submissions.items():
            filename = f"test_{identifier}_{name}.png"
            count = render(key, submission[key], destination / filename)
            cards.append(
                f"<article><p>{html.escape(name)}: {count} hotspot</p>"
                f'<a href="{filename}"><img loading="lazy" '
                f'src="{filename}" alt="test_{identifier} {name}"></a>'
                "</article>"
            )
        sections.append(
            f"<h2>test_{identifier}</h2><section>"
            + "".join(cards) + "</section>"
        )
    page = (
        '<!doctype html><html lang="zh-Hant"><meta charset="utf-8">'
        "<title>Zoom diagnostics</title><style>"
        "body{background:#17191b;color:white;font-family:sans-serif}"
        "section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));"
        "gap:12px}img{width:100%}article{background:#24282b;padding:8px}"
        "</style><h1>原圖、前景裁切與分塊對照</h1>"
        "<p>紅框為各候選實際預測，非真值。編號從1開始；"
        "只有 scored_parent 已取得官方分數，其餘為未評分研究版本。</p>"
        + "".join(sections) + "</html>"
    )
    (destination / "index.html").write_text(page, encoding="utf-8")
    hotspot_improvement_common.write(destination / "manifest.json", {
        name: {"path": str(path), "sha256": (
            hotspot_improvement_common.digest(path)
        )} for name, path in paths.items()
    })


def main() -> None:
    """Requires complete candidate artifacts and a fresh destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--root", "--output"))
    parser.add_argument("--include-highres", action="store_true")
    arguments = parser.parse_args()
    build(
        arguments.root,
        arguments.output,
        arguments.include_highres,
    )


if __name__ == "__main__":
    main()
