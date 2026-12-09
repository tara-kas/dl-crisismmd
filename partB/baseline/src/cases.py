"""Shortlist distinct paired held-out errors for human inspection after model selection."""

import csv
import textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from energy import Run, dump, load
from prepare import MANIFEST, RESULTS, LABELS, ROOT
from model import MODELS


def pairs():
    seed = load(RESULTS / "selection.json")["paired_error_analysis_seed"]
    rows = load(MANIFEST)["test"]
    merged = {r["image_id"]: dict(**r, models={}) for r in rows}
    for m in MODELS:
        with (RESULTS / "runs" / f"{m}-s{seed}" / "test_predictions.csv").open() as f:
            for p in csv.DictReader(f):
                r = merged[p["image_id"]]
                if p["true"] != r["label"]:
                    raise ValueError("ID/label disagreement")
                r["models"][m] = dict(pred=p["predicted"], probs=[float(p["p_" + c]) for c in LABELS])
    return seed, merged


def shortlist():
    with Run(
        RESULTS,
        "artefacts",
        "final",
        "review-errors",
        model="paired fusion",
        cache_used=True,
        examples=955,
        fraction=1,
    ):
        seed, merged = pairs()
        rare = LABELS[0]
        groups = {
            "rare_recovered": [],
            "new_rare_false_positive": [],
            "rare_still_missed": [],
            "common_fusion_error": [],
        }
        for r in merged.values():
            gold = r["label"]
            m = r["models"]
            b, w = m["fusion"]["pred"], m["weighted"]["pred"]
            if gold == rare and b != gold and w == gold:
                group = "rare_recovered"
            elif gold != rare and b == gold and w == rare:
                group = "new_rare_false_positive"
            elif gold == rare and b != gold and w != gold:
                group = "rare_still_missed"
            elif gold != rare and b == w and b != gold:
                group = "common_fusion_error"
            else:
                continue
            groups[group].append(r)
        out = RESULTS / "review_work"
        out.mkdir(exist_ok=True)
        shortlist = []
        for group, rows in groups.items():
            # Show several candidates with different levels of confidence for visual review.
            rows.sort(
                key=lambda r: r["models"]["weighted"]["probs"][
                    LABELS.index(r["models"]["weighted"]["pred"])
                ],
                reverse=True,
            )
            n = min(4, len(rows))
            ids = [round(i * (len(rows) - 1) / max(1, n - 1)) for i in range(n)]
            for i in ids:
                shortlist.append(dict(group=group, **rows[i]))
        dump(
            out / "candidates.json",
            dict(seed=seed, groups={k: len(v) for k, v in groups.items()}, rows=shortlist),
        )
        font_file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font = (
            ImageFont.truetype(font_file, 15) if Path(font_file).is_file() else ImageFont.load_default()
        )
        for j in range(0, len(shortlist), 4):
            batch = shortlist[j : j + 4]
            sheet = Image.new("RGB", (860, 680), "white")
            draw = ImageDraw.Draw(sheet)
            for i, r in enumerate(batch):
                x = (i % 2) * 430
                y = (i // 2) * 340
                with Image.open(ROOT / r["image"]) as im:
                    thumb = ImageOps.contain(im.convert("RGB"), (415, 223))
                    sheet.paste(thumb, (x + (420 - thumb.width) // 2, y))
                desc = f"{j + i + 1}. {r['image_id']} · {r['group']}"
                draw.text((x + 5, y + 225), desc, fill="black", font=font)
                for n, line in enumerate(textwrap.wrap(r["text"], 48)[:4]):
                    draw.text((x + 5, y + 246 + n * 17), line, fill="black", font=font)
            sheet.save(out / f"sheet-{j // 4 + 1}.jpg", quality=86)
        print({k: len(v) for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    shortlist()
