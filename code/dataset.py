import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

CLASSES = ("normal", "defect")
SPLITS = ("train", "val", "test")
FRAME_NAME = re.compile(r"(IMG_\d{4})_(\d+)\.jpg")
EXPECTED_CLASSES = dict(zip(range(5483, 5492), [(0,), (1,), (0,), (1,), (0,), (1,), (0, 1), (0,), (1,)]))


def read_boxes(path):
    rows = []
    for line in path.read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        if (c not in (0, 1) or not all(map(math.isfinite, (x, y, w, h)))
                or min(w, h) <= 0 or min(x - w / 2, y - h / 2) < -1e-5
                or max(x + w / 2, y + h / 2) > 1 + 1e-5):
            raise ValueError(f"Invalid label in {path}: {line}")
        rows.append((int(c), x, y, w, h))
    return rows


def read_csv(path, delimiter=","):
    with path.open(newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reviewed_labels(review_path, corrections_path, source, output):
    flags = defaultdict(set)
    for row in read_csv(review_path, "\t"):
        flags[row["filename"]].add(row["note"])
    rows = read_csv(corrections_path)
    corrections = {row["filename"]: row for row in rows}
    if len(corrections) != len(rows) or not corrections.keys() <= flags.keys():
        raise ValueError("Corrections must uniquely identify flagged frames")

    replacements = {}
    audit = []
    for filename, notes in sorted(flags.items()):
        path = (source / "labels" / filename).with_suffix(".txt")
        original = path.read_text().strip().replace("\n", ";")
        row = corrections.get(filename)
        decision = row["decision"] if row else "ok"
        if decision == "fixed":
            boxes = []
            for box in row["boxes_360x202"].split(";"):
                c, x0, y0, x1, y1 = map(int, box.split())
                if not (0 <= x0 < x1 <= 360 and 0 <= y0 < y1 <= 202):
                    raise ValueError(f"Invalid correction: {filename}: {box}")
                boxes.append((c, (x0+x1)/720, (y0+y1)/404, (x1-x0)/360, (y1-y0)/202))
            replacements[filename] = boxes
            final = ";".join(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}" for c, x, y, w, h in boxes)
        elif decision == "dropped":
            replacements[filename] = None
            final = ""
        elif decision == "ok" and row is None:
            final = original
        else:
            raise ValueError(f"Invalid decision: {filename}: {decision}")
        audit.append(dict(filename=filename, decision=decision, flags="; ".join(sorted(notes)),
                          reason=row["reason"] if row else "Acceptable visible-product box",
                          original_yolo=original, final_yolo=final))
    write_csv(output, audit)
    print("Label review:", dict(Counter(row["decision"] for row in audit)), flush=True)
    return replacements


def assign_chunks(frames, gap):
    frames = sorted(frames)
    usable = len(frames) - 2 * gap
    if gap < 0 or usable < 3:
        raise ValueError(f"Insufficient frames ({len(frames)}) for gap={gap}")
    train = min(max(round(.70 * usable), 1), usable - 2)
    val = min(max(round(.15 * usable), 1), usable - train - 1)
    assignments = ["train"] * train + ["gap"] * gap + ["val"] * val + ["gap"] * gap
    return zip(frames, assignments + ["test"] * (usable - train - val))


def prepare_dataset(source, review, corrections, root, gap, smoke):
    if yaml.safe_load((source / "data.yaml").read_text())["names"] != list(CLASSES):
        raise ValueError(f"Expected class order {CLASSES}")
    root.mkdir()
    replacements = reviewed_labels(review, corrections, source, root / "label_review.csv")
    groups = defaultdict(dict)
    for image in sorted((source / "images").glob("*.jpg")):
        match = FRAME_NAME.fullmatch(image.name)
        if match is None:
            raise ValueError(f"Unexpected frame name: {image.name}")
        video, frame = match[1], int(match[2])
        expected = EXPECTED_CLASSES[int(video[4:])]
        original = read_boxes(source / "labels" / image.with_suffix(".txt").name)
        boxes = replacements.get(image.name, original)
        for labels in (original, boxes):
            if labels is not None and tuple(sorted(c for c, *_ in labels)) != expected:
                raise ValueError(f"Classes/count do not match video metadata: {image.name}")
        if boxes is not None:
            groups[video][frame] = (image, boxes)

    for split in SPLITS:
        for sub in ("images", "labels"):
            (root / split / sub).mkdir(parents=True)
    manifest, counts = [], Counter()
    for video, frames in sorted(groups.items()):
        frames = dict(sorted(frames.items())[:16]) if smoke else frames
        for frame, split in assign_chunks(frames, gap):
            image, boxes = frames[frame]
            manifest.append(dict(video=video, frame=frame, original=image.name, split=split))
            counts[video, split, "images"] += 1
            for c, *_ in boxes:
                counts[video, split, CLASSES[c]] += 1
            if split == "gap":
                continue
            (root / split / "images" / image.name).symlink_to(image.resolve())
            (root / split / "labels" / image.with_suffix(".txt").name).write_text(
                "".join(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n" for c, x, y, w, h in boxes)
            )

    for split in SPLITS:
        for name in CLASSES:
            if not any(counts[video, split, name] for video in groups):
                raise ValueError(f"Class {name} missing in {split}")
    write_csv(root / "split_manifest.csv", manifest)
    write_csv(root / "split_counts.csv", [
        dict(video=video, split=split, **{k: counts[video, split, k] for k in ("images", *CLASSES)})
        for video in sorted(groups) for split in (*SPLITS, "gap")
    ])
    (root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(root), **{split: f"{split}/images" for split in SPLITS},
        "names": list(CLASSES),
    }, sort_keys=False))
    return manifest
