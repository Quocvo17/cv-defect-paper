import argparse
import gc
import os
import platform
import shutil
from pathlib import Path

import cv2
import matplotlib
import pandas as pd
import torch
import ultralytics
from ultralytics import RTDETR, YOLO

from dataset import prepare_dataset
from evaluation import benchmark, ground_truth, predict_fused, predict_view

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_SPECS = {
    "YOLOv8s": (YOLO, "yolov8s.pt"),
    "YOLO11s": (YOLO, "yolo11s.pt"),
    "RT-DETR-L": (RTDETR, "rtdetr-l.pt"),
}
HERE = Path(__file__).resolve().parent
SEED = 42


def train(args, root, device):
    checkpoints = {}
    for name, (model_type, pretrained) in MODEL_SPECS.items():
        print(f"Training: {name}", flush=True)
        model = model_type(str(args.weights.resolve() / pretrained))
        model.train(
            data=str(root / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=device, seed=SEED, deterministic=True, workers=0, amp=False,
            optimizer="AdamW", lr0=0.001, weight_decay=0.0005,
            project=str(args.output / "training"), name=name, plots=True,
        )
        checkpoints[name] = Path(model.trainer.best)
        if not checkpoints[name].is_file():
            raise FileNotFoundError(f"No validation checkpoint for {name}: {checkpoints[name]}")
        del model
        gc.collect()
        if device != "cpu":
            torch.cuda.empty_cache()
    return checkpoints


def publish(table, results, name, caption):
    table.to_csv(results / f"{name}.csv", index=False, float_format="%.6f")
    markdown = f"### {caption}\n\n{table.to_markdown(index=False, floatfmt='.3f')}\n"
    (results / f"{name}.md").write_text(markdown)
    (results / f"{name}.tex").write_text(table.to_latex(
        index=False, escape=True, float_format="%.3f", caption=caption, label=f"tab:{name}",
    ))
    print(markdown, flush=True)


def evaluate(args, device, root, manifest, checkpoints, results):
    frames = [row for row in manifest if row["split"] == "test"]
    truth = ground_truth(root, frames)
    neighbors = sum(
        before["video"] == after["video"] and before["frame"] + 1 == after["frame"]
        for before, after in zip(frames, frames[1:])
    )
    hardware = (f"CPU ({torch.get_num_threads()} threads; {platform.machine()})" if device == "cpu"
                else torch.cuda.get_device_name(device))
    (results / "run_info.txt").write_text(
        f"{'CPU smoke subset; not paper results' if args.smoke else 'Full curated dataset'}; "
        f"{len(frames)} test images ({neighbors} consecutive within-video pairs); {hardware}; "
        f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; Ultralytics {ultralytics.__version__}; "
        f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, seed={SEED}, gap={args.gap}\n"
    )
    models = {name: MODEL_SPECS[name][0](str(path)) for name, path in checkpoints.items()}
    examples = set()
    for video in ("IMG_5483", "IMG_5484", "IMG_5489"):
        sequence = [row for row in frames if row["video"] == video]
        if sequence:
            examples.add(next((after["original"] for before, after in zip(sequence, sequence[1:])
                               if after["frame"] == before["frame"] + 1), sequence[0]["original"]))
    rows = []
    for name, members in [(name, (model,)) for name, model in models.items()] + [
        ("All three", tuple(models.values())),
    ]:
        methods = {"TTA + WBF": lambda image: predict_fused(members, device, image, args.imgsz)}
        if len(members) == 1:
            methods = {"NMS": lambda image: predict_view(members[0], device, image, args.imgsz), **methods}
        for method, predict in methods.items():
            print(f"Benchmark: {name} — {method} (with/without temporal EMA)", flush=True)
            example_dir = results / "examples" / name / method
            example_dir.mkdir(parents=True)
            regular, temporal = benchmark(predict, device, root, frames, truth, examples, example_dir)
            rows.extend({"Model": name, "Post-processing": method, "Temporal EMA": smooth, **metrics}
                        for smooth, metrics in (("No", regular), ("Yes", temporal)))

    table = pd.DataFrame(rows)
    baseline = table[(table["Post-processing"] == "NMS") & (table["Temporal EMA"] == "No")]
    publish(baseline.drop(columns=["Post-processing", "Temporal EMA"]), results, "table_1_models",
            "Table 1. Model comparison (NMS)")
    publish(table[table["Temporal EMA"] == "No"].drop(columns=["Temporal EMA"]), results,
            "table_2_postprocessing", "Table 2. Image-level post-processing")
    publish(table, results, "table_3_temporal", "Table 3. Temporal smoothing on held-out frames")
    keys = ["Model", "Post-processing"]
    without = table[table["Temporal EMA"] == "No"].drop(columns=["Temporal EMA"]).set_index(keys)
    with_ema = table[table["Temporal EMA"] == "Yes"].drop(columns=["Temporal EMA"]).set_index(keys)
    publish((with_ema - without).reset_index(), results, "table_4_temporal_delta",
            "Table 4. Temporal smoothing change (EMA minus no EMA)")

    modes = {"NMS": "одиночный", "TTA + WBF": "с объединением"}
    labels = [
        f"{'Ансамбль' if row['Model'] == 'All three' else row['Model']}"
        f" — {modes[row['Post-processing']]}"
        + (", со сглаживанием" if row["Temporal EMA"] == "Yes" else "")
        for row in rows
    ]
    fig, (quality_ax, latency_ax) = plt.subplots(1, 2, sharey=True, figsize=(11, 6))
    quality_ax.barh(labels, table["mAP@0.5:0.95"], color="#27647b")
    latency_ax.barh(labels, table["Latency (ms/img)"], color="#a75043")
    quality_ax.set(xlabel="Средняя точность (пороги 0,50–0,95)", xlim=(0, 1))
    latency_ax.set(xlabel="Задержка (мс/кадр)")
    quality_ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(results / "quality_latency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    (results / "examples" / "README.txt").write_text(
        "Left: frame-local predictions. Right: temporal EMA. Confidence threshold: 0.25.\n"
        "The first test frame with a consecutive predecessor is shown for each selected video "
        "(or the first test frame if there is no consecutive pair).\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Train and benchmark defect detection models")
    parser.add_argument("--source", type=Path, default=HERE / "data/source")
    parser.add_argument("--review", type=Path, default=HERE / "data/label_review.tsv")
    parser.add_argument("--weights", type=Path, default=HERE / ".weights")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", default="0", help="CUDA device index; CPU for smoke only")
    parser.add_argument("--smoke", action="store_true", help="Train on 16 frames per video at size 160")
    parser.add_argument("--prepare-only", action="store_true", help="Create split and audit without training")
    parser.add_argument("--batch", type=int, help="Override notebook batch size")
    args = parser.parse_args()
    args.epochs, args.imgsz, batch, args.gap = (1, 160, 2, 2) if args.smoke else (50, 640, 8, 8)
    args.batch = batch if args.batch is None else args.batch
    if args.batch < 2:
        parser.error("Batch size must be at least 2")
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output = args.output.resolve()
    device = args.device if args.device == "cpu" else int(args.device)
    if not args.prepare_only and device == "cpu" and not args.smoke:
        parser.error("The full experiment requires CUDA")
    if not args.prepare_only and device != "cpu" and (device < 0 or device >= torch.cuda.device_count()):
        parser.error(f"CUDA device {device} unavailable")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    cv2.setNumThreads(1)

    args.output.mkdir(parents=True)
    root = args.output / "temporal_split"
    manifest = prepare_dataset(args.source.resolve(), args.review, HERE / "label_corrections.csv",
                               root, args.gap, args.smoke)
    if args.prepare_only:
        return

    checkpoints = train(args, root, device)
    results = args.output / "paper_results"
    results.mkdir()
    for filename in ("split_manifest.csv", "split_counts.csv", "label_review.csv"):
        shutil.copy2(root / filename, results / filename)
    for name, checkpoint in checkpoints.items():
        directory = results / "models" / name
        directory.mkdir(parents=True)
        shutil.copy2(checkpoint, directory / "best.pt")
        for filename in ("results.csv", "results.png", "args.yaml"):
            shutil.copy2(checkpoint.parent.parent / filename, directory / filename)
    evaluate(args, device, root, manifest, checkpoints, results)
    print(shutil.make_archive(str(results), "zip", root_dir=results), flush=True)


if __name__ == "__main__":
    main()
