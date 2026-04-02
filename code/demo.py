"""
Gradio demo for ARRAN validation-set inspection.

This app lets you:
- pick a validation image from the cleaned ARRAN bundle
- optionally upload your own image instead
- run the best YOLO26l checkpoint
- compare predicted boxes against ground-truth labels side by side
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw
from ultralytics import YOLO


CLASS_NAMES = {
    0: "round_house",
    1: "small_cairn",
    2: "shieling_hut",
}

CLASS_COLORS = {
    0: "#ef4444",
    1: "#22c55e",
    2: "#3b82f6",
}


def parse_args() -> argparse.Namespace:
    bundle_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the ARRAN validation demo in Gradio")
    parser.add_argument(
        "--model",
        default=str(bundle_root / "runs" / "best_yolo26l_open_positive" / "weights" / "best.pt"),
        help="Path to the YOLO checkpoint to use for inference",
    )
    parser.add_argument(
        "--data",
        default=str(bundle_root / "data" / "arran_yolo_open_positive" / "arran.yaml"),
        help="Path to the ARRAN YOLO dataset YAML",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    return parser.parse_args()


def load_dataset_paths(data_yaml: Path) -> tuple[Path, Path]:
    yaml_text = data_yaml.read_text(encoding="utf-8").splitlines()
    root = None
    val_rel = None
    for line in yaml_text:
        if line.startswith("path:"):
            root = Path(line.split(":", 1)[1].strip()).resolve()
        elif line.startswith("val:"):
            val_rel = line.split(":", 1)[1].strip()
    if root is None or val_rel is None:
        raise ValueError(f"Could not parse dataset YAML: {data_yaml}")
    val_images = root / val_rel
    val_labels = root / "labels" / "val"
    if not val_images.exists() or not val_labels.exists():
        raise FileNotFoundError(f"Validation paths not found under {root}")
    return val_images, val_labels


def draw_box(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], text: str, color: str) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    label_box = (x1, max(0, y1 - 20), x1 + (8 * len(text)) + 10, y1)
    draw.rectangle(label_box, fill=color)
    draw.text((x1 + 4, max(0, y1 - 18)), text, fill="white")


def draw_ground_truth(image_path: Path, label_path: Path) -> tuple[Image.Image, dict[str, int]]:
    image = Image.open(image_path).convert("RGB")
    drawn = image.copy()
    draw = ImageDraw.Draw(drawn)
    counts = {name: 0 for name in CLASS_NAMES.values()}

    if not label_path.exists():
        return drawn, counts

    width, height = image.size
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls_id_str, xc_str, yc_str, w_str, h_str = line.split()
        cls_id = int(cls_id_str)
        xc = float(xc_str) * width
        yc = float(yc_str) * height
        bw = float(w_str) * width
        bh = float(h_str) * height
        x1 = xc - (bw / 2.0)
        y1 = yc - (bh / 2.0)
        x2 = xc + (bw / 2.0)
        y2 = yc + (bh / 2.0)
        name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        counts[name] = counts.get(name, 0) + 1
        draw_box(draw, (x1, y1, x2, y2), f"GT {name}", CLASS_COLORS.get(cls_id, "#ffffff"))

    return drawn, counts


def draw_predictions(model: YOLO, image: Image.Image, conf: float, iou: float) -> tuple[Image.Image, dict[str, int]]:
    results = model.predict(source=image, conf=conf, iou=iou, verbose=False)
    result = results[0]
    plotted = Image.fromarray(result.plot()[:, :, ::-1])
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for box in result.boxes:
        cls_id = int(box.cls.item())
        name = result.names[cls_id]
        counts[name] = counts.get(name, 0) + 1
    return plotted, counts


def format_summary(source_name: str, gt_counts: dict[str, int], pred_counts: dict[str, int], conf: float) -> str:
    lines = [
        f"Image: {source_name}",
        f"Confidence threshold: {conf:.2f}",
        "",
        "Ground truth:",
    ]
    lines.extend(f"- {name}: {gt_counts.get(name, 0)}" for name in CLASS_NAMES.values())
    lines.append("")
    lines.append("Predictions:")
    lines.extend(f"- {name}: {pred_counts.get(name, 0)}" for name in CLASS_NAMES.values())
    return "\n".join(lines)


def build_app(model_path: Path, data_yaml: Path) -> gr.Blocks:
    model = YOLO(str(model_path))
    val_images_dir, val_labels_dir = load_dataset_paths(data_yaml)
    val_image_paths = sorted(val_images_dir.glob("*.png"))
    if not val_image_paths:
        raise FileNotFoundError(f"No validation images found in {val_images_dir}")
    image_choices = [path.name for path in val_image_paths]
    val_lookup = {path.name: path for path in val_image_paths}

    def run_demo(selected_name: str, uploaded_image, conf: float, iou: float):
        if uploaded_image is not None:
            source_name = "uploaded_image"
            image = Image.fromarray(uploaded_image).convert("RGB")
            gt_image = image.copy()
            gt_counts = {name: 0 for name in CLASS_NAMES.values()}
        else:
            image_path = val_lookup[selected_name]
            label_path = val_labels_dir / f"{image_path.stem}.txt"
            image = Image.open(image_path).convert("RGB")
            gt_image, gt_counts = draw_ground_truth(image_path, label_path)
            source_name = image_path.name

        pred_image, pred_counts = draw_predictions(model, image, conf, iou)
        summary = format_summary(source_name, gt_counts, pred_counts, conf)
        return pred_image, gt_image, summary

    with gr.Blocks(title="ARRAN Validation Demo") as app:
        gr.Markdown(
            """
            # ARRAN Validation Demo
            Compare model predictions against ground-truth labels on validation images.
            You can also upload your own image, but uploaded images will not have ground-truth boxes.
            """
        )

        with gr.Row():
            selected_name = gr.Dropdown(
                choices=image_choices,
                value=image_choices[0],
                label="Validation image",
            )
            uploaded_image = gr.Image(label="Or upload image", type="numpy")

        with gr.Row():
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence")
            iou = gr.Slider(0.10, 0.95, value=0.45, step=0.05, label="IoU")

        run_button = gr.Button("Run inference", variant="primary")

        with gr.Row():
            pred_image = gr.Image(label="Model predictions")
            gt_image = gr.Image(label="Ground truth")

        summary = gr.Textbox(label="Summary", lines=10)

        run_button.click(
            fn=run_demo,
            inputs=[selected_name, uploaded_image, conf, iou],
            outputs=[pred_image, gt_image, summary],
        )

        app.load(
            fn=run_demo,
            inputs=[selected_name, uploaded_image, conf, iou],
            outputs=[pred_image, gt_image, summary],
        )

    return app


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).resolve()
    data_yaml = Path(args.data).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    app = build_app(model_path, data_yaml)
    app.launch(server_name=args.host, server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
