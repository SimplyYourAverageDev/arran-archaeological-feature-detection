"""
ARRAN benchmark converter for Ultralytics YOLO detection training.

The benchmark split is defined by the CSV files. This script copies only the
images referenced by those CSVs so stray files in a visualization directory do
not become unlabeled negatives.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image


CLASS_MAP = {
    "round house": 0,
    "roundhouse": 0,
    "small cairn": 1,
    "smallcairn": 1,
    "cairn": 1,
    "shieling hut": 2,
    "shieling": 2,
}

VIS_ALIASES = {
    "dtm": "DTM",
    "slope": "Slope",
    "sky_view_factor": "Sky_View_Factor",
    "svf": "Sky_View_Factor",
    "hillshade": "Hillshade",
    "open_positive": "Open_Positive",
    "open-positive": "Open_Positive",
    "local_dominance": "Local_dominance",
    "local-dominance": "Local_dominance",
}


def parse_args() -> argparse.Namespace:
    bundle_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Convert ARRAN CSV annotations to YOLO format")
    parser.add_argument(
        "--arran-root",
        default="/workspace/data/Arran_benchmark",
        help="Root directory containing ARRAN visualization folders",
    )
    parser.add_argument(
        "--visualization",
        default="open_positive",
        help="Visualization to convert (dtm, slope, svf, hillshade, open_positive, local_dominance)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output dataset directory. Defaults under the bundle's data/ directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the output directory if it already exists",
    )
    return parser.parse_args()


def canonical_visualization(name: str) -> str:
    key = name.lower().strip()
    if key not in VIS_ALIASES:
        raise ValueError(f"Unknown visualization '{name}'")
    return VIS_ALIASES[key]


def get_visualization_dir(arran_root: Path, visualization: str) -> Path:
    return arran_root / visualization


def normalize_class_name(class_name: str) -> int | None:
    key = class_name.strip().lower().replace("\r", "")
    if key in CLASS_MAP:
        return CLASS_MAP[key]
    for candidate, class_id in CLASS_MAP.items():
        if candidate in key or key in candidate:
            return class_id
    return None


def yolo_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float]:
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return tuple(max(0.0, min(1.0, value)) for value in (xc, yc, w, h))


def parse_annotations(csv_path: Path) -> dict[str, list[tuple[float, float, float, float, int]]]:
    rows: dict[str, list[tuple[float, float, float, float, int]]] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 6:
                continue
            image_name = Path(row[0].strip()).name
            class_id = normalize_class_name(row[5])
            if class_id is None:
                print(f"Skipping unknown class '{row[5]}' in {csv_path.name}")
                continue
            x1, y1, x2, y2 = map(float, row[1:5])
            rows.setdefault(image_name, []).append((x1, y1, x2, y2, class_id))
    return rows


def write_split(vis_dir: Path, split_name: str, output_dir: Path) -> tuple[int, int]:
    csv_name = "train_annotations.csv" if split_name == "train" else "valid_annotations.csv"
    csv_path = vis_dir / csv_name
    annotations = parse_annotations(csv_path)

    img_out = output_dir / "images" / split_name
    lbl_out = output_dir / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    processed = 0
    total_boxes = 0
    for image_name in sorted(annotations):
        src = vis_dir / "images" / image_name
        if not src.exists():
            raise FileNotFoundError(f"Missing image referenced by {csv_path}: {src}")
        stem = Path(image_name).stem
        out_name = f"{stem}.png"
        label_name = f"{stem}.txt"

        with Image.open(src) as image:
            width, height = image.size
            image.convert("RGB").save(img_out / out_name, format="PNG")
        with (lbl_out / label_name).open("w") as handle:
            for x1, y1, x2, y2, class_id in annotations[image_name]:
                xc, yc, w, h = yolo_box(x1, y1, x2, y2, width, height)
                handle.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                total_boxes += 1
        processed += 1

    return processed, total_boxes


def write_yaml(output_dir: Path) -> Path:
    yaml_path = output_dir / "arran.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "# ARRAN archaeological site detection benchmark",
                f"path: {output_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: round_house",
                "  1: small_cairn",
                "  2: shieling_hut",
                "",
            ]
        )
    )
    return yaml_path


def main() -> None:
    args = parse_args()
    arran_root = Path(args.arran_root).resolve()
    visualization = canonical_visualization(args.visualization)
    vis_dir = get_visualization_dir(arran_root, visualization)

    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = (bundle_root / "data" / f"arran_yolo_{visualization.lower()}").resolve()

    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"{output_dir} already exists, rerun with --force to replace it")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"ARRAN root:       {arran_root}")
    print(f"Visualization:   {vis_dir.name}")
    print(f"Output directory: {output_dir}")

    grand_images = 0
    grand_boxes = 0
    if not vis_dir.exists():
        raise FileNotFoundError(f"Visualization directory not found: {vis_dir}")

    for split in ("train", "val"):
        split_images, split_boxes = write_split(vis_dir, split, output_dir)
        grand_images += split_images
        grand_boxes += split_boxes
        print(f"{split}: {split_images} images, {split_boxes} boxes")

    yaml_path = write_yaml(output_dir)
    print(f"Dataset YAML: {yaml_path}")
    print(f"Done. Wrote {grand_images} images and {grand_boxes} labels.")


if __name__ == "__main__":
    main()
