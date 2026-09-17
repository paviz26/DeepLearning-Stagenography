#!/usr/bin/env python3
"""
Data augmentation script for DIV2K dataset.
Flips training images (horizontal flip) and saves them with prefix 'aug'.
"""

import argparse
from pathlib import Path
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def augment_image(img_path: Path, prefix: str = "aug", flip_mode: str = "horizontal") -> Path:
    """Load image, flip it, and save with the augmented prefix."""
    new_filename = f"{prefix}{img_path.name}"
    out_path = img_path.parent / new_filename

    with Image.open(img_path) as img:
        if flip_mode == "horizontal":
            flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif flip_mode == "vertical":
            flipped = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif flip_mode == "both":
            flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        else:
            raise ValueError(f"Unknown flip mode: {flip_mode}")

        flipped.save(out_path)

    return out_path


def main():
    default_dir = Path(__file__).resolve().parent / "dataset" / "DIV2K" / "DIV2K_train_HR"

    parser = argparse.ArgumentParser(description="Augment dataset images with flipped copies.")
    parser.add_argument(
        "--folder",
        type=str,
        default=str(default_dir),
        help="Path to folder containing images (default: dataset/.../X2)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="aug",
        help="Prefix to prepend to filename (default: 'aug', produces 'aug0001x2.png')",
    )
    parser.add_argument(
        "--flip",
        choices=["horizontal", "vertical", "both"],
        default="horizontal",
        help="Flip direction (default: 'horizontal')",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel worker processes (default: 8)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned operations without saving files",
    )

    args = parser.parse_args()
    folder_path = Path(args.folder)

    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Error: Directory '{folder_path}' does not exist.")
        return

    # Find all PNG/JPG images, excluding already augmented files
    image_files = sorted(
        p for p in folder_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        and not p.name.startswith(args.prefix)
    )

    print(f"Found {len(image_files)} original images in {folder_path}")
    if not image_files:
        print("No images found to augment.")
        return

    if args.dry_run:
        print(f"[Dry run] Would create {len(image_files)} augmented images with prefix '{args.prefix}' and mode '{args.flip}'.")
        for img in image_files[:5]:
            print(f"  {img.name} -> {args.prefix}{img.name}")
        if len(image_files) > 5:
            print(f"  ... and {len(image_files) - 5} more.")
        return

    print(f"Augmenting images (flip={args.flip}, prefix='{args.prefix}', workers={args.workers})...")

    pbar = tqdm(total=len(image_files), desc="Augmenting") if tqdm else None
    count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(augment_image, img_path, args.prefix, args.flip): img_path
            for img_path in image_files
        }
        for future in as_completed(futures):
            future.result()
            count += 1
            if pbar:
                pbar.update(1)
            elif count % 100 == 0 or count == len(image_files):
                print(f"Progress: {count}/{len(image_files)} images processed")

    if pbar:
        pbar.close()

    print(f"Done! Successfully created {count} augmented images in {folder_path}")


if __name__ == "__main__":
    main()
