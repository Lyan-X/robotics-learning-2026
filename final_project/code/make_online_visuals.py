"""Make a fixed first-held-out-view montage from source-hashed simulator exports."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visuals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageChops

    def crop(folder, image_name, mask_name, other_mask=None):
        image = Image.open(folder / image_name).convert("RGB")
        mask = Image.open(folder / mask_name).convert("L")
        if other_mask:
            mask = ImageChops.lighter(mask, Image.open(folder / other_mask).convert("L"))
        box = mask.getbbox()
        if box is None:
            return image
        x0, y0, x1, y1 = box
        pad = max(8, int(max(x1 - x0, y1 - y0) * .12))
        return image.crop((max(0, x0 - pad), max(0, y0 - pad),
                           min(image.width, x1 + pad), min(image.height, y1 + pad)))

    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.8), constrained_layout=True)
    for row, obj in enumerate(("bunny", "dragon")):
        folder = args.visuals / (obj + "_risk_aware")
        images = [crop(folder, "initial_rgb.png", "initial_mask.png"),
                  crop(folder, "ground_truth.png", "ground_truth_mask.png", "prediction_mask.png"),
                  crop(folder, "prediction.png", "ground_truth_mask.png", "prediction_mask.png")]
        for col, image in enumerate(images):
            axes[row, col].imshow(image)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(("Initial sensor RGB", "Held-out target", "Terminal surfels")[col], fontsize=9)
        axes[row, 0].text(.02, .06, obj.title(), transform=axes[row, 0].transAxes, fontsize=9,
                          color="#19354a", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(args.output / ("online_reconstruction." + ext), bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


if __name__ == "__main__":
    main()
