"""Build paper figures from archived simulator renders and motion traces."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = None
ASSETS = ROOT / "experiments/evidence/raw/visual"
FIG = ROOT / "paper/figures"
PAIR = {
    "Bunny": ("20261128T080231Z_p23_quality_bunny_pair_r03", "p23_bunny_matte_hv00", [0, 4, 12, 19]),
    "Dragon": ("20261128T232155Z_p23_quality_dragon_pair_r04", "novel_00", [0, 8, 18, 30]),
}
RUNS = {
    "Bunny": ["20261128T030544Z_p22_online_bunny_matte_fixed_r06", "20261128T062918Z_p22_online_bunny_matte_nbpp_r08"],
    "Dragon": ["20261128T223231Z_p22_online_dragon_fixed_pair02_r02", "20261128T212829Z_p22_online_dragon_nbpp_pair02_r01"],
}


def extract():
    """Optional read-only extraction from original simulator output."""
    manifest = []
    def copy(src, name):
        dst = ASSETS / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        manifest.append({"file": name, "source": str(src), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    for obj, (pair, view, counts) in PAIR.items():
        for policy in ("fixed", "nbpp"):
            for n in counts:
                variant = "shared_observation_0000" if obj == "Dragon" and n == 0 else f"{policy}_observation_{n:04d}"
                src = SOURCE / pair / "official_cuda" / variant / "renders" / view / "gaussian_rgb.png"
                copy(src, f"{obj}_{policy}_{n:04d}.png")
        for policy, run in zip(("fixed", "nbpp"), RUNS[obj]):
            src = SOURCE / run
            copy(src / "rgbd/observation_0000_rgb.png", f"{obj}_{policy}_rgb.png")
            copy(src / "rgbd/observation_0000_depth.png", f"{obj}_{policy}_depth.png")
            points = []
            for file in sorted((src / "robot_trajectory").glob("to_observation_*.jsonl")):
                with file.open(encoding="utf-8") as stream:
                    step = int(file.stem.split("_")[-1])
                    points.extend((step, json.loads(line)["T_object_camera_optical"]) for line in stream)
            import numpy as np
            dst = ASSETS / f"{obj}_{policy}_camera.csv"
            xyz = np.asarray([p[1] for p in points])[:, :3, 3]
            np.savetxt(dst, np.column_stack(([p[0] for p in points], xyz)), delimiter=",",
                       header="step,x,y,z", comments="")
            manifest.append({"file": dst.name, "source": str(src / "robot_trajectory"), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    (ASSETS / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import os
    FIG.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(ROOT / "tmp/mplconfig")
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 4, figsize=(7.1, 5.7))
    for row, (obj, (_, _, counts)) in enumerate(PAIR.items()):
        for j, policy in enumerate(("fixed", "nbpp")):
            for col, n in enumerate(counts):
                ax = axes[2 * row + j, col]
                im = Image.open(ASSETS / f"{obj}_{policy}_{n:04d}.png").convert("RGB")
                # Same centered crop for all held-out images, preserving scale.
                w, h = im.size
                ax.imshow(im.crop((w//2-100, h//2-100, w//2+100, h//2+100)))
                ax.set_xticks([])
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(f"{obj} {policy.upper()}")
                if row == 0 and j == 0:
                    ax.set_title(f"{n} observations")
                if row == 1 and j == 0:
                    ax.set_title(f"{n} observations")
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / "reconstruction_progress.pdf", bbox_inches="tight")
    plt.close(fig)
    fig = plt.figure(figsize=(7.1, 3.1))
    for i, obj in enumerate(PAIR, 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        for policy, color in [("fixed", "#4477AA"), ("nbpp", "#CC7733")]:
            p = np.loadtxt(ASSETS / f"{obj}_{policy}_camera.csv", delimiter=",", skiprows=1)
            ax.plot(*p[:, 1:].T, color=color, linewidth=1, label=policy.upper())
        ax.set_title(obj)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "camera_paths.pdf", bbox_inches="tight")
    plt.close(fig)
    with (ROOT / "experiments/evidence/derived/execution_budget_pacing/common_budget_prefix_replay.csv").open(encoding="utf-8-sig") as stream:
        replay = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(7.1, 3.1))
    for i, obj in enumerate(PAIR, 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        for policy, label in [("fixed", "Fixed"), ("nbpp", "NBP-P")]:
            p = np.loadtxt(ASSETS / f"{obj}_{policy}_camera.csv", delimiter=",", skiprows=1)
            row = next(r for r in replay if r["object"] == obj and r["policy"] == label
                       and float(r["budget_fraction_of_lower_full_trace"]) == .5
                       and r["method"] == "previous_residual")
            n = int(row["admitted_observations"])
            ax.plot(*p[:, 1:].T, color="#a4aab1", linestyle="--", linewidth=.7)
            q = p[p[:, 0] <= n]
            if len(q):
                ax.plot(*q[:, 1:].T, linewidth=1.4, label=label + f" ({n})")
                ax.scatter(*q[-1, 1:], marker="*", s=35)
        ax.set_title(obj + " · 50% budget")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_zlabel("z (m)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "budget_camera_paths.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.2))
    for row, obj in enumerate(PAIR):
        for col, modality in enumerate(("rgb", "depth")):
            ax = axes[row, col]
            ax.imshow(Image.open(ASSETS / f"{obj}_fixed_{modality}.png"))
            ax.set_title(f"{obj} · {modality.upper()} at start")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "simulated_observations.pdf", bbox_inches="tight")
    plt.close(fig)
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.1, 2.6))
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.axis("off")
    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.04",
                                    facecolor=color, edgecolor="#34495e", linewidth=1))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=8)
    def arrow(a,b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#34495e", lw=1))
    box(.2, 2.5, 2.4, .9, "ObjSplat\nrecorded route", "#dce8f3")
    box(3.2, 2.5, 2.4, .9, "Nominal duration\n+ time calibration", "#d7eee5")
    box(6.2, 2.5, 2.0, .9, "Budget check", "#fce8c2")
    box(8.7, 2.5, 1.1, .9, "Stop", "#fce8c2")
    box(6.2, .5, 2.0, .9, "Replay next\naction", "#dce8f3")
    box(3.2, .5, 2.4, .9, "Update residual\nand time scale", "#d7eee5")
    arrow((2.6,2.95),(3.2,2.95))
    arrow((5.6,2.95),(6.2,2.95))
    arrow((8.2,2.95),(8.7,2.95))
    ax.text(8.45,3.22,"No",ha="center",fontsize=7)
    arrow((7.2,2.5),(7.2,1.4))
    ax.text(7.4,1.9,"Yes",fontsize=7)
    arrow((6.2,.95),(5.6,.95))
    arrow((4.4,1.4),(4.4,2.5))
    ax.text(.2,.6,"Blue  |  recorded inputs\nGreen  |  time estimation\nAmber  |  admission", fontsize=7, va="bottom")
    fig.savefig(FIG / "budget_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG / "budget_architecture.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-root", type=Path, help="Original objsplat_reproduction output directory")
    args = parser.parse_args()
    if args.extract_root:
        SOURCE = args.extract_root
        extract()
    build()

