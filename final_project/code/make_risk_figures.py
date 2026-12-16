"""Generate the admission diagram and online summary plots from collected evidence."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--diagram-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    navy, teal, amber, gray = "#19354a", "#147d78", "#b66613", "#5c6d79"

    def save(fig, name):
        for ext in ("pdf", "svg"):
            fig.savefig(args.output / (name + "." + ext), bbox_inches="tight", pad_inches=.08)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.25, 2.18))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, label, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.025",
                                   ec=color, fc=fill, lw=1.1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=navy, linespacing=1.2)

    def arrow(a, b, color=navy, style="-"):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "-|>", "color": color,
                     "lw": 1.1, "linestyle": style, "shrinkA": 0, "shrinkB": 0})

    box(.03, .72, .39, .19, "Route target\n+ current state", "#477da1", "#eaf2f7")
    box(.56, .72, .41, .19, "Forecast\n$\\mu_i+\\lambda\\sqrt{v_i}$", teal, "#e8f4f1")
    arrow((.43, .815), (.55, .815))
    box(.56, .38, .41, .19, "Fits remaining\n$B-S_i$?", amber, "#fff0d9")
    arrow((.765, .71), (.765, .58))
    box(.03, .38, .39, .19, "Execute +\nmeasure", teal, "#e8f4f1")
    arrow((.55, .475), (.43, .475))
    ax.text(.49, .52, "yes", ha="center", color=teal, fontsize=7)
    box(.03, .06, .39, .18, "Update $S,r,v$", "#477da1", "#eaf2f7")
    arrow((.225, .37), (.225, .25))
    ax.plot([.005, .005, .49, .49], [.15, .98, .98, .84], color=teal, lw=1, ls="--")
    ax.plot([.03, .005], [.15, .15], color=teal, lw=1, ls="--")
    arrow((.49, .84), (.55, .84), teal, "--")
    box(.56, .06, .41, .18, "Stop with\ncurrent map", "#8d4e53", "#f9eaeb")
    arrow((.765, .37), (.765, .25), "#8d4e53")
    ax.text(.81, .30, "no", color="#8d4e53", fontsize=7)
    save(fig, "risk_gate")

    if args.diagram_only:
        return
    if args.evidence is None:
        parser.error("--evidence is required unless --diagram-only is set")

    rows = json.loads((args.evidence / "online_summary.json").read_text(encoding="utf-8"))
    modes = ("fixed_q75", "previous_residual", "risk_aware")
    labels = ("Fixed q75", "Previous", "Risk-aware")
    colors = ("#477da1", amber, teal)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45), constrained_layout=True)
    for ax, obj in zip(axes, ("Bunny", "Dragon")):
        group = {r["mode"]: r for r in rows if r["object"] == obj}
        x = list(range(3))
        ax.bar(x, [group[m]["motion_s"] for m in modes], color=colors, width=.58)
        cap = group[modes[0]]["cap_s"]
        ax.axhline(cap, color=navy, linestyle="--", lw=1, label="Cap")
        ax.set_xticks(x, labels)
        ax.set_ylabel("Motion wall time (s)")
        ax.set_title(obj, color=navy, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(cap, *(group[m]["motion_s"] for m in modes)) * 1.18)
        for i, mode in enumerate(modes):
            r = group[mode]
            ax.annotate(str(r["active_observations"]) + " views", (i, max(cap, r["motion_s"])),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    save(fig, "online_budget")


if __name__ == "__main__":
    main()

