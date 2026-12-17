"""Compose post-run Isaac overviews and recorded camera paths, with provenance."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(args.output/'mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    with (args.evidence/'summary.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.8), gridspec_kw={'width_ratios':[1.7,1]}, constrained_layout=True)
    for i, (obj, cap) in enumerate((('bunny',35),('dragon',100))):
        scene = args.scene/obj
        provenance = json.loads((scene/'provenance.json').read_text())
        image = scene/'overview_frames/frame_000001.png'
        assert hashlib.sha256(image.read_bytes()).hexdigest() == provenance['image_sha256']
        row = next(r for r in rows if (r['object'],int(r['cap']),int(r['repeat']),r['mode']) == (obj,cap,1,'risk_aware'))
        assert provenance['run_id'] == row['run_id']
        traj = args.evidence/row['run_id']/'camera_trajectory.csv'
        assert hashlib.sha256(traj.read_bytes()).hexdigest() == provenance['trajectory_sha256']
        overview = Image.open(image)
        # Common crop of the raw 960 x 540 render, showing the workcell.
        assert overview.size == (960, 540)
        axes[i,0].imshow(overview.crop((245, 175, 690, 520))); axes[i,0].axis('off')
        axes[i,0].set_title(obj.title()+' | restored recorded pose', fontsize=9)
        with traj.open(newline='') as f:
            samples = list(csv.DictReader(f))
        nodes = [r for r in samples if r['is_observation_node']=='True']
        ax=axes[i,1]
        ax.plot([float(r['x_m']) for r in samples], [float(r['y_m']) for r in samples], color='#118477', lw=1.2)
        ax.scatter([float(r['x_m']) for r in nodes], [float(r['y_m']) for r in nodes], color='#19354a', s=9)
        ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.25)
        ax.set(xlabel='Object x (m)', ylabel='Object y (m)', title='Measured camera path')
        ax.tick_params(labelsize=8); ax.title.set_fontsize(9)
    args.output.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg'):
        fig.savefig(args.output/('scene_paths.'+ext), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    main()

