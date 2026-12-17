"""Generate repeat plots, trajectory panels and LaTeX table from verified exports."""
import argparse
import csv
import json
import os
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--paper', type=Path, required=True)
    p.add_argument('--truth', type=Path, help='Optional directory with object_risk_aware ground truth exports')
    args = p.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(args.analysis/'mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageChops
    groups = json.loads((args.analysis/'group_summary.json').read_text())
    with (args.evidence/'summary.csv').open(newline='') as f:
        runs = list(csv.DictReader(f))
    figdir = args.paper/'figures'
    figdir.mkdir(exist_ok=True)
    styles = {'fixed_q75': ('Fixed q75', '#4779a6', 'o'),
              'previous_residual': ('Previous residual', '#c17723', 's'),
              'risk_aware': ('Risk-aware', '#118477', '^')}
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.4), constrained_layout=True)
    for i, obj in enumerate(('bunny', 'dragon')):
        for mode, (label, color, marker) in styles.items():
            sub = sorted((g for g in groups if g['object']==obj and g['mode']==mode), key=lambda g:g['cap'])
            for j, metric in enumerate(('motion_s', 'views', 'rmse_mm')):
                ax = axes[i, j]
                ax.errorbar([r['cap'] for r in sub], [r[metric+'_mean'] for r in sub],
                            yerr=[r[metric+'_sd'] for r in sub], color=color, marker=marker,
                            markersize=4, linewidth=1.2, capsize=2, label=label)
                ax.set_xlabel('Motion cap (s)', fontsize=8)
                ax.tick_params(labelsize=8)
                ax.grid(alpha=.23)
                if j == 0:
                    ax.plot([r['cap'] for r in sub], [r['cap'] for r in sub], '--', color='.55', linewidth=.7)
        for j, title in enumerate(('Motion time (s)', 'Active views', 'Depth RMSE (mm)')):
            axes[i, j].set_title(obj.title() + '  |  ' + title, fontsize=9)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center' if tuple(map(int,matplotlib.__version__.split('.')[:2])) >= (3,7) else 'lower center', ncol=3, fontsize=8)
    for ext in ('pdf','svg'):
        fig.savefig(figdir/('repeats.'+ext), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
    lines = [r'\begin{table*}[t]', r'\centering\small',
             r'\caption{Three serial timing repeats per condition. Motion and depth are mean $\pm$ sample standard deviation. Over counts runs with any motion-cap overrun. Coverage is the fraction of target depth pixels with a valid prediction.}',
             r'\label{tab:repeats}', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{@{}llrrrrrr@{}}', r'\toprule',
             r'Object & Gate & Cap (s) & Motion (s) & Over & Views & RMSE (mm) & Cov. \\', r'\midrule']
    for obj in ('bunny','dragon'):
        for cap in sorted({g['cap'] for g in groups if g['object']==obj}):
            for mode, (label, _, _) in styles.items():
                r = next(g for g in groups if (g['object'],g['cap'],g['mode'])==(obj,cap,mode))
                lines.append(f"{obj.title()} & {label} & {cap} & {r['motion_s_mean']:.1f} $\\pm$ {r['motion_s_sd']:.1f} & {r['overrun_runs']}/3 & {r['views_mean']:.1f} & {r['rmse_mm_mean']:.2f} $\\pm$ {r['rmse_mm_sd']:.2f} & {r['coverage_mean']:.3f} \\\\")
            lines.append(r'\addlinespace[2pt]')
        if obj == 'bunny': lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    (args.paper/'sections/repeat_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf8')

    fig, axes = plt.subplots(2, 3, figsize=(7, 4.5), constrained_layout=True)
    for i, obj in enumerate(('bunny', 'dragon')):
        cap = 35 if obj=='bunny' else 100
        for j, mode in enumerate(styles):
            row = next(r for r in runs if (r['object'],int(r['cap']),int(r['repeat']),r['mode'])==(obj,cap,1,mode))
            folder = args.evidence/row['run_id']
            if j == 0:
                with (folder/'camera_trajectory.csv').open(newline='') as f:
                    tr = list(csv.DictReader(f))
                # Object-frame measured camera positions, not a commanded path.
                axes[i,j].plot([float(r['x_m']) for r in tr], [float(r['y_m']) for r in tr], color=styles[mode][1], lw=1.3)
                nodes = [r for r in tr if r['is_observation_node']=='True']
                axes[i,j].scatter([float(r['x_m']) for r in nodes], [float(r['y_m']) for r in nodes], s=9, color='#19354a')
                axes[i,j].set_aspect('equal', adjustable='box'); axes[i,j].grid(alpha=.2)
                axes[i,j].set_xlabel('Object x (m)', fontsize=8); axes[i,j].set_ylabel('Object y (m)', fontsize=8)
                axes[i,j].set_title(obj.title()+' | fixed path', fontsize=9)
            elif j == 1:
                with (folder/'camera_trajectory.csv').open(newline='') as f:
                    tr = list(csv.DictReader(f))
                axes[i,j].plot([float(r['x_m']) for r in tr], [float(r['y_m']) for r in tr], color=styles[mode][1], lw=1.3)
                nodes = [r for r in tr if r['is_observation_node']=='True']
                axes[i,j].scatter([float(r['x_m']) for r in nodes], [float(r['y_m']) for r in nodes], s=9, color='#19354a')
                axes[i,j].set_aspect('equal', adjustable='box'); axes[i,j].grid(alpha=.2)
                axes[i,j].set_xlabel('Object x (m)', fontsize=8); axes[i,j].set_ylabel('Object y (m)', fontsize=8)
                axes[i,j].set_title('Previous path', fontsize=9)
            else:
                with (folder/'camera_trajectory.csv').open(newline='') as f:
                    tr = list(csv.DictReader(f))
                axes[i,j].plot([float(r['x_m']) for r in tr], [float(r['y_m']) for r in tr], color=styles[mode][1], lw=1.3)
                nodes = [r for r in tr if r['is_observation_node']=='True']
                axes[i,j].scatter([float(r['x_m']) for r in nodes], [float(r['y_m']) for r in nodes], s=9, color='#19354a')
                axes[i,j].set_aspect('equal', adjustable='box'); axes[i,j].grid(alpha=.2)
                axes[i,j].set_xlabel('Object x (m)', fontsize=8); axes[i,j].set_ylabel('Object y (m)', fontsize=8)
                axes[i,j].set_title('Risk-aware path', fontsize=9)
    for ext in ('pdf','svg'):
        fig.savefig(figdir/('trajectories.'+ext), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    # The same predeclared held-out view and crop for all three methods.
    if args.truth is None:
        return
    truth_root = args.truth
    fig, axes = plt.subplots(2, 4, figsize=(7, 3.7), constrained_layout=True)
    for i, obj in enumerate(('bunny','dragon')):
        cap = 35 if obj=='bunny' else 100
        truth = truth_root/obj
        folders = []
        for mode in styles:
            row = next(r for r in runs if (r['object'],int(r['cap']),int(r['repeat']),r['mode'])==(obj,cap,1,mode))
            folders.append(args.evidence/row['run_id'])
        mask = Image.open(truth/'ground_truth_mask.png').convert('L')
        for folder in folders:
            mask = ImageChops.lighter(mask, Image.open(folder/'heldout_mask.png').convert('L'))
        x0,y0,x1,y1 = mask.getbbox()
        pad = max(8, int(max(x1-x0,y1-y0)*.12))
        box = (max(0,x0-pad),max(0,y0-pad),min(mask.width,x1+pad),min(mask.height,y1+pad))
        paths = [truth/'ground_truth.png'] + [folder/'heldout_prediction.png' for folder in folders]
        for j, path in enumerate(paths):
            axes[i,j].imshow(Image.open(path).convert('RGB').crop(box))
            axes[i,j].axis('off')
            if i == 0: axes[i,j].set_title(('Target','Fixed q75','Previous','Risk-aware')[j], fontsize=9)
            if j == 0: axes[i,j].set_ylabel(obj.title(), fontsize=9)
    for ext in ('pdf','svg'):
        fig.savefig(figdir/('heldout.'+ext), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


if __name__ == '__main__':
    main()

