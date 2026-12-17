"""Write results prose using verified group summaries. No inferred significance."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--paper', type=Path, required=True)
    a = p.parse_args()
    groups = json.loads((a.analysis/'group_summary.json').read_text())
    modes = ('fixed_q75','previous_residual','risk_aware')
    totals = {m: dict(over=sum(g['overrun_runs'] for g in groups if g['mode']==m),
                      gates=sum(g['total_gates'] for g in groups if g['mode']==m),
                      changed=sum(g['changed_gates'] for g in groups if g['mode']==m),
                      changed_runs=sum(g['changed_runs'] for g in groups if g['mode']==m)) for m in modes}
    risk = totals['risk_aware']
    best = []
    for obj, cap in sorted({(g['object'],g['cap']) for g in groups}):
        condition = [g for g in groups if (g['object'],g['cap'])==(obj,cap)]
        best.append(min(condition, key=lambda g:g['rmse_mm_mean'])['mode'])
    risk_best = best.count('risk_aware')
    text = r'''\section{Results}
\subsection{Historical prediction and risk-weight sweep}
Table~\ref{tab:replay} compares forecasts on held-out complete routes and their nested prefix replays. The previous-residual point forecast has the smallest mean absolute error. Adding the risk margin increases upper coverage and reduces replay overruns relative to the point forecast. The fixed reserve has fewer overruns than the risk-aware gate. These observations reuse four routes and do not support an independent-trial significance test.

Figure~\ref{fig:sweep} varies the risk weight on the same routes. At $\lambda=0,1,2$, the number of overruns is 10, 4 and 2 out of 164 nested cases, respectively. Mean utilization decreases from 94.14\% to 92.10\% and 89.71\%. Relative to $\lambda=0$, stopping changes in 30 cases at $\lambda=1$ and 61 at $\lambda=2$. These are retrospective prefixes of recorded routes, with no new map quality measurements. The sweep describes the trade-off on these traces and does not select a new online weight.

\input{sections/replay_table}
\begin{figure*}[t]
\centering
\includegraphics[width=.75\textwidth]{figures/risk_sweep.pdf}
\caption{Risk-weight sweep on four historical routes. The 164 nested caps per weight reuse the same recorded actions. Changed stops are relative to the zero-weight gate.}
\label{fig:sweep}
\end{figure*}

\subsection{Repeated online execution}
Table~\ref{tab:repeats} reports the 54 new runs. Figure~\ref{fig:repeats} shows motion time, active views and depth error across caps. The dashed line is the motion cap. Error bars are sample standard deviations over three runs, not confidence intervals. Each map is evaluated on the same eight views for its object. Depth errors must be read with target coverage, since the common valid pixels can change with the map.

Across 18 runs per gate, the fixed, previous-residual and risk-aware gates exceeded the motion cap in FIXEDOVER, PREVOVER and RISKOVER runs, respectively. On the risk-aware trajectories, the margin changed the admission decision relative to the point forecast on the same observed state at CHANGED of GATES gates, in RUNS of 18 runs. This is a local counterfactual and does not reconstruct the alternative future trajectory. Risk-aware had the lowest mean depth RMSE in BEST of six object--cap conditions. These descriptive comparisons do not establish a general quality advantage.

Figure~\ref{fig:scene} shows post-run Isaac Sim scene overviews restored from a recorded joint configuration and the measured camera paths in object coordinates. The overviews are diagnostic renders of the recorded poses, with no motion between poses implied by the restoration. Figure~\ref{fig:heldout} compares the first frozen held-out view for the first repeat at the middle cap. The crop is shared across methods for each object. These images illustrate individual maps and do not replace the eight-view metrics.

\input{sections/repeat_table}
\begin{figure*}[t]
\centering
\includegraphics[width=.96\textwidth]{figures/repeats.pdf}
\caption{Repeated online runs by object and motion cap. Lines connect condition means. Error bars show sample standard deviations across three serial timing repeats. The dashed diagonal marks the cap.}
\label{fig:repeats}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=.94\textwidth]{figures/scene_paths.pdf}
\caption{Post-run Isaac Sim overviews at recorded robot poses and measured camera paths for the middle-cap risk-aware runs. Dots mark observation nodes. The camera coordinates are object-relative.}
\label{fig:scene}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=.88\textwidth]{figures/heldout.pdf}
\caption{First frozen held-out target and terminal Gaussian renders for the first repeat at the middle cap. The same target view and crop are used across gates for each object.}
\label{fig:heldout}
\end{figure*}
'''
    for key, value in {'FIXEDOVER':totals[modes[0]]['over'], 'PREVOVER':totals[modes[1]]['over'],
                       'RISKOVER':risk['over'], 'CHANGED':risk['changed'], 'GATES':risk['gates'],
                       'RUNS':risk['changed_runs'], 'BEST':risk_best}.items():
        text = text.replace(key, str(value))
    (a.paper/'sections/results.tex').write_text(text, encoding='utf8')
    print('Wrote results with risk-aware totals', risk, 'lowest RMSE conditions', risk_best)


if __name__ == '__main__':
    main()

