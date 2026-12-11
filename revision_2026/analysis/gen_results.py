"""Generate the LaTeX Results section of the FedCTX-IoT paper from analysis/summary.json.
Values that are not yet available are printed in red via \\rerun{...}."""
import json, sys, numpy as np
S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'analysis/summary.json'))
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results_section.tex'
M = ['fedavg_cnn', 'fedprox_cnn', 'fedavg_lstm', 'fedavg_ct', 'fedrep_ct', 'fedctx']
LAB = dict(fedavg_cnn='FedAvg + CNN', fedprox_cnn='FedProx + CNN', fedavg_lstm='FedAvg + LSTM',
           fedavg_ct='FedAvg + CNN-Trans', fedrep_ct='FedRep + CNN-Trans', fedctx=r'\fedctx{} (DP)')
DSL = dict(ciciot='CICIoT2023', edge='Edge-IIoTset', nbaiot='N-BaIoT')
main = S['main']; P = S['privacy']; A = S['ablation']; B = S['byzantine']; X = S.get('xai', {}); E = S['efficiency']; N = S.get('noniid', {})
f = lambda v, d=2: f"{v:.{d}f}"
def mv(ds, task, m, k, scale=100):
    x = main.get(f'{ds}|{task}', {}).get(m)
    return None if x is None else (x[k][0] * scale, x[k][1] * scale, x['n'])
def R(s, ok): return s if ok else r'\rerun{' + s + '}'

def main_table(task, label, caption):
    rows = []
    for ds in ('ciciot', 'edge', 'nbaiot'):
        have = f'{ds}|{task}' in main
        rows.append(r'\multicolumn{6}{l}{\textit{' + DSL[ds] + r'}} \\')
        if not have:
            rows.append(r'\multicolumn{6}{l}{\rerun{(runs in progress)}} \\'); continue
        best = max((m for m in M if main[f'{ds}|{task}'].get(m)), key=lambda m: main[f'{ds}|{task}'][m]['f1_macro'][0])
        for m in M:
            x = main[f'{ds}|{task}'].get(m)
            if x is None: continue
            cells = []
            for k in ('acc', 'prec_macro', 'rec_macro', 'f1_macro'):
                c = f"{x[k][0]*100:.2f}{{\\scriptsize$\\pm${x[k][1]*100:.2f}}}"; cells.append(r'\textbf{' + c + '}' if m == best else c)
            c = f"{x['auc'][0]:.3f}"; cells.append(r'\textbf{' + c + '}' if m == best else c)
            rows.append(f"\\quad {LAB[m]} & " + ' & '.join(cells) + r' \\')
        rows.append(r'\midrule')
    rows = rows[:-1] if rows[-1] == r'\midrule' else rows
    return (r"""\begin{table}[H]
	\centering\small
	\caption{""" + caption + r"""}
	\label{""" + label + r"""}
	\begin{tabular}{lccccc}
		\toprule
		\textbf{Method} & \textbf{Accuracy} & \textbf{Macro-P} & \textbf{Macro-R} & \textbf{Macro-F1} & \textbf{AUC} \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rows) + r"""
		\bottomrule
	\end{tabular}
\end{table}
""")

def nseeds(task):
    ns = [x['n'] for k, v in main.items() if k.endswith('|' + task) for x in v.values()]
    return (min(ns), max(ns)) if ns else (0, 0)

s = []
s.append(r"""\section{Results}
\label{sec:results}

All numbers in this section come from the runs described in
Section~\ref{sec:methods:setup}; tables report mean $\pm$ standard
deviation over seeds. The complete per-run results, including
configurations and training histories, are released with the code.

\subsection{Overall Detection Performance}
\label{sec:results:performance}
""")
mc = {ds: main.get(f'{ds}|mc', {}) for ds in ('ciciot', 'edge', 'nbaiot')}
g = lambda ds, m: mc[ds][m]['f1_macro'][0] * 100
st = {(x['ds'], x['task'], x['base']): x for x in S['stats']}
s.append(r"""Table~\ref{tab:main_results} reports the multi-class results.
Three observations hold on all three datasets. First, the
CNN-Transformer network is the strongest architecture: with
plain FedAvg it improves macro-F1 over the 1D-CNN by """ +
f"{g('ciciot','fedavg_ct')-g('ciciot','fedavg_cnn'):.1f}, {g('edge','fedavg_ct')-g('edge','fedavg_cnn'):.1f} and {g('nbaiot','fedavg_ct')-g('nbaiot','fedavg_cnn'):.1f}" + r"""
points on CICIoT2023, Edge-IIoTset and N-BaIoT. Second,
\fedctx{}, which is the only method trained with differential
privacy, is significantly better than the non-private FedAvg + CNN
baseline on every dataset (+""" +
f"{st[('ciciot','mc','fedavg_cnn')]['mean']:.2f}, +{st[('edge','mc','fedavg_cnn')]['mean']:.2f} and +{st[('nbaiot','mc','fedavg_cnn')]['mean']:.2f}" + r""" points,
Holm-adjusted $p<0.05$, Table~\ref{tab:stats}) and is
statistically indistinguishable from the non-private FedAvg on
the same CNN-Transformer (""" +
f"{st[('ciciot','mc','fedavg_ct')]['mean']:+.2f}, {st[('edge','mc','fedavg_ct')]['mean']:+.2f} and {st[('nbaiot','mc','fedavg_ct')]['mean']:+.2f}" + r""" points).
Third, the non-private FedRep, which personalises only the
classification head, achieves the highest accuracy in this
setting and outperforms \fedctx{} by """ +
f"{-st[('ciciot','mc','fedrep_ct')]['mean']:.1f}, {-st[('edge','mc','fedrep_ct')]['mean']:.1f} and {-st[('nbaiot','mc','fedrep_ct')]['mean']:.1f}" + r""" points. We
therefore do not claim that \fedctx{} is the most accurate
federated method; its advantage is that it keeps this accuracy
\emph{while} providing a formal privacy guarantee
($\varepsilon=""" + f"{P['fedctx']['eps']:.2f}" + r"""$ on CICIoT2023, $\delta=10^{-5}$). Under the same
DP guarantee, the FedRep split collapses (Section~\ref{sec:results:ablation}).
The FedAvg + LSTM baseline is unstable on Edge-IIoTset, where
several seeds failed to learn more than a few classes.

""")
s.append(main_table('mc', 'tab:main_results',
    r"Multi-class detection (macro-averaged, \%; AUC is macro one-vs-rest). Mean $\pm$ s.d. over 10 seeds"
    + (r" (8 for \fedctx{} on N-BaIoT, see text)" if mc['nbaiot']['fedctx']['n'] < 10 else '') +
    r". Only \fedctx{} uses DP ($\sigma=1.3$, $\varepsilon\le 3$ per client) and compression; best macro-F1 per dataset in bold."))
bmin, bmax = nseeds('bin')
s.append(r"""
Table~\ref{tab:binary_results} gives the binary (benign vs.\ attack)
results over """ + R(f'{bmax}', bmax > 0) + r""" seeds. """ + (r"""On CICIoT2023 the ranking is the same as in the multi-class task:
\fedctx{} (""" + f"{mv('ciciot','bin','fedctx','f1_macro')[0]:.1f}" + r""") is ahead of every FedAvg/FedProx baseline but below
the non-private FedRep (""" + f"{mv('ciciot','bin','fedrep_ct','f1_macro')[0]:.1f}" + r"""). On Edge-IIoTset \fedctx{} and FedRep both
reach """ + f"{mv('edge','bin','fedctx','f1_macro')[0]:.1f}" + r""", against """ + f"{mv('edge','bin','fedavg_ct','f1_macro')[0]:.1f}" + r""" for FedAvg + CNN-Trans and
""" + f"{mv('edge','bin','fedavg_cnn','f1_macro')[0]:.1f}" + r""" for FedAvg + CNN. On N-BaIoT the binary task is saturated: all
methods exceed 99\% macro-F1 and the differences are within one
standard deviation, so this dataset does not separate the methods.""" if bmax > 0 else r"""\rerun{[Summary to be generated when the binary runs finish.]}""") + r"""

""")
s.append(main_table('bin', 'tab:binary_results', r"Binary detection (benign vs.\ attack), mean $\pm$ s.d. over seeds."))

# per-class
pc = S['per_class']
rows = [f"{c} & {pc['prec'][i]:.3f} & {pc['rec'][i]:.3f} & {pc['f1'][i]:.3f} & {pc['support_per_run'][i]:.0f} \\\\" for i, c in enumerate(pc['classes'])]
s.append(r"""\subsection{Per-Attack-Category Detection Performance}
\label{sec:results:perclass}

Table~\ref{tab:per_class} breaks the CICIoT2023 multi-class result
of \fedctx{} down by attack family, pooling the predictions of all
10 runs. Mirai ("""+f"{pc['f1'][7]:.3f}"+r""" F1), DoS and DDoS are detected
reliably. The two rare families, Web ("""+f"{pc['f1'][4]:.3f}"+r""") and BruteForce
("""+f"{pc['f1'][5]:.3f}"+r"""), are the main weakness: with about 140 and 80 test
flows per run, spread over eight non-IID clients, many clients
see only a handful of training examples. Their recall (""" + f"{pc['rec'][4]:.2f}" + r""" and
""" + f"{pc['rec'][5]:.2f}" + r""") is much higher than their precision, i.e.\ the
class-weighted focal loss makes the model flag rare attacks
aggressively at the cost of false alarms among Recon and Benign
flows. Note also that the de-duplicated CICIoT2023 subset is
harder than the raw release: even a centralised gradient-boosting
reference reaches only about 0.69 macro-F1.

\begin{table}[H]
	\centering
	\caption{Per-class results of \fedctx{} on CICIoT2023 (multi-class),
		computed from the confusion matrix pooled over 10 runs. Support is the
		mean number of test flows per run. The pooled macro-F1 ("""+f"{pc['macro'][2]:.3f}"+r""") differs
		slightly from the mean of per-run macro-F1 in Table~\ref{tab:main_results}
		(""" + f"{g('ciciot','fedctx')/100:.3f}" + r""") because pooling weights runs by their class counts.}
	\label{tab:per_class}
	\begin{tabular}{lcccc}
		\toprule
		\textbf{Class} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Support} \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rows) + r"""
		\midrule
		Macro average & """ + f"{pc['macro'][0]:.3f} & {pc['macro'][1]:.3f} & {pc['macro'][2]:.3f}" + r""" & --- \\
		Weighted average & """ + f"{pc['weighted'][0]:.3f} & {pc['weighted'][1]:.3f} & {pc['weighted'][2]:.3f} & {sum(pc['support_per_run']):.0f}" + r""" \\
		\bottomrule
	\end{tabular}
\end{table}

Figure~\ref{fig:confusion} compares the row-normalised confusion
matrices of the centralised reference and \fedctx{}. Most of the
federated loss comes from Benign/Recon/Spoofing confusions and
from the rare Web and BruteForce classes.

\begin{figure}[H]
	\centering
	\includegraphics[width=\linewidth]{figures/fig_confusion.pdf}
	\caption{Row-normalised confusion matrices on CICIoT2023 (pooled over
		runs): (a) centralised CNN-Transformer (3 runs), (b) \fedctx{} with DP
		(10 runs).}
	\label{fig:confusion}
\end{figure}

""")
# non-iid
def nv(ds, m, a):
    k = f'{ds}|{m}|{a}'; return N.get(k)
okn = all(nv(ds, m, a) is not None for ds in ('ciciot', 'edge') for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx') for a in ('a0.1', 'a1.0', 'aiid'))
rows = []
for ds in ('ciciot', 'edge'):
    for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
        cells = [f(nv(ds, m, a)) if nv(ds, m, a) is not None else r'\rerun{--}' for a in ('a0.1', 'a0.5', 'a1.0', 'aiid')]
        rows.append(f"{DSL[ds] if m == 'fedavg_cnn' else ''} & {LAB[m]} & " + ' & '.join(cells) + r' \\')
    rows.append(r'\midrule')
s.append(r"""\subsection{Effect of Non-IID Heterogeneity}
\label{sec:results:noniid}

Table~\ref{tab:noniid} and Figure~\ref{fig:noniid} vary the Dirichlet
concentration from strongly skewed ($\alpha=0.1$) to IID (3 seeds
each; $\alpha=0.5$ uses the first 3 seeds of the main runs). Because
personalised methods are evaluated on each client's own test
distribution, stronger skew makes their local task easier and their
scores can \emph{rise} as $\alpha$ falls, whereas the single global
model of FedAvg has to serve all clients. """ + (r"""The results show a clear
crossover. Under strong skew ($\alpha=0.1$) \fedctx{} matches the
non-private FedRep on CICIoT2023 (""" + f"{nv('ciciot','fedctx','a0.1'):.1f} vs.\\ {nv('ciciot','fedrep_ct','a0.1'):.1f}" + r""") and is """ + f"{nv('ciciot','fedctx','a0.1')-nv('ciciot','fedavg_ct','a0.1'):.0f}" + r""" and
""" + f"{nv('ciciot','fedctx','a0.1')-nv('ciciot','fedavg_cnn','a0.1'):.0f}" + r""" points ahead of FedAvg with the CNN-Transformer and the
CNN; on Edge-IIoTset it is within """ + f"{nv('edge','fedrep_ct','a0.1')-nv('edge','fedctx','a0.1'):.1f}" + r""" points of FedRep and """ + f"{nv('edge','fedctx','a0.1')-nv('edge','fedavg_ct','a0.1'):.1f}" + r"""
points ahead of FedAvg. As the data become more homogeneous the
advantage disappears: in the IID setting \fedctx{} is the
\emph{weakest} of the four methods (""" + f"{nv('ciciot','fedctx','aiid'):.1f} vs.\\ {nv('ciciot','fedavg_ct','aiid'):.1f}" + r""" for FedAvg + CNN-Trans on
CICIoT2023, """ + f"{nv('edge','fedctx','aiid'):.1f} vs.\\ {nv('edge','fedavg_ct','aiid'):.1f}" + r""" on Edge-IIoTset), because a personalised encoder
trained on one client's data cannot benefit from the other
clients' data, and the DP noise is not compensated by any gain from
personalisation. \fedctx{} is therefore suited to deployments with
substantial heterogeneity between sites, which is the typical IoT
case, but not to near-IID federations.""" if okn else r"\rerun{[Final description to be generated when the sweep finishes.]}") + r"""

\begin{table}[H]
	\centering\small
	\caption{Macro-F1 (\%) under different label skews (3 seeds).}
	\label{tab:noniid}
	\begin{tabular}{llcccc}
		\toprule
		\textbf{Dataset} & \textbf{Method} & $\alpha=0.1$ & $\alpha=0.5$ & $\alpha=1.0$ & IID \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rows[:-1]) + r"""
		\bottomrule
	\end{tabular}
\end{table}

\begin{figure}[H]
	\centering
	\includegraphics[width=\linewidth]{figures/fig_noniid.pdf}
	\caption{Macro-F1 as a function of label skew on CICIoT2023 and
		Edge-IIoTset (mean of 3 seeds).}
	\label{fig:noniid}
\end{figure}

""")
# convergence + efficiency
s.append(r"""\subsection{Convergence}
\label{sec:results:convergence}

Figure~\ref{fig:convergence} shows the validation accuracy per
round on CICIoT2023. All methods are still improving slowly at
round 25; the personalised methods reach a higher plateau, and
\fedctx{} converges more slowly than FedRep in the first rounds,
which is the expected effect of the DP noise on the shared backbone.

\begin{figure}[H]
	\centering
	\includegraphics[width=0.8\linewidth]{figures/fig_convergence.pdf}
	\caption{Validation accuracy per communication round on CICIoT2023
		(multi-class, mean $\pm$ s.d. over 10 seeds).}
	\label{fig:convergence}
\end{figure}

\subsection{Communication and Computational Efficiency}
\label{sec:results:efficiency}

""")
rows = []
for m in M:
    e = E[m]
    rows.append(f"{LAB[m]} & {e['n_shared']:,} / {e['n_total']:,} & {e['rounds']:.1f} & {e['mb_round']:.3f} & {e['total_mb']:.1f} & {e['gpu_ms']:.2f} & {e['cpu_ms']:.2f} \\\\".replace(',', '{,}'))
red_ct = 100 * (1 - E['fedctx']['total_mb'] / E['fedavg_ct']['total_mb']); red_rep = 100 * (1 - E['fedctx']['total_mb'] / E['fedrep_ct']['total_mb'])
s.append(r"""Table~\ref{tab:efficiency} reports parameter counts, measured
traffic and single-sample latency. Because only the """ + f"{E['fedctx']['n_shared']:,}".replace(',', '{,}') + r"""-parameter
backbone (""" + f"{100*E['fedctx']['n_shared']/E['fedctx']['n_total']:.1f}" + r"""\% of the network) is exchanged, and uplinks
are top-$k$ sparsified, \fedctx{} needs """ + f"{E['fedctx']['total_mb']:.1f}" + r"""~MB in total versus
""" + f"{E['fedavg_ct']['total_mb']:.1f}" + r"""~MB for FedAvg and """ + f"{E['fedrep_ct']['total_mb']:.1f}" + r"""~MB for FedRep on the same network,
a reduction of """ + f"{red_ct:.1f}" + r"""\% and """ + f"{red_rep:.1f}" + r"""\%. It is even lighter than FedAvg + CNN
(""" + f"{E['fedavg_cnn']['total_mb']:.1f}" + r"""~MB). The price is computation: per-example gradients make a
\fedctx{} training run about """ + f"{E['fedctx']['train_s']/E['fedrep_ct']['train_s']:.1f}" + r"""$\times$ slower than FedRep. Inference cost is
that of the CNN-Transformer, """ + f"{E['fedctx']['cpu_ms']:.1f}" + r"""~ms per flow on one CPU thread, i.e.\ several
hundred flows per second per core, and is the same for all
CNN-Transformer variants; the CNN and LSTM baselines are about
5--8$\times$ faster but less accurate.

\begin{table}[H]
	\centering\small
	\caption{Efficiency on CICIoT2023 (multi-class, mean over 10 seeds).
		Shared/total: parameters exchanged with the server / in the model.
		MB/Round: measured uplink of the 4 sampled clients plus downlink of the
		shared parameters to them. Total MB $=$ rounds to convergence $\times$ MB/round.
		Latency: batch size 1, mean of 300 runs, GTX~1650 GPU and one thread of the
		laptop CPU.}
	\label{tab:efficiency}
	\begin{tabular}{lcccccc}
		\toprule
		\textbf{Method} & \textbf{Shared / total params} & \textbf{Rounds} & \textbf{MB/Round} & \textbf{Total MB} & \textbf{GPU ms} & \textbf{CPU ms} \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rows) + r"""
		\bottomrule
	\end{tabular}
\end{table}

""")
# XAI
t = X['timing']; d5 = X['deletion5']; ag = X['agreement']; sb = X['stability']
s.append(r"""\subsection{Explainability Analysis}
\label{sec:results:xai}

We explain """ + f"{X['n_samples']}" + r""" test flows that \fedctx{} flagged as attacks on one
CICIoT2023 client (KernelSHAP on """ + f"{X['n_shap']}" + r""" of them because of its cost).
Table~\ref{tab:xai_comparison} gives the result, and it changes the
picture of attention-based explanation. Raw received attention
(Tier~1a) is extremely stable but \emph{not faithful}: removing its
top-5 features lowers the predicted-class probability by only
""" + f"{d5['att']:.3f}" + r""", less than removing five random features (""" + f"{d5['random']:.3f}" + r"""), and its
rankings are essentially uncorrelated with SHAP
($\rho=""" + f"{ag['att']:.2f}" + r"""$). This agrees with the warning of Jain and
Wallace~\cite{Jain2019Attention}. Combining attention with one
gradient$\times$input pass (Tier~1b) makes the explanation
faithful: deletion of its top-5 features drops the probability by
""" + f"{d5['agi']:.3f}" + r""" (""" + f"{d5['agi']/d5['random']:.1f}" + r"""$\times$ random), it agrees with SHAP at $\rho=""" + f"{ag['agi']:.2f}" + r"""$ per
sample, and it is far more stable than SHAP (""" + f"{sb['agi']:.2f}" + r""" vs.\ """ + f"{sb['shap']:.2f}" + r"""). KernelSHAP is
the most faithful (deletion """ + f"{d5['shap']:.3f}" + r""") but costs """ + f"{t['cpu_shap_ms']:.0f}" + r"""~ms per alert on a
CPU thread versus """ + f"{t['cpu_agi_ms']-t['cpu_forward_ms']:.1f}" + r"""~ms of extra time for Tier~1b,
about """ + f"{t['cpu_shap_ms']/(t['cpu_agi_ms']-t['cpu_forward_ms']):.0f}" + r"""$\times$ more. This supports the two-tier design, with
the correction that Tier~1 must include the gradient term.

\begin{table}[H]
	\centering\small
	\caption{Explanation tiers on CICIoT2023. Agreement: mean per-sample
		Spearman $\rho$ with KernelSHAP. Stability: mean Spearman $\rho$
		between explanations of an input and of 10 copies with Gaussian noise
		($\sigma=0.01$; 5 copies of 15 inputs for SHAP). Deletion@5: mean drop in
		predicted-class probability after setting the top-5 features to their
		local mean (higher = more faithful). Overhead: extra time per flow beyond
		the forward pass, batch size 1.}
	\label{tab:xai_comparison}
	\begin{tabular}{lccccc}
		\toprule
		\textbf{Method} & \textbf{Agreement} & \textbf{Stability} & \textbf{Deletion@5} & \textbf{CPU ms} & \textbf{GPU ms} \\
		\midrule
		Random ranking & 0.00 & --- & """ + f"{d5['random']:.3f}" + r""" & --- & --- \\
		Tier 1a: received attention & """ + f"{ag['att']:.2f} & {sb['att']:.3f} & {d5['att']:.3f} & {t['cpu_att_ms']-t['cpu_forward_ms']:.2f} & {t['cuda_att_ms']-t['cuda_forward_ms']:.2f}" + r""" \\
		Tier 1b: attention $\times$ grad$\cdot$input & """ + f"{ag['agi']:.2f} & {sb['agi']:.3f} & {d5['agi']:.3f} & {t['cpu_agi_ms']-t['cpu_forward_ms']:.2f} & {t['cuda_agi_ms']-t['cuda_forward_ms']:.2f}" + r""" \\
		Tier 2: KernelSHAP & 1.00 (ref.) & """ + f"{sb['shap']:.3f} & {d5['shap']:.3f} & {t['cpu_shap_ms']:.0f} & {t['cuda_shap_ms_measured']:.0f}" + r""" \\
		\bottomrule
	\end{tabular}
\end{table}

At the global level (mean importance over all explained flows) the
Tier-1b and SHAP rankings agree well (Spearman $\rho=""" + f"{X['global_spearman']:.2f}" + r"""$ over all
features, """ + f"{X['top15_spearman']:.2f}" + r""" over the top 15). The most important features
are """ + ', '.join(r'\texttt{' + x.replace('_', r'\_') + '}' for x in X['top_features'][:5]) + r""", i.e.\ packet-count,
size-variability, protocol and TLS indicators that are known to separate
flooding, reconnaissance and web traffic (Figure~\ref{fig:xai}).

\begin{figure}[H]
	\centering
	\includegraphics[width=\linewidth]{figures/fig_xai.pdf}
	\caption{Top: normalised global importance of the 15 highest-ranked
		features under Tier~1b and KernelSHAP. Bottom: Tier-1b importance by
		predicted class (row-normalised).}
	\label{fig:xai}
\end{figure}

""")
# privacy
rowsP = []
for nm, lab in [('central_ct', 'Centralised CNN-Trans (no DP)'), ('fedavg_cnn', 'FedAvg + CNN (no DP)'), ('fedctx_nodp', r'\fedctx{} without DP'),
                ('sigma0.7', r'\fedctx{}, $\sigma=0.7$'), ('sigma1.0', r'\fedctx{}, $\sigma=1.0$'), ('fedctx', r'\fedctx{}, $\sigma=1.3$ (default)'),
                ('sigma2.0', r'\fedctx{}, $\sigma=2.0$'), ('sigma4.0', r'\fedctx{}, $\sigma=4.0$')]:
    p = P[nm]; eps = '$\\infty$' if p['eps'] is None else f"{p['eps']:.2f} ({p['eps_mean']:.2f})"
    srv = '---' if nm == 'central_ct' else f"{p['mia_server']:.1f}"
    rowsP.append(f"{lab} & {eps} & {p['f1']:.2f} & {srv} & {p['mia_local']:.1f} \\\\")
s.append(r"""\subsection{Privacy Analysis}
\label{sec:results:privacy}

Table~\ref{tab:privacy} and Figure~\ref{fig:privacy_tradeoff} vary
the noise multiplier on CICIoT2023 (3 seeds). The accounted budget
ranges from $\varepsilon=""" + f"{P['sigma0.7']['eps']:.1f}" + r"""$ ($\sigma=0.7$) to $\varepsilon=""" + f"{P['sigma4.0']['eps']:.2f}" + r"""$ ($\sigma=4$,
worst-case client), yet macro-F1 stays within one point of the
non-private model (""" + f"{P['sigma4.0']['f1']:.2f}" + r""" vs.\ """ + f"{P['fedctx_nodp']['f1']:.2f}" + r"""). Strong privacy is thus
almost free in \fedctx{}: only """ + f"{100*E['fedctx']['n_shared']/E['fedctx']['n_total']:.0f}" + r"""\% of the parameters are
privatised, and the personalised encoder adapts to the noisy
backbone. Over the main runs the worst-case client budget is
$\varepsilon\le""" + f"{S['eps_main']['ciciot']['max']:.2f}" + r"""$ on CICIoT2023, """ + f"{S['eps_main']['edge']['max']:.2f}" + r""" on Edge-IIoTset and
""" + f"{S['eps_main']['nbaiot']['max']:.2f}" + r""" on N-BaIoT (means over clients """ + f"{S['eps_main']['ciciot']['mean_mean']:.2f}, {S['eps_main']['edge']['mean_mean']:.2f} and {S['eps_main']['nbaiot']['mean_mean']:.2f}" + r""").

The empirical membership-inference attack is weak against all
models (advantage $\le$4 percentage points, i.e.\ at most 54\%
success against 50\% for guessing), including the non-private
ones, and it does not change with $\sigma$. With balanced,
de-duplicated data and early stopping at 25 rounds the models do
not overfit enough for a loss-threshold attack to work; the
formal $\varepsilon$ is therefore the meaningful privacy
statement, and stronger attacks (e.g.\ LiRA) are left for future
work. As discussed in Section~\ref{sec:methods:fl}, the guarantee
does not cover the non-private personalised encoder.

\begin{table}[H]
	\centering\small
	\caption{Privacy on CICIoT2023 (3 seeds, $\delta=10^{-5}$, $C=1$).
		$\varepsilon$: worst-case client (mean over clients in brackets).
		MIA: advantage (percentage points above 50\% success) of a
		loss-threshold attack on the server-visible shared model with a probe
		head (server) and on the complete local model (local).}
	\label{tab:privacy}
	\begin{tabular}{lcccc}
		\toprule
		\textbf{Configuration} & $\varepsilon$ & \textbf{Macro-F1} & \textbf{MIA server} & \textbf{MIA local} \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rowsP) + r"""
		\bottomrule
	\end{tabular}
\end{table}

\begin{figure}[H]
	\centering
	\includegraphics[width=0.8\linewidth]{figures/fig_privacy.pdf}
	\caption{Privacy--utility trade-off of \fedctx{} on CICIoT2023: macro-F1
		(left) and server-side membership-inference success (right) against the
		accounted $\varepsilon$ (log scale). Dashed: no DP.}
	\label{fig:privacy_tradeoff}
\end{figure}

""")
# ablation
full = A['full']
rowsA = [r"\fedctx{} (full) & " + f"{full['acc']:.2f} & {full['f1']:.2f}" + r" & --- \\"]
for nm, lab in [('abl_headsplit', 'split at head only (FedRep split), with DP'), ('abl_nopers', 'no personalisation (all shared), with DP'),
                ('abl_notrans', 'w/o Transformer (CNN backbone + local head)'), ('abl_single', 'single kernel ($k=7$) instead of multi-scale'),
                ('abl_nosep', 'standard instead of depthwise-separable conv.'), ('abl_stdattn', 'standard attention instead of Linformer'),
                ('abl_nodp', 'w/o differential privacy'), ('abl_notopk', 'w/o top-$k$ compression')]:
    a = A[nm]; rowsA.append(f"\\quad {lab} & {a['acc']:.2f} & {a['f1']:.2f}{{\\scriptsize$\\pm${a['sd']:.2f}}} & {a['delta']:+.2f} \\\\")
s.append(r"""\subsection{Ablation Study}
\label{sec:results:ablation}

Table~\ref{tab:ablation} removes or replaces one component at a time
(CICIoT2023, 5 seeds, paired with the first five main runs). The
results separate what matters from what does not:

\begin{itemize}[leftmargin=*, nosep]
	\item \textbf{The split point is decisive under DP.} With the same DP
	noise, sharing everything but the head (FedRep split) drops macro-F1 by
	""" + f"{-A['abl_headsplit']['delta']:.1f}" + r""" points and sharing everything by """ + f"{-A['abl_nopers']['delta']:.1f}" + r""" points. Without DP the
	FedRep split is the best method (Table~\ref{tab:main_results}); with DP,
	privatising the large shared encoder destroys it, whereas privatising only
	the small backbone does not.
	\item \textbf{The Transformer encoder is essential} (""" + f"{A['abl_notrans']['delta']:+.1f}" + r""" points
	without it).
	\item \textbf{Linformer helps slightly} relative to standard attention
	(""" + f"{-A['abl_stdattn']['delta']:+.1f}" + r""" points), plausibly as a regulariser at this small $N$.
	\item \textbf{The multi-scale, depthwise-separable backbone is not
	needed.} A single kernel performs the same (""" + f"{A['abl_single']['delta']:+.2f}" + r"""), and standard
	convolutions are slightly \emph{better} (""" + f"{A['abl_nosep']['delta']:+.2f}" + r""" points) at the cost of
	more shared parameters. We report this negative result rather than
	claim a contribution for these design choices.
	\item \textbf{DP and compression are cheap}: removing them gains only
	""" + f"{A['abl_nodp']['delta']:+.2f}" + r""" and """ + f"{A['abl_notopk']['delta']:+.2f}" + r""" points respectively.
\end{itemize}

\begin{table}[H]
	\centering\small
	\caption{Ablation on CICIoT2023 (multi-class, 5 seeds). $\Delta$F1:
		paired difference to the full model on the same seeds.}
	\label{tab:ablation}
	\begin{tabular}{lccc}
		\toprule
		\textbf{Configuration} & \textbf{Accuracy} & \textbf{Macro-F1} & \textbf{$\Delta$F1} \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rowsA) + r"""
		\bottomrule
	\end{tabular}
\end{table}

\begin{figure}[H]
	\centering
	\includegraphics[width=0.62\linewidth]{figures/fig_radar.pdf}
	\caption{Selected ablation configurations across five metrics
		(CICIoT2023, mean of 5 seeds).}
	\label{fig:radar}
\end{figure}

""")
# byzantine
s.append(r"""\subsection{Robustness to a Label-Flipping Client}
\label{sec:results:byzantine}

With all eight clients participating and one of them training on
flipped labels, the macro-F1 of the seven honest clients is
""" + f"{B['byz_fedavg']['f1']:.2f}" + r""" with plain weighted averaging, versus """ + f"{B['byz_noattack']['f1']:.2f}" + r""" without the attack;
Krum, Multi-Krum and the coordinate-wise median give
""" + f"{B['byz_krum']['f1']:.2f}, {B['byz_multikrum']['f1']:.2f} and {B['byz_median']['f1']:.2f}" + r""" (3 seeds each). The attack has no measurable
effect on honest clients, so the robust aggregators bring no benefit
in this setting: label flipping mainly corrupts the classifier and
encoder, which \fedctx{} never aggregates, and the DP clipping
bounds each client's influence on the shared backbone. Stronger,
backbone-targeted poisoning remains to be studied.

""")
# stats
rowsS = []
for x in [y for y in S['stats'] if y['task'] == 'mc']:
    rowsS.append(f"{DSL[x['ds']]} & {LAB[x['base']]} & {x['n']} & {x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] & {x['p_w_holm']:.3f} & {x['p_nb']:.3f} & {x['dz']:+.2f} \\\\")
s.append(r"""\subsection{Statistical Significance}
\label{sec:results:stats}

Table~\ref{tab:stats} compares \fedctx{} with three baselines on the
multi-class task using the paired per-seed differences. We report
the exact two-sided Wilcoxon signed-rank test with Holm correction
over the nine comparisons~\cite{Holm1979}, the Nadeau--Bengio
corrected resampled $t$-test~\cite{NadeauBengio2003}, a 95\%
bootstrap confidence interval and Cohen's $d_z$. With 10 seeds the
smallest attainable exact Wilcoxon $p$ is $2/2^{10}\approx0.002$,
so significance at 0.05 is possible after correction. The
improvement over FedAvg + CNN and the deficit relative to the
non-private FedRep are significant on all datasets under both
tests; the difference to FedAvg on the same CNN-Transformer is not
significant on any dataset.

\begin{table}[H]
	\centering\small
	\caption{Paired comparison of \fedctx{} (with DP) against non-private
		baselines, multi-class macro-F1. $\bar\Delta$: mean difference in
		percentage points (positive = \fedctx{} better) with 95\% bootstrap CI.
		$p_W$: exact Wilcoxon, Holm-adjusted over 9 comparisons. $p_{NB}$:
		Nadeau--Bengio corrected $t$-test.}
	\label{tab:stats}
	\begin{tabular}{llccccc}
		\toprule
		\textbf{Dataset} & \textbf{Baseline} & $n$ & $\bar{\Delta}$ [95\% CI] & $p_W$ & $p_{NB}$ & $d_z$ \\
		\midrule
""" + '\n'.join('\t\t' + r for r in rowsS) + r"""
		\bottomrule
	\end{tabular}
\end{table}

""")
open(OUT, 'w').write(''.join(s))
print('written', OUT)
