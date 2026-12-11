"""Redraw the result figures in a MATLAB-like style (boxed axes, serif font,
markers + dash styles, hatched black-edged bars) for the two-column layout.

Usage: python figs_matlab.py ../results/combined.jsonl OUT_DIR
Reads the same runs as analyze.py; no number is changed, only the drawing.
"""
import json, sys, os, collections
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
R = [json.loads(l) for l in open(RES)]
by = collections.defaultdict(list)
for r in R:
    tag, name, ds, task, a, s = r['key'].split('|'); by[(tag, name, ds, task, a)].append(r)
def get(tag, name, ds, task, a='a0.5'):
    return sorted(by.get((tag, name, ds, task, a), []), key=lambda r: r['cfg']['seed'])

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.8, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'axes.grid': False,
    'legend.frameon': True, 'legend.edgecolor': 'black', 'legend.fancybox': False,
    'legend.framealpha': 1.0, 'lines.linewidth': 1.2, 'lines.markersize': 5,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})

# MATLAB default colour order
C = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']
MODELS = ['fedavg_cnn', 'fedprox_cnn', 'fedavg_lstm', 'fedavg_ct', 'fedrep_ct', 'fedctx']
LABEL = dict(fedavg_cnn='FedAvg + CNN', fedprox_cnn='FedProx + CNN', fedavg_lstm='FedAvg + LSTM',
             fedavg_ct='FedAvg + CNN-Trans', fedrep_ct='FedRep + CNN-Trans', fedctx='FedCTX-IoT (DP)')
STY = dict(fedavg_cnn=(C[0], 'o', '-'), fedprox_cnn=(C[2], 'v', '--'), fedavg_lstm=(C[4], 'd', '-.'),
           fedavg_ct=(C[1], 's', '--'), fedrep_ct=(C[3], '^', ':'), fedctx=(C[6], 'p', '-'))
COLW = 3.45  # inches, one column of the 5p layout

def mfc(c): return dict(markerfacecolor='white', markeredgecolor=c, markeredgewidth=1.0)

# ---------------- non-IID
nid = {}
for ds in ('ciciot', 'edge'):
    for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
        for a in ('a0.1', 'a0.5', 'a1.0', 'aiid'):
            rs = get('noniid' if a != 'a0.5' else 'main', m, ds, 'mc', a)
            if a == 'a0.5': rs = rs[:3]
            if rs: nid[(ds, m, a)] = float(np.mean([r['test']['f1_macro'] for r in rs]) * 100)
xs = ['a0.1', 'a0.5', 'a1.0', 'aiid']; xl = [r'$\alpha$=0.1', r'$\alpha$=0.5', r'$\alpha$=1.0', 'IID']
fig, axs = plt.subplots(1, 2, figsize=(2 * COLW, 2.3))
for ax, ds, tt in zip(axs, ('ciciot', 'edge'), ('(a) CICIoT2023', '(b) Edge-IIoTset')):
    for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
        c, mk, ls = STY[m]
        ax.plot(range(4), [nid[(ds, m, a)] for a in xs], ls=ls, marker=mk, color=c, label=LABEL[m], **mfc(c))
    ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_xlim(-0.25, 3.25)
    ax.set_xlabel('Label skew'); ax.set_ylabel('Macro-F1 (%)'); ax.set_title(tt)
axs[0].legend(loc='lower right')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_noniid.pdf'); plt.close()

# ---------------- convergence
fig, ax = plt.subplots(figsize=(COLW, 2.6))
for m in MODELS:
    rs = get('main', m, 'ciciot', 'mc')
    T = max(len(r['hist']) for r in rs); H = np.array([[a for _, a in r['hist']] for r in rs if len(r['hist']) == T])
    x = np.array([t for t, _ in rs[0]['hist']]); mu = H.mean(0) * 100; sd = H.std(0) * 100
    c, mk, ls = STY[m]
    idx = np.arange(0, len(x), 3)
    ax.plot(x, mu, ls=ls, color=c, lw=1.1)
    ax.errorbar(x[idx], mu[idx], yerr=sd[idx], fmt=mk, color=c, capsize=2, elinewidth=0.6, ms=4, **mfc(c))
    ax.plot([], [], ls=ls, marker=mk, color=c, label=LABEL[m], ms=4, **mfc(c))
ax.set_xlabel('Communication round'); ax.set_ylabel('Validation accuracy (%)')
ax.set_xlim(0.5, x.max() + 0.5)
ax.legend(loc='lower right', ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=2.2)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_convergence.pdf'); plt.close()

# ---------------- privacy
priv = {}
for nm in ['fedctx_nodp'] + [f'sigma{s}' for s in (0.7, 1.0, 2.0, 4.0)]:
    rs = get('priv', nm, 'ciciot', 'mc')
    if rs: priv[nm] = rs
priv['fedctx'] = [r for r in get('main', 'fedctx', 'ciciot', 'mc') if r.get('mia')]
pts = []
for k, rs in priv.items():
    if k == 'fedctx_nodp' or not rs[0]['eps']: continue
    pts.append((np.mean([r['eps']['max'] for r in rs]), np.mean([r['test']['f1_macro'] for r in rs]) * 100,
                50 + np.mean([r['mia']['server']['mia_adv'] for r in rs]) * 100))
pts.sort(); e, f1, mi = map(np.array, zip(*pts))
nodp_f1 = np.mean([r['test']['f1_macro'] for r in priv['fedctx_nodp']]) * 100
nodp_mi = 50 + np.mean([r['mia']['server']['mia_adv'] for r in priv['fedctx_nodp']]) * 100
fig, axs = plt.subplots(1, 2, figsize=(2 * COLW, 2.2))
ax = axs[0]
ax.plot(e, f1, '-o', color=C[0], label='FedCTX-IoT (DP)', **mfc(C[0]))
ax.axhline(nodp_f1, ls='--', color='k', lw=0.9, label='FedCTX-IoT without DP')
ax.set_xscale('log'); ax.set_ylim(50, 65); ax.set_xlabel(r'Accounted $\varepsilon$ (worst-case client)'); ax.set_ylabel('Macro-F1 (%)')
ax.set_title('(a) Utility'); ax.legend(loc='lower right')
ax = axs[1]
ax.plot(e, mi, '-s', color=C[1], label='FedCTX-IoT (DP)', **mfc(C[1]))
ax.axhline(nodp_mi, ls='--', color='k', lw=0.9, label='FedCTX-IoT without DP')
ax.axhline(50, ls=':', color='gray', lw=0.9, label='Random guess')
ax.set_xscale('log'); ax.set_ylim(45, 60); ax.set_xlabel(r'Accounted $\varepsilon$ (worst-case client)'); ax.set_ylabel('MIA success (%)')
ax.set_title('(b) Server-side membership inference'); ax.legend(loc='upper right')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_privacy.pdf'); plt.close()

# ---------------- ablation radar
ref = get('main', 'fedctx', 'ciciot', 'mc')[:5]
def agg(rs):
    return [np.mean([r['test'][k] for r in rs]) * 100 for k in ('acc', 'prec_macro', 'rec_macro', 'f1_macro', 'auc')]
abl = {'full': agg(ref)}
for nm in ['abl_single', 'abl_headsplit', 'abl_nopers', 'abl_notrans']:
    abl[nm] = agg(get('abl', nm, 'ciciot', 'mc'))
names = {'full': 'FedCTX-IoT (full)', 'abl_single': 'Single kernel', 'abl_headsplit': 'Head-only split (DP)',
         'abl_nopers': 'No personalisation (DP)', 'abl_notrans': 'No Transformer'}
rsty = {'full': (C[6], 'p', '-'), 'abl_single': (C[0], 'o', '--'), 'abl_headsplit': (C[3], '^', ':'),
        'abl_nopers': (C[1], 's', '-.'), 'abl_notrans': (C[4], 'd', (0, (5, 1, 1, 1, 1, 1)))}
ang = np.linspace(0, 2 * np.pi, 5, endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(COLW, 3.1)); ax = plt.subplot(111, polar=True)
for nm, v in abl.items():
    c, mk, ls = rsty[nm]; v = v + v[:1]
    ax.plot(ang, v, ls=ls, marker=mk, color=c, label=names[nm], ms=4.5, **mfc(c))
ax.set_xticks(ang[:-1]); ax.set_xticklabels(['Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1', r'AUC$\times$100'])
ax.set_ylim(0, 100); ax.set_yticks([20, 40, 60, 80]); ax.tick_params(axis='y', labelsize=7)
ax.grid(color='0.75', lw=0.5, ls=':')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_radar.pdf'); plt.close()

# ---------------- XAI
xr = [r for r in R if r['key'].startswith('xai|') and r.get('xai')]
x = xr[0]['xai']; g = x['global_rank']; feats = g['features']; agi = np.array(g['agi']); sh = np.array(g['shap'])
top = np.argsort(-agi)[:15]
fig, axs = plt.subplots(2, 1, figsize=(2 * COLW, 4.4), gridspec_kw=dict(height_ratios=[1, 1.05]))
w = 0.38; ix = np.arange(len(top))
ax = axs[0]
ax.bar(ix - w / 2, agi[top] / agi[top].max(), w, color='white', edgecolor='k', hatch='////', lw=0.7,
       label=r'Tier 1b (attention-weighted grad$\times$input)')
ax.bar(ix + w / 2, sh[top] / max(sh[top].max(), 1e-12), w, color='0.6', edgecolor='k', hatch='\\\\\\\\', lw=0.7,
       label=r'Tier 2 (KernelSHAP $|\phi|$)')
ax.set_xticks(ix); ax.set_xticklabels([feats[i] for i in top], rotation=40, ha='right')
ax.set_xlim(-0.6, len(top) - 0.4); ax.set_ylim(0, 1.15); ax.set_ylabel('Normalised importance')
ax.set_title('(a) Global importance of the top-15 features'); ax.legend(loc='upper right')
cls = xr[0]['classes']; pc = x['per_class_agi']; keys = sorted(pc, key=int)
Mx = np.array([np.array(pc[k])[top] for k in keys]); Mx = Mx / np.maximum(Mx.max(1, keepdims=True), 1e-12)
ax = axs[1]
im = ax.imshow(Mx, aspect='auto', cmap='parula' if 'parula' in plt.colormaps() else 'viridis', vmin=0, vmax=1)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([cls[int(k)] for k in keys])
ax.set_xticks(ix); ax.set_xticklabels([feats[i] for i in top], rotation=40, ha='right')
ax.set_title('(b) Tier-1b importance by predicted class (row-normalised)')
cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03); cb.ax.tick_params(labelsize=7, direction='in')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_xai.pdf'); plt.close()
print('global rho', spearmanr(agi, sh)[0], 'top15', spearmanr(agi[top], sh[top])[0])
print('privacy pts', [(round(a, 2), round(b, 2), round(c, 2)) for a, b, c in pts], 'nodp', round(nodp_f1, 2), round(nodp_mi, 2))
print('noniid ciciot a0.1 fedavg_cnn', round(nid[('ciciot', 'fedavg_cnn', 'a0.1')], 2))
