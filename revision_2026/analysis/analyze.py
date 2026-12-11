"""Turn results.jsonl into tables (JSON + LaTeX snippets) and figures for the paper."""
import json, sys, os, math, itertools, collections
import numpy as np
from scipy.stats import wilcoxon, t as tdist, spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else 'results.jsonl'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'analysis'
os.makedirs(OUT, exist_ok=True)
R = [json.loads(l) for l in open(RES)]
by = collections.defaultdict(list)
for r in R:
    tag, name, ds, task, a, s = r['key'].split('|'); by[(tag, name, ds, task, a)].append(r)

MODELS = ['fedavg_cnn', 'fedprox_cnn', 'fedavg_lstm', 'fedavg_ct', 'fedrep_ct', 'fedctx']
LABEL = dict(fedavg_cnn='FedAvg + CNN', fedprox_cnn='FedProx + CNN', fedavg_lstm='FedAvg + LSTM',
             fedavg_ct='FedAvg + CNN-Trans', fedrep_ct='FedRep + CNN-Trans', fedctx='\\fedctx{}')
DS = ['ciciot', 'edge', 'nbaiot']; DSL = dict(ciciot='CICIoT2023', edge='Edge-IIoTset', nbaiot='N-BaIoT')
summary = {}

def ms(v, scale=100, d=2): v = np.array(v) * scale; return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0

def get(tag, name, ds, task, a='a0.5'): return sorted(by.get((tag, name, ds, task, a), []), key=lambda r: r['cfg']['seed'])

# ---------------- main table
lines = []; main = {}
for task in ('bin', 'mc'):
    for ds in DS:
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DSL[ds]} --- {'Binary' if task == 'bin' else 'Multi-class'}}}}} \\\\")
        rows = {}
        for m in MODELS:
            rs = get('main', m, ds, task)
            if not rs: continue
            rows[m] = {k: [r['test'][k] for r in rs] for k in ('acc', 'prec_macro', 'rec_macro', 'f1_macro', 'auc')}
            rows[m]['n'] = len(rs)
        if not rows: lines.pop(); continue
        best = max(rows, key=lambda m: np.mean(rows[m]['f1_macro']))
        for m, v in rows.items():
            cells = []
            for k in ('acc', 'prec_macro', 'rec_macro', 'f1_macro'):
                mu, sd = ms(v[k]); c = f"{mu:.2f}\\tiny{{$\\pm${sd:.2f}}}"; cells.append(f"\\textbf{{{c}}}" if m == best else c)
            mu, sd = ms(v['auc'], 1); c = f"{mu:.3f}\\tiny{{$\\pm${sd:.3f}}}"; cells.append(f"\\textbf{{{c}}}" if m == best else c)
            lines.append(f"& {LABEL[m]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        main[(ds, task)] = rows
open(f'{OUT}/table_main.tex', 'w').write("\n".join(lines[:-1]))
summary['main'] = {f'{ds}|{task}': {m: {k: (float(np.mean(v[k])), float(np.std(v[k], ddof=1)) if len(v[k]) > 1 else 0.0) for k in v if k != 'n'} | {'n': v['n']} for m, v in rows.items()} for (ds, task), rows in main.items()}

# ---------------- statistics: FedCTX vs FedRep / FedAvg+CNN / FedAvg+CT
def nb_ttest(d, ntr_over_nte=0.7 / 0.2):
    n = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0: return 0.0 if m != 0 else 1.0
    tstat = m / math.sqrt((1 / n + 1 / ntr_over_nte) * v)
    return float(2 * tdist.sf(abs(tstat), n - 1))

stats = []
for task in ('bin', 'mc'):
    for ds in DS:
        for base in ('fedrep_ct', 'fedavg_ct', 'fedavg_cnn'):
            a = get('main', 'fedctx', ds, task); b = get('main', base, ds, task)
            sa = {r['cfg']['seed']: r['test']['f1_macro'] for r in a}; sb = {r['cfg']['seed']: r['test']['f1_macro'] for r in b}
            common = sorted(set(sa) & set(sb))
            if len(common) < 3: continue
            d = np.array([sa[s] - sb[s] for s in common]) * 100
            try: pw = float(wilcoxon(d, alternative='two-sided', method='exact').pvalue) if np.any(d != 0) else 1.0
            except Exception: pw = float(wilcoxon(d).pvalue)
            boots = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float('inf')
            stats.append(dict(task=task, ds=ds, base=base, n=len(d), mean=float(d.mean()), ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                              p_w=pw, p_nb=nb_ttest(d), dz=float(dz)))
# Holm over all comparisons
order = np.argsort([s['p_w'] for s in stats]); m = len(stats); prev = 0
for rank, i in enumerate(order):
    adj = min(1.0, max(prev, (m - rank) * stats[i]['p_w'])); stats[i]['p_w_holm'] = adj; prev = adj
summary['stats'] = stats
L = []
for s in stats:
    L.append(f"{DSL[s['ds']]} ({'B' if s['task']=='bin' else 'MC'}) & {LABEL[s['base']]} & {s['mean']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] & {s['p_w_holm']:.3g} & {s['p_nb']:.3g} & {s['dz']:.2f} \\\\")
open(f'{OUT}/table_stats.tex', 'w').write("\n".join(L))

# ---------------- per-class (CICIoT MC, FedCTX, pooled over seeds)
rs = get('main', 'fedctx', 'ciciot', 'mc')
if rs:
    cls = rs[0]['classes']; cm = sum(np.array(r['test']['confusion']) for r in rs)
    tp = np.diag(cm); sup = cm.sum(1); pred = cm.sum(0)
    p = np.where(pred > 0, tp / np.maximum(pred, 1), 0); rc = np.where(sup > 0, tp / np.maximum(sup, 1), 0); f = np.where(p + rc > 0, 2 * p * rc / np.maximum(p + rc, 1e-12), 0)
    sup1 = sup / len(rs)
    pc = dict(classes=cls, prec=p.tolist(), rec=rc.tolist(), f1=f.tolist(), support_per_run=sup1.tolist(),
              macro=[p.mean(), rc.mean(), f.mean()], weighted=[(p * sup).sum() / sup.sum(), (rc * sup).sum() / sup.sum(), (f * sup).sum() / sup.sum()])
    summary['per_class'] = pc
    L = [f"{c} & {p[i]:.3f} & {rc[i]:.3f} & {f[i]:.3f} & {sup1[i]:.0f} \\\\" for i, c in enumerate(cls)]
    L += ["\\midrule", f"Macro average & {pc['macro'][0]:.3f} & {pc['macro'][1]:.3f} & {pc['macro'][2]:.3f} & --- \\\\",
          f"Weighted average & {pc['weighted'][0]:.3f} & {pc['weighted'][1]:.3f} & {pc['weighted'][2]:.3f} & {sup1.sum():.0f} \\\\"]
    open(f'{OUT}/table_perclass.tex', 'w').write("\n".join(L))
    # confusion figure: centralised vs fedctx
    cen = get('priv', 'central_ct', 'ciciot', 'mc')
    fig, axs = plt.subplots(1, 2 if cen else 1, figsize=(12 if cen else 6, 5))
    axs = np.atleast_1d(axs)
    mats = ([('(a) Centralised CNN-Transformer', sum(np.array(r['test']['confusion']) for r in cen))] if cen else []) + [('(b) FedCTX-IoT (federated)' if cen else 'FedCTX-IoT', cm)]
    for ax, (tt, M) in zip(axs, mats):
        Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax.imshow(Mn, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(cls)):
            for j in range(len(cls)): ax.text(j, i, f"{Mn[i, j]:.2f}", ha='center', va='center', fontsize=7, color='white' if Mn[i, j] > .5 else 'black')
        ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=45, ha='right', fontsize=8); ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls, fontsize=8)
        ax.set_title(tt, fontsize=10); ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    plt.tight_layout(); plt.savefig(f'{OUT}/fig_confusion.pdf'); plt.close()

# ---------------- efficiency (CICIoT MC)
eff = {}
for m in MODELS:
    rs = get('main', m, 'ciciot', 'mc')
    if not rs: continue
    mb = np.mean([r['comm_bytes_round'] for r in rs]) / 1e6; cr = np.mean([r['conv_round'] for r in rs])
    lat = [r['latency'] for r in rs if r.get('latency')]
    eff[m] = dict(rounds=cr, mb_round=mb, total_mb=cr * mb, gpu_ms=lat[0].get('cuda_ms') if lat else None, cpu_ms=lat[0].get('cpu_ms') if lat else None,
                  n_shared=rs[0]['n_shared'], n_total=rs[0]['n_total'], train_s=np.mean([r['train_s'] for r in rs]))
summary['efficiency'] = eff
L = []
for m, e in eff.items():
    L.append(f"{LABEL[m]} & {e['rounds']:.1f} & {e['mb_round']:.3f} & {e['total_mb']:.2f} & {e['cpu_ms']:.2f} & {e['gpu_ms'] if e['gpu_ms'] is None else round(e['gpu_ms'], 2)} \\\\")
open(f'{OUT}/table_eff.tex', 'w').write("\n".join(L))

# ---------------- convergence figure (CICIoT MC)
plt.figure(figsize=(7, 4))
for m in MODELS:
    rs = get('main', m, 'ciciot', 'mc')
    if not rs: continue
    T = max(len(r['hist']) for r in rs); H = np.array([[a for _, a in r['hist']] for r in rs if len(r['hist']) == T])
    x = [t for t, _ in rs[0]['hist']]; mu = H.mean(0) * 100; sd = H.std(0) * 100
    plt.plot(x, mu, label=LABEL[m].replace('\\fedctx{}', 'FedCTX-IoT')); plt.fill_between(x, mu - sd, mu + sd, alpha=.15)
plt.xlabel('Communication round'); plt.ylabel('Validation accuracy (%)'); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f'{OUT}/fig_convergence.pdf'); plt.close()

# ---------------- ablation
abl = {}
ref = get('main', 'fedctx', 'ciciot', 'mc'); refd = {r['cfg']['seed']: r['test']['f1_macro'] for r in ref}
for nm in ['abl_headsplit', 'abl_nopers', 'abl_single', 'abl_notrans', 'abl_nosep', 'abl_stdattn', 'abl_nodp', 'abl_notopk']:
    rs = get('abl', nm, 'ciciot', 'mc')
    if not rs: continue
    f1 = [r['test']['f1_macro'] for r in rs]; d = [r['test']['f1_macro'] - refd[r['cfg']['seed']] for r in rs if r['cfg']['seed'] in refd]
    abl[nm] = dict(f1=float(np.mean(f1) * 100), sd=float(np.std(f1, ddof=1) * 100) if len(f1) > 1 else 0, delta=float(np.mean(d) * 100) if d else None, n=len(rs),
                   acc=float(np.mean([r['test']['acc'] for r in rs]) * 100), prec=float(np.mean([r['test']['prec_macro'] for r in rs]) * 100),
                   rec=float(np.mean([r['test']['rec_macro'] for r in rs]) * 100), auc=float(np.mean([r['test']['auc'] for r in rs]) * 100))
if ref: abl['full'] = dict(f1=float(np.mean([r['test']['f1_macro'] for r in ref[:5]]) * 100), acc=float(np.mean([r['test']['acc'] for r in ref[:5]]) * 100),
                           prec=float(np.mean([r['test']['prec_macro'] for r in ref[:5]]) * 100), rec=float(np.mean([r['test']['rec_macro'] for r in ref[:5]]) * 100),
                           auc=float(np.mean([r['test']['auc'] for r in ref[:5]]) * 100))
summary['ablation'] = abl
if len(abl) > 2:
    cats = ['acc', 'prec', 'rec', 'f1', 'auc']; ang = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(6, 6)); ax = plt.subplot(111, polar=True)
    for nm in ['full', 'abl_single', 'abl_nopers', 'abl_notrans', 'abl_headsplit']:
        if nm not in abl: continue
        v = [abl[nm][c] for c in cats]; v += v[:1]; ax.plot(ang, v, label={'full':'FedCTX-IoT (full)','abl_single':'single kernel','abl_nopers':'no personalisation','abl_notrans':'no Transformer','abl_headsplit':'head-only split'}[nm])
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(['Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1', 'AUC×100']); ax.legend(fontsize=7, loc='lower left', bbox_to_anchor=(-0.1, -0.15))
    plt.tight_layout(); plt.savefig(f'{OUT}/fig_radar.pdf'); plt.close()

# ---------------- privacy
priv = {}
for nm, key in [('fedctx_nodp', ('priv', 'fedctx_nodp')), ('central_ct', ('priv', 'central_ct'))] + [(f'sigma{s}', ('priv', f'sigma{s}')) for s in (0.7, 1.0, 2.0, 4.0)]:
    rs = get(key[0], key[1], 'ciciot', 'mc')
    if not rs: continue
    priv[nm] = dict(f1=float(np.mean([r['test']['f1_macro'] for r in rs]) * 100), eps=float(np.mean([r['eps']['max'] for r in rs])) if rs[0]['eps'] else None,
                    eps_mean=float(np.mean([r['eps']['mean'] for r in rs])) if rs[0]['eps'] else None,
                    mia_local=float(np.mean([r['mia']['local']['mia_adv'] for r in rs]) * 100),
                    mia_server=float(np.mean([r['mia']['server']['mia_adv'] for r in rs if r['mia'].get('server')]) * 100) if any(r['mia'].get('server') for r in rs) else None, n=len(rs))
for m in ('fedctx', 'fedavg_cnn'):
    rs = [r for r in get('main', m, 'ciciot', 'mc') if r.get('mia')]
    if rs: priv[m] = dict(f1=float(np.mean([r['test']['f1_macro'] for r in rs]) * 100), eps=float(np.mean([r['eps']['max'] for r in rs])) if rs[0]['eps'] else None,
                          eps_mean=float(np.mean([r['eps']['mean'] for r in rs])) if rs[0]['eps'] else None,
                          mia_local=float(np.mean([r['mia']['local']['mia_adv'] for r in rs]) * 100),
                          mia_server=float(np.mean([r['mia']['server']['mia_adv'] for r in rs if r['mia'].get('server')]) * 100) if any(r['mia'].get('server') for r in rs) else None, n=len(rs))
summary['privacy'] = priv
pts = sorted([(v['eps'], v['f1'], v['mia_server']) for k, v in priv.items() if (k.startswith('sigma') or k == 'fedctx') and v['eps']])
if pts:
    fig, ax = plt.subplots(figsize=(7, 4)); e, f1, mi = zip(*pts)
    ax.plot(e, f1, 'o-', label='Macro-F1 (FedCTX-IoT)'); ax.set_xscale('log'); ax.set_ylim(40, 70); ax.set_xlabel('Accounted ε (max over clients, δ=1e-5)'); ax.set_ylabel('Macro-F1 (%)')
    if 'fedctx_nodp' in priv: ax.axhline(priv['fedctx_nodp']['f1'], ls='--', c='gray', label='No DP')
    ax2 = ax.twinx(); ax2.plot(e, [50 + (x or 0) for x in mi], 's:', c='tab:red', label='Server-side MIA success (%)'); ax2.axhline(50, c='tab:red', lw=.5); ax2.set_ylabel('MIA success (%)'); ax2.set_ylim(45, 75)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='lower right')
    plt.tight_layout(); plt.savefig(f'{OUT}/fig_privacy.pdf'); plt.close()

# ---------------- byzantine
byz = {}
for nm in ['byz_noattack', 'byz_fedavg', 'byz_krum', 'byz_multikrum', 'byz_median']:
    rs = get('byz', nm, 'ciciot', 'mc')
    if rs: byz[nm] = dict(f1=float(np.mean([(r['test'].get('benign_clients') or r['test'])['f1_macro'] for r in rs]) * 100), n=len(rs))
summary['byzantine'] = byz

# ---------------- non-IID
nid = {}
for ds in ('ciciot', 'edge'):
    for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
        for a in ('a0.1', 'a0.5', 'a1.0', 'aiid'):
            rs = get('noniid' if a != 'a0.5' else 'main', m, ds, 'mc', a)
            if a == 'a0.5': rs = rs[:3]
            if rs: nid[f'{ds}|{m}|{a}'] = float(np.mean([r['test']['f1_macro'] for r in rs]) * 100)
summary['noniid'] = nid
if nid:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axs, ('ciciot', 'edge')):
        for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
            xs = [a for a in ('a0.1', 'a0.5', 'a1.0', 'aiid') if f'{ds}|{m}|{a}' in nid]
            ax.plot(range(len(xs)), [nid[f'{ds}|{m}|{a}'] for a in xs], 'o-', label=LABEL[m].replace('\\fedctx{}', 'FedCTX-IoT'))
            ax.set_xticks(range(len(xs))); ax.set_xticklabels([x[1:].replace('iid', 'IID').replace('0.', 'α=0.').replace('1.0', 'α=1.0') for x in xs])
        ax.set_title(DSL[ds]); ax.set_ylabel('Macro-F1 (%)'); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{OUT}/fig_noniid.pdf'); plt.close()

# ---------------- XAI
xr = [r for r in R if r['key'].startswith('xai|') and r.get('xai')]
if xr:
    x = xr[0]['xai']; summary['xai'] = {k: x[k] for k in ('deletion5', 'agreement', 'stability', 'timing', 'n_samples', 'n_shap')}
    g = x['global_rank']; feats = g['features']; agi = np.array(g['agi']); sh = np.array(g['shap'])
    top = np.argsort(-agi)[:15]
    summary['xai']['top_features'] = [feats[i] for i in top]
    summary['xai']['global_spearman'] = float(spearmanr(agi, sh)[0]); summary['xai']['top15_spearman'] = float(spearmanr(agi[top], sh[top])[0])
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))
    w = 0.4; ix = np.arange(len(top))
    axs[0].bar(ix - w / 2, agi[top] / agi[top].max(), w, label='Tier 1 (attention-weighted grad×input)')
    axs[0].bar(ix + w / 2, sh[top] / max(sh[top].max(), 1e-12), w, label='Tier 2 (KernelSHAP |φ|)')
    axs[0].set_xticks(ix); axs[0].set_xticklabels([feats[i] for i in top], rotation=45, ha='right', fontsize=8); axs[0].legend(fontsize=8); axs[0].set_ylabel('Normalised importance')
    cls = xr[0]['classes']; pc = x['per_class_agi']; keys = sorted(pc, key=int)
    Mx = np.array([np.array(pc[k])[top] for k in keys]); Mx = Mx / np.maximum(Mx.max(1, keepdims=True), 1e-12)
    axs[1].imshow(Mx, aspect='auto', cmap='viridis'); axs[1].set_yticks(range(len(keys))); axs[1].set_yticklabels([cls[int(k)] for k in keys], fontsize=8)
    axs[1].set_xticks(ix); axs[1].set_xticklabels([feats[i] for i in top], rotation=45, ha='right', fontsize=8); axs[1].set_title('Tier-1 importance by predicted class', fontsize=10)
    plt.tight_layout(); plt.savefig(f'{OUT}/fig_xai.pdf'); plt.close()

summary['eps_main'] = {}
for ds in DS:
    e = [r['eps'] for r in get('main', 'fedctx', ds, 'mc') if r['eps']]
    if e: summary['eps_main'][ds] = dict(max=max(x['max'] for x in e), mean_max=float(np.mean([x['max'] for x in e])), mean_mean=float(np.mean([x['mean'] for x in e])))
json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
print('runs:', len(R)); print(json.dumps({k: (len(v) if hasattr(v, '__len__') else v) for k, v in summary.items()}))
