"""
FedCTX-IoT experiment runner (corrected pipeline).

* per-flow classification; each flow's features are the tokens of the
  CNN-Transformer (no artificial sliding windows -> no train/test overlap)
* personalised split: CNN backbone shared, Transformer encoder + head local
* sample-level DP-SGD on the shared backbone (per-example clipping via
  torch.func.vmap, Gaussian noise, Poisson sampling, RDP accounting), then
  top-k sparsification with error feedback on the privatised update
* baselines: FedAvg/FedProx + CNN, FedAvg + LSTM, FedAvg/FedRep + CNN-Trans,
  centralised CNN-Trans
* results appended as JSON lines; finished runs are skipped on restart
"""
import argparse, json, math, os, sys, time, copy, traceback
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, vmap, grad

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------------------------------------------------------ data
def load_data(root, ds, task):
    d = np.load(os.path.join(root, f'{ds}.npz'), allow_pickle=True)
    X = d['X'].astype(np.float32)
    y = d['y_mc'] if task == 'mc' else d['y_bin']
    classes = list(d['class_names']) if task == 'mc' else ['benign', 'attack']
    dev = d['device'] if 'device' in d.files else None
    return X, y.astype(np.int64), classes, list(d['feature_names']), dev


def make_clients(y, dev, K, alpha, seed, public_frac=0.05, min_per_client=3000):
    """Returns public idx and list of (train, val, test) idx per client."""
    rng = np.random.default_rng(seed)
    n = len(y); perm = rng.permutation(n)
    n_pub = int(public_frac * n)
    pub = np.sort(perm[:n_pub]); rest = perm[n_pub:]
    if dev is not None and alpha is None:                     # natural partition
        groups = [rest[dev[rest] == g] for g in np.unique(dev)]
    elif alpha is None or alpha == 'iid':
        groups = np.array_split(rng.permutation(rest), K)
    else:
        for _ in range(100):
            groups = [[] for _ in range(K)]
            for c in np.unique(y[rest]):
                idx = rest[y[rest] == c]; idx = rng.permutation(idx)
                p = rng.dirichlet([alpha] * K)
                cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
                for k, part in enumerate(np.split(idx, cuts)): groups[k] += part.tolist()
            if min(len(g) for g in groups) >= min_per_client: break
        groups = [np.array(g) for g in groups]
    clients = []
    for g in groups:
        g = rng.permutation(g); tr, va, te = [], [], []
        for c in np.unique(y[g]):                              # stratified 70/10/20
            idx = g[y[g] == c]; m = len(idx)
            nte = int(round(0.2 * m)); nva = int(round(0.1 * m))
            if m >= 3: nte = max(nte, 1)
            te += idx[:nte].tolist(); va += idx[nte:nte + nva].tolist(); tr += idx[nte + nva:].tolist()
        clients.append((np.array(tr), np.array(va), np.array(te)))
    return pub, clients


class Client:
    def __init__(self, X, y, tr, va, te, C):
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6          # local standardisation
        f = lambda i: torch.tensor((X[i] - mu) / sd, dtype=torch.float32)
        self.Xtr, self.ytr = f(tr).to(DEV), torch.tensor(y[tr]).to(DEV)
        self.Xva, self.yva = f(va).to(DEV), torch.tensor(y[va]).to(DEV)
        self.Xte, self.yte = f(te).to(DEV), torch.tensor(y[te]).to(DEV)
        self.mu, self.sd = mu, sd
        cnt = np.bincount(y[tr], minlength=C).astype(np.float64)
        a = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1), 0.0); a = a / a[a > 0].mean()
        self.alpha = torch.tensor(np.clip(a, 0, 10), dtype=torch.float32, device=DEV)
        self.n = len(tr)
        self.local_state = None; self.ef = None; self.steps = 0; self.participations = 0

# ------------------------------------------------------------------ models
class Tokenizer(nn.Module):
    def __init__(s, d, C):
        super().__init__(); s.w = nn.Parameter(torch.randn(d, C) * 0.2); s.b = nn.Parameter(torch.zeros(d, C))
    def forward(s, x): return x.unsqueeze(-1) * s.w + s.b                 # (B,d,C)


class Backbone(nn.Module):
    """Multi-scale depthwise-separable 1D-CNN over the feature-token axis."""
    def __init__(s, d, C=16, D=64, kernels=(3, 7, 15), sep=True):
        super().__init__(); s.tok = Tokenizer(d, C); s.br = nn.ModuleList()
        for k in kernels:
            if sep: conv = nn.Sequential(nn.Conv1d(C, C, k, padding=k // 2, groups=C), nn.GELU(), nn.Conv1d(C, D, 1))
            else: conv = nn.Conv1d(C, D, k, padding=k // 2)
            s.br.append(nn.ModuleDict(dict(conv=conv, norm=nn.GroupNorm(4, D), res=nn.Conv1d(C, D, 1))))
        s.proj = nn.Linear(len(kernels) * D, D)
    def forward(s, x):
        t = s.tok(x).transpose(1, 2)                                       # (B,C,d)
        hs = [F.gelu(b['norm'](b['conv'](t))) + b['res'](t) for b in s.br]
        return s.proj(torch.cat(hs, 1).transpose(1, 2))                    # (B,d,D)


class Attn(nn.Module):
    def __init__(s, D, M, N, r, linformer):
        super().__init__(); s.M, s.dh = M, D // M; s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D)
        s.lin = linformer and r < N
        if s.lin:
            s.E = nn.Parameter(torch.randn(r, N) / math.sqrt(N)); s.Fm = nn.Parameter(torch.randn(r, N) / math.sqrt(N))
        s.keep = False; s.last = None
    def forward(s, x):
        B, N, D = x.shape
        q, k, v = s.qkv(x).reshape(B, N, 3, s.M, s.dh).permute(2, 0, 3, 1, 4)
        if s.lin:
            k = torch.einsum('rn,bmnd->bmrd', s.E, k); v = torch.einsum('rn,bmnd->bmrd', s.Fm, v)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(s.dh), -1)   # (B,M,N,r)
        if s.keep: s.last = a
        return s.o((a @ v).transpose(1, 2).reshape(B, N, D))
    def token_map(s):                                                       # (B,M,N,N)
        return torch.einsum('bmnr,rk->bmnk', s.last, s.E) if s.lin else s.last


class Block(nn.Module):
    def __init__(s, D, M, N, r, lin, drop=0.1):
        super().__init__(); s.n1 = nn.LayerNorm(D); s.att = Attn(D, M, N, r, lin); s.n2 = nn.LayerNorm(D)
        s.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * D, D)); s.dr = nn.Dropout(drop)
    def forward(s, x):
        x = x + s.dr(s.att(s.n1(x))); return x + s.dr(s.ff(s.n2(x)))


class Encoder(nn.Module):
    def __init__(s, N, D, M, L, r, lin):
        super().__init__(); s.pos = nn.Parameter(torch.zeros(1, N, D)); s.blocks = nn.ModuleList([Block(D, M, N, r, lin) for _ in range(L)])
    def forward(s, h):
        h = h + s.pos
        for b in s.blocks: h = b(h)
        return h


class Head(nn.Module):
    def __init__(s, D, C):
        super().__init__(); s.n = nn.LayerNorm(D); s.f = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, C))
    def forward(s, h): return s.f(s.n(h.mean(1)))


class CTX(nn.Module):
    def __init__(s, d, C, D=64, M=4, L=3, r=16, kernels=(3, 7, 15), sep=True, lin=True, transformer=True):
        super().__init__(); s.backbone = Backbone(d, 16, D, kernels, sep)
        s.encoder = Encoder(d, D, M, L, r, lin) if transformer else nn.Identity(); s.head = Head(D, C)
    def forward(s, x): return s.head(s.encoder(s.backbone(x)))
    def attn_layers(s): return [b.att for b in s.encoder.blocks] if isinstance(s.encoder, Encoder) else []


class CNN(nn.Module):
    def __init__(s, d, C):
        super().__init__()
        s.backbone = nn.Sequential(nn.Conv1d(1, 32, 7, padding=3), nn.GroupNorm(4, 32), nn.GELU(),
                                   nn.Conv1d(32, 64, 7, padding=3), nn.GroupNorm(4, 64), nn.GELU())
        s.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, C))
    def forward(s, x): return s.head(s.backbone(x.unsqueeze(1)).mean(-1))


class LSTMNet(nn.Module):
    def __init__(s, d, C):
        super().__init__(); s.tok = Tokenizer(d, 16); s.lstm = nn.LSTM(16, 64, 2, batch_first=True)
        s.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, C))
    def forward(s, x): o, _ = s.lstm(s.tok(x)); return s.head(o[:, -1])


def build(model, d, C, cfg):
    if model == 'cnn': return CNN(d, C)
    if model == 'lstm': return LSTMNet(d, C)
    return CTX(d, C, D=cfg['D'], M=cfg['M'], L=cfg['L'], r=cfg['r'],
               kernels=tuple(cfg.get('kernels', (3, 7, 15))), sep=cfg.get('sep', True),
               lin=cfg.get('linformer', True), transformer=cfg.get('transformer', True))


def focal(logits, y, alpha, gamma=2.0):
    lp = F.log_softmax(logits, -1); lpt = lp.gather(-1, y[:, None]).squeeze(-1)
    return (-alpha[y] * (1 - lpt.exp()) ** gamma * lpt).mean()

# ------------------------------------------------------------------ helpers
def keys_of(model, prefixes):
    return [k for k, _ in model.named_parameters() if any(k.startswith(p) for p in prefixes)] if prefixes else []


def shared_keys(model, algo, split):
    allk = [k for k, _ in model.named_parameters()]
    if algo in ('fedavg', 'fedprox', 'central'): return allk
    if algo == 'fedrep': return [k for k in allk if not k.startswith('head')]
    # fedctx variants
    if split == 'encoder': return [k for k in allk if k.startswith('backbone')]
    if split == 'head': return [k for k in allk if not k.startswith('head')]
    if split == 'none': return allk
    raise ValueError(split)


def flat(params, keys): return torch.cat([params[k].reshape(-1) for k in keys])


def unflat(vec, like, keys):
    out, i = {}, 0
    for k in keys:
        n = like[k].numel(); out[k] = vec[i:i + n].view_as(like[k]); i += n
    return out


def get_state(model): return {k: v.detach().clone() for k, v in model.named_parameters()}


def set_params(model, state, keys=None):
    with torch.no_grad():
        for k, p in model.named_parameters():
            if (keys is None or k in keys) and k in state: p.copy_(state[k])

# ------------------------------------------------------------------ local training
def train_plain(model, cl, keys_train, cfg, prox_ref=None, epochs=1):
    params = [p for k, p in model.named_parameters() if k in keys_train]
    for k, p in model.named_parameters(): p.requires_grad_(k in keys_train)
    opt = torch.optim.AdamW(params, lr=cfg['lr_now'], weight_decay=1e-2)
    model.train(); B = cfg['B']
    for _ in range(epochs):
        perm = torch.randperm(cl.n, device=DEV)
        for i in range(0, cl.n, B):
            idx = perm[i:i + B]
            loss = focal(model(cl.Xtr[idx]), cl.ytr[idx], cl.alpha)
            if prox_ref is not None:
                loss = loss + cfg['mu'] / 2 * sum(((p - prox_ref[k]) ** 2).sum() for k, p in model.named_parameters() if k in keys_train)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for p in model.parameters(): p.requires_grad_(True)


def train_dp(model, cl, skeys, cfg, epochs=1):
    """DP-SGD on shared keys (per-example clip + Gaussian noise, Poisson sampling);
    non-private averaged gradients for local keys. Returns number of DP steps."""
    from opacus.accountants import RDPAccountant
    model.train()
    names = [k for k, _ in model.named_parameters()]
    opt = torch.optim.AdamW(list(model.parameters()), lr=cfg['lr_now'], weight_decay=1e-2)
    q = min(1.0, cfg['B'] / cl.n); C, sig = cfg['clip'], cfg['sigma']
    steps = int(round(epochs / q))

    def loss1(p, x, y, a):
        return focal(functional_call(model, p, (x.unsqueeze(0),)), y.unsqueeze(0), a)
    g1 = vmap(grad(loss1), in_dims=(None, 0, 0, None), randomness='different')
    for _ in range(steps):
        mask = torch.rand(cl.n, device=DEV) < q
        idx = mask.nonzero().squeeze(1)
        if len(idx) == 0:
            g = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
        else:
            p = {k: v.detach() for k, v in model.named_parameters()}
            gs = {}
            for j in range(0, len(idx), cfg['vmap_chunk']):
                sub = idx[j:j + cfg['vmap_chunk']]
                part = g1(p, cl.Xtr[sub], cl.ytr[sub], cl.alpha)
                for k in names: gs[k] = part[k] if k not in gs else torch.cat([gs[k], part[k]])
            if sig > 0 or C < 1e9:
                norms = torch.sqrt(sum((gs[k].reshape(len(idx), -1) ** 2).sum(1) for k in skeys))
                fac = torch.clamp(C / (norms + 1e-6), max=1.0)
            g = {}
            for k in names:
                if k in skeys:
                    s = (gs[k] * fac.view(-1, *[1] * (gs[k].dim() - 1))).sum(0)
                    s = s + torch.randn_like(s) * sig * C
                    g[k] = s / (q * cl.n)
                else:
                    g[k] = gs[k].mean(0)
            del gs
        for k, prm in model.named_parameters(): prm.grad = g[k]
        opt.step(); opt.zero_grad(set_to_none=True)
    return steps, q


def topk_ef(delta, ef, s):
    v = delta + ef; k = max(1, int(s * v.numel()))
    idx = torch.topk(v.abs(), k).indices
    out = torch.zeros_like(v); out[idx] = v[idx]
    return out, v - out, k

# ------------------------------------------------------------------ aggregation
def agg_robust(deltas, weights, rule, f=1, m=3):
    D = torch.stack(deltas)
    if rule == 'fedavg':
        w = torch.tensor(weights, device=D.device, dtype=D.dtype); return (w[:, None] * D).sum(0) / w.sum()
    if rule == 'median': return D.median(0).values
    n = len(deltas); dist = torch.cdist(D, D) ** 2
    nn_ = max(1, n - f - 2)
    scores = torch.stack([torch.sort(dist[i])[0][1:nn_ + 1].sum() for i in range(n)])
    if rule == 'krum': return D[scores.argmin()]
    if rule == 'multikrum': return D[torch.argsort(scores)[:m]].mean(0)
    raise ValueError(rule)

# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(model, X, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(torch.softmax(model(X[i:i + bs]), -1))
    return torch.cat(out) if out else torch.zeros(0)


def metrics(y, P, C):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    yp = P.argmax(1)
    res = dict(acc=accuracy_score(y, yp))
    for avg in ('macro', 'weighted'):
        p, r, f, _ = precision_recall_fscore_support(y, yp, labels=list(range(C)), average=avg, zero_division=0)
        res[f'prec_{avg}'], res[f'rec_{avg}'], res[f'f1_{avg}'] = p, r, f
    p, r, f, sup = precision_recall_fscore_support(y, yp, labels=list(range(C)), zero_division=0)
    res['per_class'] = dict(prec=p.tolist(), rec=r.tolist(), f1=f.tolist(), support=sup.tolist())
    try:
        if C == 2: res['auc'] = roc_auc_score(y, P[:, 1])
        else:
            present = [c for c in range(C) if (y == c).any() and (y != c).any()]
            res['auc'] = float(np.mean([roc_auc_score((y == c).astype(int), P[:, c]) for c in present]))
    except Exception: res['auc'] = float('nan')
    cm = np.zeros((C, C), dtype=np.int64)
    for a, b in zip(y, yp): cm[a, b] += 1
    res['confusion'] = cm.tolist()
    return res


def load_client_model(model, cl, gstate, skeys):
    if cl.local_state is not None: set_params(model, cl.local_state)
    set_params(model, gstate, skeys)


def evaluate(model, clients, gstate, skeys, personalised, split='te', max_n=None):
    ys, Ps = [], []
    for cl in clients:
        if personalised: load_client_model(model, cl, gstate, skeys)
        else: set_params(model, gstate)
        X, y = (cl.Xte, cl.yte) if split == 'te' else (cl.Xva, cl.yva)
        if max_n: X, y = X[:max_n], y[:max_n]
        ys.append(y.cpu().numpy()); Ps.append(predict(model, X).cpu().numpy())
    return np.concatenate(ys), np.concatenate(Ps)


def conv_round(hist, tol=0.01, w=5):
    accs = [a for _, a in hist]; final = accs[-1]
    for i in range(len(accs)):
        if all(abs(a - final) <= tol for a in accs[i:i + w]) and all(abs(a - final) <= tol for a in accs[i:]):
            return hist[i][0]
    return hist[-1][0]


def latency(model, d, reps=300):
    out = {}
    x = torch.randn(1, d)
    for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
        m = copy.deepcopy(model).to(dev).eval(); xx = x.to(dev)
        th = torch.get_num_threads()
        if dev == 'cpu': torch.set_num_threads(1)
        with torch.no_grad():
            for _ in range(30): m(xx)
            if dev == 'cuda': torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(reps): m(xx)
            if dev == 'cuda': torch.cuda.synchronize()
            out[dev + '_ms'] = (time.perf_counter() - t) / reps * 1000
        torch.set_num_threads(th)
    return out

# ------------------------------------------------------------------ MIA (loss threshold)
@torch.no_grad()
def losses(model, X, y):
    model.eval()
    return np.concatenate([F.cross_entropy(model(X[i:i + 256]), y[i:i + 256], reduction='none').cpu().numpy() for i in range(0, len(X), 256)])


def mia_adv(lin, lout):
    from sklearn.metrics import roc_curve, roc_auc_score
    s = np.concatenate([-lin, -lout]); t = np.concatenate([np.ones(len(lin)), np.zeros(len(lout))])
    fpr, tpr, _ = roc_curve(t, s)
    return dict(mia_adv=float(np.max(tpr - fpr) / 2), mia_auc=float(roc_auc_score(t, s)))


def run_mia(model, clients, gstate, skeys, personalised, pubX, puby, C, d, cfg, n=1000):
    res = {}
    lin, lout = [], []
    for cl in clients:                                     # (b) full local model
        if personalised: load_client_model(model, cl, gstate, skeys)
        else: set_params(model, gstate)
        lin.append(losses(model, cl.Xtr[:n], cl.ytr[:n])); lout.append(losses(model, cl.Xte[:n], cl.yte[:n]))
    res['local'] = mia_adv(np.concatenate(lin), np.concatenate(lout))
    if personalised and isinstance(model, CTX):           # (a) server view: frozen shared backbone + probe on public data
        set_params(model, gstate, skeys)
        bb = copy.deepcopy(model.backbone).eval()
        probe = nn.Sequential(nn.LayerNorm(cfg['D']), nn.Linear(cfg['D'], C)).to(DEV)
        opt = torch.optim.Adam(probe.parameters(), 1e-2)
        with torch.no_grad(): Hp = torch.cat([bb(pubX[i:i + 256]).mean(1) for i in range(0, len(pubX), 256)])
        for _ in range(300):
            loss = F.cross_entropy(probe(Hp), puby); opt.zero_grad(); loss.backward(); opt.step()
        def f(X, y):
            with torch.no_grad():
                return np.concatenate([F.cross_entropy(probe(bb(X[i:i + 256]).mean(1)), y[i:i + 256], reduction='none').cpu().numpy() for i in range(0, len(X), 256)])
        lin = np.concatenate([f(cl.Xtr[:n], cl.ytr[:n]) for cl in clients]); lout = np.concatenate([f(cl.Xte[:n], cl.yte[:n]) for cl in clients])
        res['server'] = mia_adv(lin, lout)
    else:
        res['server'] = res['local'] if not personalised else None
    return res

# ------------------------------------------------------------------ XAI
def tier1(model, x, want_grad=True):
    """Tier 1a: received attention per feature token; Tier 1b: attention-weighted grad x input."""
    layers = model.attn_layers()
    for a in layers: a.keep = True
    x = x.clone().requires_grad_(want_grad)
    logits = model(x); c = logits.argmax(1)
    maps = [a.token_map() for a in layers]                          # (B,M,N,N)
    alpha = torch.stack([m.abs().mean(1).mean(1) for m in maps]).mean(0)   # mean over heads & queries -> (B,N)
    alpha = alpha / alpha.sum(1, keepdim=True)
    out = dict(att=alpha.detach())
    if want_grad:
        z = logits.gather(1, c[:, None]).sum()
        g = torch.autograd.grad(z, x)[0]
        out['agi'] = (alpha.detach() * (x * g).abs()).detach()
    for a in layers: a.keep = False; a.last = None
    return out, c


def run_xai(model, cl, feat_names, C, n=300, n_shap=60, seed=0):
    import shap
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    model.eval()
    with torch.no_grad(): pred = predict(model, cl.Xte).argmax(1)
    cand = torch.nonzero(pred != 0).squeeze(1).cpu().numpy()        # flagged as attack (class 0 = benign/normal)
    if len(cand) < 10: cand = np.arange(len(cl.Xte))
    sel = rng.choice(cand, min(n, len(cand)), replace=False)
    X = cl.Xte[sel]; d = X.shape[1]
    t1, c = tier1(model, X)
    att, agi = t1['att'].cpu().numpy(), t1['agi'].cpu().numpy(); cpred = c.cpu().numpy()

    def f_mask(z, x0):   # z: (m,d) in {0,1}; masked features -> 0 (= local mean after standardisation)
        zt = torch.tensor(z, dtype=torch.float32, device=DEV)
        with torch.no_grad(): return torch.softmax(model(zt * x0[None]), -1).cpu().numpy()
    shap_vals = np.zeros((n_shap, d)); shap_ms = []
    for i in range(n_shap):
        x0 = X[i]; ex = shap.KernelExplainer(lambda z: f_mask(z, x0)[:, cpred[i]], np.zeros((1, d)))
        t = time.perf_counter(); sv = ex.shap_values(np.ones((1, d)), nsamples=2 * d + 512, silent=True)
        shap_ms.append((time.perf_counter() - t) * 1000); shap_vals[i] = np.abs(np.array(sv).reshape(-1))

    def deletion(rank_scores, idxs, k=5):
        drops = []
        for j, i in enumerate(idxs):
            top = np.argsort(-rank_scores[j])[:k]; x = X[i:i + 1].clone(); x[0, top] = 0
            with torch.no_grad():
                p0 = torch.softmax(model(X[i:i + 1]), -1)[0, cpred[i]].item(); p1 = torch.softmax(model(x), -1)[0, cpred[i]].item()
            drops.append(p0 - p1)
        return float(np.mean(drops))
    ids = np.arange(n_shap)
    rnd = rng.random((n_shap, d))
    res = dict(n_samples=int(len(sel)), n_shap=n_shap,
               deletion5=dict(random=deletion(rnd, ids), att=deletion(att[:n_shap], ids), agi=deletion(agi[:n_shap], ids), shap=deletion(shap_vals, ids)),
               agreement=dict(att=float(np.nanmean([spearmanr(att[i], shap_vals[i])[0] for i in ids])),
                              agi=float(np.nanmean([spearmanr(agi[i], shap_vals[i])[0] for i in ids]))))
    # stability (10 noisy copies, sigma=0.01)
    st = dict(att=[], agi=[], shap=[])
    for i in range(min(n, len(sel))):
        xn = X[i:i + 1].repeat(10, 1) + 0.01 * torch.randn(10, d, device=DEV)
        o, _ = tier1(model, xn)
        st['att'] += [spearmanr(att[i], o['att'][j].cpu().numpy())[0] for j in range(10)]
        st['agi'] += [spearmanr(agi[i], o['agi'][j].cpu().numpy())[0] for j in range(10)]
    for i in range(min(15, n_shap)):
        for j in range(5):
            x0 = X[i] + 0.01 * torch.randn(d, device=DEV)
            ex = shap.KernelExplainer(lambda z: f_mask(z, x0)[:, cpred[i]], np.zeros((1, d)))
            sv = np.abs(np.array(ex.shap_values(np.ones((1, d)), nsamples=2 * d + 512, silent=True)).reshape(-1))
            st['shap'].append(spearmanr(shap_vals[i], sv)[0])
    res['stability'] = {k: float(np.nanmean(v)) for k, v in st.items()}
    # timing per sample (batch size 1) on GPU and CPU-1-thread
    tm = {}
    for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
        m = copy.deepcopy(model).to(dev); x1 = X[:1].to(dev)
        if dev == 'cpu': th = torch.get_num_threads(); torch.set_num_threads(1)
        for name, fn in (('forward', lambda: m(x1)), ('att', lambda: tier1(m, x1, False)), ('agi', lambda: tier1(m, x1, True))):
            for _ in range(10): fn()
            if dev == 'cuda': torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(100): fn()
            if dev == 'cuda': torch.cuda.synchronize()
            tm[f'{dev}_{name}_ms'] = (time.perf_counter() - t) / 100 * 1000
        if dev == 'cpu':
            mc = m; x0c = X[0].cpu(); dd = d
            def fm(z):
                with torch.no_grad(): return torch.softmax(mc(torch.tensor(z, dtype=torch.float32) * x0c[None]), -1).numpy()[:, cpred[0]]
            t = time.perf_counter()
            for _ in range(3): shap.KernelExplainer(fm, np.zeros((1, dd))).shap_values(np.ones((1, dd)), nsamples=2 * dd + 512, silent=True)
            tm['cpu_shap_ms'] = (time.perf_counter() - t) / 3 * 1000
            torch.set_num_threads(th)
    tm[f'{DEV.type}_shap_ms_measured'] = float(np.mean(shap_ms))
    res['timing'] = tm
    res['global_rank'] = dict(features=feat_names, agi=np.abs(agi).mean(0).tolist(), att=att.mean(0).tolist(), shap=shap_vals.mean(0).tolist())
    res['per_class_agi'] = {int(k): agi[cpred == k].mean(0).tolist() for k in np.unique(cpred)}
    return res

# ------------------------------------------------------------------ one run
def run(cfg):
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    X, y, classes, feats, dev = load_data(cfg['data'], cfg['ds'], cfg['task'])
    C, d = len(classes), X.shape[1]
    alpha = cfg['alpha']
    if cfg['ds'] == 'nbaiot' and alpha == 0.5: alpha = None          # natural device partition
    pub, parts = make_clients(y, dev if cfg['ds'] == 'nbaiot' else None, cfg['K'], alpha, cfg['seed'])
    clients = [Client(X, y, tr, va, te, C) for tr, va, te in parts]
    K = len(clients)
    mu, sd = X[pub].mean(0), X[pub].std(0) + 1e-6
    pubX = torch.tensor((X[pub] - mu) / sd, dtype=torch.float32, device=DEV); puby = torch.tensor(y[pub], device=DEV)

    algo, mname = cfg['algo'], cfg['model']
    model = build(mname, d, C, cfg).to(DEV)
    skeys = shared_keys(model, algo, cfg.get('split', 'encoder'))
    lkeys = [k for k, _ in model.named_parameters() if k not in skeys]
    personalised = algo in ('fedrep', 'fedctx') and len(lkeys) > 0
    gstate = get_state(model)
    if personalised:
        for cl in clients: cl.local_state = {kk: gstate[kk].clone() for kk in lkeys}
    n_shared = sum(gstate[k].numel() for k in skeys); n_total = sum(v.numel() for v in gstate.values())
    rng = np.random.default_rng(cfg['seed'] + 1000)
    hist, comm, ledger = [], [], {}
    byz = cfg.get('byz_rule'); flip = cfg.get('byz_attack', False)
    if flip:   # client 0 is malicious: label flipping
        clients[0].ytr = (C - 1 - clients[0].ytr)
    t0 = time.time()
    if algo == 'central':
        Xall = torch.cat([cl.Xtr for cl in clients]); yall = torch.cat([cl.ytr for cl in clients])
        cc = copy.copy(clients[0]); cc.Xtr, cc.ytr, cc.n = Xall, yall, len(Xall)
        cnt = np.bincount(yall.cpu().numpy(), minlength=C).astype(float); a = np.where(cnt > 0, 1 / np.maximum(cnt, 1), 0); a = a / a[a > 0].mean()
        cc.alpha = torch.tensor(np.clip(a, 0, 10), dtype=torch.float32, device=DEV)
        for ep in range(cfg['central_epochs']):
            cfg['lr_now'] = cfg['lr'] * 0.5 * (1 + math.cos(math.pi * ep / cfg['central_epochs']))
            train_plain(model, cc, set(skeys), cfg)
        gstate = get_state(model)
    else:
        for t in range(1, cfg['T'] + 1):
            cfg['lr_now'] = cfg['lr'] * 0.5 * (1 + math.cos(math.pi * (t - 1) / cfg['T']))
            m = max(1, int(cfg['q'] * K)); sel = rng.choice(K, m, replace=False) if m < K else np.arange(K)
            deltas, weights, up = [], [], 0
            for k in sel:
                cl = clients[k]; cl.participations += 1
                if personalised: load_client_model(model, cl, gstate, skeys)
                else: set_params(model, gstate)
                before = {kk: gstate[kk].clone() for kk in skeys}
                if algo == 'fedctx':
                    if cfg['dp']:
                        steps, q = train_dp(model, cl, set(skeys), cfg, cfg['E'])
                        ledger.setdefault(k, []).append((steps, q))
                    else:
                        train_plain(model, cl, set(skeys) | set(lkeys), cfg, epochs=cfg['E'])
                elif algo == 'fedrep':
                    train_plain(model, cl, set(lkeys), cfg, epochs=1)            # head first
                    train_plain(model, cl, set(skeys), cfg, epochs=cfg['E'])     # then representation
                elif algo == 'fedprox':
                    train_plain(model, cl, set(skeys), cfg, prox_ref=before, epochs=cfg['E'])
                else:
                    train_plain(model, cl, set(skeys), cfg, epochs=cfg['E'])
                after = get_state(model)
                if personalised: cl.local_state = {kk: after[kk] for kk in lkeys}
                delta = flat(after, skeys) - flat(before, skeys)
                if algo == 'fedctx' and cfg['topk'] < 1.0:
                    if cl.ef is None: cl.ef = torch.zeros_like(delta)
                    delta, cl.ef, kk = topk_ef(delta, cl.ef, cfg['topk']); up += kk * 8
                else:
                    up += delta.numel() * 4
                deltas.append(delta); weights.append(cl.n)
            rule = byz or 'fedavg'
            new = flat(gstate, skeys) + agg_robust(deltas, weights, rule)
            gstate.update(unflat(new, gstate, skeys))
            down = n_shared * 4 * m
            comm.append(up + down)
            if t % cfg['eval_every'] == 0 or t == cfg['T']:
                yv, Pv = evaluate(model, clients, gstate, skeys, personalised, 'va', 2000)
                hist.append((t, float((Pv.argmax(1) == yv).mean())))
    train_s = time.time() - t0
    yt, Pt = evaluate(model, clients, gstate, skeys, personalised, 'te')
    res = metrics(yt, Pt, C)
    if flip:   # evaluate on benign clients only
        yt2, Pt2 = evaluate(model, clients[1:], gstate, skeys, personalised, 'te'); res['benign_clients'] = metrics(yt2, Pt2, C)
    eps = None
    if algo == 'fedctx' and cfg['dp'] and ledger:
        from opacus.accountants import RDPAccountant
        epss = []
        for k, lst in ledger.items():
            acc = RDPAccountant()
            for steps, q in lst:
                for _ in range(steps): acc.step(noise_multiplier=cfg['sigma'], sample_rate=q)
            epss.append(acc.get_epsilon(delta=1e-5))
        eps = dict(max=float(max(epss)), mean=float(np.mean(epss)))
    out = dict(key=cfg['key'], cfg={k: v for k, v in cfg.items() if k not in ('lr_now',)}, classes=classes,
               n_shared=n_shared, n_total=n_total, K=K, train_s=train_s, hist=hist,
               comm_bytes_round=float(np.mean(comm)) if comm else 0.0, conv_round=conv_round(hist) if hist else None,
               eps=eps, test=res)
    if cfg.get('latency'):
        set_params(model, gstate); out['latency'] = latency(model, d)
    if cfg.get('mia'):
        out['mia'] = run_mia(model, clients, gstate, skeys, personalised, pubX, puby, C, d, cfg)
    if cfg.get('xai') and isinstance(model, CTX):
        cl = clients[0]; load_client_model(model, cl, gstate, skeys)
        out['xai'] = run_xai(model, cl, feats, C)
    return out

# ------------------------------------------------------------------ suite
BASE = dict(K=8, q=0.5, T=25, E=1, B=64, lr=2e-3, mu=0.01, D=64, M=4, L=3, r=16, clip=1.0, sigma=1.3,
            topk=0.1, dp=True, alpha=0.5, eval_every=1, vmap_chunk=128, central_epochs=12, split='encoder')
MODELS = {  # name: (algo, model, overrides)
    'fedavg_cnn': ('fedavg', 'cnn', {}), 'fedprox_cnn': ('fedprox', 'cnn', {}), 'fedavg_lstm': ('fedavg', 'lstm', {}),
    'fedavg_ct': ('fedavg', 'ctx', {}), 'fedrep_ct': ('fedrep', 'ctx', {}), 'fedctx': ('fedctx', 'ctx', {}),
}


def suite(stage):
    jobs = []
    def add(name, ds, task, seed, extra=None, tag=''):
        algo, model, ov = MODELS.get(name, ('fedctx', 'ctx', {}))
        c = dict(BASE); c.update(ov); c.update(extra or {})
        c.update(name=name, algo=c.get('algo', algo), model=c.get('model', model), ds=ds, task=task, seed=seed)
        c['key'] = f"{tag or 'main'}|{name}|{ds}|{task}|a{c['alpha']}|s{seed}"
        jobs.append(c)
    S = range(10)
    for part, seeds in (('main_mc_a', range(0, 5)), ('main_mc_b', range(5, 10))):
        if stage in (part, 'main_mc', 'all'):
            for s in seeds:
                for ds in ('ciciot', 'edge', 'nbaiot'):
                    for m in MODELS: add(m, ds, 'mc', s, dict(latency=(s == 0), mia=(s < 3 and m in ('fedavg_cnn', 'fedctx'))))
    if stage in ('extras', 'all'):
        for s in range(3):   # XAI + no-DP MIA + centralised
            add('fedctx', 'ciciot', 'mc', 100 + s, dict(xai=(s == 0)), tag='xai')
            add('fedctx_nodp', 'ciciot', 'mc', s, dict(dp=False, mia=True), tag='priv')
            add('central_ct', 'ciciot', 'mc', s, dict(algo='central', model='ctx', mia=True), tag='priv')
        for s in range(5):   # ablation
            for nm, ex in [('abl_headsplit', dict(split='head')), ('abl_nopers', dict(split='none')),
                           ('abl_single', dict(kernels=(7,))), ('abl_notrans', dict(transformer=False)),
                           ('abl_nosep', dict(sep=False)), ('abl_stdattn', dict(linformer=False)),
                           ('abl_nodp', dict(dp=False)), ('abl_notopk', dict(topk=1.0))]:
                add(nm, 'ciciot', 'mc', s, ex, tag='abl')
        for s in range(3):   # privacy-utility
            for sg in (0.7, 1.0, 2.0, 4.0):
                add(f'sigma{sg}', 'ciciot', 'mc', s, dict(sigma=sg, mia=True), tag='priv')
        for s in range(3):   # byzantine
            add('byz_noattack', 'ciciot', 'mc', s, dict(q=1.0), tag='byz')
            for rule in ('fedavg', 'krum', 'multikrum', 'median'):
                add(f'byz_{rule}', 'ciciot', 'mc', s, dict(q=1.0, byz_attack=True, byz_rule=rule), tag='byz')
        for s in range(3):   # non-IID sweep
            for ds in ('ciciot', 'edge'):
                for a in (0.1, 1.0, 'iid'):
                    for m in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
                        add(m, ds, 'mc', s, dict(alpha=a), tag='noniid')
    if stage in ('main_bin', 'all'):
        for s in range(5):
            for ds in ('ciciot', 'edge', 'nbaiot'):
                for m in MODELS: add(m, ds, 'bin', s)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='D:/paper1/data'); ap.add_argument('--out', default='D:/paper1/results/results.jsonl')
    ap.add_argument('--stage', default='all'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--override', default='{}')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try: done.add(json.loads(line)['key'])
            except Exception: pass
    jobs = [j for j in suite(a.stage) if j['key'] not in done]
    ov = json.loads(a.override)
    print(f'device={DEV} jobs_left={len(jobs)}', flush=True)
    for i, c in enumerate(jobs):
        if a.limit and i >= a.limit: break
        c.update(ov); c['data'] = a.data
        t = time.time()
        try:
            r = run(c)
            with open(a.out, 'a') as f: f.write(json.dumps(r) + '\n')
            msg = f"acc={r['test']['acc']:.4f} f1={r['test']['f1_macro']:.4f} eps={r['eps']}"
        except Exception as e:
            msg = 'ERROR ' + repr(e); traceback.print_exc()
            with open(a.out.replace('.jsonl', '_errors.txt'), 'a') as f: f.write(c['key'] + ' ' + traceback.format_exc() + '\n')
        line = f"{time.strftime('%H:%M:%S')} [{i + 1}/{len(jobs)}] {c['key']} {msg} ({time.time() - t:.0f}s)"
        print(line, flush=True)
        with open(a.out.replace('.jsonl', '_progress.txt'), 'a') as f: f.write(line + '\n')


if __name__ == '__main__':
    main()
