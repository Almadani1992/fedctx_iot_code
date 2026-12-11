"""Prepare compact, leakage-safe datasets for FedCTX-IoT experiments.
Each output .npz holds per-flow samples: X (float32, signed-log transformed),
y_mc, y_bin, class_names, feature_names, and (N-BaIoT) device ids."""
import numpy as np, pandas as pd, tarfile, io, os, sys, json, hashlib
RAW = os.environ.get('FEDCTX_RAW', 'raw_data')   # folder with the downloaded public datasets
OUT = os.environ.get('FEDCTX_DATA', 'data')      # folder for the prepared .npz files
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)

def slog(X):
    X = np.asarray(X, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)

def dedup(df, feats, label):
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    df = df.drop_duplicates(subset=feats + [label])
    amb = df.groupby(feats, sort=False)[label].transform('nunique') > 1
    df = df[~amb]
    return df, n0

def cap_sample(y, cap):
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > cap: idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))

def save(name, X, ymc, classes, feats, benign_name, info, device=None):
    ybin = (np.array(classes)[ymc] != benign_name).astype(np.int64)
    d = dict(X=X, y_mc=ymc.astype(np.int64), y_bin=ybin, class_names=np.array(classes),
             feature_names=np.array(feats))
    if device is not None: d['device'] = device.astype(np.int64)
    np.savez_compressed(f'{OUT}/{name}.npz', **d)
    info.update(n=int(len(X)), d=int(X.shape[1]), classes={c: int((ymc == i).sum()) for i, c in enumerate(classes)})
    json.dump(info, open(f'{OUT}/{name}_info.json', 'w'), indent=1)
    print(name, json.dumps(info)[:600])

def ciciot(cap=12000):
    df = pd.read_parquet(os.path.join(RAW, 'ciciot2023_clean.parquet'))
    feats = [c for c in df.columns if c not in ('Label', 'family', 'is_attack')]
    n_in = len(df)
    y = df['family'].values
    keep = cap_sample(y, cap)
    df = df.iloc[keep]
    classes = ['Benign', 'DDoS', 'DoS', 'Recon', 'Web', 'BruteForce', 'Spoofing', 'Mirai']
    ymc = np.array([classes.index(v) for v in df['family'].values])
    save('ciciot', slog(df[feats].values), ymc, classes, feats, 'Benign',
         dict(source='CICIoT2023 MERGED_CSV Merged01+02, de-duplicated copy (arpangl/IoT2026)', rows_available=n_in, cap_per_class=cap))

def edge():
    df = pd.read_csv(os.path.join(RAW, 'edge_ml.csv'), low_memory=False)
    drop = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
            "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
            "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    cat = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
           "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]
    for c in cat:
        if c in df.columns: df[c] = pd.factorize(df[c].astype(str))[0]
    feats = [c for c in df.columns if c not in ('Attack_label', 'Attack_type')]
    for c in feats: df[c] = pd.to_numeric(df[c], errors='coerce')
    df, n0 = dedup(df, feats, 'Attack_type')
    # drop constant columns
    feats = [c for c in feats if df[c].nunique() > 1]
    n_dedup = len(df)
    df = df.iloc[cap_sample(df['Attack_type'].values, 6000)]
    classes = sorted(df['Attack_type'].unique().tolist()); classes.remove('Normal'); classes = ['Normal'] + classes
    ymc = np.array([classes.index(v) for v in df['Attack_type'].values])
    save('edge', slog(df[feats].values), ymc, classes, feats, 'Normal',
         dict(source='Edge-IIoTset ML-EdgeIIoT-dataset.csv (sha256 53101fad...)', rows_raw=int(n0), rows_after_dedup=int(n_dedup), cap_per_class=6000))

def nbaiot(cap=1200):
    devs = ['Danmini_Doorbell', 'Ecobee_Thermostat', 'Ennio_Doorbell', 'Philips_B120N10_Baby_Monitor',
            'Provision_PT_737E_Security_Camera', 'Provision_PT_838_Security_Camera', 'Samsung_SNH_1011_N_Webcam',
            'SimpleHome_XCS7_1002_WHT_Security_Camera', 'SimpleHome_XCS7_1003_WHT_Security_Camera']
    classes = ['benign', 'gafgyt_combo', 'gafgyt_junk', 'gafgyt_scan', 'gafgyt_tcp', 'gafgyt_udp',
               'mirai_ack', 'mirai_scan', 'mirai_syn', 'mirai_udp', 'mirai_udpplain']
    Xs, ys, ds = [], [], []; total_rows = 0; files = 0; feats = None
    for di, dv in enumerate(devs):
        with tarfile.open(os.path.join(RAW, 'nbaiot', f'{dv}.tar.gz'), 'r:gz') as tf:
            for m in tf.getmembers():
                if not m.name.endswith('.csv'): continue
                p = m.name.replace('\\', '/').lower()
                base = os.path.basename(p)[:-4]
                if base.startswith('benign'): cls = 'benign'
                elif 'gafgyt' in p or 'bashlite' in p: cls = 'gafgyt_' + base
                elif 'mirai' in p: cls = 'mirai_' + base
                else: print('skip', m.name); continue
                if cls not in classes: print('skip', m.name); continue
                df = pd.read_csv(tf.extractfile(m)); files += 1; total_rows += len(df)
                if feats is None: feats = list(df.columns)
                df = df[feats].replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
                if len(df) > cap: df = df.iloc[np.sort(rng.choice(len(df), cap, replace=False))]
                Xs.append(df.values); ys += [classes.index(cls)] * len(df); ds += [di] * len(df)
        print(dv, 'done', total_rows)
    X = np.concatenate(Xs); ymc = np.array(ys); dev = np.array(ds)
    save('nbaiot', slog(X), ymc, classes, feats, 'benign',
         dict(source='N-BaIoT (UCI) 9 devices, per-device archives (manganjokean release)', csv_files=files,
              rows_total=int(total_rows), cap_per_device_class=cap, devices=devs), device=dev)

if __name__ == '__main__':
    for n in sys.argv[1:]: globals()[n]()
