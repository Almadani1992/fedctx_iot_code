import json, sys, time, fedctx_exp as fx
out = sys.argv[1]
grid = [dict(T=25, E=1), dict(T=25, E=2), dict(T=40, E=2)]
for g in grid:
    for name in ('fedavg_cnn', 'fedavg_ct', 'fedrep_ct', 'fedctx'):
        algo, model, ov = fx.MODELS[name]
        c = dict(fx.BASE); c.update(name=name, algo=algo, model=model, ds='ciciot', task='mc', seed=0, data='D:/paper1/exp/data', key=f'tune|{name}|T{g["T"]}E{g["E"]}')
        c.update(g); t = time.time(); r = fx.run(c)
        rec = dict(key=c['key'], val_last=r['hist'][-1][1], val_best=max(a for _, a in r['hist']), test_acc=r['test']['acc'], test_f1=r['test']['f1_macro'], eps=r['eps'], sec=time.time() - t)
        open(out, 'a').write(json.dumps(rec) + '\n'); print(rec, flush=True)
