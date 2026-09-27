"""汇总 results/r2/raw/<slug>/results/*.json → results/r2/summary.json + results/r2/loss_curves.png（如有 losses.json）。用 /data/samam/.venv/bin/python 跑（需 matplotlib）；系统 python3 也可（无图）。"""
import glob, json, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = os.path.join(root, 'results', 'r2', 'raw')
out = os.path.join(root, 'results', 'r2')
summ = {'kernels': {}}
curves = {}
for kd in sorted(glob.glob(os.path.join(raw, '*'))):
    slug = os.path.basename(kd)
    k = {}
    for jp in sorted(glob.glob(os.path.join(kd, 'results', '*.json'))):
        name = os.path.basename(jp)
        try:
            d = json.load(open(jp))
        except Exception as e:
            k[name] = {'error': repr(e)[:100]}
            continue
        if name == 'losses.json':
            rows = d['rows']
            curves[slug] = rows
            k[name] = {'nRows': len(rows), 'first': rows[0] if rows else None, 'last': rows[-1] if rows else None}
            if len(rows) >= 200:
                tail = rows[-100:]
                k[name]['meanLast100'] = [round(sum(r[i] for r in tail) / len(tail), 4) for i in range(1, 5)]
        elif name == 'run.json':
            k[name] = {kk: d.get(kk) for kk in ('stepsDone', 'stopReason', 'trainSec', 'secPerStep', 'peakMemGB', 'lastLoss', 'paramsM', 'gpu', 'torch', 'mamba', 'evalR1')}
            k[name]['batch'] = d.get('config', {}).get('batch_size')
            k[name]['iterations'] = d.get('config', {}).get('iterations')
            k[name]['variant'] = d.get('config', {}).get('variant')
            k[name]['identity'] = d.get('config', {}).get('identity')
        elif name == 'speed.json':
            k[name] = {'env': {kk: d['env'].get(kk) for kk in ('gpu', 'torch', 'mambaSsm')}, 'runs': [{kk: r.get(kk) for kk in ('mode', 'batch', 'patch', 'secPerStep', 'pairsPerSec', 'peakMemGB', 'stepsPer8h', 'error', 'skipped')} for r in d['runs']]}
        elif name.startswith('metrics_'):
            k[name] = {'n': d.get('n'), 'agg': {kk: round(v['mean'], 5) for kk, v in d.get('agg', {}).items()}}
        else:
            k[name] = {kk: v for kk, v in d.items() if kk != 'fails'} if isinstance(d, dict) else d
    st = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'state', slug + '.json')
    if os.path.isfile(st):
        s = json.load(open(st))
        k['kaggle'] = {kk: s.get(kk) for kk in ('url', 'status', 'pushedAt', 'fetchedAt', 'gpuHoursUsed')}
    summ['kernels'][slug] = k
json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(summ, ensure_ascii=False)[:3000])
if curves:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names = ['loss_content', 'loss_style', 'id_loss1', 'id_loss2']
        fig, axs = plt.subplots(1, 4, figsize=(18, 4))
        for slug, rows in curves.items():
            xs = [r[0] for r in rows]
            for i, ax in enumerate(axs):
                ys = [r[i + 1] for r in rows]
                w = max(1, len(ys) // 200)
                sm = [sum(ys[max(0, j - w):j + 1]) / len(ys[max(0, j - w):j + 1]) for j in range(len(ys))]
                ax.plot(xs, sm, label=slug, lw=1)
                ax.set_title(names[i] + ' (weighted, smoothed)')
                ax.set_xlabel('step')
                ax.set_yscale('log')
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'loss_curves.png'), dpi=110)
        print('saved loss_curves.png')
    except Exception as e:
        print('plot skipped', repr(e)[:200])
