"""Pre-registered source repair (PROTOCOL_scan_repair.md @d645aa1). Variants per case: id, Wall (mirror prefix of the whole
sequence, all four branches, six modules; layer_scan.py code path), Wseg (prefix = the branch's own first segment reversed: W
tokens for row snakes o1/o2, H tokens for column snakes o3/o4), pad64 (reflect-pad 64 px on all four sides, stylise, crop back).
Outputs under out/repair/<seq>_f<frame>_<style>/<variant>_raw.png/.npy (pad64 saved cropped back); the 9 face cases' id and
Wall are copied from the layer study (same code, same inputs, disclosed in the protocol)."""
import sys, json, time, pathlib, shutil
sys.path.insert(0, '/data/cpu2/code')
import torch, numpy as np
import harness as H, layer_scan as LS
root = pathlib.Path('/data/cpu2'); PAD = 64
def segWrapper(name, base):
    def fn(xs, dts, As, Bs, Cs, Ds, z=None, delta_bias=None, delta_softplus=True, return_last_state=False, **kw):
        if LS.CTX['warmMode'] != 'seg': return base(xs, dts, As, Bs, Cs, Ds, z=z, delta_bias=delta_bias, delta_softplus=delta_softplus, return_last_state=return_last_state, **kw)
        B, K, N, L = Bs.shape; d = xs.shape[1] // K; warm = LS.CTX['warm'].get(name, set()); Hh, Ww = LS.CTX['hw']
        xs4, dts4, As4, Ds4, db4 = xs.view(B, K, d, L), dts.view(B, K, d, L), As.view(K, d, N), Ds.view(K, d), delta_bias.view(K, d)
        out = torch.empty(B, K, d, L, dtype=torch.float32); groups = {}
        for k in range(K):
            seg = (Ww if k < 2 else Hh) if k in warm else 0; groups.setdefault(seg, []).append(k)
        for seg, ks in groups.items():
            i = torch.tensor(ks); cat = (lambda t: t) if seg == 0 else (lambda t: torch.cat([t[..., :seg].flip(-1), t], dim=-1))
            y = H.cpuScan(cat(xs4[:, i]).reshape(B, -1, L + seg), cat(dts4[:, i]).reshape(B, -1, L + seg), As4[i].reshape(-1, N), cat(Bs[:, i]), cat(Cs[:, i]), Ds4[i].reshape(-1), delta_bias=db4[i].reshape(-1), delta_softplus=delta_softplus)
            out[:, i] = y.view(B, len(ks), d, L + seg)[..., seg:]
        return out.view(B, K * d, L)
    return fn
def install(model):
    mods = LS.modules(model); LS.install(mods)
    for name, (ssm, kind) in mods.items(): ssm.selective_scan = segWrapper(name, ssm.selective_scan)
def plan(v):
    if v == 'Wseg': LS.CTX['warmMode'] = 'seg'; return set(), {n: {0, 1, 2, 3} for n in LS.NAMES}
    return LS.plan(v)
SEQS = {'cows': ['s00'], 'horsejump-high': ['s00', 's04', 's06', 's08', 's10', 's12', 's14'], 'lady-running': ['s00', 's04', 's06', 's08', 's10', 's12', 's14'], 'rhino': ['s00', 's03', 's05', 's07', 's09', 's11', 's13'], 'soccerball': ['s00', 's03', 's05', 's07', 's09', 's11', 's13']}
FACES = [('cows', 's00'), ('rhino', 's00'), ('horsejump-high', 's00'), ('soccerball', 's00'), ('lady-running', 's00'), ('rhino', 's05'), ('soccerball', 's05'), ('horsejump-high', 's06'), ('lady-running', 's06')]
CASES = FACES + [(seq, sid) for seq, sids in SEQS.items() for sid in sids if (seq, sid) not in FACES]
VARIANTS = ['id', 'Wseg', 'Wall', 'pad64']
def run(model, log):
    for seq, sid in CASES:
        c, s = H.content(seq, 0), H.style(sid); outDir = root / 'out' / 'repair' / f'{seq}_f0_{sid}'; outDir.mkdir(parents=True, exist_ok=True)
        model.set_style(s); H.save(c, outDir / 'input.png')
        for v in VARIANTS:
            if (outDir / (v + '_raw.npy')).exists(): continue
            src = root / 'out' / 'layer' / f'{seq}_f0_{sid}' / (v + '_raw.npy')
            if v in ('id', 'Wall') and src.exists():
                shutil.copy(src, outDir / (v + '_raw.npy')); shutil.copy(src.with_suffix('.png'), outDir / (v + '_raw.png'))
                msg = f"{time.strftime('%H:%M:%S')} {seq} {sid} {v} copied from layer study"; print(msg, file=log, flush=True); print(msg, flush=True); continue
            x = torch.nn.functional.pad(c, (PAD, PAD, PAD, PAD), mode='reflect') if v == 'pad64' else c
            LS.CTX['perm'], LS.CTX['warm'] = plan(v) if v != 'pad64' else (set(), {}); t1 = time.perf_counter()
            with torch.no_grad(): y = model.stylize(x)
            sec = round(time.perf_counter() - t1, 1); LS.CTX['perm'], LS.CTX['warm'], LS.CTX['warmMode'] = set(), {}, 'mirror'; assert torch.isfinite(y).all()
            if v == 'pad64': Hc, Wc = c.shape[-2:]; y = y[..., PAD:PAD + Hc, PAD:PAD + Wc]
            H.save(y, outDir / (v + '_raw.png')); np.save(outDir / (v + '_raw.npy'), y[0].numpy(), allow_pickle=False)
            msg = f"{time.strftime('%H:%M:%S')} {seq} {sid} {v} {sec} s {tuple(x.shape[-2:])}"; print(msg, file=log, flush=True); print(msg, flush=True)
if __name__ == '__main__':
    (root / 'logs').mkdir(exist_ok=True); log = open(root / 'logs' / 'repair.log', 'a'); print(time.strftime('%H:%M:%S'), 'start', torch.__version__, file=log, flush=True)
    model = H.loadSamam(); install(model); run(model, log); print(time.strftime('%H:%M:%S'), 'done', file=log, flush=True)
