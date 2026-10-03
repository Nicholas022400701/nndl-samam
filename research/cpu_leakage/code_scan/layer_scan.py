"""Pre-registered follow-up (PROTOCOL_scan_layer.md @6d696de): which SSM module makes the static face (Q1: rev4 per scope / per
module), is the empty start state the cause (Q2: warm start of chosen branches with the branch's own reversed sequence), and why
branch 4 (Q3: per-module, per-branch start-transient ratio, decay, share, recorded on the unmodified forward). Six SSM modules:
E1, E2 (content encoder, SS2D_encoder) and G1M1, G1M2, G2M1, G2M2 (SAVSSM SS2D, style-generated A / D). Branch indices 0-3 = o1-o4.
Outputs under out/layer/<seq>_f<frame>_<style>/: <variant>_raw.png/.npy, stats_id.json (Q3), timing.log."""
import sys, json, time, pathlib
sys.path.insert(0, '/data/cpu2/code')
import torch, numpy as np
import harness as H
import ARCHI.archi_utils as AU, ARCHI.SAVSSM.SS2D_Decoder as DEC, ARCHI.SS2D_Encoder as ENC
root = pathlib.Path('/data/cpu2'); orig = AU.get_permute_order
CTX = {'cur': None, 'hw': None, 'perm': set(), 'permKind': 'rev4', 'warm': {}, 'warmMode': 'mirror', 'stats': None}
def inv(o):
    r = [-1] * len(o)
    for p, idx in enumerate(o): r[idx] = p
    return r
def rev4Orders(h, w):
    (o1, o2, o3, o4), (i1, i2, i3, i4), ds = orig(h, w); o4 = o4[::-1]; return (o1, o2, o3, o4), (i1, i2, i3, inv(o4)), ds
def roll4Orders(h, w):
    (o1, o2, o3, o4), (i1, i2, i3, i4), ds = orig(h, w); sft = h * (w // 2); o4 = o4[sft:] + o4[:sft]; return (o1, o2, o3, o4), (i1, i2, i3, inv(o4)), ds  # branch 4 starts at column W//2, wraps round; the left column is mid-sequence
def permute(h, w):
    if CTX['cur'] not in CTX['perm']: return orig(h, w)
    return roll4Orders(h, w) if CTX['permKind'] == 'roll4' else rev4Orders(h, w)
DEC.get_permute_order = permute; ENC.get_permute_order = permute
def modules(model):
    net = model.network; mods = {}
    for i, m in enumerate([m for m in net.content_encoder if hasattr(m, 'SSM')]): mods[f'E{i + 1}'] = (m.SSM, 'enc')
    for g, G in enumerate(net.SAVSSGs):
        for j, M in enumerate(G.SAVSSMs): mods[f'G{g + 1}M{j + 1}'] = (M.SSM, 'dec')
    return mods
def record(name, xs, dts, As, Bs, Cs, Ds, db, y, K, d, L):
    Hh, Ww = CTX['hw']; y4 = y.view(-1, K, d, L); absY = y4.abs(); mag = absY.mean(dim=(0, 2))  # (K, L) mean over batch, channels
    delta = torch.nn.functional.softplus(dts.view(-1, K, d, L) + db.view(K, d)[None, :, :, None]); A4 = As.view(K, d, -1)
    rows = []
    for k in range(K):
        seg = Ww if k < 2 else Hh
        first = float(mag[k, :seg].mean()); rest = float(mag[k, seg:].mean())
        tot = 0.0; cnt = 0
        for a in range(0, L, 1024):
            e = torch.exp(delta[:, k, :, a:a + 1024, None] * A4[k][None, :, None, :]); tot += float(e.sum()); cnt += e.numel()
        decay = tot / cnt
        rows.append({'branch': k + 1, 'segment': seg, 'first': first, 'rest': rest, 'ratio': first / rest, 'decay': decay, 'memory': 1 / max(1e-9, 1 - decay),
                     'meanAbs': float(absY[:, k].mean()), 'meanDelta': float(delta[:, k].mean()), 'profile': [round(v, 5) for v in mag[k, :3 * seg].tolist()]})
    CTX['stats'][name] = {'H': Hh, 'W': Ww, 'L': L, 'd': d, 'sumMeanAbs': float(y4.sum(1).abs().mean()), 'branches': rows}
def scanWrapper(name):
    def fn(xs, dts, As, Bs, Cs, Ds, z=None, delta_bias=None, delta_softplus=True, return_last_state=False, **kw):
        B, K, N, L = Bs.shape; d = xs.shape[1] // K; warm = CTX['warm'].get(name, set())
        if not warm:
            y = H.cpuScan(xs, dts, As, Bs, Cs, Ds, delta_bias=delta_bias, delta_softplus=delta_softplus)
        else:
            xs4, dts4, As4, Ds4, db4 = xs.view(B, K, d, L), dts.view(B, K, d, L), As.view(K, d, N), Ds.view(K, d), delta_bias.view(K, d)
            out = torch.empty(B, K, d, L, dtype=torch.float32); cold = [k for k in range(K) if k not in warm]; hot = sorted(warm)
            if cold:
                i = torch.tensor(cold)
                out[:, i] = H.cpuScan(xs4[:, i].reshape(B, -1, L), dts4[:, i].reshape(B, -1, L), As4[i].reshape(-1, N), Bs[:, i], Cs[:, i], Ds4[i].reshape(-1), delta_bias=db4[i].reshape(-1), delta_softplus=delta_softplus).view(B, len(cold), d, L)
            i = torch.tensor(hot); cat = (lambda t: torch.cat([t, t], dim=-1)) if CTX['warmMode'] == 'cyc' else (lambda t: torch.cat([t.flip(-1), t], dim=-1))  # cyc: periodic prefix (state arrives from the far end); mirror: reversed prefix
            out[:, i] = H.cpuScan(cat(xs4[:, i]).reshape(B, -1, 2 * L), cat(dts4[:, i]).reshape(B, -1, 2 * L), As4[i].reshape(-1, N), cat(Bs[:, i]), cat(Cs[:, i]), Ds4[i].reshape(-1), delta_bias=db4[i].reshape(-1), delta_softplus=delta_softplus).view(B, len(hot), d, 2 * L)[..., L:]
            y = out.view(B, K * d, L)
        if CTX['stats'] is not None: record(name, xs, dts, As, Bs, Cs, Ds, delta_bias, y, K, d, L)
        return y
    return fn
def install(mods):
    for name, (ssm, kind) in mods.items():
        coreName = 'forward_core_S6' if kind == 'enc' else 'forward_core_S7'; core = getattr(ssm, coreName)
        def wrapped(x, *a, _core=core, _name=name, **k):
            CTX['cur'] = _name; CTX['hw'] = tuple(x.shape[-2:])
            try: return _core(x, *a, **k)
            finally: CTX['cur'] = None
        setattr(ssm, coreName, wrapped); ssm.selective_scan = scanWrapper(name)
NAMES = ['E1', 'E2', 'G1M1', 'G1M2', 'G2M1', 'G2M2']
def plan(name):
    CTX['permKind'] = 'roll4' if name == 'roll4' else 'rev4'; CTX['warmMode'] = 'cyc' if name == 'W4cyc' else 'mirror'
    if name == 'id': return set(), {}
    if name == 'roll4': return set(NAMES), {}
    if name == 'W4cyc': return set(), {n: {3} for n in NAMES}
    if name in ('W1', 'W2', 'W3'): return set(), {n: {int(name[1]) - 1} for n in NAMES}  # added after the main batch: one branch warmed at a time (sensitivity of each start)
    if name == 'E': return {'E1', 'E2'}, {}
    if name == 'G': return set(NAMES[2:]), {}
    if name in NAMES: return {name}, {}
    if name == 'W4': return set(), {n: {3} for n in NAMES}
    if name == 'W123': return set(), {n: {0, 1, 2} for n in NAMES}
    if name == 'Wall': return set(), {n: {0, 1, 2, 3} for n in NAMES}
    raise ValueError(name)
def run(model, cases, variants, log):
    for seq, frame, sid in cases:
        c, s = H.content(seq, frame), H.style(sid); outDir = root / 'out' / 'layer' / f'{seq}_f{frame}_{sid}'; outDir.mkdir(parents=True, exist_ok=True)
        model.set_style(s); H.save(c, outDir / 'input.png')
        for v in variants:
            if (outDir / (v + '_raw.npy')).exists(): continue
            CTX['perm'], CTX['warm'] = plan(v); CTX['stats'] = {} if v == 'id' else None; t1 = time.perf_counter()
            with torch.no_grad(): y = model.stylize(c)
            assert torch.isfinite(y).all(); sec = round(time.perf_counter() - t1, 1)
            if v == 'id': (outDir / 'stats_id.json').write_text(json.dumps(CTX['stats'], indent=1))
            CTX['perm'], CTX['warm'], CTX['stats'] = set(), {}, None
            H.save(y, outDir / (v + '_raw.png')); np.save(outDir / (v + '_raw.npy'), y[0].numpy(), allow_pickle=False)
            msg = f"{time.strftime('%H:%M:%S')} {seq} {sid} {v} {sec} s"; print(msg, file=log, flush=True); print(msg, flush=True)
FOLLOW = [('cows', 0, 's00'), ('rhino', 0, 's00'), ('horsejump-high', 0, 's00'), ('soccerball', 0, 's00'), ('lady-running', 0, 's00'), ('rhino', 0, 's05')]
OTHER = [('soccerball', 0, 's05'), ('horsejump-high', 0, 's06'), ('lady-running', 0, 's06')]
CONTROL = [(seq, 0, 's01') for seq in ['cows', 'rhino', 'horsejump-high', 'soccerball', 'lady-running']]
ALL = ['id', 'roll4', 'W4', 'W4cyc', 'E', 'G'] + NAMES + ['W123', 'Wall']  # roll4 and W4cyc added after the cows smoke test (id / G2M2 / W4), see RESULTS
if __name__ == '__main__':
    which = sys.argv[1]; (root / 'logs').mkdir(exist_ok=True); log = open(root / 'logs' / 'layer.log', 'a'); print(time.strftime('%H:%M:%S'), 'start', which, file=log, flush=True)
    model = H.loadSamam(); install(modules(model))
    if which == 'smoke': run(model, FOLLOW[:1], ['id', 'G2M2', 'W4'], log)
    elif which == 'batch': run(model, FOLLOW + OTHER, ALL, log); run(model, CONTROL, ['id'], log)
    elif which == 'batch2': run(model, FOLLOW + OTHER, ['W1', 'W2', 'W3'], log)
    print(time.strftime('%H:%M:%S'), 'done', which, file=log, flush=True)
