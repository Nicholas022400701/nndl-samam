"""Scan-start swap (not pre-registered; follows RESULTS_scan_boundary.md). Upstream get_permute_order(h, w) returns four snake
orders: o1 starts top-left (row snake), o2 bottom-right (row snake), o3 top-right (column snake, down first), o4 bottom-left
(column snake, UP first: its first H tokens are the whole left column with an empty state). Variants exchange the orders fed
to the learned branches: swap34 = branch 3 gets o4 and branch 4 gets o3 (left column is no longer any branch's start; the
right column becomes branch 4's start); swap12 likewise for the row snakes; swapAll both. Scope: decoder SSM modules, encoder,
or both. Everything else (weights, inputs, preprocessing) is identical to the main batch. Output raw PNG/NPY per variant."""
import sys, json, time, pathlib
sys.path.insert(0, '/data/cpu2/code')
import torch, numpy as np
import harness as H
import ARCHI.archi_utils as AU, ARCHI.SAVSSM.SS2D_Decoder as DEC, ARCHI.SS2D_Encoder as ENC
root = pathlib.Path('/data/cpu2'); orig = AU.get_permute_order
def inv(o):
    r = [-1] * len(o)
    for p, idx in enumerate(o): r[idx] = p
    return r
def maker(variant):
    def fn(h, w):
        (o1, o2, o3, o4), (i1, i2, i3, i4), (d1, d2, d3, d4) = orig(h, w)
        if variant in ('swap34', 'swapAll'): o3, o4, i3, i4, d3, d4 = o4, o3, i4, i3, d4, d3
        if variant in ('swap12', 'swapAll'): o1, o2, i1, i2, d1, d2 = o2, o1, i2, i1, d2, d1
        if variant == 'rev4': o4 = o4[::-1]; i4 = inv(o4)  # branch 4 keeps its weights, traverses its snake backwards: left column becomes its END
        if variant == 'rev3': o3 = o3[::-1]; i3 = inv(o3)  # branch 3 backwards: left column becomes its START
        return (o1, o2, o3, o4), (i1, i2, i3, i4), (d1, d2, d3, d4)
    return fn
def apply(variant, scope):
    fn = orig if variant == 'id' else maker(variant)
    DEC.get_permute_order = fn if scope in ('dec', 'both') else orig
    ENC.get_permute_order = fn if scope in ('enc', 'both') else orig
def run(model, cases, plan, log):
    for seq, frame, sid in cases:
        c, s = H.content(seq, frame), H.style(sid); outDir = root / 'out' / 'swap' / f'{seq}_f{frame}_{sid}'; outDir.mkdir(parents=True, exist_ok=True)
        model.set_style(s)
        for variant, scope in plan:
            key = f'{variant}_{scope}'
            if (outDir / (key + '_raw.png')).exists(): continue
            apply(variant, scope); t1 = time.perf_counter()
            with torch.no_grad(): y = model.stylize(c)
            apply('id', 'both'); assert torch.isfinite(y).all()
            H.save(y, outDir / (key + '_raw.png')); np.save(outDir / (key + '_raw.npy'), y[0].numpy(), allow_pickle=False)
            print(time.strftime('%H:%M:%S'), seq, sid, key, round(time.perf_counter() - t1, 1), 's', file=log, flush=True)
if __name__ == '__main__':
    which = sys.argv[1]
    log = open(root / 'logs' / 'swap.log', 'a'); print(time.strftime('%H:%M:%S'), 'start', which, file=log, flush=True)
    model = H.loadSamam()
    if which == 'pilot':
        run(model, [('cows', 0, 's00')], [('swap34', 'dec'), ('swap34', 'enc'), ('swap34', 'both'), ('swap12', 'both'), ('swapAll', 'both')], log)
    else:
        faces = [('cows', 0, 's00'), ('rhino', 0, 's00'), ('horsejump-high', 0, 's00'), ('soccerball', 0, 's00'), ('lady-running', 0, 's00'), ('rhino', 0, 's05'), ('soccerball', 0, 's05'), ('horsejump-high', 0, 's06'), ('lady-running', 0, 's06')]
        run(model, faces, [(v, 'both') for v in which.split(',')], log)
    print(time.strftime('%H:%M:%S'), 'done', which, file=log, flush=True)
