import json, sys, time, pathlib
sys.path.insert(0, '/data/cpu2/code')
import harness as H
root = pathlib.Path('/data/cpu2'); outRoot = root / 'out'
held = [tuple(x) for x in json.load(open(root / 'common' / 'heldout-assignment.json'))]
face = [('cows', 0, 's00'), ('rhino', 0, 's00'), ('horsejump-high', 0, 's00'), ('soccerball', 0, 's00'), ('lady-running', 0, 's00'),
        ('rhino', 0, 's05'), ('soccerball', 0, 's05'), ('horsejump-high', 0, 's06'), ('lady-running', 0, 's06')]
light = [c for c in held if c not in face]
assert len(light) == 20 and all(c in held for c in face[1:])
FULL = ['id', 'ch', 'cv', 'sh', 'sv', 'padL', 'padR', 'padT', 'padB']; LIGHT = ['id', 'ch', 'sh']; ADAIN = ['id', 'ch', 'cv', 'sh', 'padL', 'padR']
which = sys.argv[1] if len(sys.argv) > 1 else 'samam'
log = open(root / 'logs' / f'batch_{which}.log', 'a')
def say(*a):
    print(time.strftime('%H:%M:%S'), *a, file=log, flush=True)
say('parity', json.dumps(H.checkScan()), 'prereg 7fb77bbe2878ae9dc8db42c4a3c3568c4dba09d0')
model = H.loadSamam() if which == 'samam' else H.loadAdain()
say('loaded', which)
plan = [(c, FULL if which == 'samam' else ADAIN) for c in face] + [(c, LIGHT if which == 'samam' else ['id', 'ch', 'sh']) for c in light]
for (seq, frame, sid), keys in plan:
    t0 = time.perf_counter()
    H.runCase(model, seq, frame, sid, keys, outRoot / which / f'{seq}_f{frame}_{sid}', which)
    say('done', which, seq, frame, sid, len(keys), 'keys', round(time.perf_counter() - t0, 1), 's')
say('ALL DONE', which)
