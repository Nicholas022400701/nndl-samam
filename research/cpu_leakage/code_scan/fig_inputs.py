"""Regenerates the three cows×s00 outputs used by the slide-21 figure (id, padL via harness.runCase; rev4 both via swap_scan)."""
import sys, time, pathlib
sys.path.insert(0, '/data/cpu2/code')
import torch, harness as H, swap_scan as SW
root = pathlib.Path('/data/cpu2'); m = H.loadSamam()
with torch.no_grad():
    print(H.runCase(m, 'cows', 0, 's00', ['id', 'padL'], root / 'out' / 'samam' / 'cows_f0_s00', 'samam'))
    SW.run(m, [('cows', 0, 's00')], [('rev4', 'both')], open(root / 'logs' / 'swap.log', 'a'))
print('ok')
