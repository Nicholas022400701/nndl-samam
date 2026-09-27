"""Scheduler self-test: CPU only, about one minute. Writes small outputs of each kind the scheduler is allowed to fetch plus one it must skip."""
import json
import os
import platform
import time
t0 = time.time()
out = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'
gpu = os.path.isdir('/proc/driver/nvidia')
for i in range(6):
    print(f'heartbeat {i} t={time.time() - t0:.1f}s', flush=True)
    time.sleep(10)
with open(os.path.join(out, 'note.md'), 'w') as f:
    f.write('# self test\n\nscheduler round-trip check, no model, no data.\n')
with open(os.path.join(out, 'skip.bin'), 'wb') as f:
    f.write(os.urandom(1 << 20))
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2, 2), dpi=50)
    ax.plot([0, 1, 2], [0, 1, 0])
    fig.savefig(os.path.join(out, 'tiny.png'))
    img = True
except Exception as e:
    img = str(e)[:80]
res = {'ok': True, 'elapsedSec': round(time.time() - t0, 1), 'python': platform.python_version(), 'gpuDevice': gpu, 'image': img, 'files': sorted(os.listdir(out))}
with open(os.path.join(out, 'orch_test.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res))
