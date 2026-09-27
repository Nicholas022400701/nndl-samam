"""st-r1-conc-01: 1-minute GPU probe used to test whether two GPU kernels of one account run concurrently."""
import json
import os
import time
import torch
t0 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
info = {'startedAt': t0, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'nGpu': torch.cuda.device_count(), 'torch': torch.__version__}
print(info, flush=True)
x = torch.randn(4096, 4096, device='cuda')
for _ in range(20):
    x = (x @ x).tanh()
torch.cuda.synchronize()
time.sleep(60)
info['finishedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
os.makedirs('/kaggle/working/results', exist_ok=True)
with open('/kaggle/working/results/conc.json', 'w') as f:
    json.dump(info, f, indent=1)
print('DONE', info, flush=True)
