"""(d) patch 4 消融驱动（agent B）。同一 kernel 内：① 探针——按 --batches 顺序（8→4→2）各跑 --probe-steps 步，读 run.json 的 s/step 与峰值显存；
OOM（进程崩、日志含 out of memory 等）或峰值 > --risk-gb 就降一档 batch（样本数守恒：iterations = target-samples / batch）；
② 正式训练——--iterations = target-samples/batch，--max-seconds = 时间盒剩余（哪个先到哪个停，步数不齐时由 run.json/决策文件如实记录）；
正式训练 OOM 崩掉且剩余 ≥ --min-main-sec 再降一档从头跑；③ 若最终没有 model_only.pt 但有 ckpt/last.ckpt 就剥掉优化器另存（salvage）。
决策与实测写 <out>/results/abl_d_decision.json；只有连 last.ckpt 都没有时才以非 0 退出。
用法: python abl_d_driver.py --budget-sec 9000 --target-samples 16000 --batches 8,4,2 --train-args "python ext/train_short.py --upstream ... --patch-size 4" """
import argparse, json, os, shlex, shutil, subprocess, sys, time
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument('--budget-sec', type=float, default=9000, help='驱动自身起算的总时间盒（不含 kernel clone/pip）')
ap.add_argument('--target-samples', type=int, default=16000, help='与基线 step_002000 对齐：2000 步 × batch 8')
ap.add_argument('--batches', default='8,4,2')
ap.add_argument('--probe-steps', type=int, default=20)
ap.add_argument('--probe-max-sec', type=float, default=900)
ap.add_argument('--risk-gb', type=float, default=14.9, help='探针峰值 max_memory_allocated 超过它视为 OOM 风险（基线 batch 8 patch 8 实测 14.62 GB 能跑完）')
ap.add_argument('--finalize-sec', type=float, default=150, help='为收尾（存 ckpt/样例/model_only.pt）预留')
ap.add_argument('--min-main-sec', type=float, default=1200)
ap.add_argument('--out', default='/kaggle/working')
ap.add_argument('--probe-out', default='/kaggle/tmp/probe')
ap.add_argument('--train-args', required=True, help='train_short.py 公共命令（不含 --out/--batch-size/--iterations/--max-seconds）')
a = ap.parse_args()
base = shlex.split(a.train_args)
resDir = os.path.join(a.out, 'results')
os.makedirs(resDir, exist_ok=True)
D = {'budgetSec': a.budget_sec, 'targetSamples': a.target_samples, 'batches': a.batches, 'probeSteps': a.probe_steps, 'riskGB': a.risk_gb, 'probes': [], 'main': [], 'env': {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}}
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
OOM_MARKS = ('out of memory', 'cublas_status_alloc_failed', 'cudnn_status_alloc_failed', 'cudnn_status_not_initialized', 'cuda error', 'cudaerrormemoryallocation')
def save():
    D['elapsedSec'] = round(time.time() - T0, 1)
    with open(os.path.join(resDir, 'abl_d_decision.json'), 'w') as f:
        json.dump(D, f, indent=1)
def run(cmd, logPath):
    print('$', ' '.join(shlex.quote(c) for c in cmd), flush=True)
    oom = False
    with open(logPath, 'w') as lf, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env) as p:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            low = line.lower()
            if any(m in low for m in OOM_MARKS):
                oom = True
        rc = p.wait()
    print(f'rc={rc} oom={oom}', flush=True)
    return rc, oom
def remaining():
    return a.budget_sec - (time.time() - T0)
def readRun(out):
    p = os.path.join(out, 'results', 'run.json')
    return json.load(open(p)) if os.path.isfile(p) else None
def probe(b):
    out = f'{a.probe_out}_b{b}'
    shutil.rmtree(out, ignore_errors=True)
    box = min(a.probe_max_sec, remaining() - a.finalize_sec)
    cmd = base + ['--out', out, '--batch-size', str(b), '--iterations', str(a.probe_steps), '--max-seconds', str(int(box)), '--ckpt-every', '1000000', '--milestone-every', '1000000', '--sample-every', '1000000']
    t = time.time()
    rc, oom = run(cmd, os.path.join(resDir, f'probe_b{b}.log'))
    r = readRun(out)
    rec = {'batch': b, 'rc': rc, 'oomInLog': oom, 'wallSec': round(time.time() - t, 1), 'stepsDone': r and r.get('stepsDone'), 'secPerStep': r and r.get('secPerStep'), 'peakMemGB': r and r.get('peakMemGB'), 'trainSec': r and r.get('trainSec')}
    ok = rc == 0 and not oom and r is not None and (r.get('stepsDone') or 0) >= a.probe_steps and (r.get('peakMemGB') or 0) <= a.risk_gb
    rec['ok'] = ok
    if not ok:
        rec['why'] = 'crash/oom' if (rc != 0 or oom or r is None) else ('too few steps' if (r.get('stepsDone') or 0) < a.probe_steps else f'peak {r.get("peakMemGB")} GB > risk {a.risk_gb}')
    D['probes'].append(rec)
    save()
    shutil.rmtree(out, ignore_errors=True)
    return ok, rec
def clearOut():
    for d in ('ckpt', 'samples'):
        shutil.rmtree(os.path.join(a.out, d), ignore_errors=True)
    for f in ('losses.json', 'run.json'):
        p = os.path.join(resDir, f)
        if os.path.exists(p):
            os.remove(p)
def salvage():
    mo = os.path.join(a.out, 'ckpt', 'model_only.pt')
    last = os.path.join(a.out, 'ckpt', 'last.ckpt')
    if os.path.isfile(mo):
        return 'model_only.pt present'
    if not os.path.isfile(last):
        return 'nothing to salvage'
    import torch
    ck = torch.load(last, map_location='cpu', weights_only=False)
    sd = {k: v for k, v in ck['state_dict'].items() if not k.startswith('loss_func.')}
    torch.save({'state_dict': sd, 'hyper_parameters': dict(ck.get('hyper_parameters', {})), 'global_step': ck.get('global_step', -1), 'salvagedFrom': 'last.ckpt'}, mo)
    return f'model_only.pt salvaged from last.ckpt step {ck.get("global_step")}'
batches = [int(x) for x in a.batches.split(',')]
chosen = None
for i, b in enumerate(batches):
    if remaining() < a.min_main_sec + a.finalize_sec + 300:
        D['abort'] = f'no time left for probe b{b}'
        break
    ok, rec = probe(b)
    if ok:
        chosen = (i, b, rec)
        break
if chosen is None:
    D['result'] = 'no batch size passed the probe'
    save()
    print(json.dumps(D, indent=1), flush=True)
    sys.exit(1)
i, b, rec = chosen
while True:
    box = remaining() - a.finalize_sec
    steps = a.target_samples // b
    pred = min(steps, int(box / max(rec['secPerStep'] or 1e-9, 1e-9)))
    m = {'batch': b, 'iterations': steps, 'maxSeconds': int(box), 'probeSecPerStep': rec['secPerStep'], 'probePeakGB': rec['peakMemGB'], 'predictedSteps': pred, 'alignedWithBaselineStep2000': pred >= steps}
    D['main'].append(m)
    save()
    print('MAIN DECISION', json.dumps(m), flush=True)
    clearOut()
    cmd = base + ['--out', a.out, '--batch-size', str(b), '--iterations', str(steps), '--max-seconds', str(int(box)), '--auto-resume', '1']
    t = time.time()
    rc, oom = run(cmd, os.path.join(resDir, f'main_b{b}.log'))
    r = readRun(a.out)
    m.update({'rc': rc, 'oomInLog': oom, 'wallSec': round(time.time() - t, 1), 'stepsDone': r and r.get('stepsDone'), 'secPerStep': r and r.get('secPerStep'), 'peakMemGB': r and r.get('peakMemGB'), 'stopReason': r and r.get('stopReason')})
    save()
    if rc == 0 and r is not None:
        break
    hasLast = os.path.isfile(os.path.join(a.out, 'ckpt', 'last.ckpt'))
    i += 1
    if i < len(batches) and remaining() >= a.min_main_sec + a.finalize_sec and not hasLast:
        b = batches[i]
        ok, rec = probe(b)
        if not ok:
            D['result'] = f'main b{batches[i-1]} failed; probe b{b} failed too'
            break
        continue
    m['note'] = 'main failed; keeping salvageable ckpt' if hasLast else 'main failed; no time/batch left'
    break
D['salvage'] = salvage()
D['result'] = D.get('result') or ('ok' if D['main'] and D['main'][-1].get('rc') == 0 else 'main failed')
save()
print('DRIVER DONE', json.dumps(D, indent=1), flush=True)
sys.exit(0 if os.path.isfile(os.path.join(a.out, 'ckpt', 'model_only.pt')) else 1)
