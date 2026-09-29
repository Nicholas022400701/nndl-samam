#!/usr/bin/env python3
"""Sum the wall-clock hours of the scheduler's jobs (orch/state.json).
Usage: python3 tools/gpu_hours.py <path-to-state.json>
Prints (i) GPU jobs with status COMPLETE (the figure quoted in the reports), (ii) all COMPLETE jobs incl. CPU,
(iii) all GPU jobs of any status (incl. the time-boxed / failed runs), so the three readings can be told apart."""
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
jobs = d['jobs']
def tot(pred):
    sel = [(k, v) for k, v in jobs.items() if pred(v) and isinstance(v.get('wallH'), (int, float))]
    return len(sel), round(sum(v['wallH'] for _, v in sel), 3), sorted(k for k, _ in sel)
for name, pred in [('GPU & COMPLETE', lambda v: v.get('gpu') is True and v.get('status') == 'COMPLETE'),
                   ('all COMPLETE (incl. CPU)', lambda v: v.get('status') == 'COMPLETE'),
                   ('all GPU, any status', lambda v: v.get('gpu') is True)]:
    n, h, keys = tot(pred)
    print(f'{name:28s} n={n:3d}  wallH sum={h:8.3f}')
    if name.startswith('all GPU'):
        print('   non-COMPLETE GPU jobs:', {k: (jobs[k]['status'], jobs[k].get('wallH')) for k in keys if jobs[k]['status'] != 'COMPLETE'})
print('updatedAt', d.get('updatedAt'))
