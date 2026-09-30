from pathlib import Path
import hashlib
import json
import math
import statistics
import sys
import numpy as np
import pandas as pd
raw=Path('/data/raw')
out=Path('/data/analysis/cpu-study')
out.mkdir(exist_ok=True)
run=raw/'evaluation-36719530489'
cols=['contentVgg','styleVgg','ssimToContent','maeToOriginal']
methods=['id','mean4','median4','reflect64','local64']
rows=[];checks=[];cases=[];sources=[]
for p in sorted(run.rglob('metrics.json')):
    d=json.loads(p.read_text())
    slot=int(p.parts[-3].split('-')[2])
    group='development' if slot>=200 else 'newContentSameStyle' if d['style']=='s00' else 'newContentNewStyle'
    key={'slot':slot,'subset':group,'sequence':d['sequence'],'frame':d['frame'],'style':d['style']}
    assert d['checks']=={'selfContent':0.,'selfStyle':0.,'selfSsim':1.}
    assert d['inputManifestSha256']=='f6e551850ed3b3f9012660e05733cfbd4586e14df8114780dd86be61573c285e'
    env=json.loads((p.parent/'environment.json').read_text())
    assert env['torchCuda'] is None and env['device']=='cpu'
    byMethod={r['method']:r for r in d['rows']}
    base=byMethod['id']
    for r in d['rows']:
        a={**key,**{k:r[k] for k in ['method']+cols}}
        a.update({f'styleLayer{i+1}':x for i,x in enumerate(r['styleLayers'])})
        a['styleDeltaPct']=100*(r['styleVgg']/base['styleVgg']-1)
        a['contentDeltaPct']=100*(r['contentVgg']/base['contentVgg']-1)
        a['ssimDelta']=r['ssimToContent']-base['ssimToContent']
        rows.append(a)
    if 'local64' in byMethod:
        scope=json.loads((p.parent/'local64-scope.json').read_text())
        checks.append({**key,**scope})
    if slot<200:
        gen=raw/'heldout-36718456914'/f'sealed-part-{slot-150+14}-1/out'
        orig=np.load(gen/'id_aligned.npy',allow_pickle=False)
        local=np.load(p.parent/'local64.npy',allow_pickle=False)
        innerDiff=float(np.max(np.abs(orig[:,64:-64,64:-64]-local[:,64:-64,64:-64])))
        assert innerDiff==0
        independentMae=float(np.mean(np.abs(local.astype('float64')-orig.astype('float64'))))
        assert math.isclose(independentMae,byMethod['local64']['maeToOriginal'],rel_tol=1e-6,abs_tol=1e-8)
        genData=json.loads((gen/'result.json').read_text())
        assert genData['sequence']==d['sequence'] and genData['style']==d['style']
        tm={r['transform']:r['seconds'] for r in genData['rows']}
        assert set(tm)=={'id','h','v','hv','reflect64'}
        cases.append({**key,'changedAreaPct':scope['changedAreaPct'],'interiorMaxAbsChange':innerDiff,
                      'independentMae':independentMae,'originalSeconds':tm['id'],'fivePassSeconds':sum(tm.values()),
                      'fivePassOverOriginal':sum(tm.values())/tm['id'],'reflectOverOriginal':tm['reflect64']/tm['id'],
                      'styleEmbeddingSeconds':genData['styleSeconds'],'sourceFolder':str(gen),'evalFolder':str(p.parent)})
    sources.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
df=pd.DataFrame(rows)
assert len(df)==308 and not df.duplicated(['subset','sequence','frame','style','method']).any()
assert len(cases)==28 and len(checks)==34
df.to_csv(out/'metrics.csv',index=False)
caseDf=pd.DataFrame(cases)
caseDf.to_csv(out/'case-costs.csv',index=False)
checkDf=pd.DataFrame(checks)
checkDf.to_csv(out/'repair-scope.csv',index=False)
summaries=[]
for (group,method),g in df[df.method.isin(methods)].groupby(['subset','method']):
    a={'subset':group,'method':method,'cases':len(g),'styles':g['style'].nunique(),'sequences':g['sequence'].nunique()}
    for col in cols+['styleDeltaPct','contentDeltaPct','ssimDelta']:
        a[col+'Mean']=float(g[col].mean())
        a[col+'Median']=float(g[col].median())
        a[col+'Min']=float(g[col].min())
        a[col+'Max']=float(g[col].max())
    a['styleDistanceHigherCases']=int((g.styleDeltaPct>1e-6).sum())
    a['contentDistanceLowerCases']=int((g.contentDeltaPct < -1e-6).sum())
    a['ssimHigherCases']=int((g.ssimDelta>1e-8).sum())
    a['unchangedCases']=int((g.maeToOriginal==0).sum())
    summaries.append(a)
summary=pd.DataFrame(summaries)
summary.to_csv(out/'group-summary.csv',index=False)
new=df[(df.subset=='newContentNewStyle')&df.method.isin(methods)]
styleMeans=new.groupby(['style','method'])[cols+['styleDeltaPct','contentDeltaPct','ssimDelta']].mean().reset_index()
styleMeans.to_csv(out/'new-style-means.csv',index=False)
costSummary=[]
for group,g in caseDf.groupby('subset'):
    a={'subset':group,'cases':len(g)}
    for col in ['changedAreaPct','originalSeconds','fivePassSeconds','fivePassOverOriginal','reflectOverOriginal']:
        a[col+'Median']=float(g[col].median());a[col+'Min']=float(g[col].min());a[col+'Max']=float(g[col].max())
    costSummary.append(a)
independent=[]
for group in ['newContentSameStyle','newContentNewStyle']:
    vals=[]
    for p in run.rglob('metrics.json'):
        d=json.loads(p.read_text());slot=int(p.parts[-3].split('-')[2])
        if slot>=200 or (d['style']=='s00')!=(group=='newContentSameStyle'):continue
        r={x['method']:x for x in d['rows']}
        vals.append(100*(r['local64']['styleVgg']/r['id']['styleVgg']-1))
    expected=next(x for x in summaries if x['subset']==group and x['method']=='local64')
    assert math.isclose(statistics.mean(vals),expected['styleDeltaPctMean'],abs_tol=1e-10)
    assert math.isclose(statistics.median(vals),expected['styleDeltaPctMedian'],abs_tol=1e-10)
    independent.append({'subset':group,'n':len(vals),'localStyleDeltaPctMean':statistics.mean(vals),'localStyleDeltaPctMedian':statistics.median(vals),'passed':True})
changes=df[(df.subset!='development')&(df.method=='local64')][['subset','sequence','style','styleDeltaPct','contentDeltaPct','ssimDelta','maeToOriginal']]
changes=changes.merge(caseDf[['sequence','style','changedAreaPct']],on=['sequence','style'],validate='one_to_one')
changes.to_csv(out/'local-paired-changes.csv',index=False)
evidence={'schemaVersion':1,'question':'Does a fixed local boundary repair transfer to unseen content/styles without unreported quality or temporal costs?',
          'measurementContract':{'metricGrain':'one method on one sequence/frame/style case','heldoutSameStyleCases':4,
             'heldoutNewStyleCases':24,'heldoutNewStyles':12,'newSequences':4,'developmentCases':8,
             'localDevelopmentCases':6,'notes':['New-style cases comprise two contents per style; not 24 independent styles.',
             'VGG distances and SSIM are proxies, not a leakage detector or human quality score.',
             'Style deltas are paired relative changes, not percentage-point changes.',
             'No semantic labels, p-values, population prevalence or SOTA claims.',
             'All 28 heldout interiors at least 64 pixels from the image edge are bitwise unchanged.']},
          'sources':sources,'summary':summaries,'costSummary':costSummary,'independentChecks':independent,
          'localPairedChanges':changes.to_dict('records'),
          'comparisonPlan':[
              {'question':'Does local repair avoid the style-distance cost of whole-image padding and view averaging?',
               'grain':'paired method change within each image/style case, then mean within each disjoint held-out subset',
               'population':'four unseen contents with s00; 24 cases from twelve new styles, two unseen contents each',
               'unit':'relative percent change in VGG style distance versus original output',
               'finding':'Local repair has a smaller mean increase than whole-image padding on new styles, but all four method means remain positive in both subsets.',
               'derivation':'mean(100 * (method.styleVgg / original.styleVgg - 1))',
               'disposition':'chart','reason':'Shows the trade-off and the different result on the development style versus new styles.'},
              {'question':'How much image content changes?',
               'grain':'one local output versus its original counterpart','population':'all 28 heldout cases',
               'unit':'RGB mean absolute difference, edited-area percent, and maximum interior absolute change',
               'finding':'All 28 interiors are exactly unchanged; boundary edits are limited but not semantically validated.',
               'derivation':'direct comparison of saved float arrays; scope masks use alpha > 0.001',
               'disposition':'prose','reason':'The exact-invariance result and compact medians need no additional chart.'},
              {'question':'Does performance reverse on any styles or cases?',
               'grain':'paired case and per-style means','population':'all 24 new-style cases; 12 style means',
               'unit':'relative percent change, VGG distance, RGB SSIM',
               'finding':'Some cases retain visible artifacts and some incur large style-distance increases; averages are not universal improvement.',
               'derivation':'paired change and grouping two cases per style',
               'disposition':'table','reason':'Complete per-case CSV and named counterexamples preserve tails without an overcrowded chart.'},
              {'question':'What is the runtime cost?',
               'grain':'same-run sequential model-forward time ratio per case','population':'all 28 heldout cases',
               'unit':'seconds and ratio to original inference','finding':'The candidate needs five forwards, including a larger padded image.',
               'derivation':'sum(id,h,v,hv,reflect64 seconds) / id seconds',
               'disposition':'prose','reason':'A single cost comparison; postprocessing and style encoding excluded and stated.'}]}
temporalRoots=sorted(raw.glob('temporal-*/sealed-part-*/out/temporal.json'))
if temporalRoots:
    trows=[];qrows=[];tr=[];quality=[];temporalChecks=[]
    for p in temporalRoots:
        d=json.loads(p.read_text());assert d['frames']==8 and d['transitions']==7 and d['style']=='s00'
        assert len(d['inputFloor'])==7 and d['qualityFrames']==[0,3,7]
        env=json.loads((p.parent/'environment.json').read_text())
        assert env['device']=='cpu' and env['torchCuda'] is None
        assert d['load']['missing_keys']==0 and d['load']['unexpected_keys']==0 and d['load']['global_step']==200000
        assert all(x['maxAbs']<=2e-5 for x in d['scanUnitParity'])
        for t in range(8):
            a=np.load(p.parent/f'id-{t:02d}.npy',allow_pickle=False)
            b=np.load(p.parent/f'local64-{t:02d}.npy',allow_pickle=False)
            err=float(np.max(np.abs(a[:,64:-64,64:-64]-b[:,64:-64,64:-64])))
            assert err==0
            temporalChecks.append({'sequence':d['sequence'],'frame':t,'interiorMaxAbsChange':err})
        floor=statistics.mean(d['inputFloor'])
        for m,v in d['warpingError'].items():
            assert len(v)==7 and all(math.isfinite(x) and x>=0 for x in v)
            a={'sequence':d['sequence'],'method':m,'warpMean':statistics.mean(v),'inputFloor':floor}
            a['warpOverInput']=a['warpMean']/floor;tr.append(a)
            for t,x in enumerate(v):trows.append({'sequence':d['sequence'],'method':m,'transition':t+1,'warpingError':x,'inputFloor':d['inputFloor'][t]})
        for m,v in d['quality'].items():
            assert len(v)==3
            for r in v:qrows.append({'sequence':d['sequence'],'method':m,**r})
            quality.append({'sequence':d['sequence'],'method':m,**{c:statistics.mean(r[c] for r in v) for c in ['contentVgg','styleVgg','ssimToContent']}})
    ts=pd.DataFrame(tr);qs=pd.DataFrame(quality)
    assert ts.sequence.nunique()==5 and len(ts)==35 and not ts.duplicated(['sequence','method']).any()
    b=ts[ts.method=='id'][['sequence','warpMean']].rename(columns={'warpMean':'originalWarpMean'})
    ts=ts.merge(b,on='sequence',validate='many_to_one');ts['warpDeltaPct']=100*(ts.warpMean/ts.originalWarpMean-1)
    ts.to_csv(out/'temporal-by-sequence.csv',index=False);pd.DataFrame(trows).to_csv(out/'temporal-transitions.csv',index=False)
    pd.DataFrame(qrows).to_csv(out/'temporal-quality-frames.csv',index=False);qs.to_csv(out/'temporal-quality-sequence.csv',index=False)
    agg=[]
    for m,g in ts.groupby('method'):
        a={'method':m,'sequences':len(g),'warpMean':float(g.warpMean.mean()),'pairedWarpDeltaPctMean':float(g.warpDeltaPct.mean()),'warpOverInputMean':float(g.warpOverInput.mean()),'higherThanOriginalSequences':int((g.warpDeltaPct>1e-6).sum())}
        q=qs[qs.method==m];a.update({c+'Mean':float(q[c].mean()) for c in ['contentVgg','styleVgg','ssimToContent']});agg.append(a)
    evidence['temporal']={'sequenceCount':5,'frames':40,'transitions':35,'qualityFrameCount':15,'summary':agg,'sequenceResults':ts.to_dict('records'),
                         'interiorChecks':temporalChecks,
                         'inputReferenceNote':'The original code names this inputFloor, but the unstylized input error is a reference, not a mathematical lower bound. Smoothing and blending can score below it.',
                         'statisticalUnit':'Five sequence means, not 35 independent transitions; one development style only.'}
    for m in ts.method.unique():
        direct=[statistics.mean(json.loads(p.read_text())['warpingError'][m]) for p in temporalRoots]
        assert math.isclose(statistics.mean(direct),next(x for x in agg if x['method']==m)['warpMean'],abs_tol=1e-12)
    evidence['comparisonPlan'].append({'question':'Does local repair improve temporal consistency?',
        'grain':'mean of seven transitions per sequence, then equal-weight sequence mean','population':'five eight-frame clips with s00',
        'unit':'flow-warping error and paired relative percent change','finding':'The original, local and flow-blended variants are compared without treating transitions as independent trials.',
        'derivation':'same masks and flow for all output streams, sequence-level aggregation','disposition':'table',
        'reason':'Five short clips with one development style cannot support a general video claim; retain every sequence.'})
probe=Path('/data/analysis/cpu-probe/evidence.json')
if probe.exists():evidence['cpuReferenceCheck']=json.loads(probe.read_text())
visual=out/'visual-review.json'
if visual.exists():evidence['qualitativeReview']=json.loads(visual.read_text())
forwardCounts={}
for label,folder in [('probe','probe-36716844207'),('development','development-36717493668'),('heldout','heldout-36718456914')]:
    forwardCounts[label]=sum(len(json.loads(p.read_text())['rows']) for p in (raw/folder).rglob('result.json'))
if temporalRoots:forwardCounts['temporal']=sum(len(t)-1 for p in temporalRoots for t in json.loads(p.read_text())['inferenceSeconds'])
forwardCounts['total']=sum(forwardCounts.values())
evidence['fullImageModelForwardCounts']=forwardCounts
evidence['executionScope']={'gpuUse':0,'trainingRuns':0,'runtime':'torch 2.10.0+cpu','publicWorkflowMaxParallel':12,
                           'unchangedDeliverables':['paper/final','paper/progress','slides','existing scheduling workflow'],
                           'privateExperimentBranch':'research/cpu-leakage-20260930'}
series=[]
for m,label,hue in [('mean4','4视图均值','blue'),('median4','4视图中位数','purple'),('reflect64','整图补边','yellow'),('local64','局部修复','orange')]:
    vals=[next(s for s in summaries if s['subset']==g and s['method']==m)['styleDeltaPctMean'] for g in ['newContentSameStyle','newContentNewStyle']]
    series.append({'label':label,'valueKind':'percent','role':'subject' if m=='local64' else 'base',
                   'color':{'hue':hue,'strength':1},'derived':True,
                   'derivationReason':'Mean across cases of 100 * (method VGG style distance / original VGG style distance - 1)','data':vals})
chart={'version':1,'form':'categorical-bars','title':'局部修复仍有风格指标代价',
       'aside':'相对原输出的 VGG 风格距离增幅，逐样例计算后取均值',
       'derived':True,'derivationReason':'Paired relative changes averaged within each explicitly named held-out subset',
       'mode':'grouped','axis':{'zero':True},'labels':['原问题风格／4个新场景','12种新风格／24组样例'],'series':series}
(out/'style-cost-chart.json').write_text(json.dumps(chart,ensure_ascii=False,indent=2,allow_nan=False))
(out/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False))
print(summary[summary.method.isin(['mean4','median4','reflect64','local64'])][['subset','method','cases','styleDeltaPctMean','styleDeltaPctMedian','contentDeltaPctMean','ssimDeltaMean','maeToOriginalMean','styleDistanceHigherCases']].to_string(index=False))
print('Cost/area:',json.dumps(costSummary,ensure_ascii=False))
print('Independent checks passed:',len(independent),'heldout interiors unchanged:',len(caseDf))
if temporalRoots:print('Temporal:',json.dumps(evidence['temporal']['summary']))
if '--gallery' in sys.argv:
    from PIL import Image,ImageDraw,ImageFont
    import subprocess
    fontPath=subprocess.check_output(['fc-match','-f','%{file}','Arial']).decode()
    font=ImageFont.truetype(fontPath,20);title=ImageFont.truetype(fontPath,28)
    selected=sorted([c for c in cases if c['subset']=='newContentNewStyle'],key=lambda c:(c['style'],c['sequence']))
    for start in range(0,len(selected),4):
        page=Image.new('RGB',(1192,1200),'white');dr=ImageDraw.Draw(page)
        dr.text((20,16),'Held-out styles: complete deterministic sample',font=title,fill='#202020')
        dr.text((20,58),'Style reference                         Original output                                Locked local repair',font=font,fill='#555555')
        for i,c in enumerate(selected[start:start+4]):
            top=96+i*274;gen=Path(c['sourceFolder']);ev=Path(c['evalFolder'])
            dr.text((20,top),f"{c['style']} | {c['sequence']}",font=font,fill='#202020')
            style=Image.open(gen/'style.png').convert('RGB');style.thumbnail((210,230));page.paste(style,(20,top+30))
            for x,p in [(248,gen/'id_aligned.png'),(716,ev/'local64.png')]:
                im=Image.open(p).convert('RGB');im.thumbnail((456,240));page.paste(im,(x,top+30))
        page.save(out/f'heldout-gallery-{start//4+1}.png')
    print('Created six systematic galleries, covering all 24 new-style cases.')
    pair=[next(c for c in cases if c['sequence']=='soccerball' and c['style']==s) for s in ['s00','s05']]
    page=Image.new('RGB',(1192,652),'white');dr=ImageDraw.Draw(page)
    dr.text((20,16),'Same content: a transfer case and a repair failure',font=title,fill='#202020')
    dr.text((20,58),'Style reference                         Original output                                Locked local repair',font=font,fill='#555555')
    for i,c in enumerate(pair):
        top=96+i*274;gen=Path(c['sourceFolder']);ev=Path(c['evalFolder'])
        note='development style, unseen content' if c['style']=='s00' else 'unseen style and content; face remains'
        dr.text((20,top),f"{c['style']} | {note}",font=font,fill='#202020')
        style=Image.open(gen/'style.png').convert('RGB');style.thumbnail((210,230));page.paste(style,(20,top+30))
        for x,p in [(248,gen/'id_aligned.png'),(716,ev/'local64.png')]:
            im=Image.open(p).convert('RGB');im.thumbnail((456,240));page.paste(im,(x,top+30))
    page.save(out/'transfer-and-failure.png')