"""Eight-frame CPU temporal check; five sequence units, not 35 independent samples."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as f
from torchvision.transforms import functional as tf
from PIL import Image
from cpu_local import localRepair
from cpu_metrics import Vgg,stats,normal,ssim
@torch.inference_mode()
def runTemporal(root,common,out,slot):
    sys.path[:0]=[str(common/'upstream'),str(common/'code')]
    from __main__ import cpuScan,checkScan
    checks=checkScan()
    from ARCHI import selective_scan_torch as scan
    scan.selective_scan_fn=cpuScan
    from style_models import SamamModel
    import optical_flow as flow
    manifest=json.loads((root/'video'/'manifest.json').read_text());seq=manifest['sequence']
    model=SamamModel(common/'upstream',str(common/'weights'/'SaMam_patchsize_x8.ckpt'),torch.device('cpu'),use_cuda_scan=False)
    im=Image.open(common/'styles'/'s00.jpg').convert('RGB');style=tf.to_tensor(tf.center_crop(tf.resize(im,512,antialias=True),512))[None]
    model.set_style(style)
    frames=[];streams={k:[] for k in ['id','mean4','median4','reflect64','local64','flowBlend','local64Flow']};times=[];areas=[]
    for t in range(8):
        im=Image.open(root/'video'/f'{t:05d}.jpg').convert('RGB');w=max(8,round(im.width*480/im.height/8)*8)
        c=tf.to_tensor(tf.resize(im,[480,w],antialias=True))[None];frames.append(c);views=[];rec={'frame':t}
        for key,dims in [('id',[]),('h',[-1]),('v',[-2]),('hv',[-2,-1]),('reflect64',[])]:
            x=f.pad(c,(64,)*4,mode='reflect') if key=='reflect64' else torch.flip(c,dims) if dims else c
            t0=time.perf_counter();y=model.stylize(x);rec[key]=time.perf_counter()-t0
            y=y[...,64:-64,64:-64] if key=='reflect64' else torch.flip(y,dims) if dims else y
            if key=='reflect64':padded=y[0].numpy().copy()
            else:views.append(y[0].numpy().copy())
        stack=np.stack(views);local,mask=localRepair(stack,padded);areas.append(float(np.mean(mask>.001)*100))
        arrays={'id':stack[0],'mean4':stack.mean(0),'median4':np.median(stack,axis=0),'reflect64':padded,'local64':local}
        for k,a in arrays.items():streams[k].append(torch.from_numpy(a.copy())[None])
        times.append(rec)
    raft=flow.build_raft(str(root/'video'/'raft.pth'),torch.device('cpu'))
    warps={k:[] for k in streams};floor=[];masks=[];flowTimes=[]
    streams['flowBlend'].append(streams['id'][0]);streams['local64Flow'].append(streams['local64'][0])
    for t in range(1,8):
        t0=time.perf_counter();fw=flow.estimate_flow(raft,frames[t-1],frames[t],12);bw=flow.estimate_flow(raft,frames[t],frames[t-1],12);mask=flow.occlusion_mask(fw,bw);flowTimes.append(time.perf_counter()-t0)
        masks.append(float(mask.mean()));assert mask.sum()>0
        floor.append(flow.warping_error(frames[t],flow.warp(frames[t-1],bw),mask))
        for dest,base in [('flowBlend','id'),('local64Flow','local64')]:
            curr=streams[base][t];prev=flow.warp(streams[dest][t-1],bw);streams[dest].append((curr+.5*mask*(prev-curr)).clamp(0,1))
        for k,vals in streams.items():warps[k].append(flow.warping_error(vals[t],flow.warp(vals[t-1],bw),mask))
    net=Vgg(common/'weights'/'vgg_normalised.pth');quality={k:[] for k in streams}
    with torch.inference_mode():
        sm=[stats(x) for x in net(style)]
        for t in [0,3,7]:
            cf=net(frames[t])
            for k,vals in streams.items():
                af=net(vals[t]);content=sum(float(f.mse_loss(normal(af[i]),normal(cf[i]))) for i in [3,4]);terms=[]
                for x,(ym,ys) in zip(af,sm):
                    xm,xs=stats(x);terms.append(float(f.mse_loss(xm,ym)+f.mse_loss(xs,ys)))
                quality[k].append({'frame':t,'contentVgg':content,'styleVgg':sum(terms),'ssimToContent':ssim(vals[t][0].numpy(),frames[t][0].numpy())})
    def save(a,name):Image.fromarray((a[0].numpy().transpose(1,2,0).clip(0,1)*255).round().astype('uint8')).save(out/name)
    for t,c in enumerate(frames):
        save(c,f'input-{t:02d}.png')
        for k,vals in streams.items():
            save(vals[t],f'{k}-{t:02d}.png')
            if k in {'id','reflect64','local64'}:np.save(out/f'{k}-{t:02d}.npy',vals[t][0].numpy(),allow_pickle=False)
    save(style,'style.png')
    result={'sequence':seq,'style':'s00','frames':8,'transitions':7,'qualityFrames':[0,3,7],'scanUnitParity':checks,'load':model.load_report,'inputManifest':manifest,'warpingError':warps,'inputFloor':floor,'maskCoverage':masks,'quality':quality,'inferenceSeconds':times,'flowSeconds':flowTimes,'localChangedAreaPct':areas,'notes':['CPU RAFT-Large C_T_SKHT_V2, 12 iterations, same warping and occlusion definitions as the original video experiment.','One development style; five sequences, eight frames each. Short exploratory clips, not a full video benchmark.','VGG scores on frames 0/3/7 only; no LPIPS/FID claim; sequence is the aggregation unit.','All outputs originate from the same weights/style; local method uses five passes.']}
    (out/'temporal.json').write_text(json.dumps(result,indent=2))
