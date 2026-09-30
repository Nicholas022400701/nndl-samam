"""CPU image metrics matching the recorded upstream VGG definitions."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as f
from PIL import Image
from cpu_local import localRepair
class Vgg(nn.Module):
    def __init__(self,path):
        super().__init__()
        layers=[nn.Conv2d(3,3,1)]
        ch=3
        for i,(width,reps) in enumerate([(64,2),(128,2),(256,4),(512,4),(512,4)]):
            for _ in range(reps):
                layers.extend([nn.ReflectionPad2d(1),nn.Conv2d(ch,width,3),nn.ReLU()]);ch=width
            if i<4: layers.append(nn.MaxPool2d(2,2,ceil_mode=True))
        net=nn.Sequential(*layers)
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        self.net=net[:44].eval()
        self.net.requires_grad_(False)
    def forward(self,x):
        ys=[]
        for i,layer in enumerate(self.net):
            x=layer(x)
            if i in {3,10,17,30,43}: ys.append(x)
        return ys
def stats(x):
    a=x.flatten(2);return a.mean(2,keepdim=True)[...,None],(a.var(2,keepdim=True)+1e-5).sqrt()[...,None]
def normal(x):
    m,s=stats(x);return (x-m)/s
def ssim(x,y):
    vals=[]
    for a,b in zip(x,y):
        a,b=a.astype('float64'),b.astype('float64')
        blur=lambda v:cv2.GaussianBlur(v,(11,11),1.5)[5:-5,5:-5]
        ma,mb=blur(a),blur(b);va=blur(a*a)-ma*ma;vb=blur(b*b)-mb*mb;co=blur(a*b)-ma*mb
        vals.append(float((((2*ma*mb+.01**2)*(2*co+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean()))
    return float(np.mean(vals))
def png(p):
    return np.asarray(Image.open(p).convert('RGB'),dtype='float32').transpose(2,0,1)/255
def runMetrics(root,common,out,new=False):
    flip=out if new else root/'eval'/'flip';pad=root/'eval'/'pad'
    meta=json.loads((flip/'result.json').read_text())
    arrays={p.name.replace('_aligned.npy',''):np.load(p,allow_pickle=False) for p in flip.glob('*_aligned.npy')}
    stack=np.stack([arrays[k] for k in ['id','h','v','hv']]);arrays['mean4']=stack.mean(0);arrays['median4']=np.median(stack,axis=0)
    if not new and pad.exists():
        orig=np.load(pad/'id_aligned.npy',allow_pickle=False)
        assert np.max(np.abs(orig-arrays['id']))<.001
        for p in pad.glob('*_aligned.npy'):
            k=p.name.replace('_aligned.npy','')
            if k!='id': arrays[k]=np.load(p,allow_pickle=False)
    if 'reflect64' in arrays:
        arrays['local64'],mask=localRepair(stack,arrays['reflect64'])
        Image.fromarray((mask*255).round().astype('uint8')).save(out/'local64-mask.png')
        (out/'local64-scope.json').write_text(json.dumps({'changedAreaPct':float(np.mean(mask>.001)*100),'fixedBoundaryBandPixels':64,'gaussianSigma':4,'rgbDifferenceThreshold':.04,'agreementRatio':.6,'minimumAgreementViews':2,'minimumComponentPixels':64},indent=2))
    c=png(flip/'input.png');s=png(flip/'style.png')
    net=Vgg(common/'weights'/'vgg_normalised.pth')
    rows=[]
    with torch.inference_mode():
        cf=net(torch.from_numpy(c)[None]);sf=net(torch.from_numpy(s)[None])
        sm=[stats(a) for a in sf]
        for name,a in arrays.items():
            assert a.shape==c.shape and np.isfinite(a).all()
            af=net(torch.from_numpy(a.copy())[None])
            content=sum(float(f.mse_loss(normal(af[i]),normal(cf[i]))) for i in [3,4])
            terms=[]
            for x,(ym,ys) in zip(af,sm):
                xm,xs=stats(x);terms.append(float(f.mse_loss(xm,ym)+f.mse_loss(xs,ys)))
            rows.append({'method':name,'contentVgg':content,'styleVgg':sum(terms),'styleLayers':terms,'ssimToContent':ssim(a,c),'maeToOriginal':float(np.abs(a-arrays['id']).mean())})
            if name in {'mean4','median4','local64'}:
                Image.fromarray((a.transpose(1,2,0).clip(0,1)*255).round().astype('uint8')).save(out/(name+'.png'))
                np.save(out/(name+'.npy'),a,allow_pickle=False)
        selfContent=sum(float(f.mse_loss(normal(cf[i]),normal(cf[i]))) for i in [3,4])
        selfStyle=sum(float(f.mse_loss(m,m)+f.mse_loss(v,v)) for m,v in sm)
        assert selfContent==0 and selfStyle==0 and abs(ssim(c,c)-1)<1e-10
    result={'sequence':meta['sequence'],'frame':meta['frame'],'style':meta['style'],'inputManifestSha256':meta['inputManifestSha256'],'rows':rows,'checks':{'selfContent':selfContent,'selfStyle':selfStyle,'selfSsim':ssim(c,c)},'definitions':{'contentVgg':'MSE of per-instance normalised relu4_1 plus relu5_1 features','styleVgg':'Sum of mean and unbiased standard-deviation MSE at relu1_1 through relu5_1; epsilon 1e-5','ssimToContent':'RGB SSIM; Gaussian 11x11 sigma1.5, valid windows, C1=.01^2,C2=.03^2','maeToOriginal':'Mean absolute RGB change, not perceptual quality','note':'VGG distances are the training-objective family, not perceptual ground truth or a leakage detector. No LPIPS or FID is inferred.'}}
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
