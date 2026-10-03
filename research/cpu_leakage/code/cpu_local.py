"""Exploratory local boundary repair; disagreement is not a leakage label."""
import cv2
import numpy as np
def localRepair(views,padded):
    orig=views[0]
    blur=lambda a:cv2.GaussianBlur(a.transpose(1,2,0),(0,0),4)
    target=blur(padded)
    dist=np.mean(np.abs(blur(orig)-target),axis=2)
    votes=np.sum([np.mean(np.abs(blur(a)-target),axis=2)<.6*dist for a in views[1:]],axis=0)
    h,w=dist.shape;yy,xx=np.indices((h,w));edge=np.minimum.reduce([yy,xx,h-1-yy,w-1-xx])
    mask=((dist>.04)&(votes>=2)&(edge<64)).astype('uint8')
    num,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=np.zeros_like(mask)
    for i in range(1,num):
        if stats[i,cv2.CC_STAT_AREA]>=64:keep[lab==i]=1
    keep=cv2.dilate(keep,np.ones((5,5),'uint8')).astype('float32')
    alpha=cv2.GaussianBlur(keep,(0,0),3)*np.clip((64-edge)/8,0,1)
    alpha=alpha.astype('float32').clip(0,1)
    out=orig+alpha[None]*(padded-orig)
    return out,alpha
