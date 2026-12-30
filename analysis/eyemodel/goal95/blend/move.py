"""movement from frame a to frame f: lash line first (each column moved with the lid), then dense flow for the rest. F[y,x] = move of the spot (x,y) of a, full px"""
import numpy as np,cv2
M="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/";B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/blend/";_z=np.load(B+"top.npz");TOP={int(f):np.r_[t,np.full(173,t[-1])] for f,t in zip(_z["f"],_z["top"])};_I={}
def hp(f):
    if f not in _I:a=cv2.imread(f"{M}f/{f}.png",0).astype(np.float32);_I[f]=np.clip((np.minimum(cv2.GaussianBlur(a,(0,0),1),190)-cv2.GaussianBlur(np.minimum(a,190),(0,0),10))*4+128,0,255).astype(np.uint8)
    return _I[f]
YY,XX=np.mgrid[0:1080,0:960].astype(np.float32)
def dis():d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(1);return d
def field(a,f,line=True):
    s=(TOP[f]-TOP[a]).astype(np.float32) if line else np.zeros(960,np.float32);g=cv2.remap(hp(f),XX,YY+s[None],1,borderMode=cv2.BORDER_REPLICATE);d=dis().calc(hp(a),g,None);x=np.clip(XX+d[...,0],0,959);return np.stack([d[...,0],d[...,1]+np.interp(x.ravel(),np.arange(960),s).reshape(x.shape).astype(np.float32)],-1)
def agree(a,f,F):       # match of the fine detail inside the lash zone of a (0-170 px below the lash line)
    A=hp(a).astype(np.float32)-128;G=cv2.remap(hp(f),XX+F[...,0],YY+F[...,1],1).astype(np.float32)-128;m=(YY>TOP[a][None])&(YY<TOP[a][None]+170)&(XX<780)&(XX>20);p,q=A[m],G[m];return float((p*q).sum()/np.sqrt((p*p).sum()*(q*q).sum()+1))
