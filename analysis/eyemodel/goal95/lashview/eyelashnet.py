"""EyelashNet (authors' weights, unchanged) on one grey 960x1080 picture, on the processor; same settings as centreline/mark5/lashnet.py (scale .3, no trimap)"""
import sys,os,numpy as np,cv2;T="D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet";N={}
def net():
    if "m" not in N:
        import torch;sys.path.insert(0,T+"/src");real=torch.Tensor.cuda,torch.nn.Module.cuda;torch.Tensor.cuda=lambda s,*a,**k:s;torch.nn.Module.cuda=lambda s,*a,**k:s
        import toml,utils,networks
        from utils import CONFIG
        utils.load_config(toml.load(T+"/src/config/EyelashNet.toml"));m=networks.get_generator(encoder=CONFIG.model.arch.encoder,decoder=CONFIG.model.arch.decoder);m.load_state_dict(utils.remove_prefix_state_dict(torch.load(T+"/weights/EyelashNet/best_model.pth",map_location="cpu")["state_dict"]),strict=True);N["m"]=m.eval();N["k"]=real
    return N["m"]
def run(g0,s=.3):
    m=net();import torch,torch.nn.functional as F;M=torch.tensor([.485,.456,.406]).view(3,1,1);S=torch.tensor([.229,.224,.225]).view(3,1,1);g=cv2.resize(g0,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);h,w=g.shape;th,tw=32*((h-1)//32+1),32*((w-1)//32+1);x=np.pad(np.repeat(g[:,:,None],3,2),((32,th-h+32),(32,tw-w+32),(0,0)),mode="reflect");t=F.one_hot(torch.ones(x.shape[:2],dtype=torch.int64),3).permute(2,0,1).float()[None]
    with torch.no_grad():a=m(((torch.from_numpy(x.transpose(2,0,1).astype(np.float32)/255.)-M)/S)[None],t)[0][0,0].numpy()[32:h+32,32:w+32]
    return (cv2.resize(a,(g0.shape[1],g0.shape[0])).clip(0,1)*255).astype(np.uint8)
if __name__=="__main__" and sys.argv[1:]==["worker"]:      # one line in: picture path, out path ; one line out: ok
    net()
    for l in sys.stdin:
        p,q=l.rstrip("\n").split("|");cv2.imwrite(q,run(cv2.imread(p,0)));print("ok",flush=True)
elif __name__=="__main__":
    import time;ref=cv2.imread("../centreline/mark5/v/lashnet/42615.png",0);r=run(cv2.imread("../centreline/mark5/f/42615.png",0));print("same as the old view on 42615: mean difference %.2f of 255"%np.abs(r.astype(float)-ref).mean());g=cv2.imread("D:/Komisaruk_Lab/Iris Study/_cache_one/raw.png",0);t=time.time();a=run(g);print("seconds",time.time()-t);import urllib.request as u;v=lambda k:cv2.imdecode(np.frombuffer(u.urlopen(f"http://127.0.0.1:8767/v/{k}/55863.png").read(),np.uint8),1);P=[(v("local"),"your frame 55863"),(cv2.cvtColor(a,cv2.COLOR_GRAY2BGR),"EyelashNet (before)"),(v("findernew"),"my finder, new")];o=[]
    for p,n in P:q=p[190:720].copy();cv2.putText(q,n,(10,515),0,.9,(255,255,255),2,cv2.LINE_AA);o.append(q[:,:790])
    cv2.imwrite("eln_55863.png",np.hstack(o))
