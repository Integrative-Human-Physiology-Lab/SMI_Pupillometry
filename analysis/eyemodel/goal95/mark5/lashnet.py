# EyelashNet (authors' weights) on every frame of the five clips, as mc2_eyelashnet.py (scale 0.3, no trimap)
import sys,os,json;R="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2";sys.path.insert(0,R)
import mc2_gpu;mc2_gpu.acquire("EyelashNet mark5")
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
D=LD.MARK5.rstrip("/");T="D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet";sys.path.insert(0,T+"/src")
import numpy as np,cv2,toml,torch,torch.nn.functional as F,utils,networks
from utils import CONFIG
utils.load_config(toml.load(T+"/src/config/EyelashNet.toml"));m=networks.get_generator(encoder=CONFIG.model.arch.encoder,decoder=CONFIG.model.arch.decoder).cuda()
m.load_state_dict(utils.remove_prefix_state_dict(torch.load(T+"/weights/EyelashNet/best_model.pth",map_location="cuda")["state_dict"]),strict=True);m.eval();os.makedirs(D+"/v/lashnet",exist_ok=True)
M=torch.tensor([.485,.456,.406]).view(3,1,1);S=torch.tensor([.229,.224,.225]).view(3,1,1)
for c,f in json.load(open(D+"/frames.json")):
    g0=cv2.imread(f"{D}/f/{f}.png",0);g=cv2.resize(g0,None,fx=.3,fy=.3,interpolation=cv2.INTER_AREA);h,w=g.shape;th,tw=32*((h-1)//32+1),32*((w-1)//32+1);x=np.pad(np.repeat(g[:,:,None],3,2),((32,th-h+32),(32,tw-w+32),(0,0)),mode="reflect")
    t=F.one_hot(torch.ones(x.shape[:2],dtype=torch.int64),3).permute(2,0,1).float()[None].cuda()
    with torch.no_grad():a=m(((torch.from_numpy(x.transpose(2,0,1).astype(np.float32)/255.)-M)/S)[None].cuda(),t)[0][0,0].cpu().numpy()[32:h+32,32:w+32]
    cv2.imwrite(f"{D}/v/lashnet/{f}.png",(cv2.resize(a,(960,1080)).clip(0,1)*255).astype(np.uint8))
mc2_gpu.release();print("DONE",a.max())
