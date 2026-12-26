# our own lash networks + SAM 2.1 on every frame of the five clips. usage: n_main.py ours|sam [first N]
import sys,os,json;P="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/";sys.path[:0]=[P+"eyemodel/montecarlo_v2",P+"lash_synth"]
import mc2_gpu as gp;gp.acquire("mark5 "+sys.argv[1])
import numpy as np,cv2,torch
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));L=json.load(open(D+"/frames.json"));C=dict((f,c) for c,f in L);I=lambda f:cv2.imread(f"{D}/f/{f}.png",0);S=L[::int(sys.argv[2])] if len(sys.argv)>2 else L
def out(k,f,a):os.makedirs(f"{D}/v/{k}",exist_ok=True);cv2.imwrite(f"{D}/v/{k}/{f}.png",a)
if sys.argv[1]=="ours":
    import ls_nets as N;W="D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/weights/"
    A=N.LashNet(pretrained=False).cuda().eval();A.load_state_dict(torch.load(W+"lashnet_v3.pt",map_location="cuda",weights_only=True))
    B=N.LashFree().cuda().eval();B.load_state_dict(torch.load(W+"lashfree_v3.pt",map_location="cuda",weights_only=True))
    def fn(t):
        with torch.no_grad():a=A(t);return dict(alpha=a["alpha"],shadow=a["shadow"]*N.SH_SCALE,free=B(t)["lashfree"])
    for c,f in S:
        t=[I(q if C.get(q)==c else f) for q in(f-1,f,f+1)];o={k:v.cpu().numpy() for k,v in N.tile_apply(fn,torch.tensor(np.stack(t),dtype=torch.float32,device="cuda")[None],tile=512,ov=96).items()}
        g=t[1].astype(np.float32);b=np.repeat((np.clip(g*1.2,0,200))[...,None],3,2);a=np.clip(o["alpha"],0,1)[...,None]*.75;s=np.clip(o["shadow"]/25,0,1)[...,None]*.75
        b=b*(1-s)+np.array([255,140,30.])*s;b=b*(1-a)+np.array([60,230,60.])*a;out("ourlash",f,b.clip(0,255).astype(np.uint8));out("lashfree",f,o["free"].clip(0,255).astype(np.uint8))
    print("ours",o["alpha"].max(),np.percentile(o["shadow"],[50,99,100]),torch.cuda.max_memory_allocated()/1e9)
else:
    from sam2.build_sam import build_sam2;from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator as G
    m=build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml",P+"_models/sam2.1_hiera_small.pt",device="cuda");q=G(m,points_per_side=32,points_per_batch=48,pred_iou_thresh=.7,stability_score_thresh=.85,min_mask_region_area=60);cl=cv2.createCLAHE(3.,(8,8))
    for c,f in S:
        g=cl.apply(np.minimum(I(f),190).astype(np.uint8))
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):M=q.generate(np.repeat(g[...,None],3,2))
        o=np.repeat(g[...,None],3,2).astype(np.float32)
        for z in sorted(M,key=lambda z:-z["area"]):
            s=z["segmentation"];y,x=np.nonzero(s)
            if z["area"]>.5*s.size:continue
            h=int((x.mean()*.37+y.mean()*.61)%180);col=cv2.cvtColor(np.uint8([[[h,200,255]]]),cv2.COLOR_HSV2BGR)[0,0].astype(np.float32);o[s]=.65*np.repeat(g[s][:,None],3,1)+.35*col
            k,_=cv2.findContours(s.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);o=np.ascontiguousarray(o);cv2.drawContours(o,k,-1,col.tolist(),1)
        out("sam",f,o.clip(0,255).astype(np.uint8))
    print("sam",len(M),torch.cuda.max_memory_allocated()/1e9)
gp.release()
