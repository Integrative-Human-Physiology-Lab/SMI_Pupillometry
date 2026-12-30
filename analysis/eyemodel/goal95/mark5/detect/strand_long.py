# the 26 lashes in hundreds of further frames (50100-56000, detect/fresh.pkl): start = registration of the lash band to a clip 1 frame; shape, width, darkness fixed from clip 1; free = each lash's own shift, turn, bend in each frame. frames independent of each other
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_fit.py").read().split('if __name__=="__main__":')[0].replace('if __name__=="__main__" else None','')
src=src.replace("verbose=False):","verbose=False,init=None):").replace("    fac=(len_/50)","    if init is not None:\n        st=torch.as_tensor(init['st'],device=dev);sg=torch.as_tensor(init['sg'],device=dev);dp=torch.as_tensor(init['dp'],device=dev);gn=torch.zeros(T,nS,device=dev,requires_grad=True);opt=torch.optim.Adam([dict(params=[mv],lr=.06),dict(params=[gn],lr=.03)],betas=(.9,.98))\n    fac=(len_/50)").replace("m=mv-mv.mean(0,keepdim=True) if own else mv;","m=mv-mv.mean(0,keepdim=True) if own and init is None else mv;").replace("d=torch.nn.functional.softplus(ip(dp));","d=torch.nn.functional.softplus(ip(dp));d=d if init is None else d*gn[:,sid].exp();").replace("(e*ok).reshape","(e*ok).reshape").replace("return dict(X=","return dict(st=st.detach().cpu().numpy(),sg=sg.detach().cpu().numpy(),dp=dp.detach().cpu().numpy(),gain=None if init is None else gn.exp().detach().cpu().numpy(),X=").replace("*(d*2/(s*2.5066))[:,None]","*(d*2/(s*2.5066))[...,None]")
assert src.count("init is not None")==1 and "exp()/x" not in src
exec(src)
import strand_set as SS
torch.set_num_threads(4)
if __name__=="__main__":
    A=SS.strands();C=[S.res(c) for _,c,_ in A];O=pickle.load(open("detect/fresh.pkl","rb"));LD=pickle.load(open("detect/layer_data.pkl","rb"));cc=np.array([O[h]["cc"] for h in O]);print("registered frames",len(O),"correlation 10/50/90 %",np.percentile(cc,[10,50,90]).round(2))
    G0=S.motion("mt4",50040);Ic=[cv2.imread(f"f/{f}.png",0) for f in G0["F"]];F0=fit(C,G0,Ic,reg=(0.,.05));ini={k:F0[k] for k in("st","sg","dp")}
    p3=np.array([[300,400],[700,420],[480,600],[600,520.]]);lid0=lambda f:np.median(np.asarray(LD[f]["lid"],float)[250:650])
    def aff(h):   # reference -> clip frame f -> fresh frame h
        q=O[h];f=q["f"];x=SS.at(f,p3)[0];y=np.c_[x,np.ones(4)]@np.asarray(q["M"],float).T;c=np.linalg.lstsq(np.c_[p3-G0["m"],np.ones(4)],y,rcond=None)[0];xx=np.arange(250,650);l=np.c_[xx,np.asarray(LD[f]["lid"],float)[250:650],np.ones(400)]@np.asarray(q["M"],float).T;return c,np.median(l[:,1]),SS.at(f,p3)[1]
    H=[h for h in sorted(O) if O[h]["cc"]>=np.percentile(cc,35)];AF={h:aff(h) for h in H};H=[h for h in H if AF[h][2]<=2];lid=np.array([AF[h][1] for h in H]);print("usable",len(H),"lid height 5/50/95 %",np.percentile(lid,[5,50,95]).round(),"| episodes (gap > 5 frames)",1+int((np.diff(H)>5).sum()))
    N=int(sys.argv[1]) if len(sys.argv)>1 else 480
    # keep even cover of lid heights
    b=np.digitize(lid,np.percentile(lid,np.linspace(0,100,13)[1:-1]));r=np.random.default_rng(0);k=np.sort(np.concatenate([r.permutation(np.nonzero(b==i)[0])[:N//12] for i in range(12)]));H=[H[i] for i in k];OUT={}
    t0=time.time();B_=16
    for i in range(0,len(H),B_):
        hs=H[i:i+B_];G=dict(m=G0["m"],C=[AF[h][0] for h in hs],F=hs);im=[cv2.copyMakeBorder(cv2.imread(f"fresh/{h}.png",0),0,0,0,173,cv2.BORDER_REPLICATE) for h in hs];Q=fit(C,G,im,reg=(0.,.05),init=ini,steps=200)
        for j,h in enumerate(hs):OUT[h]=dict(X=[x[j] for x in Q["X"]],o=[x[j] for x in Q["o"]],gain=Q["gain"][j],lid=AF[h][1],C=AF[h][0],cc=O[h]["cc"])
        if i%(B_*4)==0:print(i,"of",len(H),"frames, %.0f s"%(time.time()-t0),"typical own movement %.2f px"%np.median([np.abs(np.concatenate(OUT[h]["o"])).mean() for h in hs]),flush=True)
    pickle.dump(dict(OUT=OUT,G0=G0,C=C,ini=ini,clip=F0),open("detect/strand_long.pkl","wb"));print("DONE",len(OUT))
