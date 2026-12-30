# all registered fresh frames, coarse-to-fine; two different starts per frame: where both end in the same place the lash is trusted
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_long2.py").read().split('\nif __name__=="__main__":')[0])
import strand_set as SS
Z=pickle.load(open("detect/strand_long.pkl","rb"));C,G0,ini=Z["C"],Z["G0"],Z["ini"];O=pickle.load(open("detect/fresh.pkl","rb"));LD=pickle.load(open("detect/layer_data.pkl","rb"));p3=np.array([[300,400],[700,420],[480,600],[600,520.]]);r=np.random.default_rng(0)
def aff(h):
    q=O[h];f=q["f"];x,off=SS.at(f,p3);M=np.asarray(q["M"],float);c=np.linalg.lstsq(np.c_[p3-G0["m"],np.ones(4)],np.c_[x,np.ones(4)]@M.T,rcond=None)[0];xx=np.arange(250,650);l=np.c_[xx,np.asarray(LD[f]["lid"],float)[250:650],np.ones(400)]@M.T;return c,np.median(l[:,1]),off
H=sorted(O);AF={h:aff(h) for h in H};OUT={}
for i in range(0,len(H),12):
    hs=H[i:i+12];im=[cv2.imread(f"fresh/{h}.png",0) for h in hs];Q=[]
    for k in(0,1):G=dict(m=G0["m"],C=[AF[h][0]+(np.r_[r.normal(0,.02,(2,2)),r.normal(0,2.,(1,2))] if k else 0) for h in hs]);Q.append((place(C,G,im,ini),G))
    for j,h in enumerate(hs):
        a,b=Q[0][0],Q[1][0];w=int(b["corr"][j]>a["corr"][j]);q,G=Q[w];p=Q[1-w][0];base=[S.fwd(dict(m=G0["m"],C=[AF[h][0]]),0,c) for c in C]
        OUT[h]=dict(X=[x[j] for x in q["X"]],o=[((x[j]-b_)*n[j]).sum(-1) for x,b_,n in zip(q["X"],base,q["N"])],agree=np.array([np.abs(((x[j]-y[j])*n[j]).sum(-1)).mean() for x,y,n in zip(q["X"],p["X"],q["N"])]),gain=q["gain"][j],corr=float(q["corr"][j]),lid=AF[h][1],C=AF[h][0],cc=O[h]["cc"],off=AF[h][2])
pickle.dump(dict(Z,OUT=OUT),open("detect/strand_long3.pkl","wb"));c=np.array([OUT[h]["corr"] for h in H]);g=np.array([OUT[h]["agree"] for h in H]);print("frames",len(H),"picture match r 10/50/90 %",np.percentile(c,[10,50,90]).round(2),"(clip 1: .80) | two starts agree within .5 px: %.2f of lashes; in frames with match > .6: %.2f (%d frames)"%((g<.5).mean(),(g[c>.6]<.5).mean(),(c>.6).sum()));old=Z["OUT"];print("picture frames per match:",np.histogram(c,[-1,.3,.4,.5,.6,.7,.8,1])[0].tolist())
