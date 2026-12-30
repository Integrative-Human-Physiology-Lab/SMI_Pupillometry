import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_cast.py").read();s=s[s.index('    s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/whole_pattern.py")'):s.index("    # 40 profiles")];exec("\n".join(l[4:] if l.startswith("    ") else l for l in s.split("\n")));exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_root.py").read())
v=[];rng=np.random.default_rng(4);pal=np.array([[60,60,255],[60,220,60],[255,150,40],[0,220,255],[255,80,255],[255,255,60],[120,160,255],[160,255,160],[200,120,60],[230,230,230],[90,90,200],[40,180,160]])
for n_ in(6,10):
    LB,G=clumps_root(n_);row=[]
    for i in(0,3,6):g=cv2.cvtColor(IM[i],cv2.COLOR_GRAY2BGR).astype(float);l=LB[i];m=l>0;g[m]=.45*g[m]+.55*pal[l[m]%12];y=int(L.lid[i][380]//2)-45;row.append(cv2.resize(g.astype(np.uint8)[y:y+150,60:360],None,fx=2.2,fy=2.2))
    v.append(np.hstack(row));print(n_,G,[np.bincount(l.ravel(),minlength=G+1)[1:].tolist() for l in LB[::3]])
cv2.imwrite("nets/clumps_root.png",np.vstack(v))
