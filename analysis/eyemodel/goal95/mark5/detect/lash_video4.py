# new pieces (lash_pieces.pkl, 99 % threshold), only those found by BOTH halves of the openings on their own. grey = the 42
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/lash_video3.py").read()
i=s.index("A=cKDTree(");j=s.index("D0=pickle.load(")
s=s[:i]+'''Q=pickle.load(open("detect/lash_pieces.pkl","rb"));A=cKDTree(np.concatenate([rs(a) for a in al]));keep=[];hf=[Q["half 1",.99],Q["half 2",.99]];one=0
for a_,b_ in((0,1),(1,0)):
    T=cKDTree(np.concatenate([rs(l) for l in hf[b_]]))
    for x in sorted(hf[a_],key=lambda x:-len(x)):
        x=gf(rs(x),2,axis=0,mode="nearest");n=A.query(x)[0]>5;both=T.query(x)[0]<3.;one+=1.5*(n&~both).sum()
        if keep:n&=cKDTree(np.concatenate(keep)).query(x)[0]>4
        g=n&both;e=np.flatnonzero(np.diff(np.r_[0,g.astype(int),0]))
        for a,b in zip(e[::2],e[1::2]):
            if (b-a)*1.5>=24:keep.append(x[a:b])
keep=sorted(keep,key=lambda x:x[:,0].mean());print("new pieces in both halves",len(keep),"total %d px, lengths"%sum(1.5*len(x) for x in keep),[int(1.5*len(x)) for x in keep],"| seen by one half only: %d px"%one);pickle.dump(keep,open("detect/lash_cand4.pkl","wb"))
'''+s[j:]
s=s.replace("'M%d'","'P%d'").replace("lash_video_M_1229","lash_video_P_1229")
exec(s)
