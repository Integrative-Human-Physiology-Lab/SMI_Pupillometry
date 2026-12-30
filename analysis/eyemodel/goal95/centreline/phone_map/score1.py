import json,numpy as np
S=np.array([[1297.3,712.4],[1225,802.8]]);q=np.linspace(0,1,25)[:,None];S=S[0]+q*(S[1]-S[0]);sd=(S[-1]-S[0]);sd=sd/np.linalg.norm(sd)
def d(p,c):
    a,b=c[:-1],c[1:];ab=b-a;u=np.clip(((p[:,None]-a)*ab).sum(-1)/((ab**2).sum(-1)+1e-9),0,1);return np.linalg.norm(p[:,None]-a-u[...,None]*ab,axis=-1).min(1)
for fn in("closing_3d_sets_unweighted.json","closing_3d_sets.json"):
    J=json.load(open(fn));R=[];print(fn)
    for l,L in J["lashes"].items():
        for li in J["lights"]:
            for i,c in enumerate(((L["shadows"].get(li) or {}).get("49997") or {}).get("curves") or []):
                c=np.array([p if p is not None and None not in p else [np.nan,np.nan] for p in (c or [])],dtype=float).reshape(-1,2);c=c[np.isfinite(c).all(1)]
                if len(c)<4:continue
                t=c[-1]-c[0];t=t/(np.linalg.norm(t)+1e-9);R.append((d(S,c).mean(),l,li,i,L["curve_end_height_mm"][i],float(np.degrees(np.arccos(np.clip(t@sd,-1,1))))))
    R.sort();PH=["LED_N_near","LED_N_far","T_mirror","other_unit_N","other_unit_T","LED_T"];f=lambda x:(round(float(x[0]),1),x[2],"tip %.1f mm"%x[4],"angle %.0f"%x[5])
    for l in J["lashes"]:
        r=[x for x in R if x[1]==l];p=[x for x in r if x[2] in PH];print(l,"any:",*map(f,r[:3]),"| physical:",*map(f,p[:2]),"| lights <6 px:",len({x[2] for x in r if x[0]<6}))
