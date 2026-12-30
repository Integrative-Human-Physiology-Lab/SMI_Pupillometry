import gtrack as G,pickle
from concurrent.futures import ProcessPoolExecutor
if __name__=="__main__":
    O=pickle.load(open(G.K.OUT+"gpaths.pkl","rb"))
    with ProcessPoolExecutor(8) as ex:RR=list(ex.map(G.frag,[(c,t,d,V[0][1]) for c,t,d,V,_ in O]))
    G.report(RR)
    import rt
    D={}
    for c,t,d,r in RR:D.setdefault(c,{}).update(r["band + Kalman, smoothed"][0])
    print("GPU, hidden lines covered: blinks",rt.tab(lambda c,f:D[c][f],list(rt.LOW)),"\n clip 4",rt.tab(lambda c,f:D[c][f],[3]));print("GFINDONE")
