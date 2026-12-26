"""full-resolution tie of the bridge candidates to 42957 and 42960 with the quality rule of amendment_1 -> bridge_full.pkl"""
from gc_routes import *
def one2(g):
    try: a=hop(42957,g,BD[42957],(-90,90,-95,95)); b=hop(g,42960,a["pol"],(-90,90,-95,95))
    except Exception as e: return g,None
    return g,(a,b)
good=lambda h:h["score"]>=.55 and h["score"]-h["rival"]>=.2 and h["tb"]<=2
if __name__=="__main__":
    E=[e[0] for e in json.load(open(OUT+"bridge_q4.json"))]; 
    with Pool(3) as p: R_=dict(p.imap_unordered(one2,E+[62401]))
    S={}
    for g,r in sorted(R_.items(),key=lambda t:-min(t[1][0]["score"],t[1][1]["score"]) if t[1] else 0):
        if r: 
            ok=good(r[0]) and good(r[1]); 
            if min(r[0]["score"],r[1]["score"])>.38: print(g,"low %.2f/%.2f back %.1f | high %.2f/%.2f back %.1f"%(r[0]["score"],r[0]["rival"],r[0]["tb"],r[1]["score"],r[1]["rival"],r[1]["tb"]),"BRIDGE" if ok else "",flush=True)
            if ok: S[g]=r
    pickle.dump(S,open(OUT+"bridge_full.pkl","wb")); print("bridges",list(S))
