"""Compare two followers in the review page (copy, port 8774; the page on 8773 stays as it is): left half one follower, right half another, same lash numbers, same zoom and frame. Writes centreline/REVIEW/page_compare.html from page.html and adds the curve tracker numbered like the '3D lid' follower. python run.py tracker/compare_page.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import core as C,json
from concurrent.futures import ProcessPoolExecutor
A="Tracker with the CURVED lid line (numbers as in the 3D lid)";B="3D lid carries the lashes of frame 12"
LEFT="NEW: tracker with the CURVED lid line";RIGHT="Same lash, same number in every blink"   # what the page opens on: both numbered by the inventory (curve_page.py)
def one(c):
    F=rt.FF[c];fa=F[11];Q=[(k,p) for k,(p,s) in enumerate(lashes(fa)) if np.hypot(*np.diff(p,axis=0).T).sum()>25];Q.sort(key=lambda q:q[1][:,0].mean());T=C.run(c,bend="root");by={t.seen[fa]:t for t in T if fa in t.seen};X=[by.get(k) for k,_ in Q];u={id(t) for t in X if t};n=len(X);X+=[t for t in T if id(t) not in u];r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q]
    return str(c),{str(f):[r1(t.h[f]) if t and f in t.h else None for t in X] for f in F},{str(f):[int(bool(t) and f in t.seen) for t in X] for f in F},n,len(u)
if __name__=="__main__":
    O=os.environ["LASH_DATA"]+"/centreline/review/data.json"
    with ProcessPoolExecutor(8) as ex:R=list(ex.map(one,sorted(rt.FF)))
    D=json.load(open(O));assert B in D["versions"];D["versions"][A]={r[0]:r[1] for r in R};D["live"][A]={r[0]:r[2] for r in R};bad=[r[0] for r in R if len(D["versions"][B][r[0]][str(rt.FF[int(r[0])][11])])!=r[3]];print("clips with other numbering:",bad);json.dump(D,open(O+".tmp","w"));os.replace(O+".tmp",O);print([(int(r[0])+1,"%d of %d lashes in both"%(r[4],r[3])) for r in R])
    H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/centreline/REVIEW/";s=open(H+"page.html",encoding="utf8").read()
    def rep(a,b,n=1):
        global s
        assert s.count(a)>=1,a;s=s.replace(a,b,n)
    rep('<img id="m2" alt="" draggable="false"></div><div class="tag">Without lines</div>','<img id="m2" alt="" draggable="false"><svg viewBox="0 0 960 1080"><g id="g2"></g></svg></div><div class="tag" id="tag2"></div>')
    rep("split=false,play=0,ver,","split=true,play=0,ver,ver2,GN='g',");rep("$('g').append(e);return e","$(GN).append(e);return e")
    rep("for(const q of $('g').children)","for(const q of [...$('g').children,...$('g2').children])")
    rep("function draw(){$('g').replaceChildren();","function draw(){const v=ver;GN='g';dr();GN='g2';ver=ver2;dr();ver=v;GN='g'}\nfunction dr(){$(GN).replaceChildren();")
    rep("ver=Object.keys(D.versions)[0];","ver="+json.dumps(LEFT)+";ver2="+json.dumps(RIGHT)+";pic.classList.add('split');");rep("function ui(){","function ui(){$('tag2').textContent=$('ver2').value.slice(0,40);")
    rep("$('ver').add(new Option(k,k));","{$('ver').add(new Option(k,k));$('ver2').add(new Option(k,k))}$('ver').value=ver;$('ver2').value=ver2;$('ver2').onchange=()=>{ver2=$('ver2').value;draw();ui()};")
    rep('<label>Follower <select id="ver" style="flex:1"></select></label>','<label>Left <select id="ver" style="flex:1"></select></label><label>Right <select id="ver2" style="flex:1"></select></label>')
    rep("`Clip ${+c+1}, frame ${f+1} of ${n}`+","(split?ver.slice(0,40)+': ':'')+`Clip ${+c+1}, frame ${f+1} of ${n}`+");s=s.replace("<title>Review followed lashes","<title>COMPARE followers");open(H+"page_compare.html","w",encoding="utf8").write(s);print("page written")
