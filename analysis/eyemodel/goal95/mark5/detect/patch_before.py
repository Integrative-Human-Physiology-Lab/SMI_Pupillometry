# P in frames 4-11 (before the blink): flips through K + T possibilities; the shadow keeps Valentin's hand-tuned heights (T: live sliders; K: his saved fit in marks.json, frame 7).
import sys,json,re,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from lineup import *
B=json.load(open("toolbox/test_before.json"));D=json.load(open("detect/trident_long.json"));sub=lambda q:np.array(q,float)-[900,0]
def join(h,e):
    a,b=h[-1],e[0];d=np.hypot(*(b-a));ta=h[-1]-h[-6];ta=ta/np.hypot(*ta)*d;tb=e[5]-e[0];tb=tb/np.hypot(*tb)*d;s=np.linspace(0,1,14)[1:-1,None];return np.vstack([h,(2*s**3-3*s**2+1)*a+(s**3-2*s**2+s)*ta+(3*s**2-2*s**3)*b+(s**3-s**2)*tb,e])
near=lambda q,p:int(np.hypot(*(q-p).T).argmin())
def on(h,px):t=h[-1]-h[-8];return np.vstack([h,h[-1]+t/np.hypot(*t)*np.linspace(3,px,8)[:,None]])
def build(f,own,k2):
    k=rs(sub(B[f]["66"]),80);h=rs(sub(B[f]["67"]),80);e=rs(sub(B[f]["68"]),80);q=rs(sub(D[f]["?"]),160);n=rs(sub(D[f]["19"]),80);j=near(q,k[-1]);low=q[min(j+22,140):];o={}
    o["K"]=join(k[:74],low) if own=="K" else k
    if k2=="ends":o["K2"]=h
    if k2=="joins":i=near(k,h[-1]);o["K2"]=join(h[:74],k[min(i+10,72):]-[0,1.5])
    if k2=="straight on":o["K2"]=on(h,28)
    if own=="K2":o["K2"]=join(h[:76],low)
    o["18"]=join(e[:74],low) if own=="18" else e;o["?"]=q if own=="?" else q[:j+4];o["19"]=n
    return {a:np.round(rs(b,26)+[900,0],1).tolist() for a,b in o.items()}
OW={"?":"? long, runs on below K","18":"18 long, runs on below K","K":"K's own tip runs on below","K2":"K's 2nd hair runs on below"};KK={"ends":"two hairs, 2nd ends at the edge","joins":"two hairs that join","straight on":"two hairs, 2nd runs straight on","-":"two hairs"}
SC=json.load(open("detect/before_scores.json")) if os.path.exists("detect/before_scores.json") else {}
P=[]
for own in("?","18","K","K2"):
    for k2 in(("ends","joins","straight on") if own!="K2" else ("-",)):
        n=own+"|"+k2;P.append(dict(n=n,t="K: "+KK[k2]+"; "+OW[own]+"; "+("? stops at K; " if own!="?" else "18 stops at K; ")+"19 long",e=SC.get(n),f={f:build(f,own,k2) for f in B}))
if SC:P.sort(key=lambda p:sum(p["e"]))
json.dump(P,open("detect/poss_before.json","w"));print(len(P),"possibilities before the blink")
if __name__=="__main__":
    p=open("page.html",encoding="utf8").read()
    def r(a,b,c=1):
        global p
        assert p.count(a)==c,(p.count(a),a[:90]);p=p.replace(a,b)
    J=json.dumps(P,separators=(",",":"),ensure_ascii=False)
    if "/*B0*/" in p:p=re.sub(r"/\*B0\*/.*?/\*B1\*/",lambda m:"/*B0*/"+J+"/*B1*/",p,flags=re.S)
    else:
        r("else pi=(pi+1)%POSS.length;ui()};","else if(POSB[pj].f[fn()])pj=(pj+1)%POSB.length;else pi=(pi+1)%POSS.length;phKey='';ui()};const POSB=/*B0*/"+J+"/*B1*/;let pj=0;const KH={h0:1.8,h1:4.2,hm:-.9,ht:.2,up:9},KB={},bb=P=>{const X=P.map(q=>q[0]),Y=P.map(q=>q[1]),a=Math.min(...X),c=Math.min(...Y),b=Math.max(...X)-a,d=Math.max(...Y)-c;return p=>[Math.min(1,Math.max(0,(p[0]-a)/b)),Math.min(1,Math.max(0,(p[1]-c)/d))]};")
        r("const PG=l=>{","const PG=l=>{const o=l.g&&grp===2&&tOn&&POSB[pj].f[fn()];if(o){if(!KB[fn()]){grp=true;const g=group();grp=2;KB[fn()]=g?bb(g.flatMap(q=>q.p)):bb(o.K)}const tb=bb(['18','?','19'].flatMap(k=>T3[fn()][k])),kh=u=>Math.max(0,KH.h0+(KH.h1-KH.h0)*u[1]+4*u[1]*(1-u[1])*KH.hm+(u[0]-.5)*KH.ht);return Object.entries(o).map(([k,p])=>k[0]==='K'?{p,h:p.map(q=>kh(KB[fn()](q))),up:KH.up}:{p,h:p.map(q=>gh(tb(q)))})}")
        r("cast(t.p,0,0,+$('hu').value,LP,false,t.h)","cast(t.p,0,0,t.up??+$('hu').value,LP,false,t.h)")
        r("PG(l).map(t=>[t.p,t.h])","PG(l).map(t=>[t.p,t.h,t.up])");r("for(const[P,E]of LL){const S=cast(P,+$('h0').value,+$('h1').value,up,s0,l.z,E)","for(const[P,E,U]of LL){const S=cast(P,+$('h0').value,+$('h1').value,U??up,s0,l.z,E)");r("l.id,split,pi].join()","l.id,split,pi,pj].join()")
        # drawing
        r("if(tOn){grp=2;const g=group();if(g){r+=P(g,'#ff7ad9','Trident');","if(tOn){grp=2;const B=POSB[pj].f[fn()];if(B){const m=POSB[pj],L=(z,c)=>'<path d=\"M'+B[z].map(p=>un(p).join(' ')).join('L')+'\" stroke=\"'+c+'\" stroke-width=\"'+3/s+'\" fill=\"none\"/>'+lab(B[z][25],z==='K2'?'K 2':z,c);for(const z in B)r+=L(z,z[0]==='K'?'#ffe14a':'#ff7ad9');const c=B['18'][0];['Possibility '+(pj+1)+' of '+POSB.length+' (P = next)',...m.t.split('; '),m.e?'error: all '+m.e[0]+', where they meet '+m.e[1]+', below '+m.e[2]:'not scored yet'].forEach((t,j)=>r+=lab([c[0]-20,c[1]+(245+j*17)],t,j===1?'#ffe14a':'#ff7ad9'))}const g=B?null:group();if(g){r+=P(g,'#ff7ad9','Trident');")
    open("page_new_before.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")]);open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1))
