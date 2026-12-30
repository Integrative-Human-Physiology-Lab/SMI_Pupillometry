"""Page: tracker saved (straight lid line) beside tracker with the curved lid line, all clips, frame by frame. python run.py tracker/curve_view.py -> new_blinks/tracker/curve_view.html"""
import os,sys,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,lash_strip as S,numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(a):
    c,b=a;return a,[dict(id=t.id,n=len(t.seen),h={rt.FF[c].index(f):np.round(p[::2]).astype(int).tolist() for f,p in t.h.items()},s=[rt.FF[c].index(f) for f in t.seen]) for t in C.run(c,bend=b)]
if __name__=="__main__":
    cs=sorted(rt.FF)
    with ProcessPoolExecutor(8) as ex:R=dict(ex.map(one,[(c,b) for c in cs for b in(None,"root")]))
    D=[dict(clip=c+1,f=[int(f) for f in rt.FF[c]],lid=[np.asarray(S.K.TOP[f],float)[:787:20].round().astype(int).tolist() for f in rt.FF[c]],line=[[int(np.polyval(rt.PL[f],0)),int(np.polyval(rt.PL[f],780))] for f in rt.FF[c]],A=R[c,None],B=R[c,"root"]) for c in cs]
    H='''<!doctype html><meta charset=utf8><title>Tracker with the curve</title><style>body{margin:0;background:#111;color:#ddd;font:15px sans-serif}#b{padding:6px 10px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}#w{display:flex;gap:4px;justify-content:center}canvas{height:calc(100vh - 50px);max-width:49.5vw;object-fit:contain}button,select{font-size:16px;padding:3px 10px}#s{width:22vw}</style>
<div id=b>Clip <select id=c></select><button id=p>Play</button><input id=s type=range min=0 value=0><b id=t></b><label><input type=checkbox id=n checked>numbers</label><label><input type=checkbox id=g checked>guessed lashes (dashed)</label><span>arrow keys = one frame. Numbers differ left and right.</span></div>
<div id=w><canvas id=r width=787 height=1080></canvas><canvas id=l width=787 height=1080></canvas></div><script>const D='''+json.dumps(D,separators=(",",":"))+''';
const $=i=>document.getElementById(i);let I={},T=null;D.forEach((d,i)=>$('c').add(new Option(d.clip,i)));
function im(f){if(!I[f]){I[f]=new Image();I[f].onload=draw;I[f].src='../centreline/mark5/f/'+f+'.png'}return I[f]}
function side(cv,d,k,L,name,cur){const x=cv.getContext('2d'),m=im(d.f[k]);x.filter='brightness(1.15)';x.fillRect(0,0,787,1080);if(m.complete&&m.width)x.drawImage(m,0,0);x.filter='none';x.lineWidth=3;x.strokeStyle='#ff9020';x.beginPath();if(cur)d.lid[k].forEach((y,i)=>i?x.lineTo(i*20,y):x.moveTo(0,y));else{x.moveTo(0,d.line[k][0]);x.lineTo(780,d.line[k][1])}x.stroke();let a=0,b=0;
for(const t of L){const p=t.h[k];if(!p)continue;const s=t.s.includes(k);s?a++:b++;if(!s&&!$('g').checked)continue;x.strokeStyle=x.fillStyle='hsl('+(t.id*67%360)+',95%,62%)';x.lineWidth=s?3:2;x.setLineDash(s?[]:[5,6]);x.beginPath();p.forEach((q,i)=>i?x.lineTo(...q):x.moveTo(...q));x.stroke();x.setLineDash([]);if($('n').checked){x.font='bold 17px sans-serif';const q=p[p.length-1];x.fillText(t.id,q[0]+3,q[1]+6)}}
x.fillStyle='#000a';x.fillRect(0,0,787,42);x.fillStyle='#fff';x.font='bold 24px sans-serif';x.fillText(name+'   on a line: '+a+'   guessed: '+b,10,29)}
function draw(){const d=D[$('c').value],k=+$('s').value;$('s').max=d.f.length-1;$('t').textContent='frame '+(k+1)+' of '+d.f.length;side($('l'),d,k,d.A,'SAVED (straight)',0);side($('r'),d,k,d.B,'WITH THE CURVE',1)}
const step=v=>{const n=+$('s').max+1;$('s').value=(+$('s').value+v+n)%n;draw()};$('c').onchange=()=>{$('s').value=0;D[$('c').value].f.forEach(im);draw()};['s','n','g'].forEach(i=>$(i).oninput=draw);$('p').onclick=()=>{if(T){clearInterval(T);T=null;$('p').textContent='Play'}else{T=setInterval(()=>step(1),220);$('p').textContent='Stop'}};onkeydown=e=>{if(e.key=='ArrowRight'){step(1);e.preventDefault()}if(e.key=='ArrowLeft'){step(-1);e.preventDefault()}};D[0].f.forEach(im);const h=location.hash.slice(1);if(h)$('s').value=h-1;draw()</script>'''
    open(os.environ["LASH_DATA"]+"/tracker/curve_view.html","w",encoding="utf8").write(H);print("ok",[(d["clip"],len(d["A"]),len(d["B"])) for d in D])
