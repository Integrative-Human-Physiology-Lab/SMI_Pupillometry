# stand-alone page: the seven-lash group in 3D on the eye, drag to turn, slider for the frame
import sys;sys.path[:0]=["detect","."]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from open3d import *
MD=json.load(open("detect/arc_models.json"));O_={}
Mall=json.load(open("detect/open3d.json"))["M"]
Y0,_=lift(np.array([[400.,500.]]),np.array([0.]));Y1,_=lift(np.array([[400.,500.]]),np.array([3.]));vd=(Y1-Y0)[0];vd/=np.linalg.norm(vd)
for nm,(X,M) in MD.items():
    M={int(k):np.array(v) for k,v in M.items()};M[11]=np.zeros(6);O_[nm]={f:{a:((Ro.from_rotvec(M[f][:3]).apply(np.array(x)-T)+M[f][3:])[::1]*[-1,1,-1]).round(3).tolist() for a,x in X.items()} for f in sorted(M)}
S=json.load(open("detect/stripes2.json"));sh={}
for f in(5,8,11,13,15,17,40):sh[f]={k:((lift(rs(np.array(v[str(f)],float),12),np.zeros(12))[0]-T)*[-1,1,-1]).round(3).tolist() for k,v in S.items() if str(f) in v}
D=dict(m=O_,s=sh)
open("group3d.html","w",encoding="utf8").write("""<!doctype html><meta charset=utf8><title>Clip 2 group in 3D</title><style>body{margin:0;background:#15171c;color:#eee;font:16px system-ui}#t{position:absolute;left:16px;top:12px;max-width:640px}label{margin-right:18px}button{font:inherit;margin-right:6px}canvas{display:block}</style><div id=t><b>Clip 2, your group in 3D</b> &nbsp;<span id=n></span><br>Drag to turn, wheel to zoom.<br><label>Frame <input id=f type=range min=0 max=6 value=1></label><button id=c>Camera view</button><button id=d>From the side</button><button id=u>From above</button><br><label><input id=w type=checkbox> second possible shape (heights differ)</label><br><small>Yellow: lashes, thick end = tip. Blue: shadow stripes S1 to S4 on the eye. Each lash is one smooth bend. Grid = the eye. Lash 72 is still wrong: it curls back.</small></div><canvas id=v></canvas><script>
const D="""+json.dumps(D)+""",C=v.getContext('2d'),K=Object.keys(D.m),F=Object.keys(D.m[K[0]]);let a=0,b=0,z=55,g=null;const cen=[9,.3,9];
function P(p){let x=p[0]-cen[0],y=p[1]-cen[1],q=p[2]-cen[2],X=x*Math.cos(a)-q*Math.sin(a),Z=x*Math.sin(a)+q*Math.cos(a),Y=y*Math.cos(b)+Z*Math.sin(b);return[v.width/2+X*z,v.height/2+40-Y*z,-y*Math.sin(b)+Z*Math.cos(b)]}
function L(q,c,w0,w1){for(let i=1;i<q.length;i++){const A=P(q[i-1]),B=P(q[i]);C.beginPath();C.strokeStyle=c;C.lineWidth=w0+(w1-w0)*i/q.length;C.moveTo(A[0],A[1]);C.lineTo(B[0],B[1]);C.stroke()}}
function dr(){v.width=innerWidth;v.height=innerHeight;const f=F[+document.getElementById('f').value];n.textContent='frame '+f;C.lineCap='round';
for(let i=-80;i<=80;i+=10){let r=[],t=[];for(let j=-90;j<=90;j+=5){const e=i*Math.PI/180,h=j*Math.PI/180;r.push([12*Math.cos(e)*Math.sin(h),12*Math.sin(e),12*Math.cos(e)*Math.cos(h)]);t.push([12*Math.cos(h)*Math.sin(e),12*Math.sin(h),12*Math.cos(h)*Math.cos(e)])}L(r,'#3a4250',1,1);L(t,'#3a4250',1,1)}
const m=D.m[K[w.checked?1:0]][f];for(const k in D.s[f]){L(D.s[f][k],'#6aa5ff',4,4);const p=P(D.s[f][k][11]);C.fillStyle='#9cc4ff';C.font='15px system-ui';C.fillText(k,p[0]+4,p[1]+14)}
for(const k in m){L(m[k],'#ffd84a',2,7);const p=P(m[k][0]);C.fillStyle='#ffe99a';C.fillText(k,p[0]-8,p[1]-8)}}
v.onpointerdown=e=>{g=[e.clientX,e.clientY,a,b];v.setPointerCapture(e.pointerId)};v.onpointermove=e=>{if(g){a=g[2]+(e.clientX-g[0])/200;b=g[3]+(e.clientY-g[1])/200;dr()}};v.onpointerup=()=>g=null;v.onwheel=e=>{e.preventDefault();z*=e.deltaY<0?1.1:.9;dr()};
document.getElementById('f').oninput=w.onchange=onresize=dr;c.onclick=()=>{a=b=0;dr()};d.onclick=()=>{a=1.3;b=0;dr()};u.onclick=()=>{a=0;b=1.4;dr()};dr()</script>""")
