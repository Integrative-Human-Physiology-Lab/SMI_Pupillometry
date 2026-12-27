s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
r("function group(){if(!hasG()","const TRI=[12,18,19];function group(){if(!hasG()||grp===2&&cp()!==1")
r("const t=traced().filter(t=>inG(t.q));","const t=traced().filter(t=>grp===2?t.q.view==='clip2'&&TRI.includes(t.q.line):inG(t.q));")
r("return t.filter(t=>!OUT.has(ok_(t.q))).map(","return t.filter(t=>grp===2||!OUT.has(ok_(t.q))).map(t=>({line:t.q.line,...t})).map(")
r("{id:'clumpA',name:cp()===1?'clump in clip 2':'clump 8, 26, 7…',g,p:g[0].p}","{id:grp===2?'trident':'clumpA',name:grp===2?'trident 18, 19, 12':cp()===1?'clump in clip 2':'clump 8, 26, 7…',g,p:g[0].p}")
r("drawGroup=()=>{if(!grp||","drawGroup=()=>{if(grp===2){const g=group();if(!g)return'';let h='';for(const q of g)h+='<path d=\"M'+q.p.map(p=>un(p).join(' ')).join('L')+'\" stroke=\"#ff7ad9\" stroke-width=\"'+3/s+'\" fill=\"none\"/>';return h+lab(g[g.length-1].p[0],'Trident','#ff7ad9')}if(!grp||")
r("setAttribute('aria-pressed',grp)","setAttribute('aria-pressed',grp===true);$('gt').setAttribute('aria-pressed',grp===2)")
r("$('gc').onclick=setG;","$('gc').onclick=setG;const setT=()=>{grp=grp===2?false:2;if(grp){sel=null;tl=null;if(cp()!==1)go(ix(42639));hide=false}ui()};$('gt').onclick=setT;")
r("grp=!grp;if(grp){","grp=grp!==true;if(grp){")
r(",k:setG,",",k:setG,t:setT,")
i=s.index('id="gc"');a=s.rindex("<button",0,i);b=s.index("</button>",i)+9;print(s[a:b]);s=s[:b]+'<button id="gt" aria-pressed="false">Trident (T)</button>'+s[b:]
open("page_new_trident.html","w",encoding="utf8").write(s)
t=s.replace("function group(){","window.X={go:n=>go(ix(n)),tr:()=>traced().filter(t=>[12,18,19,14,17].includes(t.q.line)).map(t=>[t.q.line,t.q.view,!!t.own,t.p]),st:()=>!!G.state[f],lid:()=>{setT();setT()}};function group(){",1)
open("_test/page.html","w",encoding="utf8").write(t);open("detect/p.js","w",encoding="utf8").write(s[s.rindex("<script>")+8:s.rindex("</script>")])
