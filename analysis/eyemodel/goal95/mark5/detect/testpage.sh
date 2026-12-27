# build, syntax check, run the page on port 8766 and take pictures: sh detect/testpage.sh
PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
$PY -W ignore detect/patch_ko.py >/dev/null && node --check detect/p.js || exit 1
$PY - <<'P'
p=open("page_new_ko.html",encoding="utf8").read()
open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n)),set:(k,t)=>{ki=k;ti=t;kOn=tOn=true;grp=2;phKey='';ui()},ks:()=>{const T=throwS(lash()),n=PG(lash()),c=(a,b)=>n.slice(a,b),h=q=>q.length?q.map(z=>z.h[z.h.length-1].toFixed(1)).join('/')+' up '+q[0].up:'-',k=tOn?3:0;return 'moves '+KM+' | T '+h(c(0,k))+' | K '+h(c(k,99)).slice(-22)+' | slider bottom '+$('h1').value+' text '+$('hv1').textContent+' lamp '+$('hvu').textContent},st:()=>[kOn,tOn,ki,ti,KPO.length,TPO.length,KPO[ki].t,TPO[ti].t].join('|')};function group(){",1))
P
for i in $(seq 1 20); do curl -s -m 2 -o /dev/null http://127.0.0.1:8766/ || break; sleep 4; done
( cd _test && timeout 60 $PY server.py > srv.log 2>&1 & ); sleep 3; (cd _test; timeout 55 node ${1:-tf.mjs})
