import {spawn} from 'child_process';import fs from 'fs';
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port=9333','--user-data-dir='+process.cwd().replace(/\\/g,'/')+'/_prof','--window-size=1600,950','http://127.0.0.1:8766/'],{stdio:'ignore'});
const w=t=>new Promise(r=>setTimeout(r,t));let u;for(let i=0;i<40&&!u;i++){await w(300);try{u=(await(await fetch('http://127.0.0.1:9333/json')).json()).find(q=>q.type==='page')?.webSocketDebuggerUrl}catch{}}
const ws=new WebSocket(u);await new Promise(r=>ws.onopen=r);let n=0;const W={};ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id)W[m.id](m);else if(/exception|entryAdded/i.test(m.method))console.log('ERR',JSON.stringify(m.params).slice(0,500))};
const c=(method,params={})=>new Promise(r=>{W[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});await c('Runtime.enable');await c('Log.enable');await w(1500);
const ev=async e=>(await c('Runtime.evaluate',{expression:e,returnByValue:true})).result.result.value;
const ms=(type,x,y,b='left')=>c('Input.dispatchMouseEvent',{type,x,y,button:type==='mouseMoved'?'none':b,buttons:type==='mouseReleased'?0:b==='left'?1:2,clickCount:1});
const stroke=async(P,b)=>{await ms('mousePressed',...P[0],b);for(let i=1;i<P.length;i++)for(let j=1;j<=8;j++)await c('Input.dispatchMouseEvent',{type:'mouseMoved',x:P[i-1][0]+(P[i][0]-P[i-1][0])*j/8,y:P[i-1][1]+(P[i][1]-P[i-1][1])*j/8,buttons:b==='right'?2:1});await ms('mouseReleased',...P.at(-1),b);await w(120)};
const key=async(k,code,vk,mod=0)=>{for(const type of['keyDown','keyUp'])await c('Input.dispatchKeyEvent',{type,key:k,code,windowsVirtualKeyCode:vk,modifiers:mod});await w(120)};
const say=async t=>console.log(t,'|',await ev("document.getElementById('tag').textContent+' | '+say.textContent+' | '+st.textContent+' | '+[...document.querySelectorAll('#list button')].map(b=>b.innerText.replace(/\\n/g,' ')).join(' ; ')+' | paths '+document.querySelectorAll('#g path').length"));
const shot=async f=>fs.writeFileSync(f,Buffer.from((await c('Page.captureScreenshot',{format:'png'})).result.data,'base64'));

await ev("location.hash='42719'");await c('Page.reload');await w(1800);
await key('b','KeyB',66);for(let i=0;i<6;i++)await key('ArrowDown','ArrowDown',40);await w(500);
await say('split');console.log(await ev("tag2.textContent+' '+pic.className"));
await key('l','KeyL',76);await stroke([[850,300],[870,380],[900,440]]);await say('drawn right');
await key('l','KeyL',76);await stroke([[150,300],[170,380],[200,440]]);await say('drawn left');
await c('Input.dispatchMouseEvent',{type:'mouseWheel',x:900,y:400,deltaX:0,deltaY:-200});await w(200);
console.log(await ev("getComputedStyle(document.getElementById('in')).transform===getComputedStyle(in2).transform"));
await ms('mouseMoved',900,420);await w(200);await shot('sp1.png');
await key('b','KeyB',66);await w(300);await say('single');console.log(await ev("ly.children.length+' '+ly2.children.length+' '+getComputedStyle(w2).display"));
console.log(fs.readFileSync('marks.json','utf8').replace(/\],\[[^\]]*/g,'').slice(0,600));
await c('Browser.close');ch.kill();process.exit(0);