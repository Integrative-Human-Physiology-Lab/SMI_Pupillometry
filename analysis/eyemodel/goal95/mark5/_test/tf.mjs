import {spawn} from 'child_process';import fs from 'fs';
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port=9333','--user-data-dir='+process.cwd().replace(/\\/g,'/')+'/_prof','--window-size=1600,950','http://127.0.0.1:8766/'],{stdio:'ignore'});
const w=t=>new Promise(r=>setTimeout(r,t));let u;for(let i=0;i<40&&!u;i++){await w(300);try{u=(await(await fetch('http://127.0.0.1:9333/json')).json()).find(q=>q.type==='page')?.webSocketDebuggerUrl}catch{}}
const ws=new WebSocket(u);await new Promise(r=>ws.onopen=r);let n=0;const W={};ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id)W[m.id](m)};
const c=(method,params={})=>new Promise(r=>{W[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});await c('Runtime.enable');await w(3500);

const ev=async e=>{const r=(await c('Runtime.evaluate',{expression:e,returnByValue:true}));if(r.result.exceptionDetails)console.log('ERR',e.slice(0,60),r.result.exceptionDetails.exception?.description);return r.result.result.value};

const key=async k=>{for(const t of['keyDown','keyUp'])await c('Input.dispatchKeyEvent',{type:t,key:k,code:'Key'+k.toUpperCase(),windowsVirtualKeyCode:k.toUpperCase().charCodeAt(0)});await w(300)};
const shot=async n=>{await w(700);fs.writeFileSync(n,Buffer.from((await c('Page.captureScreenshot',{format:'png'})).result.data,'base64'))};
await ev("if(document.getElementById('kt').checked)document.getElementById('kt').click()");await ev('X.go(42616)');await w(400);const st=async n=>console.log(n,await ev('X.st()'));for(const [f,k,t] of[[42615,26,0],[42624,42,4],[42644,26,0],[42619,0,0],[42610,30,3],[42650,60,20]]){await ev('X.go('+f+')');await ev('X.set('+k+','+t+')');await w(250);console.log(f-42608,await ev('X.st()'));await shot('f'+f+'.png')}for(const k of '123456'){await key(k);console.log(k,await ev('X.st()'))}await key('o');await key('p');console.log('o p',await ev('X.st()'));ch.kill();process.exit(0)