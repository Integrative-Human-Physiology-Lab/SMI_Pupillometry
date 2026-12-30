# two layers on clip 1 (frame N = 49992+N), then compare its dark layer with clip 2's
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/twolayer_view.py").read().replace("42608","49992").replace("f=16 if 16 in fr else 9","f=q['show']").replace("f0=11 if 11 in fr else 13","f0=q['show']")
a=s.index("G={");b=s.index("\n",a)
box="iris=(125,690,90,90),lash=(290,500,170,80),roi=(270,560,310,210)"
s=s[:a]+"G={'c1a':dict(fr=[4,8,12,16,20,23],show=12,%s),'c1b':dict(fr=[40,42,44,46,49,52,56],show=46,%s)}"%(box,box)+s[b:]
s=s.replace("    z=fit(fr,.8)","    print(g,'eye',{f:eye[f].tolist() for f in fr},'lashes',{f:lid[f].tolist() for f in fr})\n    for f in fr:\n        t=[x for x in fr if x!=f];p,y,ok=err(fit(t,1,False),f,1,False);e0=100*np.abs(p-y)[ok].mean();p,y,ok=err(fit(t,.8),f,.8);print('  hold out',f,'eye only %.2f, with dark layer %.2f'%(e0,100*np.abs(p-y)[ok].mean()),flush=True)\n    z=fit(fr,.8)",1)
exec(s)
