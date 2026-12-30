"""How much a real lash and the real lid turn as the lid drops: side camera (400059, 79 deg from the front, temple side) of one Multiface person (5372021), marks placed BY EYE on 12 frames (about 2-3 px). Head motion removed with the nose skin.
marks per frame: lid edge (where the lashes leave), tip of one long lash followed through the blink, point ~28 px along the lash bundle near the root, point on the front face of the lid above the edge.
python -I lash_swing.py <MULTIFACE_blink folder> -> photos_5372021/lash_swing.png, .csv"""
import sys,glob,cv2,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M=sys.argv[1]; PX=7714/1062.
K={30:((824,902),(893,922),(854,933),(834,860)),32:((839,884),(902,903),(857,903),(832,835)),33:((843,845),(915,834),(869,860),(830,818)),57:((820,794),(875,756),(845,797),(809,776)),110:((834,834),(900,808),(860,843),(826,815)),111:((840,847),(905,826),(866,858),(831,827)),112:((844,875),(918,875),(868,890),(836,837)),113:((843,885),(916,896),(865,905),(836,837)),114:((844,865),(918,865),(870,880),(831,829)),115:((841,845),(912,834),(866,858),(831,824)),116:((839,840),(907,823),(867,850),(828,819)),118:((837,836),(903,812),(864,844),(827,814))}
P=sorted(glob.glob(M+"/photos_5372021/**/400059/*.png",recursive=True)); im={k:cv2.imread(P[k-1]) for k in K}
g=lambda a:cv2.GaussianBlur(cv2.cvtColor(a[880:1080,880:1080],cv2.COLOR_BGR2GRAY),(0,0),2).astype(np.float32); R=g(im[57]); out=[]; T=[]
for k,m in sorted(K.items(),key=lambda q:q[1][0][1]):
    W=np.eye(2,3,dtype=np.float32); cc,W=cv2.findTransformECC(R,g(im[k]),W,cv2.MOTION_EUCLIDEAN,(3,300,1e-6)); A=W[:,:2].astype(float); t=W[:,2]          # frame 57 -> frame k
    q=np.array(m,float)-880; h=(q-t)@A+880; roll=np.degrees(np.arctan2(A[1,0],A[0,0])); a=lambda v:np.degrees(np.arctan2(-v[1],v[0])); e,L,b,f=h
    out.append([k,e[1],e[0],a(L-e),a(b-e),a(f-e),roll,cc,np.hypot(*(L-e))])
    B=cv2.convertScaleAbs(im[k],alpha=1.7,beta=10); I=cv2.resize(B[740:1010,700:1060],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); s=lambda p:(int((p[0]-700)*2),int((p[1]-740)*2))
    for p,c in((m[1],(255,255,0)),(m[2],(0,140,255)),(m[3],(80,255,80))): cv2.line(I,s(m[0]),s(p),c,2,cv2.LINE_AA)
    cv2.circle(I,s(m[0]),4,(0,0,255),-1); T.append(cv2.putText(I,"frame %d"%k,(8,525),0,1,(0,255,255),2))
O=np.array(out); o=O[0]; d=(O[:,1]-o[1])/PX
print("frame drop_mm forward_mm | lash chord, lash root, lid face (deg up from straight ahead) | turned since open: lash, root, face | head roll, match, lash length mm")
for x,dd in zip(O,d): print("%4d %6.1f %6.1f | %6.0f %6.0f %6.0f | %6.0f %6.0f %6.0f | %5.1f %.3f %.1f"%(x[0],dd,(x[2]-o[2])/PX,*x[3:6],*(o[3:6]-x[3:6]),x[6],x[7],x[8]/PX))
f=[np.polyfit(d,o[j]-O[:,j],1)[0] for j in(3,4,5)]; print("deg per mm of drop: lash %.1f, root %.1f, lid face %.1f | pure turn on a 13.4 mm ball %.1f"%(*f,np.degrees(1/13.36)))
np.savetxt(M+"/photos_5372021/lash_swing.csv",np.c_[O,d],delimiter=",",fmt="%.2f",header="frame,edge_y,edge_x,lash_deg,root_deg,face_deg,head_roll,match,lash_px,drop_mm",comments="")
cv2.imwrite(M+"/photos_5372021/lash_swing_marks.png",np.vstack([np.hstack(T[i:i+4]) for i in(0,4,8)]))
