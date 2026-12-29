// White-box H.264 decoder for the lab recorder: Baseline, CAVLC, progressive, one slice per frame, one reference, 4x4 transform, luma only (colour planes are constant).
// Writes for every frame what a normal decoder hides: copy vectors, block modes, step size, stored numbers, prediction, picture before edge smoothing, final picture, bits per macroblock.
// usage: wb264 in.h264 outprefix first count | wb264 in.h264 outprefix @list.txt 0 (frame numbers, ascending); prefix.crc = checksum of every frame (1080 rows)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <string>
using namespace std; typedef uint8_t u8; typedef int16_t i16;
static int W,H,MW,MH;
static void die(const char*m,int a=0,int b=0){fprintf(stderr,"FAIL %s %d %d\n",m,a,b);exit(2);}
struct Bits{const u8*p;long n,pos,end;
 int u1(){int b=pos<n*8?(p[pos>>3]>>(7-(pos&7)))&1:0;pos++;return b;}
 unsigned u(int k){unsigned v=0;while(k--)v=v*2+u1();return v;}
 unsigned ue(){int z=0;while(!u1()){if(++z>31)die("ue");}return (1u<<z)-1+u(z);}
 int se(){unsigned k=ue();return k&1?(int)((k+1)/2):-(int)(k/2);}
 bool more(){return pos<end;}
 void setend(){long e=n*8-1;while(e>=0&&!((p[e>>3]>>(7-(e&7)))&1))e--;end=e;}};
static const u8 ctL[4][68]={{1,0,0,0,6,2,0,0,8,6,3,0,9,8,7,5,10,9,8,6,11,10,9,7,13,11,10,8,13,13,11,9,13,13,13,10,14,14,13,11,14,14,14,13,15,15,14,14,15,15,15,14,16,15,15,15,16,16,16,15,16,16,16,16,16,16,16,16},
{2,0,0,0,6,2,0,0,6,5,3,0,7,6,6,4,8,6,6,4,8,7,7,5,9,8,8,6,11,9,9,6,11,11,11,7,12,11,11,9,12,12,12,11,12,12,12,11,13,13,13,12,13,13,13,13,13,14,13,13,14,14,14,13,14,14,14,14},
{4,0,0,0,6,4,0,0,6,5,4,0,6,5,5,4,7,5,5,4,7,5,5,4,7,6,6,4,7,6,6,4,8,7,7,5,8,8,7,6,9,8,8,7,9,9,8,8,9,9,9,8,10,9,9,9,10,10,10,10,10,10,10,10,10,10,10,10},
{6,0,0,0,6,6,0,0,6,6,6,0,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6}};
static const u8 ctB[4][68]={{1,0,0,0,5,1,0,0,7,4,1,0,7,6,5,3,7,6,5,3,7,6,5,4,15,6,5,4,11,14,5,4,8,10,13,4,15,14,9,4,11,10,13,12,15,14,9,12,11,10,13,8,15,1,9,12,11,14,13,8,7,10,9,12,4,6,5,8},
{3,0,0,0,11,2,0,0,7,7,3,0,7,10,9,5,7,6,5,4,4,6,5,6,7,6,5,8,15,6,5,4,11,14,13,4,15,10,9,4,11,14,13,12,8,10,9,8,15,14,13,12,11,10,9,12,7,11,6,8,9,8,10,1,7,6,5,4},
{15,0,0,0,15,14,0,0,11,15,13,0,8,12,14,12,15,10,11,11,11,8,9,10,9,14,13,9,8,10,9,8,15,14,13,13,11,14,10,12,15,10,13,12,11,14,9,12,8,10,13,8,13,7,9,12,9,12,11,10,5,8,7,6,1,4,3,2},
{3,0,0,0,0,1,0,0,4,5,6,0,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}};
static const u8 cdL[20]={2,0,0,0,6,1,0,0,6,6,3,0,6,7,7,6,6,8,8,7},cdB[20]={1,0,0,0,7,1,0,0,4,6,1,0,3,3,2,5,2,3,2,0};
static const u8 tzL[15][16]={{1,3,3,4,4,5,5,6,6,7,7,8,8,9,9,9},{3,3,3,3,3,4,4,4,4,5,5,6,6,6,6},{4,3,3,3,4,4,3,3,4,5,5,6,5,6},{5,3,4,4,3,3,3,4,3,4,5,5,5},{4,4,4,3,3,3,3,3,4,5,4,5},{6,5,3,3,3,3,3,3,4,3,6},{6,5,3,3,3,2,3,4,3,6},{6,4,5,3,2,2,3,3,6},{6,6,4,2,2,3,2,5},{5,5,3,2,2,2,4},{4,4,3,3,1,3},{4,4,2,1,3},{3,3,1,2},{2,2,1},{1,1}};
static const u8 tzB[15][16]={{1,3,2,3,2,3,2,3,2,3,2,3,2,3,2,1},{7,6,5,4,3,5,4,3,2,3,2,3,2,1,0},{5,7,6,5,4,3,4,3,2,3,2,1,1,0},{3,7,5,4,6,5,4,3,3,2,2,1,0},{5,4,3,7,6,5,4,3,2,1,1,0},{1,1,7,6,5,4,3,2,1,1,0},{1,1,5,4,3,3,2,1,1,0},{1,1,1,3,3,2,2,1,0},{1,0,1,3,2,1,1,1},{1,0,1,3,2,1,1},{0,1,1,2,1,3},{0,1,1,1,1},{0,1,1,1},{0,1,1},{0,1}};
static const u8 czL[3][4]={{1,2,3,3},{1,2,2,0},{1,1,0,0}},czB[3][4]={{1,1,1,0},{1,1,0,0},{1,0,0,0}};
static const u8 rbL[7][16]={{1,1},{1,2,2},{2,2,2,2},{2,2,2,3,3},{2,2,3,3,3,3},{2,3,3,3,3,3,3},{3,3,3,3,3,3,3,4,5,6,7,8,9,10,11}},rbB[7][16]={{1,0},{1,1,0},{3,2,1,0},{3,2,1,1,0},{3,2,3,2,1,0},{3,0,1,3,2,5,4},{7,6,5,4,3,2,1,1,1,1,1,1,1,1,1}};
static const u8 cbI[48]={47,31,15,0,23,27,29,30,7,11,13,14,39,43,45,46,16,3,5,10,12,19,21,26,28,35,37,42,44,1,2,4,8,17,18,20,24,6,9,22,25,32,33,34,36,40,38,41};
static const u8 cbP[48]={0,16,1,2,4,8,32,3,5,10,12,15,47,7,11,13,14,6,9,31,35,37,42,44,33,34,36,40,39,43,45,46,17,18,20,24,19,21,26,28,23,27,29,30,22,25,38,41};
static const int ZZ[16]={0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15},BX[16]={0,1,0,1,2,3,2,3,0,1,0,1,2,3,2,3},BY[16]={0,0,1,1,0,0,1,1,2,2,3,3,2,2,3,3};
static int ZI[4][4]; // y,x -> block order
static const int LV[6][3]={{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
static const u8 AL[52]={0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,32,36,40,45,50,56,63,71,80,90,101,113,127,144,162,182,203,226,255,255};
static const u8 BE[52]={0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15,16,16,17,17,18,18};
static const u8 T0[52][3]={{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,2},{1,1,2},{1,1,2},{1,1,2},{1,2,3},{1,2,3},{2,2,3},{2,2,4},{2,3,4},{2,3,4},{3,3,5},{3,4,6},{3,4,6},{4,5,7},{4,5,8},{4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},{8,11,16},{9,12,18},{10,13,20},{11,15,23},{13,17,25}};
static int vlc(Bits&b,const u8*L,const u8*C,int n){int c=0;for(int l=1;l<=16;l++){c=c*2+b.u1();for(int i=0;i<n;i++)if(L[i]==l&&C[i]==c)return i;}die("vlc",(int)b.pos,n);return 0;}
static int resid(Bits&b,int nC,int maxc,int*out){ // out in scan order, returns number of non-zero
 memset(out,0,sizeof(int)*16);int k=nC<0?vlc(b,cdL,cdB,20):vlc(b,ctL[nC<2?0:nC<4?1:nC<8?2:3],ctB[nC<2?0:nC<4?1:nC<8?2:3],68);int tot=k>>2,t1=k&3;if(!tot)return 0;int lv[16],sl=tot>10&&t1<3;
 for(int i=0;i<tot;i++){if(i<t1){lv[i]=1-2*b.u1();continue;}
  int pre=0;while(!b.u1())if(++pre>30)die("prefix");int lc=min(15,pre)<<sl,sz=sl;if(pre==14&&!sl)sz=4;if(pre>=15)sz=pre-3;if(sz)lc+=b.u(sz);if(pre>=15&&!sl)lc+=15;if(pre>=16)lc+=(1<<(pre-3))-4096;if(i==t1&&t1<3)lc+=2;lv[i]=lc&1?(-lc-1)>>1:(lc+2)>>1;if(!sl)sl=1;if(abs(lv[i])>(3<<(sl-1))&&sl<6)sl++;}
 int z=0;if(tot<maxc)z=nC<0?vlc(b,czL[tot-1],czB[tot-1],4):vlc(b,tzL[tot-1],tzB[tot-1],16);int p=tot-1+z;
 for(int i=0;i<tot;i++){out[p]=lv[i];if(i==tot-1)break;int r=0;if(z>0){int q=min(z,7)-1;r=vlc(b,rbL[q],rbB[q],16);z-=r;}p-=1+r;}return tot;}
struct Fr{vector<u8> y;};
static vector<u8> cur,pred,refp,pre; static vector<i16> lev,mv; static vector<u8> mbt,qpm,nz,imode,bi; static vector<signed char> rf; static vector<u8> nzc[2]; static vector<unsigned short> bitsmb;
static inline int cl(int v){return v<0?0:v>255?255:v;}
static inline int R(int x,int y){x=x<0?0:x>=W?W-1:x;y=y<0?0:y>=H?H-1:y;return refp[y*W+x];}
static inline int h1(int x,int y){return R(x-2,y)-5*R(x-1,y)+20*R(x,y)+20*R(x+1,y)-5*R(x+2,y)+R(x+3,y);}
static inline int v1(int x,int y){return R(x,y-2)-5*R(x,y-1)+20*R(x,y)+20*R(x,y+1)-5*R(x,y+2)+R(x,y+3);}
static inline int hh(int x,int y){return cl((h1(x,y)+16)>>5);} static inline int vv(int x,int y){return cl((v1(x,y)+16)>>5);}
static inline int jj(int x,int y){return cl((h1(x,y-2)-5*h1(x,y-1)+20*h1(x,y)+20*h1(x,y+1)-5*h1(x,y+2)+h1(x,y+3)+512)>>10);}
static int interp(int x,int y,int f){
#define A2(a,b) (((a)+(b)+1)>>1)
 switch(f){case 0:return R(x,y);case 1:return A2(R(x,y),hh(x,y));case 2:return hh(x,y);case 3:return A2(hh(x,y),R(x+1,y));case 4:return A2(R(x,y),vv(x,y));case 8:return vv(x,y);case 12:return A2(vv(x,y),R(x,y+1));
 case 5:return A2(hh(x,y),vv(x,y));case 7:return A2(hh(x,y),vv(x+1,y));case 13:return A2(vv(x,y),hh(x,y+1));case 15:return A2(hh(x,y+1),vv(x+1,y));case 6:return A2(hh(x,y),jj(x,y));case 14:return A2(jj(x,y),hh(x,y+1));case 9:return A2(vv(x,y),jj(x,y));case 11:return A2(jj(x,y),vv(x+1,y));default:return jj(x,y);}}
static void mc(int bx,int by,int w,int h,int mx,int my){int f=(my&3)*4+(mx&3);for(int y=by*4;y<(by+h)*4;y++)for(int x=bx*4;x<(bx+w)*4;x++)pred[y*W+x]=interp(x+(mx>>2),y+(my>>2),f);}
static void idct(int*d,int X,int Y){int t[16];for(int i=0;i<4;i++){int*s=d+i*4;int a=s[0]+s[2],b=s[0]-s[2],c=(s[1]>>1)-s[3],e=s[1]+(s[3]>>1);t[i*4]=a+e;t[i*4+1]=b+c;t[i*4+2]=b-c;t[i*4+3]=a-e;}
 for(int i=0;i<4;i++){int a=t[i]+t[8+i],b=t[i]-t[8+i],c=(t[4+i]>>1)-t[12+i],e=t[4+i]+(t[12+i]>>1);int r[4]={a+e,b+c,b-c,a-e};for(int k=0;k<4;k++){int q=(Y+k)*W+X+i;cur[q]=cl(pred[q]+((r[k]+32)>>6));}}}
static void deq(int*l,int*d,int qp,bool dc){for(int i=0;i<16;i++){int y=i>>2,x=i&3,c=(x&1)&&(y&1)?1:(x&1)||(y&1)?2:0;d[i]=i==0&&dc?d[0]:(l[i]*LV[qp%6][c])<<(qp/6);}}
static void copyp(int X,int Y,int n){for(int y=0;y<n;y++)memcpy(&cur[(Y+y)*W+X],&pred[(Y+y)*W+X],n);}
static void i4(int X,int Y,int m,bool L,bool T,bool TR,bool TL){int t[8],l[4],q=0;u8*c=&cur[0];if(T){for(int i=0;i<4;i++)t[i]=c[(Y-1)*W+X+i];for(int i=4;i<8;i++)t[i]=TR?c[(Y-1)*W+X+i]:t[3];}if(L)for(int i=0;i<4;i++)l[i]=c[(Y+i)*W+X-1];if(TL)q=c[(Y-1)*W+X-1];
 int e[9];if(L&&T&&TL){for(int i=0;i<4;i++){e[3-i]=l[i];e[5+i]=t[i];}e[4]=q;}
 #define P(x,y) pred[(Y+(y))*W+X+(x)]
 #define F3(a,b,c) (((a)+2*(b)+(c)+2)>>2)
 for(int y=0;y<4;y++)for(int x=0;x<4;x++){int v=0;switch(m){
  case 0:v=t[x];break;case 1:v=l[y];break;
  case 2:{int s=0;if(T)for(int i=0;i<4;i++)s+=t[i];if(L)for(int i=0;i<4;i++)s+=l[i];v=T&&L?(s+4)>>3:T||L?(s+2)>>2:128;}break;
  case 3:v=x==3&&y==3?(t[6]+3*t[7]+2)>>2:F3(t[x+y],t[x+y+1],t[x+y+2]);break;
  case 4:v=F3(e[4+x-y-1],e[4+x-y],e[4+x-y+1]);break;
  case 5:{int z=2*x-y;if(z>=0){int k=4+x-(y>>1);v=z&1?F3(e[k-1],e[k],e[k+1]):(e[k]+e[k+1]+1)>>1;}else if(z==-1)v=F3(l[0],q,t[0]);else v=F3(e[4-y],e[4-y+1],e[4-y+2]);}break;
  case 6:{int z=2*y-x;if(z>=0){int k=4-(y-(x>>1));v=z&1?F3(e[k-1],e[k],e[k+1]):(e[k]+e[k-1]+1)>>1;}else if(z==-1)v=F3(l[0],q,t[0]);else v=F3(e[4+x],e[4+x-1],e[4+x-2]);}break;
  case 7:{int k=x+(y>>1);v=y&1?F3(t[k],t[k+1],t[k+2]):(t[k]+t[k+1]+1)>>1;}break;
  case 8:{int z=x+2*y,k=y+(x>>1);v=z>5?l[3]:z==5?(l[2]+3*l[3]+2)>>2:z&1?F3(l[k],l[k+1],l[k+2]):(l[k]+l[k+1]+1)>>1;}break;default:die("i4 mode",m);}
  P(x,y)=v;}}
static void pr16(int X,int Y,int m,bool L,bool T){u8*c=&cur[0];int dc=128;if(m==2){int s=0;if(T)for(int i=0;i<16;i++)s+=c[(Y-1)*W+X+i];if(L)for(int i=0;i<16;i++)s+=c[(Y+i)*W+X-1];dc=T&&L?(s+16)>>5:T||L?(s+8)>>4:128;}
 int a=0,b=0,k=0;if(m==3){int h=0,v=0;for(int i=0;i<8;i++){h+=(i+1)*(c[(Y-1)*W+X+8+i]-c[(Y-1)*W+X+6-i]);v+=(i+1)*(c[(Y+8+i)*W+X-1]-c[(Y+6-i)*W+X-1]);}b=(5*h+32)>>6;k=(5*v+32)>>6;a=16*(c[(Y+15)*W+X-1]+c[(Y-1)*W+X+15]);}
 for(int y=0;y<16;y++)for(int x=0;x<16;x++)P(x,y)=m==0?c[(Y-1)*W+X+x]:m==1?c[(Y+y)*W+X-1]:m==2?dc:cl((a+b*(x-7)+k*(y-7)+16)>>5);}
static vector<u8> dn; // macroblock already decoded in this frame
static int nCof(int x,int y){bool a=x>0&&dn[(y>>2)*MW+((x-1)>>2)],b=y>0&&dn[((y-1)>>2)*MW+(x>>2)];int s=4*MW,A=a?nz[y*s+x-1]:0,B=b?nz[(y-1)*s+x]:0;return a&&b?(A+B+1)>>1:a?A:b?B:0;}
static int nCch(int c,int x,int y){bool a=x>0&&dn[(y>>1)*MW+((x-1)>>1)],b=y>0&&dn[((y-1)>>1)*MW+(x>>1)];int s=2*MW,A=a?nzc[c][y*s+x-1]:0,B=b?nzc[c][(y-1)*s+x]:0;return a&&b?(A+B+1)>>1:a?A:b?B:0;}
static int CX,CY; // current macroblock
struct NB{int r,x,y;};
static NB nb(int x,int y,int ci){NB n={-2,0,0};if(x<0||y<0||x>=4*MW)return n;int mx=x>>2,my=y>>2;if(mx==CX&&my==CY){if(ZI[y&3][x&3]>=ci)return n;}else if(my>CY||(my==CY&&mx>CX)||!dn[my*MW+mx])return n;int k=y*4*MW+x;n.r=rf[k];if(n.r==0){n.x=mv[k*2];n.y=mv[k*2+1];}return n;}
static int med(int a,int b,int c){return max(min(a,b),min(max(a,b),c));}
static void mvp(int x,int y,int w,int dir,int&px,int&py){int ci=ZI[y&3][x&3];NB A=nb(x-1,y,ci),B=nb(x,y-1,ci),C=nb(x+w,y-1,ci);if(C.r==-2)C=nb(x-1,y-1,ci);
 if(dir==1&&B.r==0){px=B.x;py=B.y;return;}if(dir==2&&A.r==0){px=A.x;py=A.y;return;}if(dir==3&&C.r==0){px=C.x;py=C.y;return;}
 if(B.r==-2&&C.r==-2&&A.r!=-2){B=A;C=A;}int n=(A.r==0)+(B.r==0)+(C.r==0);if(n==1){NB q=A.r==0?A:B.r==0?B:C;px=q.x;py=q.y;}else{px=med(A.x,B.x,C.x);py=med(A.y,B.y,C.y);}}
static void setmv(int x,int y,int w,int h,int mx,int my){for(int j=y;j<y+h;j++)for(int i=x;i<x+w;i++){int k=j*4*MW+i;mv[k*2]=mx;mv[k*2+1]=my;rf[k]=0;}mc(x,y,w,h,mx,my);}
static void part(Bits&b,int x,int y,int w,int h,int dir){int px,py;mvp(x,y,w,dir,px,py);int dx=b.se(),dy=b.se();setmv(x,y,w,h,px+dx,py+dy);}
static void mbres(Bits&b,int mbi,int cbp,int qp,bool is16){int s=4*MW,l[16],d[16],dcv[16]={0},rast[16];
 if(is16){resid(b,nCof(CX*4,CY*4),16,l);int m[16]={0},t[16];for(int i=0;i<16;i++)m[ZZ[i]]=l[i];for(int i=0;i<16;i++)rast[i]=m[i];
  for(int i=0;i<4;i++){int*q=m+i*4;int a=q[0]+q[1],c=q[0]-q[1],e=q[2]+q[3],f=q[2]-q[3];t[i*4]=a+e;t[i*4+1]=a-e;t[i*4+2]=c-f;t[i*4+3]=c+f;}
  for(int i=0;i<4;i++){int a=t[i]+t[4+i],c=t[i]-t[4+i],e=t[8+i]+t[12+i],f=t[8+i]-t[12+i];int r[4]={a+e,a-e,c-f,c+f};for(int k=0;k<4;k++){int v=16*LV[qp%6][0];dcv[k*4+i]=qp>=36?(r[k]*v)<<(qp/6-6):(r[k]*v+(1<<(5-qp/6)))>>(6-qp/6);}}}
 for(int i=0;i<16;i++){int x=CX*4+BX[i],y=CY*4+BY[i],k=y*s+x;if(!is16&&mbt[mbi]==1){ // intra 4x4 predicted block by block
   bool L=x>0,T=y>0,TL=x>0&&y>0,TR;int xx=x&3,yy=y&3;if(yy==0)TR=T&&(xx<3||(CX+1<MW));else TR=xx<3&&ZI[yy-1][xx+1]<i;if(yy==0&&xx==3)TR=T&&CX+1<MW;i4(x*4,y*4,imode[k],L,T,TR,TL);}
  int n=0,r[16]={0};if(cbp>>(i>>2)&1){n=resid(b,nCof(x,y),is16?15:16,l);if(is16)for(int j=0;j<15;j++)r[ZZ[j+1]]=l[j];else for(int j=0;j<16;j++)r[ZZ[j]]=l[j];}
  nz[k]=n;if(is16){d[0]=dcv[BY[i]*4+BX[i]];deq(r,d,qp,true);r[0]=rast[BY[i]*4+BX[i]];}else deq(r,d,qp,false);for(int j=0;j<16;j++)lev[k*16+j]=r[j];
  bool any=false;for(int j=0;j<16;j++)any|=d[j]!=0;bool now=!is16&&mbt[mbi]==1;if(any)idct(d,x*4,y*4);else copyp(x*4,y*4,4);(void)now;}
 if(cbp>>4){for(int c=0;c<2;c++)resid(b,-1,4,l);}
 for(int c=0;c<2;c++)for(int i=0;i<4;i++){int x=CX*2+(i&1),y=CY*2+(i>>1);nzc[c][y*2*MW+x]=(cbp>>4)==2?resid(b,nCch(c,x,y),15,l):0;}}
static void mb(Bits&b,int mbi,bool Ps,int&qp){CX=mbi%MW;CY=mbi/MW;dn[mbi]=1;int s=4*MW,t=b.ue();bool intra=!Ps||t>=5;if(Ps&&intra)t-=5;int x0=CX*4,y0=CY*4;
 for(int j=0;j<4;j++)for(int i=0;i<4;i++){int k=(y0+j)*s+x0+i;rf[k]=-1;mv[k*2]=mv[k*2+1]=0;imode[k]=2;nz[k]=0;}
 if(!intra){mbt[mbi]=10+t;if(t==0)part(b,x0,y0,4,4,0);else if(t==1){part(b,x0,y0,4,2,1);part(b,x0,y0+2,4,2,2);}else if(t==2){part(b,x0,y0,2,4,2);part(b,x0+2,y0,2,4,3);}
  else{int st[4];for(int i=0;i<4;i++){st[i]=b.ue();if(st[i]>3)die("sub",st[i]);}for(int i=0;i<4;i++){int x=x0+(i&1)*2,y=y0+(i>>1)*2;if(st[i]==0)part(b,x,y,2,2,0);else if(st[i]==1){part(b,x,y,2,1,0);part(b,x,y+1,2,1,0);}else if(st[i]==2){part(b,x,y,1,2,0);part(b,x+1,y,1,2,0);}else for(int j=0;j<4;j++)part(b,x+(j&1),y+(j>>1),1,1,0);}}
  int cbp=cbP[b.ue()];if(cbp)qp=(qp+b.se()+52)%52;qpm[mbi]=qp;mbres(b,mbi,cbp,qp,false);dn[mbi]=1;return;}
 if(t==25){mbt[mbi]=3;while(b.pos&7)b.u1();for(int y=0;y<16;y++)for(int x=0;x<16;x++){int v=b.u(8);cur[(y0*4+y)*W+x0*4+x]=pred[(y0*4+y)*W+x0*4+x]=v;}b.pos+=128*8;for(int j=0;j<4;j++)for(int i=0;i<4;i++)nz[(y0+j)*s+x0+i]=16;for(int c=0;c<2;c++)for(int i=0;i<4;i++)nzc[c][(CY*2+(i>>1))*2*MW+CX*2+(i&1)]=16;qpm[mbi]=0;dn[mbi]=1;return;}
 if(t==0){mbt[mbi]=1;for(int i=0;i<16;i++){int x=x0+BX[i],y=y0+BY[i],k=y*s+x;int p=2;if(x>0&&y>0)p=min(imode[k-1],imode[k-s]);if(!b.u1()){int r=b.u(3);p=r<p?r:r+1;}imode[k]=p;}
  b.ue();int cbp=cbI[b.ue()];if(cbp)qp=(qp+b.se()+52)%52;qpm[mbi]=qp;mbres(b,mbi,cbp,qp,false);}
 else{t--;mbt[mbi]=2;b.ue();int cbp=(t>=12?15:0)|((t/4)%3)<<4;qp=(qp+b.se()+52)%52;qpm[mbi]=qp;pr16(x0*4,y0*4,t%4,CX>0,CY>0);mbres(b,mbi,cbp,qp,true);}
 dn[mbi]=1;}
static void edge(u8*p,int st,int bS,int qp){int a=AL[qp],be=BE[qp];int p0=p[-st],p1=p[-2*st],p2=p[-3*st],p3=p[-4*st],q0=p[0],q1=p[st],q2=p[2*st],q3=p[3*st];if(abs(p0-q0)>=a||abs(p1-p0)>=be||abs(q1-q0)>=be)return;int ap=abs(p2-p0),aq=abs(q2-q0);
 if(bS<4){int t0=T0[qp][bS-1],tc=t0+(ap<be)+(aq<be),d=max(-tc,min(tc,(((q0-p0)<<2)+(p1-q1)+4)>>3));p[-st]=cl(p0+d);p[0]=cl(q0-d);if(ap<be)p[-2*st]=p1+max(-t0,min(t0,(p2+((p0+q0+1)>>1)-(p1<<1))>>1));if(aq<be)p[st]=q1+max(-t0,min(t0,(q2+((p0+q0+1)>>1)-(q1<<1))>>1));}
 else{bool sm=abs(p0-q0)<((a>>2)+2);if(ap<be&&sm){p[-st]=(p2+2*p1+2*p0+2*q0+q1+4)>>3;p[-2*st]=(p2+p1+p0+q0+2)>>2;p[-3*st]=(2*p3+3*p2+p1+p0+q0+4)>>3;}else p[-st]=(2*p1+p0+q1+2)>>2;
  if(aq<be&&sm){p[0]=(p1+2*p0+2*q0+2*q1+q2+4)>>3;p[st]=(p0+q0+q1+q2+2)>>2;p[2*st]=(2*q3+3*q2+q1+q0+p0+4)>>3;}else p[0]=(2*q1+q0+p1+2)>>2;}}
static void deblock(){int s=4*MW;for(int m=0;m<MW*MH;m++)for(int dir=0;dir<2;dir++)for(int e=0;e<4;e++){int cx=m%MW,cy=m/MW;if(e==0&&(dir==0?cx==0:cy==0))continue;for(int i=0;i<4;i++){int x=cx*4+(dir?i:e),y=cy*4+(dir?e:i),k=y*s+x,kp=dir?k-s:k-1,mp=e?m:dir?m-MW:m-1;bool in=mbt[m]<10||mbt[mp]<10;int bS=in?(e?3:4):nz[k]||nz[kp]?2:abs(mv[k*2]-mv[kp*2])>=4||abs(mv[k*2+1]-mv[kp*2+1])>=4?1:0;if(!bS)continue;int q=(qpm[m]+qpm[mp]+1)>>1;for(int j=0;j<4;j++)edge(dir?&cur[y*4*W+x*4+j]:&cur[(y*4+j)*W+x*4],dir?W:1,bS,q);}}}
int main(int c,char**v){for(int i=0;i<16;i++)ZI[BY[i]][BX[i]]=i;FILE*f=fopen(v[1],"rb");if(!f)die("open");vector<u8> D;{static u8 B[1<<20];size_t n;while((n=fread(B,1,sizeof B,f))>0)D.insert(D.end(),B,B+n);}fclose(f);
 int first=atoi(v[3]),cnt=atoi(v[4]);vector<char> want;if(v[3][0]=='@'){FILE*q=fopen(v[3]+1,"r");if(!q)die("list");int a;while(fscanf(q,"%d",&a)==1){if((int)want.size()<=a)want.resize(a+1,0);want[a]=1;}fclose(q);first=0;cnt=1<<30;}unsigned ct[256];for(unsigned a=0;a<256;a++){unsigned x=a;for(int k=0;k<8;k++)x=x&1?0xEDB88320u^(x>>1):x>>1;ct[a]=x;}FILE*fc=fopen((string(v[2])+".crc").c_str(),"w");W=1920;H=1088;MW=120;MH=68;int s=4*MW;cur.assign(W*H,0);pred=refp=cur;nz.assign(s*4*MH,0);imode=nz;rf.assign(s*4*MH,-1);mv.assign(s*4*MH*2,0);lev.assign((size_t)s*4*MH*16,0);mbt.assign(MW*MH,0);qpm=mbt;dn=mbt;bitsmb.assign(MW*MH,0);nzc[0].assign(4*MW*MH,0);nzc[1]=nzc[0];
 const char*nm[]={"rec","pre","pred","lev","mv","mbt","qp","bits","imode","nz","hdr"};FILE*o[11];for(int i=0;i<11;i++)o[i]=fopen((string(v[2])+"."+nm[i]).c_str(),"wb");
 int fr=0;long i=0,N=(long)D.size();while(i+3<N){if(!(D[i]==0&&D[i+1]==0&&D[i+2]==1)){i++;continue;}i+=3;long j=i;while(j+2<N&&!(D[j]==0&&D[j+1]==0&&D[j+2]<=1))j++;if(j+2>=N)j=N;int hd=D[i],ty=hd&31,rid=hd>>5&3;
  if(ty==1||ty==5){vector<u8> r;r.reserve(j-i);int z=0;for(long k=i+1;k<j;k++){if(z>=2&&D[k]==3){z=0;continue;}z=D[k]?0:z+1;r.push_back(D[k]);}r.push_back(0);r.push_back(0);
   Bits b={r.data(),(long)r.size(),0,0};b.setend();int fm=b.ue();if(fm)die("more than one slice",fm);int st=b.ue()%5;b.ue();b.u(5);if(ty==5)b.ue();bool Ps=st==0;if(!Ps&&st!=2)die("slice type",st);
   if(Ps){if(b.u1())b.ue();if(b.u1()){int op;while((op=b.ue())!=3)b.ue();}}if(rid){if(ty==5)b.u(2);else if(b.u1()){int op;while((op=b.ue())!=0){b.ue();if(op==3)b.ue();}}}
   int qp=26+b.se(),sq=qp;fill(dn.begin(),dn.end(),0);fill(lev.begin(),lev.end(),0);int m=0,tot=MW*MH;
   while(m<tot){long p0=b.pos;if(Ps){int run=b.ue();while(run--&&m<tot){CX=m%MW;CY=m/MW;int x=CX*4,y=CY*4;for(int a=0;a<16;a++){int k=(y+BY[a])*s+x+BX[a];nz[k]=0;imode[k]=2;rf[k]=-1;}for(int q=0;q<2;q++)for(int a=0;a<4;a++)nzc[q][(CY*2+(a>>1))*2*MW+CX*2+(a&1)]=0;
       NB A=nb(x-1,y,0),B=nb(x,y-1,0);int px=0,py=0;if(!(A.r==-2||B.r==-2||(A.r==0&&!A.x&&!A.y)||(B.r==0&&!B.x&&!B.y)))mvp(x,y,4,0,px,py);setmv(x,y,4,4,px,py);copyp(x*4,y*4,16);mbt[m]=20;qpm[m]=qp;bitsmb[m]=0;dn[m]=1;m++;}
      if(!b.more())break;if(m>=tot)break;}
    p0=b.pos;mb(b,m,Ps,qp);bitsmb[m]=(unsigned short)min(65535L,b.pos-p0);m++;}
   if(m!=tot)die("macroblocks",m,fr);if(labs(b.pos-b.end)>0)fprintf(stderr,"frame %d ends at bit %ld of %ld\n",fr,b.pos,b.end);pre=cur;deblock();
   {unsigned x=~0u;for(int a=0;a<1920*1080;a++)x=ct[(x^cur[a])&255]^(x>>8);fprintf(fc,"%u %d %d\n",~x,(int)Ps,sq);}
   if(want.empty()?(fr>=first&&fr<first+cnt):(fr<(int)want.size()&&want[fr])){int h[4]={fr,Ps,sq,(int)(r.size())};fwrite(&cur[0],1,cur.size(),o[0]);fwrite(&pre[0],1,pre.size(),o[1]);fwrite(&pred[0],1,pred.size(),o[2]);fwrite(&lev[0],2,lev.size(),o[3]);fwrite(&mv[0],2,mv.size(),o[4]);fwrite(&mbt[0],1,mbt.size(),o[5]);fwrite(&qpm[0],1,qpm.size(),o[6]);fwrite(&bitsmb[0],2,bitsmb.size(),o[7]);fwrite(&imode[0],1,imode.size(),o[8]);fwrite(&nz[0],1,nz.size(),o[9]);fwrite(h,4,4,o[10]);}
   refp=cur;fr++;if(fr>=first+cnt)break;}
  i=j;}
 for(int k=0;k<11;k++)fclose(o[k]);fclose(fc);printf("decoded %d frames\n",fr);return 0;}
