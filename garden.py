import numpy as np, random, math, sys, time, os
from math import sin,cos,pi,tau,sqrt,atan2
from PIL import Image,ImageFont,ImageDraw
import moderngl as gl, av
from pathlib import Path
from functools import lru_cache
random.seed(761)
rng=np.random.default_rng(19)
U=random.uniform
pick=random.choice
N=np.array
W,H=1080,1308
def mix(a,b,k):return a+(b-a)*k
def smooth(a,b,x):
    k=min(1,max(0,(x-a)/(b-a)))
    return k*k*(3-2*k)
groups=[]
def batch(x,y,z,s,c,angle,birth,kind,extra=0,pivot=(0,0,0),spin=0,data=(0,0,0),v=0):
    raw=[x,y,z,s,*c,angle,birth,kind,0.,extra,*pivot,spin,*data,v]
    arr=np.stack(np.broadcast_arrays(*raw),-1,dtype='f').reshape(-1,20)
    arr[:,10]=rng.random(len(arr))
    groups.append(arr)
def col(rgb,b):return [x*b for x in rgb]
def field():
    # Rows of type on a vermilion disk
    i,j=np.mgrid[-352:353:11,-352:353:8]
    m=i*i+j*j<308**2
    i,j=i[m],j[m]
    rad=np.hypot(i,j)/308
    lum=(.94+.24*rad**8+.05*np.sin(i*0.1)+.25*rng.random(len(i)))
    batch(j+747,i+355,-650,15.4,[lum,lum*(.092+.065*i/350),lum*(.091-.036*i/350)],0,.15+.7*rad,1)
    # Long low bars of ink across the disc
    for x,y,w in [(352,478,192),(455,485,96),(966,588,148),(997,578,197),(525,761,265),(833,854,185),(250,820,230),(280,838,157),(190,325,115),(230,330,66),(934,280,120)]:
        u=np.linspace(-1,1,int(w*.62))
        batch(x+w*u,y+np.sin(u*5+x)*1.2,-600,6.3,(.65,.25,.22),0,U(.5,1.4),2,u)
    # Mount Fuji, two receding ridges
    for k in range(3):
        x,y=np.mgrid[-170:1260:4.2,730:1240:5.5]
        if k==0:
            a=np.maximum(abs(x-190)-38,0)
            top=869+222*(1-np.exp(-a/290))+1.7*np.sin(x*.18)+2*np.sin(x*.072)
            snow=top+np.maximum(0,1-a/220)*(47+18*np.sin(x*.119)+25*np.sin(x*.052)+12*np.sin(x*.32))
        else:top=974+k*32+38*np.sin(.006*x+k*2)+12*np.cos(x*.02+k)+4*np.sin(x*.07)
        h=y-top
        m=h>=0
        b=(np.exp(-h/65)*.6+.28)*rng.uniform(.6,1.05,x.shape)
        c=col([(.51,.22,.31),(.29,.23,.32),(.1,.34,.32)][k],b)
        if k==0:
            c=[np.where(y<snow,b*z,c[j]) for j,z in enumerate((1.,.66,.68))]
        batch(x[m],y[m],-480+90*k,7.9,[z[m] for z in c],0,1.1+k*.28+rng.uniform(0,.45,len(x[m])),3,k)
    # Meadow with curved illuminated stalks and feathery tips
    for j in range(1850):
        d=U(0,1)
        x=U(-80,1150)
        y=1145+219*d+18*cos(.006*x)+U(-13,13)
        z=-74+d*260
        h=U(14,53)*(1+d**3*1.2)
        if random.random()<.085:h*=1.55
        u=np.linspace(0,1,int(h/(3.3+1.2*d))+1)
        lean=U(-.54,.72)
        b=U(.28,.92)*(.23+.82*u**1.8)*(.68+.32*d)
        rgb=mix(N([.09,.76,.53]),N([1,.52,.36]),.8*math.exp(-((x-740)/190)**2)*(1-d))
        s=5+3.2*d
        batch(x+h*lean*u**1.6,y-u*h,z,s,col(rgb,b),lean*u, .25+d*.5+u*.48+U(0,.7),4,u,(x,y,z),h)
        if h>84:
            batch(x+h*lean*u[-6:]**1.6+np.sin(np.arange(6)*3)*2,y-u[-6:]*h,z+.1,s*1.12,col(pick([(.93,.8,.55),(.84,.42,.43),(.24,.91,.69)]),b[-6:]),lean,.9+d,4,u[-6:],(x,y,z),h)
def curve(pts,n):
    p=N([pts[0]]+pts+[pts[-1]],float)
    t=np.linspace(0,len(pts)-1.000001,n)
    j=t.astype(int)
    s=(t-j)[:,None]
    a,b,c,d=[p[j+k] for k in range(4)]
    return .5*(2*b+(-a+c)*s+(2*a-5*b+4*c-d)*s*s+(-a+3*b-3*c+d)*s**3)
def limb(pts,r0,r1,t0,t1,front=0):
    length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
    line=curve(pts,max(5,int(length/(2.85 if r0>8 else 3.15))))
    dx,dy,dz=np.gradient(line,axis=0).T
    th=np.arctan2(dy,dx)
    u=np.linspace(0,1,len(line))
    rad=mix(r0,r1,u**.76)*(1+.045*np.cos(u*31)+.054*np.sin(u*15))
    ph=U(0,6)
    # longitudinal lines on the curved bark
    for j in range(max(1,int(pi*r0/4.4))):
        count=max(1,int(pi*r0/4.4))
        a=(j+.5)*pi/count+.13*np.sin(u*5+ph)+.04*np.sin(u*17+j)
        x,y,z=line.T
        side=np.cos(a)
        light=.24+.94*np.maximum(side,0)**2+.33*np.sin(a*5+u*8)**6
        light*=rng.uniform(.74,1.08,len(u))*U(.67,1.14)
        rgb=mix(N([.2,.99,.75]),N([.13,.63,.42]),smooth(.28,.75,j/count))
        if count<4:light+=.22
        batch(x-np.sin(th)*rad*side,y+np.cos(th)*rad*side,z+np.sin(a)*rad,10.1 if r0>8 else 6.25,col(rgb,light),th+pi/2,mix(t0,t1,u),5,front)
    return line

def old_tree():
    # separate root spurs curl into the ground
    base=(621,1147,21)
    spine=[base,(633,1066,21),(640,985,17),(605,903,13),
           (558,845,4),(551,752,6),(505,651,1),(499,556,-8)]
    limb(spine,63,17,.04,4.82)
    for i in range(12):
        angle=i*tau/12
        x=U(93,199)*cos(angle)
        z=U(62,138)*sin(angle)
        limb([(628+x*.12,1060,z*.35+16),(619+x*.34,1114,z*.64+18),
              (616+x*.69,1132+z*.16,z),(620+x,1140+z*.24,z)],
              U(17,35),2,.24,1.06)
    leaders=[
     ([(606,906,11),(547,859,35),(443,818,44),(341,746,48),(219,707,69)],2.04),
     ([(561,848,5),(516,776,-17),(404,705,-58),(341,595,-68),(222,522,-69)],2.44),
     ([(555,765,3),(498,699,48),(430,633,91),(407,536,106),(322,448,145)],3.02),
     ([(503,656,8),(494,537,12),(423,456,39),(405,362,39),(347,317,13)],3.84),
     ([(505,652,-2),(542,563,2),(527,450,-25),(579,332,-34),(623,249,-43)],3.8),
     ([(590,888,3),(598,782,-66),(664,690,-86),(686,548,-124),(764,461,-132)],2.52),
     ([(626,951,15),(647,831,13),(731,769,26),(788,688,41),(924,618,69)],2.01),
     ([(612,913,13),(585,783,47),(618,675,97),(555,532,153)],2.59)]
    for line,at in leaders:
        limb(line,32,4,at,at+2.86)
    return leaders

def sprig(node,end,birth):
    d=end-node
    elbow=node+.47*d+rng.normal(0,[17,16,25])
    limb([node,elbow,end],U(4,9),1,birth,birth+1.33)
    for i in range(3):
        p=end+rng.normal(0,[19,18,16])
        limb([end,(end+p)*.5+rng.normal(0,6,3),p],3,1,birth+1.18,birth+1.9)

def blossom_cloud(center,radius,start):
    # A hollow shell of bouquets, shaded toward the interior
    count=int(radius*radius/55)
    size=(count,1)
    v=rng.normal(size=(count,3))
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    dist=rng.uniform(.08,1,size)**.42
    pt=center+radius*dist*v*[1,.89,.91]
    x,y,z=pt.T[:,:,None]
    angle=rng.uniform(0,tau,size)+np.arange(5)*tau/5
    roll=rng.uniform(0,tau,size)
    r=rng.uniform(3.1,7.5,size)
    tilt=rng.uniform(.34,1,size)
    dx=r*(np.cos(angle)*np.cos(roll)-np.sin(angle)*np.sin(roll)*tilt)
    dy=r*(np.cos(angle)*np.sin(roll)+np.sin(angle)*np.cos(roll)*tilt)
    dz=r*np.sin(angle)*np.sqrt(1-tilt*tilt)
    b=start+rng.uniform(-.65,2.75,size)+.15*np.sin(angle)
    light=(.16+.59*dist+.45*(v[:,2:3]-.6*v[:,1:2]-.35*v[:,0:1]))
    light*=rng.uniform(.58,1.14,size)*np.clip(.83+z/500,.46,1.09)
    light=light*rng.uniform(.71,1.28,(count,5))
    tone=rng.uniform(.17,.61,size)
    tint=[light*1.65,light*tone*1.08,light*(tone*.64+.46)]
    # Life in seconds, air time, landing and sweep
    release=rng.uniform(16.4,31.8,(count,5))
    release[rng.random((count,5))>.208]=120
    duration=rng.uniform(3.1,7.6,(count,5))
    floor=1145+(z-55)*.28+rng.normal(0,35,(count,5))
    sweep=rng.normal(70,89,(count,5))
    batch(x+dx,y+dy,z+dz,1.87*r,tint,angle+roll,b,6,
          release,(x,y,z),duration,(floor,sweep,r),tilt)

def crown(leaders):
    # x, y, depth, radius, branch index
    masses=[
        (189,687,92,103,0),(276,682,133,105,0),(331,769,99,93,0),
        (183,548,18,135,1),(141,447,-58,84,1),(294,478,-50,126,1),
        (375,581,140,109,2),(357,426,136,109,2),(235,372,40,85,2),
        (299,347,15,79,3),(400,341,54,101,3),(476,465,29,66,3),
        (547,368,-7,103,4),(640,305,10,87,4),(682,399,21,104,4),
        (732,517,15,106,5),(669,637,-42,109,5),(843,510,-71,70,5),
        (794,661,94,123,6),(921,570,54,91,6),(724,758,60,74,6),
        (471,726,171,89,7),(524,560,207,104,7),(602,493,202,73,7)]
    for x,y,z,r,k in masses:
        line,t=leaders[k]
        for j in range(7):
            a=tau*j/7
            tip=N([x+r*.62*cos(a),y+r*.61*sin(a),z+U(-35,35)])
            sprig(N(line[-1 if j%2 else -2]),tip,t+U(2.62,3.21))
        start=max(t+4.45,6.73+(870-y)*.006+U(-1.3,1.52))
        blossom_cloud(N([x,y,z]),r,start)
        for j in range(6):
            a=tau*j/6+U(-.35,.35)
            seed=N([x+.88*r*cos(a),y+.81*r*sin(a),z+U(-.45,.68)*r])
            blossom_cloud(seed,r*U(.24,.49),start+U(-.42,1.83))

def night_soil():
    x,y=np.mgrid[-30:1110:6,994:1320:5]
    d=((x-605)/591)**2+((y-1140)/167)**2
    light=np.exp(-2.7*d)*rng.uniform(.13,.34,x.shape)
    batch(x+.17*(x-605)*(y-1140)/105,y,-220,8.3,
          col((.11,.76,.51),light),.0005*(605-x),.14+.31*d,9)
field()
night_soil()
crown(old_tree())
pts=np.concatenate(groups)
del groups
