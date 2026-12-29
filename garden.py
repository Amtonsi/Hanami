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
def limb(pts,r0,r1,t0,t1,trunk=False):
    """Space type along each curved strip of bark, from root to tip."""
    length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
    line=curve(pts,max(18,int(length/2)))
    dist=np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
    u=dist/dist[-1]
    rad=r1+(r0-r1)*(1-u)**1.19
    if trunk:
        rad+=74*np.exp(-dist/31)+10*np.exp(-dist/105)
    angle=np.unwrap(np.arctan2(*np.gradient(line[:,:2],axis=0).T[::-1]))
    # Nested rows disappear one at a time as the limb narrows.
    step=8.4 if trunk else 6.35
    n=int(rad.max()/step)
    phase=U(0,tau)
    for j in range(-n,n+1):
        offset=j*step
        keep=np.flatnonzero(rad>=abs(offset))
        if len(keep)<2:continue
        q=u[keep]
        radius=rad[keep]
        side=offset/np.maximum(radius,.1)
        # Shift the outer rows toward the edges of the silhouette.
        v=np.sin(side*1.43)
        lateral=radius*v
        lateral+=.065*radius*np.sin(q*7+phase+j*.43)
        a=angle[keep]
        x,y,z=line[keep].T.copy()
        x-=np.sin(a)*lateral
        y+=np.cos(a)*lateral
        z+=radius*np.sqrt(np.maximum(0,1-v*v))
        if trunk:
            y+=np.exp(-dist[keep]/55)*(6*sin(j*.72)+8*np.cos(j*.56))
        # Advance by the width of each character along its own arc.
        run=np.r_[0,np.hypot(np.diff(x),np.diff(y)).cumsum()]
        size=np.clip(8.2+radius*.21,8.2,15.2)
        cadence=np.r_[0,np.cumsum(np.diff(run)/(.54*size[1:]))]
        stamps=np.arange(U(.02,.81),cadence[-1],1.)
        if not len(stamps): continue
        def at(values):return np.interp(stamps,cadence,values)
        heading=np.unwrap(np.arctan2(np.gradient(y),np.gradient(x)))
        light=(.38+.54*(1-v)*.5+.12*np.cos(phase+q*6+j*.9))
        light*=.68+.32*np.cos(phase+j*1.13+q*4)**2
        if trunk:
            light*=.09+.91*np.clip((dist[keep]+3*sin(j))/48,0,1)**.72
        elif r0>4:
            light*=.36+.64*np.clip(dist[keep]/(r0*1.35),0,1)
        if j:light*=np.clip((radius-abs(offset))/step+.22,0,1)
        else:light*=.28+.72*np.clip(radius/2.5,0,1)
        bright=at(light)*rng.uniform(.79,1.23,len(stamps))
        if r0<7:bright*=1.26
        batch(at(x),at(y),at(z),at(size)*(.83+.17*np.clip(at(radius)/4,0,1)),col((.21,.94,.62),bright),
              at(heading),mix(t0,t1,at(q)),5,at(radius))
    return line

# Reserve space around growing shoots in the camera plane.
occupied=Image.new('1',(W,H))
outline=ImageDraw.Draw(occupied)

def reserve(line,width):
    outline.line([tuple(p[:2]) for p in line],fill=1,width=width)

def sprig(node,heading,length,birth,order,sign):
    """Continue the direction of the parent and fork partway along it."""
    turn=sign*U(.19,.52)
    def ray(a):
        return N([cos(a),sin(a),.13*sin(2*a)])
    # Look for open space before drawing. Shorten crowded tips.
    for delta in (0,.29,-.29,.53,-.53):
        course=heading+delta
        mid=node+length*.51*ray(course)
        end=mid+length*.49*ray(course+turn)
        if end[0]<38 or end[0]>1042 or end[1]<156:continue
        test=curve([node,mid,end],15)
        if not any(occupied.getpixel((round(x),round(y)))
                   for x,y,_ in test[5:]):break
    else:return
    reserve(test,19)
    duration=.31+length*.0023
    limb([node,mid,end],1.15+order*1.25,.48,birth,birth+duration)
    if order:
        sprig(mid,course-sign*U(.50,.87),length*U(.52,.81),
              birth+duration*.52,order-1,-sign)
        sprig(end,course+turn*.92,length*U(.56,.85),
              birth+duration,order-1,-sign)

def old_tree():
    base=(612,1159,0)
    spine=[base,(626,1071,3),(619,979,0),(573,905,4),
           (528,846,6),(517,773,4),(546,685,0),(542,616,2),
           (509,551,6),(498,491,9),(529,428,3),(536,363,2),
           (581,305,2),(626,279,6),(659,221,5)]
    limb(spine,53,1,.02,6.76,trunk=True)
    # Each line starts at an existing node. Diameter falls at each fork.
    leaders=[
      (3,31,[(499,854),(402,826),(330,773),(260,744),(176,730),(96,692)]),
      (5,25,[(461,706),(383,657),(334,606),(243,582),(181,541),(105,532)]),
      (6,23,[(527,625),(490,565),(421,518),(386,449),(313,411),(274,338)]),
      (8,16,[(468,471),(447,396),(390,347),(368,283)]),
      (10,13,[(586,399),(650,407),(701,380),(736,328)]),
      (2,29,[(621,906),(659,841),(746,800),(791,753),(876,723),(953,665)]),
      (4,24,[(573,795),(618,734),(629,649),(694,578),(718,501),(769,451)]),
      (7,17,[(574,557),(621,526),(642,466)]),
    ]
    # Side shoots use the same nested construction as the main limbs.
    laterals=[
      (0,2,[(335,823),(271,807),(196,823)]),
      (0,3,[(282,709),(211,656),(160,654)]),
      (0,5,[(129,751),(82,741)]),
      (1,1,[(393,705),(350,687),(315,658)]),
      (1,3,[(304,539),(241,486),(192,465),(165,413)]),
      (1,4,[(186,606),(131,599),(86,564)]),
      (2,3,[(357,504),(325,463)]),
      (2,4,[(370,389),(319,344),(310,290)]),
      (2,5,[(247,399),(208,365),(157,364)]),
      (3,2,[(464,337),(441,290),(453,244)]),
      (4,2,[(658,356),(634,306)]),
      (5,2,[(711,767),(742,693),(787,646),(870,623),(915,573),(987,552)]),
      (5,4,[(845,753),(931,750)]),
      (6,2,[(670,667),(727,619)]),
      (6,4,[(769,564),(812,524),(828,463)]),
      (7,1,[(591,500),(573,462)]),
    ]
    def branch(nodes,radius,birth,duration):
        time=[birth]
        for d in np.linalg.norm(np.diff(nodes,axis=0),axis=1):
            time.append(time[-1]+d)
        ends=mix(birth,birth+duration,(N(time)-birth)/(time[-1]-birth))
        limb(nodes,radius,.65,birth,ends[-1])
        return nodes,ends,radius
    def extend(start,xy,layer):
        return [start]+[(x,y,start[2]+layer*(j+1)/len(xy))
                        for j,(x,y) in enumerate(xy)]
    main=[]
    arc=np.r_[0,np.linalg.norm(np.diff(spine,axis=0),axis=1).cumsum()]
    for i,(index,radius,xy) in enumerate(leaders):
        birth=.02+6.74*arc[index]/arc[-1]
        points=extend(spine[index],xy,(-1)**i*U(16,58))
        main.append(branch(points,radius,birth,6.65-birth+U(-.56,.37)))
    canopy=main.copy()
    for i,k,xy in laterals:
        nodes,t,r=main[i]
        r=min(13,r*.62*(1-k/len(nodes)))
        points=extend(nodes[k],xy,U(-46,46))
        canopy.append(branch(points,r,t[k],max(1.,7.12-t[k]+U(-.51,.31))))
    canopy.append((spine,6.74*arc/arc[-1],53))
    for path,_,r in canopy:
        reserve(curve(path,140),16)
    for i,(path,times,r) in enumerate(canopy):
        sign=(-1)**i
        for k in range(1,len(path)):
            pos=N(path[k],float)
            if pos[1]>804 or (i==len(canopy)-1 and k<10):continue
            dx,dy,_=pos-path[k-1]
            a=atan2(dy,dx)
            sign=-sign
            if k==len(path)-1:
                sprig(pos,a+sign*.21,U(33,60),times[k],2,sign)
            else:
                a+=sign*U(.49,.97)
                sprig(pos,a,U(34,64),times[k]+.14,2,-sign)
    return [2.,2.5,3.,3.8,3.8,2.5,2.,2.6]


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
    b=start+rng.uniform(-.38,2.32,size)+.15*np.sin(angle)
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
        t=leaders[k]
        start=max(t+4.45,9.12+(870-y)*.005+U(-.48,.68))
        blossom_cloud(N([x,y,z]),r,start)
        for j in range(6):
            a=tau*j/6+U(-.35,.35)
            seed=N([x+.88*r*cos(a),y+.81*r*sin(a),z+U(-.45,.68)*r])
            blossom_cloud(seed,r*U(.24,.49),start+U(-.18,1.14))

def night_soil():
    x,y=np.mgrid[-30:1110:6,994:1320:5]
    d=((x-605)/591)**2+((y-1140)/167)**2
    light=np.exp(-2.7*d)*rng.uniform(.13,.34,x.shape)
    batch(x+.17*(x-605)*(y-1140)/105,y,-220,8.3,
          col((.11,.76,.51),light),.0005*(605-x),.14+.31*d,9)
field()
night_soil()
timing=old_tree()
# The flower sequence stays independent of the bark sampling rate.
rng=np.random.default_rng(913)
random.seed(137)
crown(timing)
pts=np.concatenate(groups)
del groups
