"""V12 cutaway. World units, Y up, Z along the crankshaft.
The line samples are deterministic. Only the rigid transforms change.
"""
import numpy as np
from math import sin,cos,sqrt,pi

R=.36
L=1.30
PHI=np.deg2rad([0.,120.,240.,240.,120.,0.])

def smooth(t):
    x=min(1.,max(0.,t))
    return x*x*(3.-2.*x)

class Part:
    def __init__(self,density=1):
        self.items=[]
        self.density=density

    def trace(self,x,y,z,w):
        data=np.broadcast_arrays(x,y,z,w)
        self.items.append(np.stack(data,axis=-1).reshape(-1,4))

    def line(self,a,b,n,w):
        u=np.linspace(0.,1.,self.density*n)[:,None]
        v=np.array(a)*(1.-u)+np.array(b)*u
        self.trace(*v.T,w)

    def ring(self,r,h,n,w,axis='z',x=0.,y=0.,start=0.,end=2*pi):
        a=np.linspace(start,end,n*self.density,endpoint=False)
        xx=x+r*np.cos(a)
        yy=r*np.sin(a)
        if axis=='y':
            self.trace(xx,h,yy,w)
        else:
            self.trace(xx,y+yy,h,w)

    def pack(self):
        return np.vstack(self.items).astype('f')

def bearing(radius,width):
    p=Part()
    for sign in (-1,1):
        p.ring(radius,width*sign,62,.93)
        p.ring(radius-.014,width*sign,48,.48)
    for a in np.arange(12)*pi/6:
        x,y=radius*cos(a),radius*sin(a)
        p.line((x,y,-width),(x,y,width),9,.52)
    return p.pack()

def cheek():
    # Counterweight sector and two machined faces of a crank web.
    p=Part()
    for z in (-.046,.046):
        for r,w in [(.53,.98),(.505,.49),(.372,.63)]:
            p.ring(r,z,51,w,start=-2.24,end=-.90)
        p.ring(.165,z,42,.94,y=R,start=0.,end=pi)
        p.ring(.108,z,30,.63,y=R)
        p.ring(.159,z,39,.63)
        for s in (-1,1):
            p.line((.165*s,R,z),(.172*s,-.17,z),27,.89)
            p.line((.172*s,-.17,z),(.329*s,-.415,z),14,.88)
            p.ring(.024,z,12,.73,x=.146*s,y=-.432)
    for a in np.linspace(-2.24,-.90,9):
        x,y=.53*cos(a),.53*sin(a)
        p.line((x,y,-.046),(x,y,.046),6,.55)
    return p.pack()

def rod(d=1):
    p=Part(d)
    for side in (-1,1):
        z=.067*side
        for y,r1,r2 in [(0.,.109,.162),(L,.059,.096)]:
            p.ring(r1,z,48,.77,y=y)
            p.ring(r2,z,53,.98,y=y)
            p.ring(r2-.012,z,44,.51,y=y)
        for x in (-1,1):
            # Tapered I-beam with flared ends and a recessed web.
            for u,w in [(1.,.92),(.68,.53)]:
                v=.054*x*u
                p.line((.108*x*u,.121,z),(v,.285,.78*z),16,w)
                p.line((v,.285,.78*z),(.040*x*u,L-.178,.71*z),48,w)
                p.line((.040*x*u,L-.178,.71*z),(.068*x*u,L-.066,z),12,w)
            p.line((.101*x,-.025,z),(.185*x,-.025,z),8,.91)
        if d>1:
            for a in np.linspace(.20,L-.14,21):
                p.line((-.033,a,z*.38),(.033,a,z*.38),7,.4)
    for side in (-1,1):
        for y in (-.083,.024,.055):
            p.ring(.030,y,12,.94,axis='y',x=.156*side)
        for dx in (-.022,.022):
            x=.156*side+dx
            p.line((x,-.083,0.),(x,.054,0.),10,.86)
    return p.pack()

def piston(d=1):
    p=Part(d)
    for y,r,n,w in [(-.174,.386,92,.94),(-.16,.388,78,.48),
                    (.057,.393,89,.63),(.182,.394,97,.74),
                    (.211,.394,97,.93),(.22,.382,108,.99),
                    (.22,.32,84,.58),(.208,.268,71,.45)]:
        p.ring(r,y,n,w,'y')
    # Machined reliefs in the piston crown.
    for a in np.arange(4)*pi/2+pi/4:
        b=np.linspace(0,2*pi,29*d)
        p.trace(.19*cos(a)+.082*np.cos(b),.216,.19*sin(a)+.082*np.sin(b),.69)
    for a in np.arange(22*d)*pi/(11*d):
        x,z=.387*cos(a),.387*sin(a)
        if abs(x)>.105:
            p.line((x,-.174,z),(x,.055,z),12,.48)
    for s in (-1,1):
        for r in (.063,.084,.103):
            p.ring(r,s*.379,34,.86)
    if d>1:
        for i in range(24):
            p.ring(.387,-.153+.008*i,58,.32,'y')
        for s in (-1,1):
            p.ring(.124,s*.151,58,.7)
            for x in (-.125,.125):
                p.line((x,-.118,s*.151),(x,.162,s*.151),27,.76)
    return p.pack()

def rings(d=1):
    p=Part(d)
    for i,y in enumerate([.162,.121,.079]):
        a=i*2*pi/3
        for h in (-.009,.009):
            p.ring(.40,y+h,106,.96,'y',start=a,end=a+2*pi-.037)
        if i==2:
            q=np.linspace(0,2*pi,172*d)
            p.trace(.398*np.cos(q),y+.008*np.sin(42*q),.398*np.sin(q),.58)
    return p.pack()

def wrist(d=1):
    p=Part(d)
    for side in (-1,1):
        for r in (.039,.058):
            p.ring(r,side*.353,36,.87)
    for a in np.arange(8)*pi/4:
        x,y=.058*cos(a),.058*sin(a)
        p.line((x,y,-.353),(x,y,.353),30,.71)
    return p.pack()

main=bearing(.153,.179)
pin=bearing(.108,.177)
web=cheek()
standard=tuple(part() for part in (rod,piston,rings,wrist))
detail=tuple(part(3) for part in (rod,piston,rings,wrist))

def core(theta,stage,focus=0.):
    """Return world-space x,y,z and optical weights. Focus follows bank -1, journal 2."""
    data=[]
    fade=1.-focus
    def place(piece,s,c,x,y,z,w):
        if w<.00005:
            return
        a,b,h,p=piece.T
        out=np.empty_like(piece)
        out[:,0]=a*c+b*s+x
        out[:,1]=b*c-a*s+y
        out[:,2]=h+z
        out[:,3]=p*w
        data.append(out)

    def arrival(start,duration,offset=0.):
        if stage<7.:
            return 1.-smooth((stage-5.-offset)/(1.46-offset))
        return smooth((stage-start)/duration)

    # Seven main journals stay on the crank axis.
    for i in range(7):
        z=(i-3)*.98
        s,c=sin(theta),cos(theta)
        a=arrival(7.+abs(i-3)*.39,.93,.49)
        if i==3:
            a=1.
        place(main,s,c,0.,0.,z*(1.+.38*(1.-a)),a*fade)

    for j,phi in enumerate(PHI):
        angle=theta+phi
        s,c=sin(angle),cos(angle)
        z0=(j-2.5)*.98
        qx,qy=R*s,R*c
        selected=(j==2)
        shaft=fade+(.48*focus if selected else 0.)
        a=arrival(7.43+.44*j,1.23,.41)
        place(pin,s,c,qx+(1-a)*.88*s,qy+(1-a)*.88*c,z0,a*shaft)
        for b in (-1,1):
            a=arrival(7.91+.45*j+.19*b,1.48,.21)
            place(web,s,c,-s*(1.-a),-c*(1.-a),z0+b*(.224+.21*(1-a)),a*shaft)

            # The crank pin is shared. The two rod centres are staggered in Z.
            z=z0+b*.085
            sx,cy=sin(b*pi/6),cos(b*pi/6)
            lateral=qx*cy-qy*sx
            height=qx*sx+qy*cy+sqrt(L*L-lateral*lateral)
            px,py=height*sx,height*cy
            dx,dy=(px-qx)/L,(py-qy)/L
            active=selected and b==-1
            base=1. if active else fade
            order=2*j+(b+1)//2
            arm=arrival(12.+.37*order,1.85,.35)
            slug=arrival(18.+.30*order,1.63,.18)
            seal=arrival(19.+.30*order,1.66,.08)
            bolt=arrival(19.43+.29*order,1.36,.00)
            models=[(standard,base)]
            if active and focus>0.:
                models=[(standard,1.-focus),(detail,focus)]
            for (beam,body,bands,axle),w in models:
                d=(1.-arm)*1.46
                place(beam,dx,dy,qx+d*sx,qy+d*cy,z,arm*w)
                d=(1.-slug)*1.38
                place(body,sx,cy,px+d*sx,py+d*cy,z,slug*w)
                d=(1.-seal)*1.59
                place(bands,sx,cy,px+d*sx,py+d*cy,z,seal*w)
                place(axle,sx,cy,px,py,z+b*(1.-bolt)*1.17,bolt*w)
    return np.vstack(data)

