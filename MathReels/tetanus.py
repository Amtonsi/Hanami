"""Tetanus prevention. Ten short etchings for a white phosphor display."""
import numpy as np
from PIL import Image, ImageDraw

TAU=2*np.pi
sin,cos=np.sin,np.cos

def ease(x):
    u=np.clip(x,0.,1.)
    return u*u*(3.-2.*u)

def seq(n):
    return np.linspace(0,1,n,dtype='f')

def path(nodes,n,smooth=False):
    a=np.asarray(nodes,float)
    d=np.sqrt(np.sum(np.diff(a,axis=0)**2,axis=1))
    u=seq(n)*d.sum()
    k=np.clip(np.searchsorted(d.cumsum(),u),0,len(a)-2)
    s=((u-np.r_[0,d.cumsum()][k])/np.maximum(d[k],1e-8))[:,None]
    p,q=a[k],a[k+1]
    if not smooth:return p+s*(q-p)
    v=(q-a[np.maximum(0,k-1)])*.5
    w=(a[np.minimum(len(a)-1,k+2)]-p)*.5
    return p+(q-p)*s*s*(3-2*s)+s*(1-s)*((1-s)*v-s*w)

class Etch:
    def __init__(self):
        self.parts=[]
    def add(self,x,y,z=0,w=.35):
        self.parts.append(np.stack(np.broadcast_arrays(x,y,z,w),axis=-1).reshape(-1,4))
    def trace(self,nodes,n=680,w=.63,z=0,depth=0,steps=6,smooth=False):
        x,y=path(nodes,n,smooth).T
        self.add(x,y,z,w)
        if depth:
            u=seq(steps)[1:,None]
            self.add(x,y,z-depth*u,w*(.19+.23*(u==1)))
    def circle(self,x,y,r,w=.75,z=0,ry=None,n=250):
        a=TAU*seq(n)
        self.add(x+r*cos(a),y+(r if ry is None else ry)*sin(a),z,w)
    def tube(self,p,q,r,R=None,w=.42,n=340,layers=18):
        x,y,z=p
        a,b,c=np.subtract(q,p)
        h=np.hypot(a,b)
        angle=seq(layers)[:,None]*TAU
        t=seq(n)
        f=r if R is None else r+(R-r)*t
        self.add(x+a*t+b/h*f*cos(angle),y+b*t-a/h*f*cos(angle),
                 z+c*t+f*sin(angle),w*(.35+.65*abs(cos(angle))**5))
        v=seq(165)*TAU
        for u,rad in [(0,r),(1,r if R is None else R)]:
            if rad>.003:
                self.add(x+a*u+b/h*rad*cos(v),y+b*u-a/h*rad*cos(v),z+c*u+rad*sin(v),w)
    def box(self,x,y,W,H,z=.05,depth=0,w=.44):
        self.trace([(x,y),(x+W,y),(x+W,y+H),(x,y+H),(x,y)],int((W+H)*762)+32,w,z,depth)
    def cross(self,x,y,r,z=.22):
        points=np.array([(-1,3),(1,3),(1,1),(3,1),(3,-1),(1,-1),(1,-3),
                         (-1,-3),(-1,-1),(-3,-1),(-3,1),(-1,1),(-1,3)])
        self.trace(points*r/3+[x,y],int(r*3900),.88,z,.09)
        for k in range(1,9):
            self.trace(points*r*(1-k*.028)/3+[x,y],int(r*2750),.24,z)
    def finish(self,angle,roll,dy):
        x,y,z,e=np.vstack(self.parts).T
        X=x*cos(angle)+z*sin(angle)
        Z=z*cos(angle)-x*sin(angle)
        Y=y*cos(.12)-Z*sin(.12)
        scale=1./(1.-Z*.115)
        out=np.c_[scale*(X*cos(roll)-Y*sin(roll)),
                  scale*(Y*cos(roll)+X*sin(roll))+dy,e*np.clip(1.+.66*Z,.4,1.5)]
        if len(out)>60000:
            out=out[np.linspace(0,len(out)-1,60000).astype(int)]
        if len(out)<33000:
            old=len(out)
            indices=np.arange(36000)%old
            out=out[indices]
            out[:,2]/=np.bincount(indices)[indices]
        out[:,2]*=18900/max(out[:,2].sum(),1)
        out[:,1]*=.976
        return out.astype('f')

def nail(g,u):
    # A suspended boot clears the tip. Split rubber tread and stacked welt.
    gap=.129+.067*cos(TAU*u)
    def upper(line,**kw):
        g.trace(np.array(line)+[.005,.014+gap],**kw)
    boot=[(-.735,.02),(-.67,.31),(-.64,.55),(-.20,.55),(-.13,.37),
          (.16,.2),(.56,.17),(.73,.09),(.76,.015),(.63,-.02),(.12,-.02),
          (-.22,.024),(-.52,.012),(-.735,.02)]
    upper(boot,n=2350,w=.76,z=.16,depth=.32,smooth=True)
    for k in range(5):
        h=-.021*k
        upper([(-.74,h),(-.39,h+.01),(-.19,h+.034),(.19,h),(.64,h),(.765,h+.028)],
              n=920,w=.46,z=.17,depth=.32 if k==4 else 0,smooth=True)
    for a in np.linspace(-.69,.67,13):
        b=-.087+.027*np.exp(-((a+.18)/.21)**2)
        upper([(a,b),(a+.017,b-.042),(a+.082,b-.042),(a+.093,b)],n=86,z=.16,depth=.32)
    upper([(-.7,.215),(-.47,.19),(-.35,.04)],w=.51,z=.17,smooth=True)
    upper([(-.3,.52),(-.19,.33),(.16,.109),(.26,.018)],w=.43,z=.17,smooth=True)
    for i in range(5):
        a,b=-.208+.075*i,.364-.047*i
        g.circle(a,b+gap,.021,.39,.18,n=80)
        g.tube((a,b+gap,.18),(a+.079,b+gap+.069,0),.01,n=42,layers=6)
    g.tube((.12,-.552,0),(.21,-.162,0),.028,w=.59)
    g.tube((.21,-.162,0),(.24,-.042,0),.028,.001,w=.59,n=175)
    g.tube((.11,-.594,0),(.12,-.552,0),.095,w=.85,n=42,layers=40)
    rng=np.random.default_rng(42)
    a=seq(460)[None,:]
    j=seq(25)[:,None]
    g.add(1.48*a-.74,-.591-.079*j+.007*sin(37*a+9*j),.51*j-.24,rng.uniform(.06,.32,(25,460)))

def soil(g,u):
    # Wild thorns. A branching stem rises out of pebbles.
    v=seq(850)
    x=-.49+1.02*v+.035*sin(8*v+4*u)
    y=-.53+1.17*v
    r=.058-.044*v
    a=TAU*seq(19)[:,None]
    g.add(x+r*cos(a),y-r*cos(a),r*sin(a),.34)
    for i in range(2,10):
        k=80*i
        s=(-1)**i
        length=.26-.011*i
        t=seq(214)
        w=.084*(1-t)**2
        g.add(x[k]+s*(length*t+w*cos(a)),y[k]+s*(-.12*t*t+w*cos(a)),
              w*sin(a),.46)
    for k in [372,575]:
        t=seq(410)
        q=seq(14)[:,None]-.5
        width=.37*abs(sin(t*np.pi))**.75*q
        g.add(x[k]-.49*t+width*.62,y[k]+.267*t+width,
              .07*sin(t*np.pi)+q*.096,.28+.28*(abs(q)>.46))
    rng=np.random.default_rng(82)
    m=148
    p=rng.uniform(-.78,.78,(m,1))
    h=rng.uniform(-.63,-.42,(m,1))+.045*sin(p*9)
    a=seq(120)*TAU
    r=rng.uniform(.015,.092,(m,1))*(1+.13*sin(3*a+5*p))
    g.add(p+r*cos(a),h+r*sin(a)*.69,rng.uniform(-.32,.32,(m,1)),.27)
    z=rng.uniform(-.36,.36,4600)
    x=rng.uniform(-.77,.77,4600)
    f=(rng.random(4600)+u*.28)%1.
    g.add(x+.035*cos(f*6+z*13),-.51+f**3*1.14,z,.54*(1-f)**.48)

def wash(g,u):
    # Mixer body, tap handle and a stream of moving water.
    pipe=[(-.8,.49),(-.51,.49),(-.42,.545),(-.32,.55),(-.19,.51),
          (.03,.51),(.135,.47),(.164,.35),(.166,.283),(-.003,.283),
          (-.022,.348),(-.22,.343),(-.32,.299),(-.44,.304),(-.54,.35),(-.8,.35)]
    g.trace(pipe,1470,.66,.086,.2,9,True)
    g.tube((-.375,.482,0),(-.375,.642,0),.062,n=89)
    g.tube((-.61,.667,0),(-.15,.667,0),.031,n=256)
    for y in (.252,.278,.303):
        g.circle(.079,y,.104,.51,ry=.015)
    for x in (-.63,-.6,-.55):
        g.tube((x,.34,0),(x,.50,0),.019,n=80,layers=7)
    a=seq(25)[:,None]*TAU
    v=seq(440)
    f=TAU*(6*v-8*u)+a*1.3
    r=.066-.021*v+.005*sin(f)
    g.add(.079+r*cos(a)+.008*sin(12*v+u*26),.246-.59*v,
          r*sin(a),.23+.14*cos(f))
    x=seq(860)[None,:]*1.59-.79
    z=seq(18)[:,None]-.5
    g.add(x,-.333-.14*(x-.05)**2-.11*z**2-.059*np.exp(-((x-.079-.065*z)/.035)**2),
          z*.55,.18+.49*(abs(z)>.47))
    rng=np.random.default_rng(57)
    t=(rng.uniform(0,1,(240,1))+u*5+seq(22)*.032)%1
    a=rng.uniform(0,TAU,(240,1))
    power=rng.uniform(.22,1.,(240,1))
    g.add(.08+.63*t*cos(a)*power,-.32+1.31*power*t*(1-t),
          .38*t*sin(a)*power,.49*(1-t))

def clinic(g,u):
    # Stepped wings flank a lit entrance.
    g.box(-.322,-.552,.644,1.176,.176,.33,.72)
    g.box(-.355,.59,.71,.043,.194,.36)
    g.cross(0,.381,.148,.204)
    for s in (-1,1):
        a=.33 if s>0 else -.783
        g.box(a,-.552,.453,.883,.03,.35,.64)
        g.box(a-.022,.311,.497,.06,.054,.369)
        for k in range(3):
            for j in range(4):
                x,y=a+.034+.14*k,.123-.183*j
                g.box(x,y,.104,.119,.042)
                g.trace([(x+.052,y),(x+.052,y+.119)],58,.46,.046)
                grid=seq(14)[:,None]
                strength=.035+.17*ease(sin(29*x+17*y+TAU*u))
                g.add(x+.104*grid,y+.117*seq(17),.036,strength)
        for j in range(2):
            for k in range(2):
                g.box(s*(.087+.132*k)-.047,.063-.169*j,.095,.113,.195)
        shift=.096*ease(3*u-.53)
        g.box(s*(.073+shift)-.069,-.554,.138,.323,.199,.036)
    g.box(-.306,-.239,.612,.048,.347,.16)
    for j in range(4):
        g.box(-.329-.019*j,-.58-.026*j,.658+.038*j,.026,.29+.067*j)
    g.trace([(-.846,-.565),(.846,-.565)],1012,.63)

def record(g,u):
    # Punched card, coiled wire binding, calendar boxes and hand-drawn ticks.
    for i in range(3):
        g.box(-.636+i*.016,-.488+i*.019,1.25,1.008,.02*i,.019)
    for i in range(12):
        a=TAU*seq(216)
        x=-.529+.097*i
        g.circle(x,.476,.021,.37,.056,n=72)
        g.add(x+.008*sin(a),.542+.077*cos(a),.026+.077*sin(a),.49)
    g.cross(-.351,.253,.122,.109)
    for j in range(3):
        g.trace([(-.089,.332-j*.071),(.482-j*.045,.332-j*.071)],328,.52,.072)
    for j in range(3):
        y=.015-.16*j
        g.box(-.475,y-.088,.107,.107,.071)
        g.trace([(-.267,y-.043),(.469,y-.043)],392,.51,.069)
        p=path([(-.476,y-.018),(-.425,y-.064),(-.322,y+.064)],178)
        w=ease((u-.12-j*.213)*4.7-seq(178))
        h=seq(21)[:,None]-.5
        g.add(p[:,0]+.018*h,p[:,1]-.018*h,.102,w*.281)
    g.trace([(-.523,.074),(.523,.074)],700,.56,.063)

def shield(g,u):
    # A shield and a syringe, drawn separately from the human body.
    outline=[(-.287,.61),(-.039,.494),(.147,.441),(.151,.106),(.099,-.22),
             (-.043,-.452),(-.287,-.63),(-.531,-.452),(-.673,-.22),
             (-.725,.106),(-.721,.441),(-.535,.494),(-.287,.61)]
    a,b=path(outline,1310,True).T
    r=seq(25)[:,None]
    h=.994-.737*r
    power=.058+.22*(r<.2)+.55*(r==0)
    g.add(-.287+(a+.287)*h,b*h,.219*(1.-h*h),power)
    g.cross(-.287,.018,.193,.288)
    dx=.022*cos(TAU*u)
    def rod(y,Y,r,w=.62,n=184,R=None):
        g.tube((.536+.37*y+dx,y,0),(.536+.37*Y+dx,Y,0),r,R,w,n,12)
    rod(-.565,-.278,.005)
    rod(-.278,-.18,.024,R=.048)
    rod(-.18,.276,.098)
    rod(.276,.306,.144,n=46)
    stem=.464+.045*cos(TAU*u)
    rod(.086+.045*cos(TAU*u),stem,.033)
    rod(stem,stem+.036,.106,n=46)
    for i in range(12):
        y=-.123+.028*i
        x=.536+.37*y+dx
        d=.069 if i%3==0 else .039
        g.trace([(x-.087,y),(x-.087+d,y-d*.37)],44,.61,.077)

def muscle(g,u):
    # Fusiform fibres thicken as their endpoints approach one another.
    contraction=(.5-.5*cos(3.9*np.pi*u))**1.5
    L=.764-.192*contraction
    v=seq(620)[None,:]
    j=seq(71)[:,None]
    a=TAU*j+.58*sin(v*np.pi)
    thickness=(.212+.157*contraction)*abs(sin(v*np.pi))**1.39+.034
    noise=.008*sin(132*v+14*j+TAU*u*2)
    x=L*(2*v-1)
    g.add(x,(thickness+noise)*cos(a)+.21*x,
          (thickness+noise)*sin(a),.217+.36*(.5+.5*cos(a*7)))
    for s in (-1,1):
        g.tube((s*L,s*.21*L,0),(s*(L+.108),s*(.21*L+.027),0),.035,.059,n=94)
        for j in range(3):
            g.circle(s*(L+.103),s*(.21*L+.027),.041+.015*j,.46,ry=.087+.015*j,n=203)
    v=seq(52)[:,None]*TAU
    w=seq(81)
    width=(.212+.157*contraction)*abs(sin(w*np.pi))**1.39+.04
    g.add(L*(2*w-1),width*cos(v)+.21*L*(2*w-1),width*sin(v),.34)

def jaw(g,u):
    # Profile, closed lips and a hinged mandible suspended below the ear.
    outline=[(-.384,-.611),(-.39,-.37),(-.529,-.18),(-.56,.156),
             (-.458,.462),(-.204,.635),(.116,.665),(.358,.567),(.481,.378),
             (.497,.258),(.473,.199),(.527,.092),(.609,-.021),(.582,-.055),
             (.503,-.063),(.511,-.119),(.541,-.158),(.496,-.172),
             (.526,-.209),(.491,-.243),(.489,-.319),(.434,-.392),
             (.251,-.396),(.13,-.533),(.147,-.687)]
    g.trace(outline,2270,.91,.108,.191,7,True)
    h=seq(1000)
    r=seq(16)[:,None]
    a=np.pi*(.139+1.068*h)
    g.add(-.056+(.524-.089*r)*cos(a),.121+(.55-.069*r)*sin(a),.119-.16*r,.17)
    for s in (1.,.72):
        ear=np.array([(-.16,-.05),(-.207,.083),(-.166,.164),(-.069,.133),
                      (-.064,.014),(-.138,-.084),(-.16,-.05)])
        g.trace((ear+[.142,-.03])*s+[-.142,.03],395,.63,.123,smooth=True)
    for eye in [[(.268,.219),(.378,.268),(.448,.255)],
                [(.307,.166),(.412,.16),(.366,.136)],
                [(.497,-.176),(.426,-.175),(.389,-.186)]]:
        g.trace(eye,210,.67,.141,smooth=True)
    lock=.5-.5*cos(4*np.pi*u)
    edge=[(-.03,.026),(.058,-.307),(.312,-.391),(.443,-.368),(.463,-.273),
          (.243,-.249),(.135,-.159),(.084,.016),(-.03,.026)]
    x,y=path(edge,946,True).T
    d=seq(14)[:,None]
    angle=.121*(1.-lock)
    g.add(x*cos(angle)+y*sin(angle),y*cos(angle)-x*sin(angle)+.074*d,
          .146-.041*d,.29+.369*lock)
    a=seq(330)*TAU
    r=.049+.126*((u*3)%1.)
    g.circle(.027,.011,.036,.84,.16)
    g.add(.026+r*cos(a),.01+r*sin(a),.16,.83*(1.-((u*3)%1)))

def earth_points():
    # Simplified coastlines in longitude and latitude.
    land=Image.new('1',(1440,720))
    pen=ImageDraw.Draw(land)
    for p in [
        [(-17,15),(-8,34),(11,37),(31,31),(43,12),(51,11),(42,-2),
         (39,-17),(32,-30),(20,-35),(10,-18),(9,2),(-9,6)],
        [(-10,36),(-8,43),(1,44),(-6,50),(11,55),(7,60),(19,71),
         (47,67),(74,74),(102,78),(162,68),(178,62),(161,53),(142,59),
         (137,43),(119,35),(122,23),(104,14),(102,2),(96,18),(85,23),
         (78,8),(68,23),(56,25),(45,32),(41,43),(31,41),(27,37),(18,43),(10,46),(5,38)],
        [(35,31),(52,26),(57,21),(45,12)],[(113,-24),(134,-12),(140,-17),
         (146,-11),(153,-29),(140,-39),(132,-32),(115,-35)],
        [(-168,65),(-157,71),(-117,70),(-99,75),(-82,71),(-62,57),
         (-75,44),(-81,26),(-88,30),(-97,21),(-82,9),(-97,14),
         (-116,28),(-128,50),(-145,62),(-161,56)],
        [(-81,7),(-70,12),(-53,4),(-36,-6),(-42,-23),(-57,-35),(-67,-55),(-75,-41),(-74,-15)],
        [(-55,59),(-74,77),(-49,84),(-17,81),(-27,70)],
        [(131,31),(138,36),(143,44),(145,42),(141,34)],
        [(95,6),(108,-6),(117,-9),(114,-4),(104,2)],
        [(44,-25),(49,-13),(51,-18),(47,-26)], [(-7,50),(-6,59),(1,53)]]:
        pen.polygon([(int((x+180)*4),int((90-y)*4)) for x,y in p],fill=1)
    rng=np.random.default_rng(413)
    x=rng.uniform(-np.pi,np.pi,128000)
    y=np.arcsin(rng.uniform(-1,1,len(x)))
    mask=np.array(land)[((.5-y/np.pi)*720).astype(int),((x/TAU+.5)*1440).astype(int)]
    return x[mask],y[mask]

def globe(g,u,land):
    # A rotating globe built from equal-area dots, meridians and parallels.
    def project(lon,lat,w):
        t=lon-.59-2.22*(u-.5)
        front=cos(t)*cos(lat)
        g.add(.624*sin(t)*cos(lat),.624*sin(lat),.624*front,
              w*(.105+.895*ease(front*7)))
    project(*land,.53)
    project(seq(22)[:,None]*TAU,(seq(392)-.5)*np.pi,.31)
    project(seq(641)*TAU,(seq(14)[:,None]-.5)*2.77,.25)
    for j in range(3):
        g.circle(0,0,.625+.006*j,.49,n=1600)
    a=seq(2110)*TAU
    for i in range(2):
        X=.837*cos(a)
        Y=.21*sin(a)
        j=.41*i-.17
        g.add(X*cos(j)-Y*sin(j),X*sin(j)+Y*cos(j),.82*sin(a),
              (.08+.66*((a/TAU-u*1.6+i*.5)%1.)**8)*(.35+.65*(sin(a)>0)))

def pulse(g,u):
    # A revolving cross and a travelling pulse end the sequence.
    g.cross(0,.122,.452,.103)
    a=seq(1410)*TAU
    for k in range(8):
        r=.555+.008*k
        g.add(r*cos(a),.108+r*sin(a),-.061,
              .07+.32*((a/TAU-u+.099*k)%1.)**4)
    for k in [-1,1]:
        t=seq(410)
        g.add(k*(.615+.186*t),.11+.002*sin(6*t),0,.53)
    x=seq(1700)*1.61-.805
    q=seq(12)[:,None]-.5
    h=-.578+.018*q
    y=.024*np.exp(-((x+.203)/.063)**2)-.048*np.exp(-((x+.082)/.029)**2)
    y+=.168*np.exp(-((x+.018)/.024)**2)-.085*np.exp(-((x-.034)/.027)**2)
    y+=.055*np.exp(-((x-.155)/.052)**2)
    trace=(x/1.61+.5-2*u)%1
    g.add(x,h+y,.208,.165+.82*trace**7)

def make():
    land=earth_points()
    scenes=(nail,soil,wash,clinic,record,shield,muscle,jaw,
            lambda g,u:globe(g,u,land),pulse)
    def draw(i,v):
        g=Etch()
        scenes[i](g,v)
        yaw=.34*sin(4.44*v-.96)
        if i in (0,2,7): yaw*=.57
        if i==8: yaw*=.25
        return g.finish(yaw,.038*sin(TAU*v),.022*sin(TAU*v-.44))
    def frame(t):
        t=float(np.clip(t,0,60.-1./30.))
        i=int(t//6)
        left=t-i*6
        if i and left<.45:
            i-=1
            left+=6.
        a=draw(i,left/6.)
        if i==9 or left<=5.55:return a
        f=ease((left-5.55)/.9)
        b=draw(i+1,(left-6.)/6.)
        # Continuous ink wash: light traces dissolve while the next form arrives.
        for points,r in [(a,f),(b,f-1)]:
            x,y=points[:,:2].T.copy()
            theta=.43*r*(1.09-x*x-y*y)
            k=1.-.096*r*r
            points[:,0]=k*(x*cos(theta)-y*sin(theta))
            points[:,1]=k*(x*sin(theta)+y*cos(theta))
            points[:,2]*=1.-abs(r)
        # Trade one half of each sample set without sudden changes in density.
        def thin(p,k):
            p[::2,2]*=1.+k
            if k>=1.:return p[::2]
            p[1::2,2]*=1.-k
            return p
        a=thin(a,ease(f*3.))
        b=thin(b,ease((1.-f)*3.))
        return np.vstack((a,b))
    return frame




