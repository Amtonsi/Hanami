"""Ten kinetic reliefs. World units are relative to the half-width of the image."""
import numpy as np

TAU=2*np.pi
N=56500

def ease(a):
    t=np.clip(a,0.,1.)
    return t*t*(3.-2.*t)

def trace(nodes,curved,closed):
    """Arc-length samples of a polyline or interpolating cubic spline."""
    p=np.asarray(nodes,float)
    if closed:p=np.vstack((p,p[0]))
    if curved:
        a,p1,p2,b=np.array([p[:-1],p[:-1],p[1:],p[1:]])
        a[1:]=p[:-2]
        b[:-1]=p[2:]
        if closed:a[0],b[-1]=p[-2],p[1]
        t=np.arange(12)[None,:,None]/12
        A,B,C,D=[v[:,None,:] for v in (a,p1,p2,b)]
        q=B+.5*t*((C-A)+t*((2*A-5*B+4*C-D)+t*(3*(B-C)+D-A)))
        p=np.vstack((q.reshape(-1,p.shape[1]),p[-1]))
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    u=np.linspace(0,length[-1],max(10,int(length[-1]*730)))
    return np.array([np.interp(u,length,col) for col in p.T])

class Relief:
    def __init__(self):
        self.data=[]
        self.center=(0.,0.)
        self.scale=1.
        self.tag=0

    def add(self,x,y,z,w,phase=None):
        x,y,z,w=np.broadcast_arrays(x,y,z,w)
        cx,cy=self.center
        n=x.size
        if phase is None:phase=np.linspace(0,1,n)
        self.data.append(np.column_stack((cx+self.scale*x.ravel(),cy+self.scale*y.ravel(),
                         z.ravel()*self.scale,w.ravel(),np.full(n,self.tag),phase)))

    def pen(self,p,z=0.,w=1.,curve=True,loop=False):
        pts=trace(p,curve,loop)
        if len(pts)==3:self.add(*pts,w)
        else:self.add(*pts,z,w)

    def form(self,nodes,depth=.12,layers=8,w=1.,curve=True,z=0.,loop=True):
        """Ribs of a rounded extrusion, strongest along the front silhouette."""
        x,y=trace(nodes,curve,loop)
        cx,cy=(x.max()+x.min())*.5,(y.max()+y.min())*.5
        for i,u in enumerate(np.linspace(-1,1,layers)):
            k=1.-.065*u*u
            self.add(cx+k*(x-cx),cy+k*(y-cy),z+u*depth,
                     w*(1.15 if i==layers-1 else .27 if i else .55))

    def oval(self,x,y,a,b=None,z=0.,w=1.,tilt=0.):
        if b is None:b=a
        t=np.linspace(0,TAU,max(30,int(2500*(a+b))))
        u=a*np.cos(t)
        v=b*np.sin(t)
        self.add(x+u*np.cos(tilt)-v*np.sin(tilt),y+u*np.sin(tilt)+v*np.cos(tilt),z,w)

    def ball(self,x,y,r,w=1.,z=0.):
        for a in np.linspace(-1.3,1.3,9):
            self.oval(x,y,r*np.cos(a),z=z+r*np.sin(a),w=.55*w)

    def finish(self,index):
        data=np.vstack(self.data)
        # Uniformly resample each drawing along a weighted arclength.
        mass=np.cumsum(np.sqrt(data[:,3]))
        q=np.searchsorted(mass,(np.arange(N)+.5)*mass[-1]/N)
        p=data[q].astype('f')
        p[:,3]=np.sqrt(p[:,3])
        p[:,3]*=18500/p[:,3].sum()
        # Pair neighbouring directions during the dispersal between scenes.
        theta=np.arctan2(p[:,1],p[:,0])
        radius=np.hypot(p[:,0],p[:,1])
        order=np.argsort(np.floor(64*theta)+radius*.8)
        return p[order]

def dog(g):
    # Muzzle and forehead, flowing into the long guard hairs on the chest.
    g.form([(-.61,-.58),(-.49,-.27),(-.59,.05),(-.52,.39),(-.33,.57),
            (-.07,.6),(.14,.55),(.28,.39),(.34,.27),(.51,.21),(.79,.16),
            (.78,.02),(.69,-.10),(.45,-.16),(.3,-.24),(.08,-.27),
            (.05,-.46),(.15,-.67)],.155,10,loop=False)
    g.form([(-.43,.44),(-.29,.49),(-.08,.38),(-.14,.18),(-.20,-.11),
            (-.37,-.29),(-.55,-.24),(-.68,.04),(-.59,.31)],.083,10,z=.165)
    g.form([(.64,.15),(.72,.20),(.82,.16),(.8,.046),(.73,.014),(.66,.071)],.046,11,z=.035)
    g.oval(.742,.12,.028,.019,z=.11,w=2.)
    g.tag=1
    g.form([(.018,.285),(.10,.345),(.202,.305),(.122,.25)],.042,7,z=.222)
    g.ball(.12,.299,.043,2.4,.241)
    g.tag=0
    g.pen([(-.015,.38),(.086,.415),(.205,.382)],.201,1.35)
    for k in range(5):
        d=k*.007
        g.pen([(.74,.018),(.631,-.06+d),(.34,-.099+d),(.188,-.018+d)],.138+d,.92)
        g.pen([(-.61,-.42+d),(-.282,-.491+d),(.063,-.41+d)],.13+d,.77)
    g.oval(-.024,-.541,.068,.071,z=.18,w=1.42)
    g.oval(-.024,-.541,.05,.054,z=.18,w=1.15)
    for k in np.arange(15)/15:
        g.pen([(-.5+.34*k,.39),(-.57+.32*k,.13),(-.41+.14*k,-.20)],.25,.25)
        g.pen([(-.444+.22*k,-.03),(-.39+.32*k,-.29),(-.32+.36*k,-.417)],.1,.19)
    for x,y in [(.51,.075),(.44,.035),(.565,.023),(.51,-.018)]:
        g.oval(x,y,.009,z=.137,w=1.2)

def hand(g):
    # Open palm. Each finger has a different length, bend and web.
    p=[(-.34,-.68),(-.34,-.44),(-.47,-.20),(-.57,.14),(-.568,.30),
       (-.52,.334),(-.46,.292),(-.39,.033),(-.405,.475),(-.35,.544),
       (-.28,.501),(-.239,.148),(-.202,.622),(-.139,.68),(-.071,.63),
       (-.08,.175),(.028,.536),(.096,.573),(.154,.515),(.088,.064),
       (.094,-.054),(.233,.108),(.35,.168),(.403,.114),(.352,.024),
       (.229,-.16),(.033,-.423),(.018,-.68)]
    g.form(p,.082,8,loop=False)
    g.pen([(-.393,.014),(-.22,.002),(-.056,-.083)],.112,.91)
    g.pen([(-.381,-.135),(-.222,-.071),(-.024,-.022)],.114,.82)
    g.pen([(.107,-.052),(-.02,-.16),(-.08,-.337)],.114,.96)
    for x,y in [(-.51,.19),(-.334,.34),(-.135,.418),(.071,.355)]:
        for i in [0,.013]:g.pen([(x-.04,y+i),(x,y+i-.009),(x+.04,y+i)],.12,.84)
    for x,y in [(-.27,-.206),(-.12,-.143)]:
        g.ball(x,y,.019,2.,.145)
        for r in [.033,.062,.09]:g.oval(x,y,r,z=.138,w=.55)
    g.tag=2
    for x,y,r in [(.54,.155,.132),(.724,.384,.063),(.595,-.22,.05)]:
        a=np.linspace(0,TAU,520)
        for u in np.linspace(-1.4,1.4,13):
            f=np.cos(u)
            g.add(x+r*f*np.sin(a)*(1.-.44*np.cos(a)),y+1.41*r*np.cos(a),
                  r*np.sin(u)*np.abs(np.sin(a)),.75)

def faucet(g):
    # Brass spout, handle and a threaded aerator.
    g.form([(-.82,.38),(-.21,.38),(-.14,.34),(-.14,.213),(.077,.213),
            (.077,.399),(-.084,.554),(-.82,.554)],.097,9,loop=False)
    for y in [.18,.202,.24]:g.oval(-.03,y,.137,.018,w=1.7)
    for x in np.linspace(-.15,.09,21):g.pen([(x,.18),(x,.23)],.073,.85)
    g.form([(-.534,.55),(-.534,.65),(-.422,.65),(-.422,.55)],.07,5,curve=False)
    g.form([(-.676,.628),(-.685,.695),(-.268,.695),(-.275,.628)],.036,5)
    g.tag=3
    for i in range(21):
        u=np.linspace(0,1,451)
        a=TAU*i/21+.44*u
        g.add(-.028+(.102-.034*u)*np.cos(a)+.008*np.sin(10*u+a),
              .178-.575*u,(.102-.032*u)*np.sin(a),.58,u)
    g.tag=0
    g.form([(-.44,-.45),(-.36,-.355),(.224,-.355),(.35,-.428),(.307,-.579),
            (-.34,-.579)],.156,9)
    g.pen([(-.436,-.438),(-.32,-.476),(.23,-.476),(.34,-.435)],.169,1.64)
    g.tag=4
    rng=np.random.default_rng(16)
    for i in range(34):
        x,y=rng.uniform(.193,.674),rng.uniform(-.305,.199)
        r=rng.uniform(.014,.081)
        g.oval(x,y,r,z=.083,w=.86)
        g.oval(x-r*.36,y+r*.36,r*.17,r*.1,z=.12,w=1.)

def plus(g,x,y,r,z=.12,depth=.035):
    a=.335
    shape=[(-a,1),(a,1),(a,a),(1,a),(1,-a),(a,-a),(a,-1),
           (-a,-1),(-a,-a),(-1,-a),(-1,a),(-a,a)]
    g.form([(x+r*u,y+r*v) for u,v in shape],depth,10,curve=False,z=z)

def clinic(g):
    # Split facade, glass doors, window reveals and canopy.
    def box(x,y,w,h,z,d):
        g.form([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],d,5,curve=False,z=z)
    for s in [-1,1]:
        box(s*.32,-.54,s*.42,.805,-.1,.138)
        for y in np.arange(-.385,.23,.186):
            for x in [.446,.614]:box(s*x-.049,y,.098,.097,.06,.02)
    box(-.32,-.545,.64,1.12,0,.18)
    box(-.246,-.53,.492,.326,.219,.041)
    box(-.279,-.216,.558,.045,.276,.051)
    g.pen([(0,-.52),(0,-.198)],.286,1.42)
    for i in [-1,1]:
        for y in [-.076,.071]:box(i*.116-.071,y,.142,.094,.18,.01)
    g.tag=5
    plus(g,0,.356,.156,.246)
    g.tag=0
    for j in range(4):
        x=.261+.03*j
        y=-.54-j*.027
        g.pen([(-x,y),(x,y)],.257+j*.05,1.4)

def shield(g):
    g.center=(-.22,0.)
    g.form([(0,.622),(.218,.51),(.50,.45),(.486,-.037),(.37,-.341),
            (0,-.654),(-.37,-.341),(-.486,-.037),(-.50,.45),(-.218,.51)],.082,11)
    g.form([(0,.534),(.41,.389),(.381,-.128),(0,-.534),
            (-.381,-.128),(-.41,.389)],.07,4,.65)
    g.form([(-.27,.024),(-.191,.11),(-.059,-.014),(.216,.255),
            (.296,.175),(-.055,-.186)],.034,8,1.32,False,.131)
    g.tag=6
    g.center=(.548,.088)
    def syringe(x,y):
        return .888*x+.46*y,-.46*x+.888*y
    for y,r in [(-.285,.035),(-.203,.091),(.32,.107),(.337,.17),(.536,.12),(.563,.12)]:
        a=np.linspace(0,TAU,428)
        g.add(*syringe(r*np.cos(a),y),r*np.sin(a),.87)
    for i in range(14):
        x,z=.101*np.cos(i*TAU/14),.101*np.sin(i*TAU/14)
        g.pen([syringe(0,-.29),syringe(x,-.205),syringe(x,.325)],z,.54,False)
    for x in [-.04,.04]:g.pen([syringe(x,.33),syringe(x,.54)],0.,1.62)
    for y in np.linspace(-.148,.254,11):
        g.pen([syringe(-.09,y),syringe(.026,y)],.114,1.11)
    g.pen([syringe(0,-.29),syringe(0,-.632)],0.,2.8)

def pets(g):
    g.scale=.586
    g.center=(-.434,-.036)
    dog(g)
    g.center=(.444,-.087)
    g.scale=.642
    g.tag=7
    g.form([(-.49,.103),(-.49,.778),(-.165,.522),(.176,.514),(.48,.757),
            (.48,.125),(.477,-.151),(.262,-.421),(0,-.514),(-.264,-.419),(-.485,-.161)],.095,9)
    for s in (-1,1):
        g.pen([(s*.211,.448),(s*.423,.637),(s*.428,.278)],.118,1.3,False)
        g.form([(s*.084,.144),(s*.219,.231),(s*.359,.198),(s*.232,.108)],.031,6,z=.119)
        g.oval(s*.219,.176,.015,.057,z=.161,w=1.99)
        g.pen([(0,-.121),(s*.076,-.206),(s*.215,-.16)],.125,1.53)
        for i in np.arange(4):
            g.pen([(s*.184,-.085-i*.033),(s*.42,-.038-i*.068),
                   (s*(.65+i*.023),.013-i*.106)],.136,.92)
        g.pen([(s*.361,-.373),(s*.41,-.534),(s*.54,-.751)],.095,1.25)
    g.form([(-.085,-.037),(.091,-.037),(0,-.135)],.027,6,z=.145)
    for s in (-1,0,1):
        g.pen([(s*.135,.516),(s*.103,.426),(s*.068,.343)],.14,1.05)

def nerves(g):
    """The cerebral lobes are folded shells with a descending branching cord."""
    rng=np.random.default_rng(108)
    for side in (-1,1):
        for phi in np.linspace(-1.28,1.28,13):
            u=np.linspace(0,TAU,834)
            x=np.cos(u)*np.cos(phi)
            y=np.sin(u)*np.cos(phi)
            z=np.sin(phi)+0*x
            fold=1.+.059*np.cos(11*u+3*np.cos(phi*5+u))+.027*np.sin(23*u-1.6*phi)
            g.add(side*(.295+.262*x*fold),.278+.378*y*fold,.282*z,2.1 if abs(phi)<.01 else .72)
        # Interior sulci curve around the midline.
        for j in range(10):
            a=np.linspace(-1.2,1.2,275)
            y=np.sin(a)*.328
            x=(j-4.5)*.042*np.cos(a)+.03*np.sin(a*10+j)
            g.add(side*(.292+x),.278+y,.23*np.cos(a),1.05)
        for i in range(8):
            y=-.13-.065*i
            reach=.22+.47*(1-i*.101)
            for k in range(3):
                x=side*reach*rng.uniform(.72,1.08)
                dx,dy=rng.uniform(-.07,.07,2)
                g.pen([(0,y),(.14*side,y+.01),(.65*x,y+.053+dy),
                       (x+dx,y-.067+dy)],.06+k*.021,.91)
                for f in [-1,1]:
                    g.pen([(.65*x,y+.053+dy),(.82*x,y+.057+dy),
                           (x+dx+.065*f,y+.024+dy+f*.092)],.065,.51)
    for i in range(12):
        y=np.linspace(-.683,.103,548)
        u=TAU*i/12+y*9
        g.add(.06*np.cos(u),y,.065*np.sin(u),.75)
    g.tag=8
    for i in range(4):
        y=np.linspace(-.664,.274,761)
        x=.026*np.cos(33*y+i)+np.sign(i-1.5)*.219*ease((y+.039)/.344)
        g.add(x,y,.23,1.54)

def earth(g):
    """Longitude/latitude in degrees. Coasts are simplified for this scale."""
    def sphere(lon,lat,r,w):
        lon,lat=np.radians(lon),np.radians(lat)
        g.add(r*np.sin(lon)*np.cos(lat),r*np.sin(lat),r*np.cos(lon)*np.cos(lat),w)
    for a in range(-180,180,15):sphere(a,np.linspace(-89.,89.,812),.609,.36)
    for b in range(-75,81,15):sphere(np.linspace(-180.,180.,1194),b,.609,.43)
    coasts=[
      [(-17,15),(-12,27),(-6,36),(9,37),(12,32),(25,32),(34,30),(44,12),(51,11),
       (42,0),(40,-16),(33,-24),(30,-32),(18,-35),(12,-23),(9,-5),(8,4),(-8,5)],
      [(-9,36),(-8,44),(-1,46),(-4,49),(7,54),(13,56),(5,59),(12,66),(25,71),(46,67),
       (62,72),(74,70),(101,76),(140,71),(177,67),(171,61),(153,58),(160,51),(137,54),
       (132,43),(119,40),(121,29),(109,20),(108,10),(102,12),(102,2),(96,15),(89,22),
       (78,8),(70,21),(56,25),(53,18),(43,13),(36,30),(26,36),(19,41),(17,45),
       (16,38),(11,43),(4,43),(1,39)],
      [(112,-22),(125,-15),(138,-18),(143,-11),(153,-25),(148,-39),(135,-34),(116,-35)],
      [(-165,68),(-138,69),(-113,72),(-78,72),(-67,57),(-58,51),(-71,41),(-80,31),
       (-81,25),(-92,29),(-96,21),(-81,10),(-78,7),(-90,12),(-108,23),(-118,33),
       (-125,50),(-151,60),(-166,56),(-167,63)],
      [(-80,10),(-70,12),(-49,1),(-35,-7),(-41,-21),(-53,-32),(-67,-54),(-74,-51),
       (-71,-21),(-80,-9)],
      [(-59,61),(-42,59),(-17,76),(-30,84),(-66,81),(-54,70)],
      [(-7,50),(-2,51),(0,56),(-5,59)],[(43,-21),(49,-13),(47,-25)],
      [(130,31),(140,38),(144,44),(140,34)],[(107,-7),(105,-5),(115,-7)],
      [(96,5),(100,4),(106,-5)],[(109,1),(117,7),(119,-3),(111,-3)]]
    rng=np.random.default_rng(511)
    for shape in coasts:
        line=np.array(shape+[shape[0]])
        # Short geodesic segments and a stippled interior.
        for a,b in zip(line,line[1:]):
            p=np.linspace(a,b,int(np.linalg.norm(a-b)*10)+2)
            sphere(*p.T,.62,1.87)
        lo,hi=line.min(axis=0),line.max(axis=0)
        x,y=rng.uniform(lo,hi,(int(np.prod(hi-lo)*.76)+1,2)).T
        keep=np.zeros(len(y),bool)
        for a,b in zip(line,line[1:]):
            if a[1]!=b[1]:
                keep^=((a[1]>y)!=(b[1]>y))&(x<a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))
        sphere(x[keep],y[keep],.616,.95)
    g.tag=9
    for r in [.629,.648,.684]:
        g.oval(0,0,r,w=1.14 if r<.64 else .43)

def clock(g):
    for r in [.55,.574,.60,.625]:
        for z in np.linspace(-.051,.051,3):
            g.oval(0,0,r,z=z,w=.82)
    for i in range(60):
        a=i*TAU/60
        long=i%5==0
        r=.429 if long else .493
        for da in np.linspace(-.012,.012,6 if long else 2):
            d=np.array([np.sin(a+da),np.cos(a+da)])
            g.pen([d*r,d*.536],.08,1.64)
    g.form([(-.092,.618),(-.092,.708),(.092,.708),(.092,.618)],.045,5,curve=False)
    for s in [-1,1]:
        g.form([(s*.297,.542),(s*.373,.632),(s*.47,.55),(s*.397,.478)],.04,5,curve=False)
    g.ball(0,0,.043,2.,.174)
    for tag,length,base in [(10,.321,.042),(11,.438,.024),(12,.512,.008)]:
        g.tag=tag
        g.form([(-base,-.082),(-base,.144),(0,length),(base,.144),(base,-.082)],
               .013,6,1.8,False,.118+tag*.003)

def heart(g):
    # Fourier heart surface. A cross sits in front, with an ECG running through.
    t=np.linspace(0,TAU,2100)
    x=.044*16*np.sin(t)**3
    y=.043*(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))
    for u in np.linspace(-1.18,1.18,24):
        r=.4+.6*np.cos(u)
        g.add(r*x,.076+r*y,.18*np.sin(u),.46+.47*np.cos(2*u)**2)
    plus(g,0,.051,.23,.213,.057)
    g.tag=13
    pts=[(-.842,-.055),(-.526,-.055),(-.454,.016),(-.383,-.154),(-.326,.203),
         (-.26,-.055),(-.12,-.055),(.16,-.055),(.302,-.055),(.369,.026),
         (.423,-.055),(.843,-.055)]
    for k in range(6):
        g.pen([(u,v+k*.0035) for u,v in pts],.324,1.97,False)

def make():
    models=[]
    for j,sketch in enumerate([dog,hand,faucet,clinic,shield,pets,nerves,earth,clock,heart]):
        g=Relief()
        sketch(g)
        models.append(g.finish(j))
    phase=np.linspace(0,TAU,N,dtype='f')
    swirl=np.sin(phase*43)
    curl=np.cos(phase*19)
    def pose(j,s):
        x,y,z,w,tag,a=models[j].T.copy()
        q=TAU*s/6
        turn=.32*np.sin(q*.84-.75)
        tilt=.102*np.sin(q*.74+.7)
        if j==7:
            turn=-.44-(s-3)*.527
            tilt=.19+.05*np.cos(q)
        if j in (0,5):
            blink=np.exp(-((s-2.31)/.089)**2)+np.exp(-((s-4.9)/.084)**2)
            m=tag==1
            base=.296 if j==0 else .15
            y[m]-=(y[m]-base)*blink*.93
            m=tag==7
            y[m]+=.022*np.cos(q+.53)
        if j==1:
            m=tag==2
            y[m]-=.117*np.sin(.85*q-.43)
            w[m]*=.93+.26*np.sin(1.7*q)
        if j==2:
            m=tag==3
            x[m]+=.006*np.sin(a[m]*18.-q*13)
            w[m]*=.92+.74*np.sin(32*a[m]-q*14)
            m=tag==4
            x[m]+=.033*np.sin(2*q+8*x[m])
            y[m]+=.134*np.sin(q-.26+3*y[m])
        if j==3:
            w[tag==5]*=1.2+.49*np.cos(q*3.1)
        if j==4:
            m=tag==6
            x[m]+=.046*np.cos(q)
            y[m]+=.079*np.cos(q)
        if j==6:
            m=tag==8
            w[m]*=.42+6.*np.exp(-((a[m]-(s*.82%1.))/.09)**2)
        if j==8:
            for n,angle in [(10,-.916+s*.023),(11,.86+s*.12),(12,2.1+s*1.86)]:
                m=tag==n
                c,b=np.cos(angle),np.sin(angle)
                x[m],y[m]=x[m]*c+y[m]*b,y[m]*c-x[m]*b
        if j==9:
            beat=np.exp(-((s%1.-.24)/.075)**2)+.55*np.exp(-((s%1.-.46)/.094)**2)
            m=tag==0
            x[m]*=1.+.054*beat
            y[m]*=1.+.054*beat
            w[~m]*=.75+3*np.exp(-((x[~m]-1.7*((s*.61)%1.-.5))/.13)**2)
        # Rigid camera orbit with a shallow elevation and soft depth falloff.
        c,b=np.cos(turn),np.sin(turn)
        X,Z=c*x+b*z,c*z-b*x
        c,b=np.cos(tilt),np.sin(tilt)
        Y,Z=c*y-b*Z,c*Z+b*y
        if j==7:
            back=tag!=9
            w[back]*=.095+1.69*ease((Z[back]+.097)/.21)
            rim=~back
            X[rim],Y[rim],Z[rim]=x[rim],y[rim],0
        else:
            w*=1.+.56*Z
        scale=1./(1.-Z*.124)
        w*=1.+.155*np.sin(17*a-q*2.7+Z)
        return np.column_stack((X*scale*.965,Y*scale*.965,w)).astype('f')

    def frame(t):
        j=min(9,max(0,int(t/6.)))
        s=t-j*6.
        if s<.54 and j>0:j-=1;s+=6.
        p=pose(j,s)
        if s>=5.46 and j<9:
            u=ease((s-5.46)/1.08)
            f=np.float32(np.sin(u*np.pi))
            v=pose(j+1,s-6.)
            p*=1.-u
            p+=u*v
            # The cloud follows curved paths, with no cut or frame of black.
            x,y=p[:,0].copy(),p[:,1].copy()
            p[:,0]+=f*(.038*swirl-.139*y)
            p[:,1]+=f*(.028*curl+.109*x)
            p[:,2]*=1.-.31*f
        p[:,2]*=min(1.,19800./p[:,2].sum())
        return p
    return frame

