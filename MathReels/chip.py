"""Processor. From a planar MOSFET to a conceptual CPU floorplan."""
import numpy as np
from numpy import pi, cos, sin


def smooth(s):
    v=np.clip(s,0.,1.)
    return v*v*(3.-2.*v)


class Etch:
    """Material points carry local reveal times and electrical activity."""
    def __init__(self):
        self.items=[]
        self.layer(0.)
        self.density=320

    def layer(self,start,lift=.0,signal=0):
        self.start,self.lift,self.signal=start,lift,signal

    def ink(self,x,y,z,w,phase=-1.):
        a=np.broadcast_arrays(x,y,z,w,self.start,self.lift,self.signal,phase)
        self.items.append(np.stack(a,axis=-1).reshape(-1,8).astype('f'))

    def path(self,points,w=.54,trace=False,n=None):
        p=np.array(points,'f')
        d=np.linalg.norm(np.diff(p,axis=0),axis=1)
        arc=np.r_[0,np.cumsum(d)]
        u=np.linspace(0.,1.,n or max(16,int(self.density*arc[-1])),dtype='f')
        x,y,z=[np.interp(u*arc[-1],arc,axis) for axis in p.T]
        self.ink(x,y,z,w,u if trace else -1.)

    def rect(self,x,y,z,a,b,w=.55):
        self.path([(x-a,y-b,z),(x+a,y-b,z),(x+a,y+b,z),
                   (x-a,y+b,z),(x-a,y-b,z)],w)

    def block(self,x,y,z,a,b,h,w=.56,hatch=4):
        self.rect(x,y,z+h,a,b,w)
        self.rect(x,y,z,a,b,.56*w)
        for i in (-1,1):
            for j in (-1,1):
                self.path([(x+a*i,y+b*j,z),(x+a*i,y+b*j,z+h)],w)
        if hatch:
            u=np.linspace(-1.,1.,max(13,int(2*a*self.density*.61)))
            v=np.linspace(-1.,1.,hatch+2)[1:-1,None]
            self.ink(x+a*u,y+b*v,z+h,w*.225)
            self.ink(x+a*u,y-b,z+h*(1+v)*.5,w*.182)
            u=np.linspace(-1.,1.,max(13,int(2*b*self.density*.55)))
            self.ink(x+a,y+b*u,z+h*(1+v)*.5,w*.18)

    def via(self,x,y,z,h,r=.025):
        t=np.linspace(0,2*pi,39)
        for at in (z,z+h):
            self.ink(x+r*cos(t),y+r*sin(t),at,.51)
        a=np.linspace(0,2*pi,11)[:-1,None]
        self.ink(x+r*cos(a),y+r*sin(a),z+h*np.linspace(0,1,39),.28)

    def pack(self):
        p=np.concatenate(self.items)
        size=min(71300,max(46800,len(p)))
        if size!=len(p):
            k=np.linspace(0,len(p)-1,size).round().astype(int)
            p=p[k]
            if size>k[-1]+1:
                p[:,3]/=np.bincount(k)[k]
        return np.ascontiguousarray(p.T)


def transistor(g,j):
    # Source and drain are doped regions in the same silicon substrate.
    twin=j==2
    lanes=(-.315,.315) if twin else (0.,)
    depth=.24 if twin else .396
    g.density=244 if twin else 407
    g.layer(-1.)
    g.block(0.,0.,-.322,.638,.589 if twin else .461,.292,.63,14)
    rng=np.random.default_rng(128)
    xy=rng.random((2,5109))*2.-1.
    g.ink(.628*xy[0],(.574 if twin else .441)*xy[1],
          -.031-.282*rng.random(5109),.122)
    if twin:
        g.rect(0.,.315,-.026,.593,.258,.64)
    for k,y in enumerate(lanes):
        sign=1 if k==0 else -1
        g.layer(-.5 if j==1 else .27+k*.21)
        for x in (-.351,.351):
            g.block(x,y,-.145,.162,depth,.115,.68,8)
            # Distribution of dopants in each diffusion.
            p=rng.random((3,1844))
            g.ink(x+.316*(p[0]-.5),y+depth*(2*p[1]-1),
                  -.041-.098*p[2],.247)
        g.layer(-1 if j==1 else 1.03+k*.21,.074)
        g.block(0.,y,-.03,.207,depth,.028,.76,4)
        g.layer(-1 if j==1 else 1.71+k*.19,.186)
        g.block(0.,y,-.002,.184,depth,.181,.82,13)
        g.layer(-1 if j==1 else 2.45+k*.14,.143)
        for x in (-.369,0.,.369):
            bottom=.179 if x==0 else -.029
            g.via(x,y,bottom,.342-bottom,.037)
            g.block(x,y,.342,.102,.107,.041,.72,4)
        if j==1:
            # Positive gate voltage establishes an inversion channel.
            g.layer(.58,0.,1)
            for x in np.linspace(-.143,.143,7):
                for v in np.linspace(-.33,.33,5):
                    g.path([(x,v,.073),(x,v,-.093)],.78,True)
            ax=np.linspace(-.179,.179,182)
            row=np.linspace(-.375,.375,19)[:,None]
            g.ink(ax,row,-.041,.576,(ax+.179)/.358)
        g.layer(.5 if j==1 else 3.14,0.,sign)
        for v in np.linspace(-.84,.84,9):
            x0,x1=-.367,.367
            g.path([(x0,y,.341),(x0,y,-.074),(x0,y+v*depth,-.054),
                    (x1,y+v*depth,-.054),(x1,y,-.074),(x1,y,.341)],.38,True)
    if twin:
        g.layer(3.21,.17)
        for x in (0.,.369):
            g.block(x,0.,.382,.047,.39,.042,.8,4)
            g.path([(x,-.315,.426),(x,.315,.426)],.59,True)
        for y in lanes:
            g.path([(-.369,y,.383),(-.551,y,.383)],.84,True)


def logic(g,adder):
    # A circuit symbol is a change of abstraction, not a process step.
    g.density=648
    def line(xy,w=.79,flow=False):
        g.path([(x,y,.0) for x,y in xy],w,flow)
    def dot(x,y,r=.021):
        a=np.linspace(0.,2*pi,136)
        radii=np.linspace(.3,1,7)[:,None]*r
        g.ink(x+radii*cos(a),y+radii*sin(a),.004,.377)
    def digit(x,y,bit,start):
        for state in (-1,1):
            g.layer(start,.05,bit*state)
            for h in np.linspace(-.004,.004,9):
                if state==1:
                    line([(x-.04,y+.041+h),(x+h,y+.079),(x+h,y-.079)],.59)
                else:
                    a=np.linspace(0.,2*pi,271)
                    g.ink(x+(.053+h)*cos(a),y+(.078+h)*sin(a),.008,.342)
    if not adder:
        # A series pair. The two drains meet at the output.
        g.layer(-1.)
        line([(-.06,.603),(.265,.603)])
        line([(.105,.603),(.105,.345)])
        line([(.105,-.345),(.105,-.581)])
        for k in range(3):
            y=-.581-k*.031
            line([(-.018+.037*k,y),(.228-.037*k,y)])
        for i in (-1,1):
            y=.238*i
            g.layer(.12,.06)
            line([(-.232,0),(-.232,y),(-.128 if i==1 else -.069,y)])
            line([(-.069,y-.135),(-.069,y+.135)],1.26)
            if i==1:
                a=np.linspace(0.,2*pi,227)
                g.ink(-.099+.03*cos(a),y+.03*sin(a),0.,.964)
            for x in np.linspace(-.038,-.015,7):
                line([(x,y+.108),(.105,y+.108)],.61)
                line([(x,y-.108),(.105,y-.108)],.61)
                line([(x,y-.123),(x,y+.123)],.41)
            g.layer(.51,.0,-i)
            for x in np.linspace(.012,.049,11):
                line([(.105,i*.488),(.105,i*.346),(x,i*.346),
                      (x,i*.13),(.105,i*.13),(.105,0),(.536,0)],.32,True)
        g.layer(-1.)
        for x in (-.232,.105):
            dot(x,0.)
        line([(.105,-.13),(.105,.13)])
        line([(-.569,0),(-.232,0)],.94,True)
        line([(.105,0),(.565,0)],.83)
        digit(-.692,0,1,.09)
        digit(.692,0,-1,.09)
    else:
        # Half adder. XOR gives the sum, AND gives the carry.
        g.layer(-.86)
        for y in (-.246,.246):
            line([(-.653,y),(-.471 if y>0 else -.366,y)],.85,True)
        for s in (-1,1):
            y=s*.246
            g.layer(-.86)
            x0=-.471 if s==1 else -.366
            dot(x0,y)
            z=y-s*.067
            line([(x0,y),(x0,y+s*.067),(-.11,y+s*.067)])
            line([(x0,y),(x0,-z),(-.11,-z)])
            g.layer(.31,.074)
            for k in np.linspace(-.004,.004,6):
                a=np.linspace(-pi/2,pi/2,398)
                r=.146+k
                if s<0:
                    g.ink(.09+r*cos(a),y+r*sin(a),0.,.42)
                    line([(.09,y+r),(-.111,y+r),(-.111,y-r),(.09,y-r)],.473)
                else:
                    h=np.linspace(-1.,1.,334)
                    for dx in (0.,-.036):
                        g.ink(-.146+dx+.046*(1-h*h)+k,y+r*h,0.,.373)
                    u=np.linspace(0.,1.,256)
                    for side in (-1,1):
                        g.ink(-.146+.42*u,y+r*(1-u**2.67)*side,0.,.44)
            g.layer(.75)
            line([(.273 if s==1 else .237,y),(.637,y)],.87)
            g.layer(.75,.0,3 if s>0 else 4)
            for h in np.linspace(-.009,.009,6):
                line([(.273 if s==1 else .237,y+h),(.637,y+h)],.38,True)
        digit(-.748,.246,1,.17)
        digit(-.748,-.246,2,.17)
        digit(.742,.246,3,.83)
        digit(.742,-.246,4,.83)

def traces(g):
    # Interconnects change direction between adjacent metal planes.
    g.layer(-1.)
    g.density=173
    g.block(0.,0.,-.356,.58,.495,.123,.61,12)
    for k in range(5):
        x=-.438+.219*k
        for i in (-1,1):
            g.block(x,.245*i,-.232,.086,.16,.04,.55,2)
            g.block(x,.245*i,-.192,.02,.157,.045,.75,3)
    for layer in range(3):
        z=-.05+layer*.176
        swap=layer%2
        for k in range(6):
            g.layer(.58+1.33*layer+.081*k,.18)
            p=(k-2.5)*.167
            if swap:
                g.block(p,0.,z,.033,.467,.029,.77,5)
            else:
                g.block(0.,p,z,.524,.033,.029,.77,4)
            x=(k-1.5 if k%2==0 else k-3.5)*.167
            a,b=(p,x) if swap else (x,p)
            if layer==0:
                g.via(a,b,-.192,.142,.019)
            else:
                g.via(a,b,z-.147,.147,.024)
            g.path([(-.467,p,z+.03),(a,p,z+.03),(.467,p,z+.03)] if not swap
                   else [(p,-.446,z+.03),(p,b,z+.03),(p,.446,z+.03)],.53,True)


def array(g):
    # Repeated standard-cell rows, each with a power rail boundary.
    g.density=312
    g.layer(-1.)
    g.block(0.,0.,-.163,.628,.529,.127,.6,6)
    for row in range(4):
        y=.361-.24*row
        for k in range(6):
            x=-.471+.188*k
            g.layer(.087*k+.38*row,.146)
            g.block(x,y,-.035,.083,.089,.059,.61,2)
            for s in (-1,1):
                g.rect(x,y+s*.04,.028,.064,.021,.62)
                for m in (-1,1):
                    g.path([(x+m*.027,y-.067,.039),(x+m*.027,y+.067,.039)],.58)
            g.layer(1.72+.17*row+.115*k,.11)
            g.path([(x-.087,y-.102,.073),(x+.088,y-.102,.073)],.84,True)
            if row!=3:
                dx=.188*((row+k)%3-1)
                dx=np.clip(x+dx,-.47,.47)-x
                g.path([(x,y,.037),(x,y,.135),(x,y-.146,.135),
                        (x+dx,y-.146,.135),(x+dx,y-.214,.135),(x+dx,y-.214,.028)],.78,True)
    for r in range(5):
        y=.479-.24*r
        g.layer(2.56+r*.16,.07)
        g.path([(-.573,y,.093),(.573,y,.093)],.589,True)


def registers(g,x,y,z,a,b,n,m):
    # Regular bit arrays and a row of decoder connections.
    g.rect(x,y,z,a,b,.74)
    for i in range(1,n):
        xx=x-a+2*a*i/n
        g.path([(xx,y-b,z),(xx,y+b,z)],.332)
    for i in range(1,m):
        yy=y-b+2*b*i/m
        g.path([(x-a,yy,z),(x+a,yy,z)],.34,i%5==1)


def core(g,x0,y0,scale,start,mini=False):
    # Stylized datapath, with a notched arithmetic logic unit.
    def path(xy,z=.115,weight=.72,flow=False):
        g.path([(x0+scale*x,y0+scale*y,z*scale) for x,y in xy],weight,flow)
    for i,(x,y,a,b) in enumerate([(-.31,.284,.209,.132),(.261,.296,.247,.121),
                                  (-.374,-.176,.148,.244),(.353,-.347,.151,.078)]):
        g.layer(start+i*.295,.121*scale)
        g.block(x0+x*scale,y0+y*scale,0.,a*scale,b*scale,.093*scale,.59,3)
        registers(g,x0+x*scale,y0+y*scale,.094*scale,
                  .885*a*scale,.847*b*scale,5 if mini else 10,4 if mini else 12)
    g.layer(start+1.24,.183*scale)
    alu=[(-.112,.022),(.096,.022),(.154,-.052),(.214,.022),
         (.453,.022),(.329,-.216),(.019,-.216),(-.112,.022)]
    for z in np.linspace(.016,.117,6 if mini else 12):
        path(alu,z,.44)
    for k in range(5 if mini else 11):
        g.layer(start+1.67+.067*k,.067*scale)
        delta=.011*k
        path([(-.31+delta,.284),(-.31+delta,.119-delta*.32),
              (.027+delta,.119-delta*.32),(.027+delta,.017)],.133,.49,True)
        path([(.261+delta,.281),(.261+delta,.017)],.133,.48,True)
        path([(.068+delta,-.213),(.068+delta,-.276-delta),
              (-.353,-.276-delta),(-.353,-.198)],.128,.48,True)
    g.layer(start+2.42,.074*scale)
    path([(-.358,-.186),(-.557,-.186),(-.557,.294),(-.36,.294)],.131,.84,True)


def floorplan(g,j):
    # From one execution core to a cache bank and a complete die.
    mini=j==9
    g.density=316 if mini else 311
    g.layer(-1.)
    g.block(0.,0.,-.151,.612,.527,.151,.68,5)
    g.rect(0.,0.,.004,.585,.497,.83)
    if j==7:
        core(g,0.,0.,1.,.04)
    if j==8:
        core(g,-.274,0.,.467,-2.61,True)
        for row in range(4):
            for col in range(2):
                g.layer(row*.39+col*.148,.116)
                x=.137+.259*col
                y=.333-.224*row
                g.block(x,y,.002,.117,.091,.052,.54,1)
                registers(g,x,y,.055,.107,.079,14,9)
                g.layer(2.02+row*.16+col*.049,.101)
                g.path([(-.222,-.032,.062),(-.031,-.032,.081),
                        (-.031,y-.101,.081),(x,y-.101,.081),(x,y,.063)],.58,True)
        for side in (-1,1):
            g.layer(-1.)
            registers(g,-.28,.365*side,.034,.219,.072,12,4)
    if mini:
        for i,x in enumerate((-.287,.287)):
            for k,y in enumerate((-.261,.261)):
                g.layer(-.51+.367*(i+2*k),.057)
                g.rect(x,y,.008,.258,.201,.93)
                core(g,x,y,.411,.56*(i+2*k)-1.22,True)
        for i in range(8):
            g.layer(2.26+i*.081,.083)
            d=(i-3.5)*.009
            g.path([(-.548,d,.064),(.548,d,.064)],.54,True)
            g.path([(d,-.451,.074),(d,.451,.074)],.49,True)
        for i in (-1,1):
            for k in range(21):
                g.layer(2.997+.048*k,.037)
                g.rect((k-10)*.055,i*.483,.017,.013,.009,.52)
                g.rect(i*.567,(k-10)*.044,.017,.008,.012,.51)


def build(j):
    g=Etch()
    if j<3:
        transistor(g,j)
    elif j<5:
        logic(g,j==4)
    elif j==5:
        traces(g)
    elif j==6:
        array(g)
    else:
        floorplan(g,j)
    return g.pack()


def make():
    model=[build(j) for j in range(10)]
    def scene(j,t):
        u=t-6*j
        x,y,z,dark,start,lift,signal,progress=model[j]
        placed=smooth((u-start)/.84)
        z=z+.54*lift*(1.-placed)
        w=dark*placed
        # The four input states of a half-adder cycle in Gray order.
        slot=min(3,int(max(0.,u)/1.42))
        a,b=((0,0),(1,0),(1,1),(0,1))[slot]
        if j<4:
            a=int((u+.32)%2.58>=1.29)
        values=np.array([1,a,b,a^b,a&b],dtype='f')
        on=values[np.abs(signal).astype(int)]
        active=np.where(signal<0,1.-on,on)
        w*=active
        # Traces indicate switching activity, not electron velocity.
        sweep=(u*.82)%1.21-.105
        d=(progress-sweep)/.076
        flash=np.maximum(0.,1.-d*d)**2
        w*=1.+5.67*flash
        if j in (3,4):
            az=.056*sin(.88*t)
            el=1.439+.062*cos(.82*t)
        else:
            az=.47+.246*sin(.689*t)
            el=.458+.072*cos(.73*t)
            if j>=6:
                az=.255+.215*sin(.523*t)
                el=.911+.235*sin(.617*t)
        h=x*sin(az)+y*cos(az)
        X=x*cos(az)-y*sin(az)
        Y=h*sin(el)+z*cos(el)
        depth=z*sin(el)-h*cos(el)
        w*=1.+.414*depth
        w*=26100./max(float(w.sum()),1.)
        return np.stack((X,Y,w),axis=1).astype('f')
    def frame(t):
        j=min(9,int((t+.39)//6))
        p=scene(j,t)
        if not j or t>=6*j+.39:
            return p
        r=smooth((t-6*j+.39)/.78)
        old=scene(j-1,t)
        old[:,2]*=1.-r
        p[:,2]*=r
        both=np.vstack((old,p))
        out=both[np.linspace(0,len(both)-1,81000).astype(int)]
        out[:,2]*=26100./out[:,2].sum()
        return out
    return frame

META=('Processor','От транзистора до кристалла',[
 ('Миллиарды ключей','Планарный МОП','Как транзисторы складывают числа?','Начнём с истока, стока и затвора.'),
 ('Затвор','Полевой эффект','Напряжение между затвором и истоком','управляет проводимостью канала.'),
 ('Пара КМОП','Два типа ключей','В инверторе затворы соединены вместе.','Вход управляет обоими ключами.'),
 ('Инвертор','Логическая схема','При нуле на входе на выходе единица.','При единице на входе на выходе ноль.'),
 ('Полусумматор','Два бита','Сверху XOR даёт бит суммы.','Снизу И даёт перенос. В битах 1 + 1 = 10.'),
 ('Межсоединения','Физическая структура','Металлические дорожки идут по слоям.','Контакты связывают разные уровни.'),
 ('Стандартные ячейки','Топология','Ячейки выполняют логические операции.','Проектировщик соединяет их в блоки.'),
 ('Ядро','Схема узлов','Ядро декодирует и выполняет команды.','Арифметический блок работает с числами.'),
 ('Кэш','Быстрая память','Кэш хранит копии данных из памяти.','Повторный доступ может быть быстрее.'),
 ('Кристалл','Условная модель','Здесь четыре ядра. При производстве','структуры формируют слоями на пластине.')])
LINKS=['https://computationstructures.org/notes/cmos/notes.html',
       'https://computationstructures.org/notes/performance/notes.html',
       'https://computationstructures.org/lectures/combinational/combinational.html',
       'https://computationstructures.org/notes/isas/notes.html',
       'https://computationstructures.org/lectures/caches/caches.html',
       'https://www.asml.com/en/technology/all-about-microchips/how-microchips-are-made']
STARTS=[71,103,116,152,374,224,246,288,319,331]

