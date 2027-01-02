"""Two-speed constant-mesh gearbox. A schematic, not a production drawing.
The wheels keep the output turning during an unloaded shift.
The main clutch is external to this cutaway. No simulated clutch slip
is used once the sleeve has engaged a dog ring.
"""
import numpy as np
from math import sin,cos,pi,tan
from scipy.interpolate import PchipInterpolator

TAU=2*pi
MODULE=.040
PAIRS=[(18,36),(24,30)]
CENTRE=MODULE*sum(PAIRS[0])/2
HALF=CENTRE/2
DOGS=18
OUT=.69

def ease(t,a,b):
    f=np.clip((t-a)/(b-a),0.,1.)
    return f*f*(3.-2.*f)

def integral(t,a,b):
    # Integral of a cubic speed transition.
    d=b-a
    u=min(1.,max(0.,(t-a)/d))
    return d*(u**3-.5*u**4)+max(0.,t-b)

def angles(t):
    roll=-OUT*t
    first=OUT*36/18
    second=OUT*30/24
    loss=24*TAU/(DOGS*9.5)
    free=integral(t,15.,19.)-integral(t,24.,29.)
    drive=first*t-loss*free
    drive+=(second-first)*integral(t,44.,48.)
    return drive,roll

def mesh(drive,a,b):
    # A tooth at pi on the input meets a gap at zero on the output.
    return pi/b-drive*a/b

def selector(t):
    # Stop on the blocker, match the speed, then lock the dogs.
    slide=-.267*(1.-ease(t,12.,14.7))
    slide-=.108*ease(t,21.5,24.)
    slide-=.159*ease(t,29.,31.5)
    slide+=.267*ease(t,41.,42.6)
    slide+=.108*ease(t,42.6,44.)
    slide+=.159*ease(t,48.,50.)
    return slide

class Lines:
    def __init__(self):
        self.items=[]

    def trace(self,x,y,z,w):
        data=np.broadcast_arrays(x,y,z,w)
        self.items.append(np.stack(data,axis=-1).reshape(-1,4))

    def arc(self,r,z,n,w,a=0.,b=TAU,x=0.,y=0.):
        q=np.linspace(a,b,n,endpoint=False)
        self.trace(x+r*np.cos(q),y+r*np.sin(q),z,w)

    def wire(self,r,a,z1,z2,n,w):
        self.trace(r*cos(a),r*sin(a),np.linspace(z1,z2,n),w)

    def line(self,a,b,n,w):
        q=np.linspace(0.,1.,n)[:,None]
        p=np.array(a)*(1.-q)+q*np.array(b)
        self.trace(*p.T,w)

    def pack(self):
        return np.vstack(self.items).astype('f')

def gear(n):
    p=Lines()
    alpha=pi/9
    radius=MODULE*n/2
    base=radius*cos(alpha)
    root=radius-1.25*MODULE
    tip=radius+MODULE
    pitch=TAU/n
    # Involute flank. Continue radially under the base circle.
    r=np.linspace(root,tip,18)
    a=np.arccos(np.minimum(1.,base/r))
    side=pitch/4+tan(alpha)-alpha-(np.tan(a)-a)
    half=.132
    for i in range(n):
        centre=pitch*i
        for sign in (-1,1):
            q=centre+sign*side
            for z in (-half,half):
                p.trace(r*np.cos(q),r*np.sin(q),z,.99)
            p.wire(tip,q[-1],-half,half,17,.84)
            p.wire(root,q[0],-half,half,14,.65)
        for z in (-half,half):
            p.arc(tip,z,8,1.08,centre-side[-1],centre+side[-1])
            p.arc(root,z,8,.81,centre+side[0],centre+pitch-side[0])
    # Hub, web, through bores and rim.
    for sign in (-1,1):
        for d,r,w in [(.132,root-.019,.95),(.132,root-.042,.84),
                      (.080,root-.050,.63),(.080,.183,.66),
                      (.132,.157,.96),(.132,.126,.75)]:
            p.arc(r,d*sign,8*n,w)
        for i in range(6):
            q=TAU*i/6
            middle=(root-.05+.183)/2
            bore=.34*(root-.05-.183)
            for dr,w in [(0.,.98),(.009,.44)]:
                p.arc(bore+dr,.080*sign,2*n,w,
                      x=middle*cos(q),y=middle*sin(q))
        for a in np.arange(30)*TAU/30:
            p.wire(.157,a,.080*sign,.132*sign,7,.6)
            p.wire(root-.046,a,.080*sign,.132*sign,7,.6)
    return p.pack()

def dog(r,h):
    p=Lines()
    for z in (-h,h):
        p.arc(r-.018,z,152,.66)
        for q in np.arange(DOGS)*TAU/DOGS:
            p.arc(r,z,9,1.,q-.074,q+.074)
            for a in (q-.074,q+.074):
                p.wire(r,a,-h,h,11,.84)
                m=np.linspace(r-.018,r,5)
                p.trace(m*cos(a),m*sin(a),z,.71)
    return p.pack()

def cone():
    p=Lines()
    p.arc(.16,.259,148,.84)
    p.arc(.198,.417,148,.97)
    for a in np.arange(28)*TAU/28:
        p.line((.16*cos(a),.16*sin(a),.259),
               (.198*cos(a),.198*sin(a),.417),21,.64)
    return p.pack()

def collar():
    p=Lines()
    for side in (-1,1):
        for z,r,w in [(.19,.254,.92),(.19,.31,1.),(.17,.317,.79),
                      (.056,.317,1.53),(.056,.286,.88),(.037,.286,.62)]:
            p.arc(r,z*side,268,w)
        for a in np.arange(39)*TAU/39:
            p.wire(.317,a,.056*side,.17*side,13,.63)
        for a in np.arange(DOGS)*TAU/DOGS+pi/DOGS:
            p.arc(.241,.19*side,11,.87,a-.074,a+.074)
            p.wire(.241,a,0.,.19*side,24,.82)
    return p.pack()

def shaft():
    p=Lines()
    for side in (-1,1):
        p.arc(.104,side*1.29,123,.89)
        p.arc(.069,side*1.29,93,.83)
        for a in np.arange(12)*pi/6:
            p.wire(.104,a,side*1.104,side*1.29,22,.95)
            p.wire(.092,a+.092,side*1.104,side*1.29,22,.77)
    for a in np.arange(15)*TAU/15:
        p.wire(.104,a,-1.104,1.104,159,.52)
    return p.pack()

def bearing():
    stationary,inner,cage=Lines(),Lines(),Lines()
    for z in (-.084,.084):
        for r in (.105,.13):
            inner.arc(r,z,93,.82)
        for r in (.208,.232):
            stationary.arc(r,z,114,.92)
    for q in np.arange(12)*TAU/12:
        x,y=.169*cos(q),.169*sin(q)
        cage.arc(.039,0.,30,.98,x=x,y=y)
        a=np.linspace(0.,TAU,32)
        cage.trace(x+.039*cos(q)*np.cos(a),y+.039*sin(q)*np.cos(a),
                   .039*np.sin(a),.93)
    return stationary.pack(),inner.pack(),cage.pack()

def fork():
    p=Lines()
    for z in (-.038,.038):
        for r in (.288,.372):
            p.arc(r,z,286,1.31,1.23,TAU-1.23)
            for s in (-1,1):
                p.line((r*cos(1.23),s*r*sin(1.23),z),(.165,.94*s*r,z),10,.9)
        for y in (-.075,.075):
            p.line((-.36,y,z),(-.617,y,z),70,1.32)
        p.arc(.079,z,104,1.43,x=-.617)
        p.arc(.045,z,78,1.43,x=-.617)
    for q in np.linspace(1.23,TAU-1.23,36):
        p.wire(.372,q,-.038,.038,9,.68)
    return p.pack()

def dot(r):
    p=Lines()
    for size in np.linspace(.002,.021,7):
        p.arc(size,.134,48,1.,x=r)
    return p.pack()

def make():
    wheels={n:gear(n) for pair in PAIRS for n in pair}
    marks={n:dot(n*MODULE/2-.078) for n in wheels}
    axle=shaft()
    slider=collar()
    selector_arm=fork()
    clutch=dog(.249,.037)
    brake=dog(.249,.027)
    hub=dog(.249,.182)
    taper=cone()
    fixed,race,balls=bearing()
    hubs=[]
    for i,(n,m) in enumerate(PAIRS):
        # Clock the clutch teeth so the splines coincide after each shift.
        drive,roll=angles(0. if i==0 else 50.)
        hubs.append(roll-mesh(drive,n,m))
    knots=[0,5,8,11,15,20,25,30,34,37,40,44,48,51,54,57,60]
    turns=[.65,.91,1.43,1.53,.81,.39,.61,.43,.76,1.41,1.51,.49,.38,.7,1.45,1.39,.65]
    camera=PchipInterpolator(knots,turns)

    def frame(t):
        theta,output=angles(t)
        z=selector(t)
        burst=ease(t,4.7,7.8)*(1.-ease(t,10.8,14.4))
        one=ease(t,33.,36.8)*(1.-ease(t,39.6,42.9))
        two=ease(t,50.,53.7)*(1.-ease(t,56.6,60.))
        isolated=burst+one+two
        close=ease(t,15.,20.)*(1.-ease(t,30.5,34.))
        close+=ease(t,41.,44.)*(1.-ease(t,48.5,52.))
        objects=[]
        def draw(template,angle,x,z,w,mirror=1):
            u,v,h,p=template.T
            s,c=sin(angle),cos(angle)
            xyz=np.empty_like(template)
            xyz[:,0]=x+u*c-v*s
            xyz[:,1]=v*c+u*s
            xyz[:,2]=z+mirror*h
            xyz[:,3]=p*w
            objects.append(xyz)

        for x,speed in [(HALF,theta),(-HALF,output)]:
            alpha=(1.-.98*isolated)*(1.-.66*close)
            draw(axle,speed,x,0.,alpha*.76)
            for d in (-1,1):
                draw(fixed,0.,x,d*1.013,alpha)
                draw(race,speed,x,d*1.013,alpha)
                draw(balls,speed*.13/.338,x,d*1.013,alpha)
        power=(.63+.37*close)*(1.-.995*isolated)
        draw(hub,output,-HALF,0.,power)
        draw(slider,output,-HALF,z,power*1.17)
        draw(selector_arm,0.,-HALF,z,power*1.31)
        for i,(a,b) in enumerate(PAIRS):
            d=2*i-1
            q=mesh(theta,a,b)
            other=two if i==0 else one+burst
            lit=(1.-.995*other)*(1.-.87*close)
            locked=ease(-z*d,.106,.267)
            lit*=1.-.54*locked*(1.-isolated)*(1.-close)
            for n,x,r in ((a,HALF,theta),(b,-HALF,q)):
                draw(wheels[n],r,x,.635*d,lit)
                draw(marks[n],r,x,.635*d,lit*(.49+1.47*isolated)*(1.-.95*close))
            draw(taper,q,-HALF,0.,power,d)
            draw(clutch,q+hubs[i],-HALF,.459*d,power)
            contact=ease(z*d,.048,.108)
            draw(brake,output,-HALF,d*(.294+.024*contact),power)
        # Oblique cutaway and a face-on view share one continuous camera.
        raw=np.vstack(objects)
        x,y,h,e=raw.T
        yaw=float(camera(t))
        pitch=(.29*cos(t*.226)+.074)*(1.-isolated)
        h=h+.635*(one+burst-two)
        x=x+.16+.395*close-.105*two
        # The lower shaft occupies the centre in the selector close-up.

        xp=cos(yaw)*h+sin(yaw)*y
        side=cos(yaw)*y-sin(yaw)*h
        yp=cos(pitch)*x+sin(pitch)*side
        depth=cos(pitch)*side-sin(pitch)*x
        scale=.544+.076*isolated+.421*close
        xp*=scale
        yp*=scale
        e*=np.clip(1.-.81*depth,.28,1.76)
        e*=1.-ease(np.abs(xp),.84,.939)
        e*=1.-ease(np.abs(yp),.70,.789)
        keep=(abs(xp)<.94)&(abs(yp)<.79)
        pts=np.column_stack((xp[keep],yp[keep],e[keep])).astype('f')
        pts[:,2]*=27600./pts[:,2].sum()
        return pts
    return frame

META=('Gearbox','Механическая коробка передач',[
 ('Зачем переключать передачу?','Две ступени','Шестерни уже сцеплены попарно.','Что меняется при переключении?'),
 ('Первая пара','18 и 36 зубьев','За два оборота малой шестерни','большая делает один в обратную сторону.'),
 ('Нейтраль','Муфта по центру','Вилка сдвигает муфту к центру.','Обе шестерни свободны на нижнем валу.'),
 ('Почему вал ещё вращается?','Машина катится','Колёса вращают нижний вал. Шестерни','на нём могут вращаться независимо.'),
 ('Синхронизатор','Трение конусов','Кольцо прижимается к конусу. Скорости','шестерни и вала выравниваются.'),
 ('Первая передача','Жёсткая связь','Зубья муфты входят в зацепление.','Вал и шестерня вращаются как одно целое.'),
 ('Выигрыш в моменте','36 / 18 = 2','На выходе вдвое меньше оборотов','и вдвое больше момента без учёта потерь.'),
 ('Переключение','Сцепление разомкнуто','Муфта идёт вправо. Синхронизатор','замедляет входной вал через вторую пару.'),
 ('Вторая передача','30 / 24 = 1,25','Муфта соединяет вторую шестерню с валом.','Пять оборотов на входе — четыре на выходе.'),
 ('При той же скорости','1,25 / 2 = 0,625','Машина едет так же быстро. Обороты','двигателя снизились на 37,5 %.')])
LINKS=['https://www.howacarworks.com/basics/how-manual-gearboxes-work',
       'https://tremec.com/wp-content/uploads/2023/05/2368_7.pdf#page=6',
       'https://tremec.com/wp-content/uploads/2023/05/TRSM_T56_0711.pdf#page=31',
       'https://dev-khknew.avatarsyn.com/media/izojpong/gear_guide1.pdf#page=14']
STARTS=[10,75,42,28,129,117,82,138,250,211]
