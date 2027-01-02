"""Swiss lever movement. Kinematic illustration, units in case radii.
The going train is geared exactly. Profiles, spring deflection, pallet contact
and the 12:1 motion work are schematic. No collision or elasticity solver.
"""
import numpy as np
from math import pi, tau, atan2, hypot, cos, sin, floor


def ease(t,a,b):
    v=max(0.,min(1.,(t-a)/(b-a)))
    return v*v*(3.-2.*v)


def running(t):
    # Smoothly slow the working mechanism for the close-ups.
    def hinge(x):
        return 0. if x<0. else x-1 if x>2. else .25*x*x
    return t-.8*(hinge(t-5.)-hinge(t-41.))


def train(t):
    # 2.5 complete oscillations and five releases each second.
    clock=running(t)
    half=clock*5.
    k=floor(half+.5)
    passby=ease(half-k,-.055,.055)
    index=k+passby-.5
    wheel=index*tau/30
    fork=(-1 if k%2 else 1)*.083*(1.-2.*passby)
    balance=4.2*sin(pi*half)
    # Tooth counts: fourth 80/8, third 75/10, centre 80/10.
    fourth=-wheel*8/80
    third=-fourth*10/75
    centre=-third*10/80
    barrel=-centre*10/84
    return barrel,centre,third,fourth,wheel,fork,balance


def unit(n):
    return np.arange(n,dtype='f')/n


class Sketch:
    def __init__(self):
        self.items=[]

    def add(self,x,y,z,w):
        data=np.broadcast_arrays(x,y,z,w)
        self.items.append(np.column_stack(data).astype('f'))

    def ring(self,r,z,n,w,x=0.,y=0.):
        a=tau*unit(n)
        self.add(x+r*np.cos(a),y+r*np.sin(a),z,w)

    def path(self,points,z,n,w):
        p=np.array(points,dtype='f')
        lengths=np.cumsum(np.hypot(*np.diff(p,axis=0).T))
        d=np.r_[0.,lengths]
        x,y=(np.interp(unit(n)*d[-1],d,col) for col in p.T)
        self.add(x,y,z,w)

    def jewel(self,x,y,z,r):
        for size,d in [(1.,0),(.86,.006),(.61,.01),(.29,.012)]:
            self.ring(size*r,z+d,70,.87,x,y)
        a=tau*unit(78)
        self.add(x+r*.75*np.cos(13*a),y+r*.75*np.sin(13*a),
                 z+.012*unit(78),.52)

    def done(self):
        return np.vstack(self.items)


def teeth(p,r,z,n,escape=False):
    # Project the two rims of each tooth and the flanks between them.
    if escape:
        u=[0.,.20,.28,.36,.38,.55,.63,1.]
        shape=[.69,.75,.93,1.,1.,.95,.75,.69]
        samples=n*122
    else:
        u=[0.,.17,.23,.33,.62,.72,.8,1.]
        shape=1.+np.array([-2,-2,.25,1.8,1.8,.25,-2,-2])/n
        samples=n*(21 if n>15 else 38)
    arcs=np.cumsum(np.hypot(np.diff(u)*tau/n,np.diff(shape)))
    s=n*unit(samples)
    f=np.floor(s)+np.interp(s%1.*arcs[-1],np.r_[0.,arcs],u)
    a=tau*f/n
    radius=r*np.interp(f%1.,u,shape)
    x,y=radius*np.cos(a),radius*np.sin(a)
    p.add(x,y,z,.82)
    p.add(x,y,z-.018,.41)
    p.add(x[::5],y[::5],z-.009,.41)


def spokes(p,r,z,n,thick):
    for k in range(n):
        a=tau*k/n
        for sign in (-1,1):
            u=unit(83)
            x=r*(.111+.88*u)
            y=sign*thick*(1.+1.45*(2*u-1.)**6)
            p.add(x*cos(a)-y*sin(a),x*sin(a)+y*cos(a),z,.7)


def wheel(r,n,pinion=None,escape=False):
    p=Sketch()
    teeth(p,r,0.,n,escape)
    inner=r*(.595 if escape else .865)
    for size,z in [(1.,0.),(.976,-.016)]:
        p.ring(inner*size,z,470,.55)
    if not pinion:
        p.ring(.965*r,.112,615,.77)
        p.ring(.906*r,.112,615,.49)
        a=tau*unit(740)
        p.add(.955*r*np.cos(a),.955*r*np.sin(a),
              .108*(unit(740)*71%1.),.24)
    else:
        spokes(p,inner,0.,5,.008 if escape else .014)
        # The previous wheel meshes here with a smaller, co-axial pinion.
        q=Sketch()
        r0,m,delta=pinion
        teeth(q,r0,-.062,m)
        x,y,h,e=q.done().T
        p.add(x*cos(delta)-y*sin(delta),x*sin(delta)+y*cos(delta),h,e*.48)
    p.jewel(0.,0.,.011,.028)
    u=unit(187)
    p.add(.018*np.cos(24*tau*u),.018*np.sin(24*tau*u),.146*u-.094,.31)
    return p.done()


def anchor():
    p=Sketch()
    # Draw symmetrical branches ending in two faceted pallet stones.
    for sign in (-1.,1.):
        limb=[(0.,.029),(-.035,.13),(-.087,.169),(-.14,.167),
              (-.143,.15),(-.101,.15),(-.056,.116),(-.022,.018)]
        stone=[(-.153,.157),(-.127,.161),(-.115,.123),
               (-.14,.113),(-.153,.157)]
        horn=[(.255,.011),(.319,.012),(.356,.029),(.347,.044),
              (.288,.033),(.255,.029),(.214,.014),(.021,.017)]
        for pts,n in [(limb,293),(stone,133),(horn,312)]:
            for z,w in [(.016,.86),(-.006,.4)]:
                p.path([(x,y*sign) for x,y in pts],z,n,w)
        u=unit(129)
        p.add(-.149+.012*u+.022*((u*11)%1.),
              sign*(.154-.031*u),.012,.66)
    p.jewel(0.,0.,.023,.037)
    return p.done()


def oscillator():
    p=Sketch()
    for r,z in [(.338,0.),(.335,.024),(.31,.024),(.307,.0)]:
        p.ring(r,z,656,.88)
    spokes(p,.315,.01,3,.016)
    for a in tau*unit(12):
        x,y=.322*cos(a),.322*sin(a)
        p.ring(.013,.029,39,.8,x,y)
        u=.023*(unit(14)-.5)
        p.add(x+u*cos(a),y+u*sin(a),.03,.86)
    p.ring(.085,-.067,265,.8)
    p.jewel(-.074,0.,-.081,.013)
    p.jewel(0.,0.,.076,.042)
    return p.done()


def spring(outer,turns,height,n):
    u=unit(n)
    r=.042+(outer-.042)*u
    # The outer attachment stays fixed, the inner end follows the arbor.
    return r,(u-1.)*turns*tau,1.-u,height


def winding(coil,angle):
    r,a,f,h=coil
    a=a+angle*f
    # Keep both ends attached. Let the intermediate turns breathe.
    radius=r*(1.+.032*angle*f*(1.-f))
    x=radius*np.cos(a)
    y=radius*np.sin(a)
    p=Sketch()
    p.add(x,y,0.,.74)
    p.add(x,y,h,.57)
    return p.done()

def indices(p,r,z,density):
    for k in range(60):
        largest=k%5==0
        a=k*tau/60
        h=r*(.113 if largest else .054)
        u=r-h*unit((74 if largest else 29)*density)
        offset=.013*r if largest else 0.
        for side in ((-1,1) if largest else (0,)):
            p.add(u*cos(a)-side*offset*sin(a),u*sin(a)+side*offset*cos(a),
                  z,1.31 if largest else .9)
        if largest:
            p.ring(.011*r,z,31,1.17,r*cos(a),r*sin(a))


def case():
    p=Sketch()
    for r,z,n,w in [(1.,.303,1590,.84),(1.004,.27,1120,.68),
                    (1.004,-.114,1160,.62),(.984,-.149,837,.48),
                    (.968,.323,1117,.59),(.954,.31,913,.87),
                    (.945,.313,992,.47),(.891,.311,788,.37)]:
        p.ring(r,z,n,w)
    indices(p,.928,.329,1)
    # Knurled winding crown and the stem.
    for d in [1.,1.04,1.064,1.127,1.135]:
        a=unit(151)*tau
        r=.115 if d>1.02 else .05
        p.add(d,r*np.cos(a),r*np.sin(a)+.082,.77)
    for a in unit(28)*tau:
        p.add(1.038+.091*unit(26),.112*cos(a),.112*sin(a)+.082,.63)
    # Chamfered lugs.
    for x in (-1.,1.):
        for y in (-1.,1.):
            for z in (.252,-.079):
                p.path([(u*x,v*y) for u,v in
                       [(.52,.858),(.425,1.09),(.346,1.09),(.34,.932)]],
                       z,160,.72)
    return p.done()


def hand(r,z,w):
    p=Sketch()
    for sign in (-1.,1.):
        p.path([(-r*.21,.014*sign),(r*.72,w*sign),(r,0.),
                (r*.7,.64*w*sign),(0.,.006*sign)],z,462,.98)
    p.ring(.046,z,196,1.15)
    p.ring(.028,z,137,1.15)
    return p.done()


def make():
    # Coordinates of the mainspring barrel, three train wheels and escapement.
    P=[(-.397,.24),(0.,0.),(.16,.31),(.44,.307),(.44,-.044)]
    N=[84,80,75,80]
    teeth_in=[10,10,10,8]
    gears=[]
    pin=None
    line=atan2(-.553,-.833)
    for i,(n,m) in enumerate(zip(N,teeth_in)):
        dx=P[i+1][0]-P[i][0]
        dy=P[i+1][1]-P[i][1]
        pitch=hypot(dx,dy)/(n+m)
        gears.append(wheel(n*pitch,n,pin))
        # Pick an initial pinion angle such that a tooth enters a gap.
        axis=atan2(dy,dx)
        slot=axis+pi+(n*axis-3*pi)/m
        pin=(m*pitch,m,slot-(line+.275 if i==3 else 0.))
    gears.append(wheel(.2,15,pin,True))

    E=P[4]
    def along(d):
        return E[0]+d*cos(line),E[1]+d*sin(line)
    lever=anchor()
    rocker=oscillator()
    drive=spring(.358,10.,.038,4220)
    hair=spring(.247,10.,.004,3780)
    bezel=case()
    minute=hand(.818,.45,.029)
    hour=hand(.565,.424,.042)
    second=hand(.255,.378,.009)
    p=Sketch()
    p.ring(.283,.364,601,.82)
    p.ring(.275,.364,607,.6)
    indices(p,.273,.365,1)
    subdial=p.done()
    s=unit(360)
    p=Sketch()
    p.add(.014*np.cos(tau*16*s),.014*np.sin(tau*16*s),.19+.186*s,.51)
    staff=p.done()

    def frame(t):
        # Close-ups use the same positions and angles as the whole mechanism.
        motion=train(t)
        barrel,centre,third,fourth,escape,fork,balance=motion
        def win(a,b,c,d):
            return ease(t,a,b)-ease(t,c,d)
        shell=1.-win(3.45,5.63,52.4,55.8)
        barrel_view=win(4.31,7.,10.4,14.)
        train_view=win(10.4,14.,16.8,19.65)
        escapement=win(16.8,19.65,22.64,25.9)
        lever_view=win(22.64,25.9,28.39,31.16)
        trio=win(28.39,31.16,34.4,37.33)+win(40.44,43.,46.71,49.16)
        spring_view=win(34.4,37.33,40.44,43.)
        seconds=win(46.71,49.16,51.58,54.32)
        # Camera targets and half-heights interpolate on a single clock.
        targets=[(barrel_view,P[0],.066,.527),
                 (train_view,(-.047,.208),.092,.802),
                 (escapement,E,.248,.291),
                 (lever_view,along(.226),.248,.482),
                 (trio,along(.418),.296,.727),
                 (spring_view,along(.704),.354,.443),
                 (seconds,P[3],.29,.403)]
        x0=y0=z0=0.
        extent=1.142
        for weight,(px,py),height,radius in targets:
            x0+=weight*px
            y0+=weight*py
            z0+=weight*height
            extent+=weight*(radius-1.142)
        body=1.-shell
        z0+=.186*shell
        lean=.188+.129*sin(.52*t)+.46*train_view+.228*escapement
        yaw=.323*cos(.43*t)+.123*body
        roll=.134*sin(.62831853*t)+.336*trio-.135*train_view
        cy,sy=cos(yaw),sin(yaw)
        ct,st=cos(lean),sin(lean)
        cr,sr=cos(roll),sin(roll)
        layers=[]
        def draw(geom,loc,z,angle,light,lift=0.):
            x,y,h,e=geom.T
            ca,sa=cos(angle),sin(angle)
            x,y=ca*x-sa*y+loc[0]-x0,sa*x+ca*y+loc[1]-y0
            h=h+z+lift-z0
            x,h=cy*x+sy*h,cy*h-sy*x
            y,h=ct*y-st*h,ct*h+st*y
            u=(cr*x-sr*y)*(.717/extent)
            v=(sr*x+cr*y)*(.717/extent)
            edge=np.maximum(abs(u)/.92,abs(v)/.774)
            fade=np.clip((1.-edge)*6.,0.,1.)
            w=e*light*(1.+.21*np.tanh(3.*h))*fade*fade
            layers.append(np.column_stack((u.clip(-.92,.92),v.clip(-.774,.774),w)))
        def seat(start,duration=2.):
            return min(1.,shell+ease(t,start,start+duration))

        light=1.-.39*shell
        away=1.-.982*(escapement+lever_view+trio+spring_view)
        for i,gear in enumerate(gears):
            level=seat([0.,10.9,12.12,13.43,17.33][i])
            if i==4:
                bright=(1.-.877*seconds)*light
                angle=escape+line+.275
            else:
                bright=away*light*(1.-(.91 if i<3 else .22)*seconds)
                angle=motion[i]
            draw(gear,P[i],.062*i,angle,bright*level,.347*(1.-level))

        winding_angle=-3.9*win(5.2,6.91,7.,11.)
        coil=winding(drive,winding_angle)
        draw(coil,P[0],.046,barrel,light*away*(1.-.91*seconds))

        # The pallets alternate and the impulse jewel rocks with the balance.
        arrive=seat(23.05)
        intensity=(1.-.945*seconds)*light
        draw(lever,along(.284),.248,line+fork,
             intensity*arrive,.335*(1.-arrive))
        arrive=seat(28.94,2.54)
        draw(rocker,along(.704),.329,line+balance,
             intensity*arrive,.421*(1.-arrive))
        arrive=seat(34.8)
        coil=winding(hair,balance)
        draw(coil,along(.704),.377,line,
             intensity*arrive,.24*(1.-arrive))

        # The fourth wheel carries the small seconds directly.
        dial=seat(47.29)
        draw(subdial,P[3],0.,0.,dial,.26*(1.-dial))
        draw(staff,P[3],0.,fourth,dial)
        draw(second,P[3],0.,pi/2+fourth,dial*1.41,.26*(1.-dial))
        origin=(0.,0.)
        draw(bezel,origin,0.,0.,shell,.38*(1.-shell))
        draw(minute,origin,0.,pi/2-.238+centre,shell*2.7,.534*(1.-shell))
        draw(hour,origin,0.,pi/2+.504+centre/12,shell*2.7,.49*(1.-shell))
        cloud=np.vstack(layers).astype('f',copy=False)
        cloud[:,2]*=23200./cloud[:,2].sum()
        return cloud
    return frame


META=('Swiss-Watch','Швейцарские часы',[
    ('Почему часы тикают?','Анкерный спуск','Что не даёт пружине раскрутиться сразу?','Соберём механизм и замедлим его ход.'),
    ('Заводная пружина','Барабан','При заводе стальная лента запасает','энергию. Она вращает зубчатый барабан.'),
    ('Колёсная передача','600 к 1','Когда минутная стрелка делает оборот,','спусковое колесо успевает сделать 600.'),
    ('Спусковое колесо','15 зубьев','За один такт колесо проходит половину','зубцового шага. Это 12 градусов.'),
    ('Анкерная вилка','Две палеты','Один камень отпускает зуб колеса.','Второй камень задерживает колесо.'),
    ('Баланс','Импульс','При каждом проходе через середину','баланс получает толчок от вилки.'),
    ('Волосок','Спираль баланса','Внутренний конец спирали движется с осью.','Спираль возвращает баланс к равновесию.'),
    ('Возвращаем обычный ход','2,5 Гц','На одно полное колебание приходится','два такта. За секунду их пять.'),
    ('Малая секундная стрелка','5 шагов в секунду','За один шаг стрелка проходит 1,2 градуса.','За минуту она делает 300 шагов.'),
    ('Снова на циферблате','18 000 тактов в час','Пружина даёт энергию, баланс задаёт ритм.','Колёса передают этот ритм стрелкам.')])

LINKS=['https://www.m-p.co.uk/muk/acrobat/tech/platforms.pdf',
       'https://theindex.nawcc.org/Articles/Zoller-SwissEscModel.pdf#page=2',
       'https://watchesbysjx.com/2024/08/geometric-efficiency-escapements.html']
STARTS=[274,173,29,75,132,150,166,23,357,362]


def mechanism_sound(pcm,n):
    # Find the instant of release within this frame, including the slow shots.
    lo=n/30.
    hi=(n+1)/30.
    a=5*running(lo)
    b=5*running(hi)
    index=int(np.ceil(a-1.e-9))
    if not a-1.e-9<=index<b-1.e-9:
        return
    for _ in range(16):
        mid=(lo+hi)*.5
        if 5*running(mid)<index:lo=mid
        else:hi=mid
    first=max(n*1600,round(lo*48000))
    if first<960 or first>=len(pcm)-2000:return
    t=np.arange(min(1440,(n+1)*1600-first))/48000.
    # Damped, slightly different contact sounds from the two pallets.
    w=tau*(3140 if index%2 else 2780)
    pulse=(np.sin(w*t)+.56*np.sin(1.69*w*t)+.3*np.sin(2.84*w*t))*np.exp(-t*408.)
    env=np.minimum(1.,(t.size-np.arange(t.size))/65.)
    pcm[first:first+len(t)]+=(.081*pulse*env)[:,None]
