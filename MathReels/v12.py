"""V12 cutaway. Angles are radians, geometry is in model units."""
import numpy as np
from numpy import pi,cos,sin
from PIL import ImageDraw
from .display import font
from .v12core import core
from .v12heads import heads
PINS=np.deg2rad([0,120,240,240,120,0])
SELECTED=(2,-1)
def smooth(t,a,b):
    f=np.clip((t-a)/(b-a),0.,1.)
    return f*f*(3-2*f)

def cycle(theta,j,b):
    # Every throw is shared by one rod from each bank.
    bank=b*pi/6
    alpha=theta+PINS[j]-bank
    return (alpha+(j>=3)*2*pi)%(4*pi)

def piston(phase):
    radius=.36
    length=1.30
    cross=radius*sin(phase)
    pin=radius*cos(phase)+np.sqrt(length**2-cross**2)
    return pin+.22

def crank(t):
    # One slow cycle from t=30 to t=54.
    delta=t-30.
    k=max(-delta,0.)
    speedup=max(t-54.,0.)
    return .5*pi+pi*delta/6.-1.05*(k-2*(1-np.exp(-k/2)))+speedup**2*.43

def gases(theta,t,focus,samples):
    out=[]
    reveal=smooth(t,28.,30.)+1.-smooth(t,4.7,5.6)
    if reveal<=0:return np.empty((0,4),'f')
    for j in range(6):
        for b in (-1,1):
            main=(j,b)==SELECTED
            a=cycle(theta,j,b)
            fire=np.exp(-((a/pi-2.065)/.104)**2)
            if not main and (focus>=1. or fire<.01):continue
            u,v,w=samples[:,:4800 if main else 960]
            angle=b*pi/6
            bottom=piston(a)
            h=bottom+.01+(1.95-bottom)*u
            r=.375*np.sqrt(v)
            x=r*np.cos(2*pi*w+u*.36+sin(t*.72))
            z=r*np.sin(2*pi*w+u*.36+sin(t*.72))
            # Dots travel through the open port at either end of the cycle.
            intake=a<pi
            exhaust=a>3*pi
            if (intake or exhaust) and main:
                k=a/pi if intake else 4-a/pi
                stream=.28*sin(k*pi)
                mask=u<stream
                s=(u[mask]/max(1e-5,stream)+1.-k*2.)%1.
                h[mask]=1.64+.57*s
                x[mask]=(-1 if intake else 1)*(.215+.08*cos(6.28*v[mask]))
                z[mask]=.08*sin(6.28*v[mask])
            exposure=1. if main else 1.-focus
            burn=np.exp(-((u-np.clip(1.-(a/pi-2.)*2.,0,1))/.12)**2)
            power=(.05*focus if main else 0)+fire*(.44+1.6*burn)
            if main and exhaust:power=power*(.35+.65*(4-a/pi))
            weight=power*exposure*reveal
            out.append(np.column_stack((x*cos(angle)+h*sin(angle),
                         h*cos(angle)-x*sin(angle),z+(j-2.5)*.98+b*.085,weight)))
    return np.vstack(out).astype('f') if out else np.empty((0,4),'f')

def camera(pts,t,focus):
    # Orbit around the engine. Align the selected cylinder with the vertical.
    x,y,z,w=pts.T
    yaw=.87+.33*sin(.255*t-.4)
    yaw=yaw*(1-focus)+focus*.18*sin(.26*t)
    pitch=.36+.14*sin(.18*t)
    pitch=pitch*(1-focus)+.085*focus
    roll=focus*pi/6
    x=x+focus*.63
    y=y-(.93+.33*focus)
    z=z+focus*.575
    u=cos(roll)*x+sin(roll)*y
    v=cos(roll)*y-sin(roll)*x
    left=u*cos(yaw)-z*sin(yaw)
    far=z*cos(yaw)+u*sin(yaw)
    up=v*cos(pitch)-far*sin(pitch)
    depth=far*cos(pitch)+v*sin(pitch)
    scale=(.245+.168*focus-.235*focus*(1.-focus)-.039*smooth(t,4.7,5.75)*(1.-smooth(t,6.35,7.2)))/(1.-depth*.022)
    weight=w*np.exp(depth*.21)
    cloud=np.column_stack((left*scale,up*scale+.035,weight)).astype('f')
    cloud[:,2]*=(39000.-11100.*focus)/max(cloud[:,2].sum(),6000.)
    return cloud

def make():
    samples=np.random.default_rng(1260).random((3,4800),dtype='f')
    def frame(t):
        theta=crank(t)
        focus=smooth(t,27.5,31.)-smooth(t,52.,55.5)
        body=core(theta,t,focus)
        top=heads(theta,t,focus)
        gas=gases(theta,t,focus,samples)
        return camera(np.vstack((body,top,gas)),t,focus)
    return frame

def annotate(im,t):
    d=ImageDraw.Draw(im)
    if 30<=t<54:
        u=(t-30)/24.
        for i in range(4):
            start=430+i*327
            end=start+300
            d.line((start,2233,end,2233),fill=201,width=6)
            pct=np.clip(4*u-i,0.,1.)
            if pct:d.line((start,2233,start+300*pct,2233),fill=10,width=7)
            d.text((start,2180),str(i*180)+'°',font=font(39),fill=58,anchor='lm')
        d.text((1711,2180),'720°',font=font(39),fill=58,anchor='rm')
    elif t>=54:
        angle=crank(t)
        for i in range(12):
            u=(angle-pi/6-i*pi/3)%(4*pi)
            level=round(207*(1-np.exp(-u*2.7)))
            x=420+i*120
            d.ellipse((x-19,2190,x+19,2228),fill=level)

META=('V12','Двигатель V12',[
 ('Почему ход такой ровный?','12 цилиндров','В каждом ряду по шесть цилиндров.','Угол между рядами этой модели равен 60°.'),
 ('Коленчатый вал','6 шатунных шеек','На каждую шейку встанут два шатуна,','по одному из каждого ряда.'),
 ('Шатуны','12 звеньев','Нижняя головка идёт по кругу. Верхняя','связана с поршнем через палец.'),
 ('Поршни','Ход равен 2r','За оборот вала поршень проходит вниз','и вверх. Радиус кривошипа задаёт ход.'),
 ('Головки цилиндров','Привод 2 к 1','Кулачки открывают клапаны. Распредвал','делает один оборот за два оборота коленвала.'),
 ('01  Впуск','0–180°','Поршень идёт вниз. Через открытый','впускной клапан поступает свежий заряд.'),
 ('02  Сжатие','180–360°','Оба клапана закрыты. Поршень идёт вверх.','Вблизи верхней точки свеча даёт искру.'),
 ('03  Рабочий ход','360–540°','Давление газов толкает поршень вниз.','Через шатун усилие передаётся на вал.'),
 ('04  Выпуск','540–720°','Открывается выпускной клапан. Поршень','вытесняет отработавшие газы из цилиндра.'),
 ('Два оборота','720° / 12 = 60°','В этой схеме каждые 60° начинается','рабочий ход следующего цилиндра.')])
LINKS=['https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/internal-combustion-engine-otto-cycle/',
       'https://www.caranddriver.com/reviews/a15138588/mercedes-benz-cl600-first-drive-review/',
       'https://media.mercedes-benz.com/en/article/f56b86bf-4749-4cee-a5d5-142f5e658e65']
SOURCES=['v12','v12core','v12core','v12core','v12heads','v12','v12','v12','v12heads','v12']
STARTS=[7,170,192,121,158,51,19,61,159,12]
