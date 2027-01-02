"""Standing waves of an ideal simply supported square plate.

Nodal positions follow the eigenmodes. Grain transport between them is an
illustration, not a granular contact solver. Vertical motion is slowed down.
"""
import numpy as np
from functools import lru_cache

PI = np.pi
TAU = np.pi*2
sin,cos = np.sin,np.cos

# (m, n, relative weight of the transposed mode).
MODES = ((5,3,1.), (2,1,-1.), (3,1,1.), (4,2,0.), (4,2,1.),
         (4,2,-1.), (5,4,1.), (7,3,-1.), (7,5,1.), (5,3,1.))
BASE_HZ = 18.


def smooth(u):
    v=np.clip(u,0.,1.)
    return v*v*(3.-2.*v)


def freq(t):
    # Choose the plate scale so that f(m,n) = 18 (m^2+n^2) Hz.
    lookup=np.array([BASE_HZ*(m*m+n*n) for m,n,_ in MODES])
    index=np.clip(np.asarray(t)//6,0,len(MODES)-1).astype(int)
    return lookup[index]


def mode(x,y,spec):
    # The two basis functions share an eigenfrequency.
    m,n,q=spec
    p=sin(PI*m*x)*sin(PI*n*y)
    r=sin(PI*n*x)*sin(PI*m*y)
    return (p+q*r)/(1.+abs(q))


def settle(x,y,spec):
    # Project each seed towards the nearest zero contour along its normal.
    m,n,q=spec
    u,v=x.copy(),y.copy()
    for _ in range(12):
        mx,nx,my,ny=PI*m*u,PI*n*u,PI*m*v,PI*n*v
        p=sin(mx)*sin(ny)+q*sin(nx)*sin(my)
        dx=m*cos(mx)*sin(ny)+q*n*cos(nx)*sin(my)
        dy=n*sin(mx)*cos(ny)+q*m*sin(nx)*cos(my)
        scale=p/(PI*(dx*dx+dy*dy)+.0001)
        k=np.minimum(1.,.049/(abs(scale)*np.hypot(dx,dy)+1.e-6))
        u=np.clip(u-k*scale*dx,0.,1.)
        v=np.clip(v-k*scale*dy,0.,1.)
    return u,v


def make():
    rng=np.random.default_rng(974)
    # Permanent grains with individual phase, inertia and residual scatter.
    count=42700
    x,y=rng.random((2,count),dtype='f')
    beta,delay,scatter,air=rng.random((4,count),dtype='f')
    shift=rng.standard_normal((2,count),dtype='f')
    angle=TAU*beta
    width=.0019+.0038*scatter**2
    dust=np.where(air<.92,1.,.32)
    @lru_cache(None)
    def bed(spec):
        px,py=settle(x,y,spec)
        # Some sand remains loose, preserving the field around the nodes.
        k=np.where(air<.924,1.,(1.-air)*9).astype('f')
        return x+k*(px-x),y+k*(py-y)

    # Reference wires follow the instantaneous displacement of the plate.
    horizontal=np.linspace(.029,.971,24,dtype='f')[:,None]
    vertical=np.linspace(0.,1.,494,dtype='f')[None,:]
    u,v=np.broadcast_arrays(horizontal,vertical)
    sx=np.r_[u.ravel(),v.ravel()]
    sy=np.r_[v.ravel(),u.ravel()]
    edge=np.linspace(0.,1.,733,dtype='f')
    ox=np.r_[edge,edge*0+1,1-edge,edge*0]
    oy=np.r_[edge*0,edge,edge*0+1,1-edge]

    def frame(t):
        # The drive selects a new mode every six seconds.
        section=min(9,int(t/6.))
        sec=t-6.*section
        first=MODES[max(0,section-1)]
        last=MODES[section]
        f=float(smooth(sec/.86))
        loosen=sin(PI*smooth(sec/3.65))
        drift=smooth((sec-.27-.87*delay)/(1.87+.65*air))
        left,down=bed(first)
        right,up=bed(last)
        if section==0:
            left,down=x,y
            drift=smooth((sec+.24-.68*delay)/(1.63+.48*air))
        # As the pattern changes, release the grains towards the loose bed.
        xx=left+(right-left)*drift
        yy=down+(up-down)*drift
        k=loosen*(.23+.46*delay)
        xx+=(x-xx)*k
        yy+=(y-yy)*k
        # The oscillation is shown in slow motion. The pitch stays physical.
        phase=TAU*t*(2./3.)
        z0=mode(xx,yy,first)
        z=z0+(mode(xx,yy,last)-z0)*f
        hop=abs(z)*(.28+.72*air)*(1.+sin(2*phase+angle))*.5
        spread=.013*loosen+.0021*hop
        # Grains reflect at the rim rather than leaving the image.
        dx=width*shift[0]+spread*sin(angle+4.3*t)
        dy=width*shift[1]+spread*cos(angle-3.1*t)
        xx=1.-abs(1.-abs(xx+dx))
        yy=1.-abs(1.-abs(yy+dy))

        # Yaw and pitch reveal the vibrating profile, then the plan view.
        side=float(smooth((t-5.7)/2.43)*(1.-smooth((t-9.15)/3.48)))
        pitch=.28+.175*sin(.43*t)+.85*side
        yaw=.48*sin(.277*t+.42)+.149*sin(.823*t)
        lens=.751/(1.+.69*abs(sin(yaw)))
        amplitude=.097+.128*side
        cp,sp,cy,ss=cos(pitch),sin(pitch),cos(yaw),sin(yaw)
        osc=sin(phase)*amplitude
        def project(u,v,h,w):
            X,Y=(u-.5)*2,(v-.5)*2
            x=cy*X+ss*Y
            y=cy*Y-ss*X
            depth=h*cp-y*sp
            k=lens/(1.-.092*depth)
            return np.stack((k*x,k*(cp*y+h*sp),
                             np.broadcast_to(w,x.shape)),axis=-1).astype('f')

        # Use relief and depth to separate the loose grains from the grid.
        height=osc*z+.008+hop*(.044+.061*side)
        power=.44+.31*scatter+.11*sin(angle+phase)
        grains=project(xx,yy,height,power*dust)
        lower=mode(sx,sy,first)
        current=lower+(mode(sx,sy,last)-lower)*f
        mesh=project(sx,sy,osc*current,.099+.078*side+.058*abs(current))
        rim=project(ox,oy,0.,.78)
        bottom=project(ox,oy,-.024,.46)
        cloud=np.vstack((grains,mesh,rim,bottom))
        cloud[:,2]*=24600./cloud[:,2].sum()
        return cloud
    return frame


META=('Chladni','Фигуры Хладни',[
    ('Можно ли увидеть звук?','612 Гц','На квадратной пластине лежит песок.','Включим вибрацию. Откуда этот узор?'),
    ('Вид сбоку','90 Гц','Поверхность изгибается. Для наглядности','колебания замедлены и увеличены.'),
    ('Узловые линии','180 Гц','Песчинки покидают подвижные области','и собираются там, где прогиб равен нулю.'),
    ('Стоячая волна','360 Гц','Здесь четыре полуволны по одной оси','и две по другой. Узлы образуют сетку.'),
    ('Наложение колебаний','360 Гц','Поменяем оси местами и сложим','эти два колебания одной частоты.'),
    ('Противофаза','360 Гц','У второго колебания поменяем знак.','Частота та же, а форма узлов другая.'),
    ('Резонанс','738 Гц','Меняем частоту и возбуждаем другую','форму колебаний. Песок перестраивается.'),
    ('Симметрия','1044 Гц','Симметрию рисунка задают форма пластины','и способ возбуждения колебаний.'),
    ('Тонкая структура','1332 Гц','В этой модели края пластины опираются','на шарниры. Частоты выбраны для примера.'),
    ('Обратный переход','612 Гц','Возвращаем исходную форму колебаний.','Узловые линии снова на своих местах.')])

LINKS=['https://sciencedemonstrations.fas.harvard.edu/presentations/chladni-plates',
       'https://vssd-iitd.vlabs.ac.in/exp/simply-supported-plate/images/manual_exp6.pdf#page=2']
STARTS=[55,114,39,72,31,42,24,84,108,131]

