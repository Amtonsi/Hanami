"""A pedagogical inspiral, merger and ringdown. This is not detector data."""
import numpy as np
from numpy import sin,cos,exp

TAU=2.*np.pi
PEAK=32.
def smooth(x,a,b):
    v=np.clip((x-a)/(b-a),0.,1.)
    return v*v*(3.-2.*v)

def phase(time):
    # Leading-order phase with a finite turnover at the illustrative peak.
    remaining=np.maximum(0.,PEAK-time)
    return 3.17*(.72**.625-(remaining+.72)**.625)

def wave(time):
    # The dominant mode oscillates twice per orbit.
    h=2.*phase(time)
    age=np.maximum(0.,time-PEAK)
    gain=(.72/(.72+np.maximum(0.,PEAK-time)))**.25
    chirp=gain*cos(h)
    # Two synthetic decaying components of the ringdown.
    fundamental=.77*exp(-age/3.)*cos(4.79*age)
    overtone=.23*exp(-age/1.26)*cos(4.14*age)
    return np.where(time<PEAK,chirp,fundamental+overtone)

def glyphs(t):
    # A continuous move from an inclined view to the orbital axis.
    blend=smooth(t,29.3,32.45)
    plot=smooth(t,12.,17.)
    high=smooth(t,44.,48.)
    end=smooth(t,52.,58.)
    level=.134*plot+.094*high-.118*end
    flatten=.63+.20*smooth(t,3,14)+.073*sin(.29*t)-.19*high
    turn=.21*sin(.195*t+.44)
    cc,ss=cos(turn),sin(turn)
    def orbit(x,y):
        return cc*x-ss*y*flatten,level+ss*x+cc*y*flatten
    # The radial coordinate has a fourth-root dependence far from merger.
    age=max(0.,t-PEAK)
    r=.545*((.72+max(0.,PEAK-t))/(PEAK+.72))**.25
    r*=1.-blend
    p=phase(t)
    x0,y0=orbit(r*cos(p),r*sin(p))
    x1,y1=-x0,2*level-y0

    a=.104+.037*smooth(t,6.,30.)+.076*blend+.071*high
    return blend,plot,high,end,level,orbit,age,x0,y0,x1,y1,a

def annotate(scene,t):
    # Flat black masks occlude the field behind the projected silhouettes.
    from PIL import ImageDraw
    blend,plot,high,end,level,orbit,age,x0,y0,x1,y1,a=glyphs(t)
    draw=ImageDraw.Draw(scene)
    ray=np.linspace(0,TAU,520,endpoint=False)
    for sign,x,y in [(1,x0,y0),(-1,x1,y1)]:
        if sign<0 and blend==1.:continue
        r=a if sign>0 else a*(1.-blend**4)
        shape=1.+.179*blend*exp(-age/3.)*cos(2*ray-4.79*age)
        shape+=.047*blend*exp(-age/1.26)*cos(4*ray-4.14*age)
        px=1080+1045*(x+.977*r*shape*cos(ray))
        py=1354-1045*(y+.977*r*shape*sin(ray))
        draw.polygon(list(zip(px.tolist(),py.tolist())),fill=7)

def make():
    # A sampled surface of constant retarded times, showing a quadrupole.
    ring=np.linspace(0,TAU,692,dtype='f')[None,:]
    rows=np.linspace(.09,1.02,34,dtype='f')[:,None]
    ux,uy=cos(ring),sin(ring)
    # The dark silhouettes are glyphs, not an optical ray tracing.
    i=np.arange(7800,dtype='f')+.5
    rr=np.sqrt(i/len(i))
    pin=i*2.39996323
    dx=rr*cos(pin)
    dy=rr*sin(pin)
    sector=np.linspace(0,TAU,780,dtype='f')[None,:]
    lanes=np.arange(7,dtype='f')[:,None]
    history=np.linspace(0,1,3840,dtype='f')
    spread=np.linspace(-1,1,8,dtype='f')[:,None]
    delay=11.8*rows
    arc=np.linspace(0,1,660,dtype='f')
    braid=np.arange(11,dtype='f')[:,None]

    def frame(t):
        result=[]
        def draw(x,y,w):
            x,y,w=np.broadcast_arrays(x,y,w)
            result.append(np.column_stack((x.ravel(),y.ravel(),w.ravel())).astype('f'))
        blend,plot,high,end,level,orbit,age,x0,y0,x1,y1,a=glyphs(t)
        # Warp the field on delayed phase fronts to show outgoing waves.
        tr=t-delay
        elapsed=np.maximum(0.,tr-PEAK)
        retarded=2.*phase(tr)+4.79*elapsed
        decay=exp(-elapsed/3.)
        mode=retarded-2.*ring
        offset=sin(mode)*(.085+.020*rows)*decay
        tilt=cos(mode)*(.101+.053*rows)*decay
        scatter=.018*sin(3*mode+.7*t)*decay
        grid=rows*(1.+offset+scatter)
        X,Y=orbit(grid*ux,grid*uy)
        Y+=tilt*rows
        power=.49*(1.-smooth(rows,.78,1.02))*(.67+.33*cos(mode))
        power*=.52+.48*decay
        draw(X,Y,power*(1.-.7*high))

        # Render the two orbit histories as fading ribbons.
        trail=(1.-smooth(t,31.,34.5))
        if trail>0.:
            past=t-6.1*arc
            theta=phase(past)
            rho=.545*((.72+np.maximum(0,PEAK-past))/(PEAK+.72))**.25
            rho*=1.-smooth(past,29.3,32.45)
            width=.099*sin(np.pi*arc)*sin(.61*braid+arc*7.+t*.66)
            xx,yy=orbit((rho+width)*cos(theta),(rho+width)*sin(theta))
            draw(xx,yy,.29*(1.-arc)*trail)
            draw(-xx,2*level-yy,.29*(1.-arc)*trail)

        # A damped distortion of the common outline.
        for sign,x,y in [(1,x0,y0),(-1,x1,y1)]:
            if sign<0 and blend==1.:continue
            alpha=1.-blend if sign<0 else 1.
            radius=a if sign>0 else a*(1.-blend*.48)
            angle=2*sector-4.79*age
            shape=1.+.179*blend*exp(-age/3.)*cos(angle)
            shape+=.047*blend*exp(-age/1.26)*cos(4*sector-4.14*age)
            ex=1.+.179*blend*exp(-age/3.)*cos(4.79*age)
            ey=2.-ex
            draw(x+radius*dx*ex,y+radius*dy*ey,1.06*alpha)
            fil=radius*shape*(1.025+.048*lanes+.046*sin(2*sector+.36*t+lanes))
            draw(x+fil*cos(sector),y+fil*sin(sector),(.97-.096*lanes)*alpha)

        # The chart follows the signal from the first orbits to ringdown.
        if plot>0:
            finish=t+(1.-t/60)*.25
            start=finish-19.-15.*smooth(t,32.,53.)
            htime=start+(finish-start)*history
            amp=wave(htime)
            base=-.527+.022*end
            x=1.72*history-.86
            draw(x,base,.23*plot)
            draw(x,base+.199*amp,1.08*plot)
            halo=spread*(.003+.018*np.abs(amp))
            draw(x[::3],base+.199*amp[::3]+halo[:,::3],.32*plot)
            mark=amp[-1]*.199
            draw(.86+.011*dx[:3300],base+mark+.011*dy[:3300],plot*.44)
        # Detectors are represented by a ring of freely moving markers.
        if high>0:
            angle=TAU*np.arange(23,dtype='f')[:,None]/23
            d=.08*sin(4.1*t)
            q=.418+.076*end
            x=q*cos(angle)*(1.+d)
            y=q*sin(angle)*(1.-d)
            draw(x+.009*ux[:,::5],level+y+.009*uy[:,::5],high*.92)
            shape=q*(1.+.061*sin(2*sector-1.6*t+.28*lanes))
            draw(shape*cos(sector),level+shape*sin(sector),high*.31)
        pts=np.vstack(result)
        pts[:,2]*=1.-smooth(np.abs(pts[:,0]),.827,.94)
        pts[:,2]*=1.-smooth(np.abs(pts[:,1]),.69,.79)
        pts=pts[(abs(pts[:,0])<.94)&(abs(pts[:,1])<.79)]
        pts[:,2]*=26800./pts[:,2].sum()
        return pts
    return frame

META=('Black-Hole-Merger','Слияние чёрных дыр',[
 ('Можно ли услышать космос?','GW250114','Две чёрные дыры сближаются.','Как узнать об этом, не видя света?'),
 ('Движение по спирали','Учебная модель','Гравитационные волны уносят энергию.','Расстояние между телами уменьшается.'),
 ('Ритм орбиты','Два пика за оборот','Внизу возникает график волны. За оборот','главная гармоника совершает два цикла.'),
 ('Частота растёт','Орбита сжимается','Чем ближе чёрные дыры друг к другу,','тем быстрее они обращаются.'),
 ('Перед слиянием','Масштаб условный','Пики на графике всё выше и ближе.','Такой сигнал напоминает короткий свист.'),
 ('Общий горизонт','Слияние','Два горизонта сменяются общим.','Образуется одна чёрная дыра.'),
 ('Затухание','После слияния','Новая чёрная дыра приходит в равновесие.','Затухающие колебания похожи на звон.'),
 ('Частота и время затухания','Спектроскопия','По этим величинам можно судить о массе','и вращении оставшейся чёрной дыры.'),
 ('Действие волны','Эффект усилен','Кольцо пробных тел меняет форму.','Так волна изменяет расстояния между ними.'),
 ('14 января 2025 года','LIGO','LIGO зарегистрировал сигнал GW250114.','В кадре условная модель этого события.')])
LINKS=['https://ligo.org/science-summaries/GW250114_TGR/',
       'https://ligo.org/science-summaries/o4b_tgr/',
       'https://www.physics.ucla.edu/~yasuda/Lecture%20Notes/Notes/gr/gravitational-waves.pdf#page=38']
STARTS=[27,39,16,11,90,118,122,22,146,132]

