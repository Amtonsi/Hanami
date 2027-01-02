"""A heart in a thousand circles. Drawn with complex Fourier coefficients."""
import numpy as np
from scipy.interpolate import CubicSpline
from PIL import ImageDraw
from .display import font
TAU=2*np.pi
N=8192

def ease(a,b,x):
    u=np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2*u)

def sample(nodes,n,closed=False):
    p=np.asarray(nodes,float)
    if closed:p=np.vstack((p,p[0]))
    z=p[:,0]+1j*p[:,1]
    d=np.r_[0,np.cumsum(abs(np.diff(z)))]
    curve=CubicSpline(d,z,bc_type='periodic' if closed else 'natural')
    u=curve(np.linspace(0,d[-1],len(z)*80))
    # Equal arc lengths prevent long strokes from disappearing.
    length=np.r_[0,np.cumsum(abs(np.diff(u)))]
    return np.interp(np.linspace(0,length[-1],n,endpoint=not closed),length,u)

def silhouette():
    # Anterior contour, starting at the ventricular apex and following the arch.
    return sample([(.378,-.716),(.442,-.656),(.501,-.468),(.507,-.19),
      (.48,.007),(.418,.155),(.355,.195),(.403,.242),(.523,.263),
      (.532,.299),(.502,.372),(.457,.374),(.285,.31),(.26,.425),
      (.214,.495),(.25,.588),(.27,.632),(.248,.659),(.196,.668),
      (.184,.635),(.146,.543),(.104,.561),(.095,.68),(.082,.72),
      (.008,.719),(-.003,.676),(.002,.555),(-.059,.55),(-.121,.655),
      (-.141,.674),(-.223,.635),(-.217,.599),(-.157,.482),(-.234,.373),
      (-.281,.343),(-.314,.46),(-.352,.477),(-.446,.45),(-.451,.405),
      (-.406,.213),(-.467,.131),(-.508,.009),(-.507,-.154),(-.466,-.268),
      (-.386,-.389),(-.196,-.533),(.051,-.622),(.27,-.711)],N,True)

def anatomy():
    # Separate interior strokes do not affect the spectrum of the outline.
    rng=np.random.default_rng(413)
    paths=[]
    def pen(nodes,weight=1.,r=.003):
        line=sample(nodes,560)
        norm=np.gradient(line)
        norm=norm/np.maximum(abs(norm),1.e-9)
        for k in (-1,1):
            paths.append((line+k*1j*norm*r,weight))
        return line
    pen([(-.237,.368),(-.233,.18),(-.154,.106),(-.08,.12),(.018,.23),(.034,.32),(.126,.344),(.17,.267)],1.2)
    pen([(.27,.305),(.145,.228),(.066,.145),(-.001,.039),(-.045,-.081)],1.4,.009)
    pen([(.357,.195),(.262,.145),(.218,.064),(.166,-.017),(.054,-.078),(-.08,-.099),(-.117,-.061),(-.104,.065),(-.013,.191),(.101,.28),(.217,.327)],1.3,.005)
    pen([(-.41,.209),(-.309,.27),(-.197,.242),(-.13,.14),(-.174,.051),(-.298,.078),(-.388,.055),(-.45,-.04)],1.1)
    pen([(-.383,.074),(-.35,-.061),(-.405,-.162),(-.443,-.191),(-.476,-.177)],.82)
    pen([(.417,.154),(.345,.099),(.334,.034),(.246,.031),(.182,-.056),(.068,-.076)],.86)
    for x,y,r,ry in [(-.378,.464,.065,.016),(-.181,.652,.044,.014),(.045,.709,.043,.012),(.235,.643,.039,.013),(.523,.307,.011,.051)]:
        a=np.linspace(0,TAU,240)
        paths.append((x+1j*y+r*np.cos(a)+(1j*ry+.002)*np.sin(a),1.2))
    lad=pen([(.08,-.073),(.153,-.139),(.214,-.213),(.208,-.308),(.288,-.438),(.285,-.531),(.352,-.657)],1.55,.007)
    right=pen([(-.14,.073),(-.255,-.035),(-.303,-.101),(-.412,-.193),(-.4,-.305),(-.352,-.393)],1.,.006)
    def branch(a,delta,level):
        b=a+delta
        mid=a+delta*(.5+1j*rng.uniform(-.28,.28))
        curve=sample([(p.real,p.imag) for p in (a,mid,b)],max(28,int(abs(delta)*1780)))
        paths.append((curve,.69*(.62**(3-level))))
        if level>0:
            branch(curve[int(len(curve)*.59)],delta*(.32+.34j),level-1)
            branch(b,delta*(.38-.12j),level-1)
    for j in range(10):
        u=(j+.26)/11.
        b=lad[int(u*550)]
        branch(b,complex(-.21*(1-u)**.5,-.106*(1-u)**.5),3)
        branch(b,complex((.48-b.real)*.36,-.066),2)
    for j in range(5):branch(right[140+73*j],.081-.105j,2)
    # Engraved tone follows the curve of the ventricular wall.
    for i in range(31):
        u=i/31
        cloud=sample([(-.36+.44*u,-.225+.1*u),(-.258+.393*u,-.376+.167*u),
                      (-.06+.264*u,-.51+.16*u),(.22+.095*u,-.653+.089*u)],250)
        paths.append((cloud,.071+.092*u))
    pts=np.concatenate([p for p,w in paths])
    power=np.concatenate([np.full(len(p),w) for p,w in paths])
    birth=np.concatenate([.68*i/len(paths)+.32*np.linspace(0,1,len(p)) for i,(p,w) in enumerate(paths)])
    return pts,power,birth

def amount(t):
    return float(np.interp(t,[0,5,11,18,24,30,36,54,57,59.94],[1,1,3,12,35,110,1000,1000,16,1]))
def make():
    contour=silhouette()
    coef=np.fft.fft(contour)/N
    orders=np.fft.fftfreq(N,1/N).astype(int)
    rank=np.argsort(-abs(coef[1:]))[:1000]+1
    selected=coef[rank]
    harmonic=orders[rank]
    inside,ink,birth=anatomy()
    ramp=np.arange(1000)
    ring=np.linspace(0,TAU,420)
    # Fewer samples on the smallest circles, but each radius is represented.
    count=np.clip((abs(selected)*5800).astype(int),8,2600)
    group=np.repeat(ramp,count)
    f=(np.arange(len(group))-np.repeat(np.cumsum(count)-count,count))/count[group]
    unit=np.exp(1j*TAU*f)
    def frame(t):
        turns=t/6.
        amount_now=amount(t)
        phase=TAU*turns
        gain=np.clip(amount_now-ramp,0.,1.)
        vec=gain*selected*np.exp(1j*harmonic*phase)
        chain=coef[0]+np.r_[0,np.cumsum(vec)]
        spec=np.zeros(N,complex)
        spec[0]=coef[0]
        spec[rank]=selected*gain
        shape=np.fft.ifft(spec)*N
        rings=chain[group]+unit*abs(vec[group])
        assembly=ease(35.,39.,t)*(1.-ease(53.5,55.,t))
        reveal=ease(36.,47.,t)*(1.-ease(53.5,55.3,t))
        pulse=ease(46.,48.,t)*(1.-ease(53.,54.,t))
        beat=.5-.5*np.cos(TAU*(t-46.)*1.1)
        pressure=pulse*beat**3
        def compress(z):
            # Stylised pulse of the drawing, not a medical model.
            h=np.clip(.39-z.imag,0,1)
            return z+pressure*h*(-.102*z.real+.083j+.024)
        result=[]
        def plot(z,w):
            arr=np.column_stack([z.real,z.imag,np.broadcast_to(w,z.shape)])
            result.append(arr[arr[:,2]>.0001])
        plot(compress(rings),gain[group]*(1-.96*assembly)*.37)
        plot(compress(chain[group]+vec[group]*f),gain[group]*(1.-assembly)*.39)
        head=chain[-1]
        age=(turns-np.arange(N)/N)%1.
        fade=.15+.85*ease(0,6,t)*(1.-ease(55.,60.,t))
        power=(.26+.78*fade)*(1.-age*.54)
        for k in (-1,0,1):
            plot(compress(shape+k*.0015j),power*.58)
        if reveal>0:
            mask=ease(birth-.017,birth+.019,reveal)
            plot(compress(inside),mask*ink*.86)
        probe=compress(head)
        plot(probe+.011*np.exp(1j*ring),1.29)
        plot(probe+.017*np.exp(1j*ring),.87)
        return np.vstack(result).astype('f')
    return frame

def annotate(im,t):
    count=round(amount(t))
    d=ImageDraw.Draw(im)
    d.text((1080,2212),f'N = {count}',font=font(46,True),anchor='mm',fill=28)

META=('Fourier-Portrait','Портрет Фурье',[
 ('Что нарисуют окружности?','Один вектор','Кончик вращающейся стрелки рисует круг.','Какой образ прячется в тысяче таких стрелок?'),
 ('Сумма вращений','Разные частоты','К первой стрелке крепим вторую. Её начало','движется вместе с концом первой.'),
 ('Точки контура','8 192 отсчёта','Координаты каждой точки записаны как','одно комплексное число z = x + iy.'),
 ('Разложение Фурье','FFT','Код определяет длину, частоту и начальный','угол каждой вращающейся стрелки.'),
 ('От крупных черт к мелким','Порядок амплитуд','Сначала берём самые длинные стрелки.','Они задают общие пропорции силуэта.'),
 ('Тысяча окружностей','Обратное FFT','Короткие стрелки добавляют изгибы.','Теперь виден внешний контур сердца.'),
 ('Внутри контура','Отдельные штрихи','Внутренние линии построены отдельно.','Появляются дуга аорты и крупные сосуды.'),
 ('Ветвление','Кривые и ответвления','От крупных линий отходят всё более тонкие.','Они повторяют изгибы стенки сердца.'),
 ('Рисунок оживает','Условный пульс','При каждом ударе нижняя часть сжимается.','Это художественная деформация рисунка.'),
 ('Обратный путь','От 1 000 к 1','Убираем мелкие детали и короткие стрелки.','Снова остаётся одна окружность.')])
LINKS=['https://sigproc.mit.edu/_static/spring25/lectures/DT_Fourier_Series.pdf#page=22','https://www.nhlbi.nih.gov/health/heart']
STARTS=[97,100,10,87,89,104,39,52,113,84]

