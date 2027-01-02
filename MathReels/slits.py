"""Two coherent slits. Surface height is a field, never a photon trajectory."""
import numpy as np

sin, cos = np.sin, np.cos
PI = np.pi
TAU = PI*2
WAVE = .047
WIDTH = .031
RANGE = .69
EXTENT = .795


def ease(x):
    k = np.clip(x, 0., 1.)
    return k*k*(3.-2.*k)


def exposure(grid, gap, visibility):
    # Fraunhofer intensity for identical rectangular apertures.
    direction = grid/np.sqrt(RANGE**2+grid**2)
    envelope = np.sinc(WIDTH*direction/WAVE)**2
    phase = TAU*gap*direction/WAVE
    intensity = envelope*(1.+visibility*cos(phase))
    return intensity/(1.+visibility)


def make():
    rng = np.random.default_rng(69281)
    unit = np.linspace(0, 1, 847, dtype='f')
    sample = np.linspace(-EXTENT, EXTENT, 2465, dtype='f')
    chance = rng.random(31200, dtype='f')
    offset = rng.uniform(-1, 1, len(chance)).astype('f')
    # Vertical slits are tall. Vertical illumination varies smoothly.
    breadth = .88+.12*cos(PI*offset)
    row = np.linspace(.003, RANGE, 45, dtype='f')[:, None]
    cross = EXTENT*(2*unit-1)
    theta = TAU*np.arange(320, dtype='f')/320
    # Inverse transform sampling, one permanent random number per event.
    def hits(distribution):
        cdf = np.cumsum(distribution, dtype='f8')
        return np.interp(cdf[-1]*chance, cdf, sample).astype('f')

    stripes = hits(exposure(sample, .241, 1.))
    plain = hits(exposure(sample, .241, 0.))

    def frame(t):
        def ramp(a,b):
            return float(ease((t-a)/(b-a)))

        # A mask admits one beam, and later both beams.
        closed = ramp(5.2,6.65)-ramp(11.5,12.85)
        closed += ramp(29.48,30.66)-ramp(35.3,36.69)
        detector = ramp(17.2,18.86)-ramp(53.,55.16)
        marking = ramp(41.8,43.35)-ramp(47.47,48.68)
        gamma = 1.-marking
        amplitude = 1.-closed
        visibility = 2*amplitude*gamma/(1.+amplitude**2)
        gap = .241+.174*(ramp(48.88,52.46)-ramp(54.,56.85))
        phase = TAU*(1.12*t+.026*sin(.83*t))
        # The input, transmitting mask and receiver share one projection.
        tilt = .123*sin(.68*t)*(1.-detector)
        cx, sx = cos(tilt),sin(tilt)
        packets=[]
        def emit(x,y,w):
            x,y,w=np.broadcast_arrays(x,y,w)
            a = np.empty((x.size,3),'f')
            a[:,0]=(cx*x-sx*y).ravel()
            a[:,1]=(sx*x+cx*y).ravel()
            a[:,2]=w.ravel()
            packets.append(a)

        mask_y = .262+.337*detector
        screen_y = -.432+.077*detector
        top = .65+.051*detector

        # A train of plane wave fronts approaches the slits.
        depth = (np.arange(9,dtype='f')[:,None]+(phase/TAU)%1)/9
        if detector<1.:
            incoming = top-(top-mask_y)*depth
            weight = abs(sin(PI*depth))**.65
            emit(cross,incoming,.94*weight*(1.-detector))

        # Apertures and engraved edge of the mask.
        left, right = -gap/2,gap/2
        outer,inner = (gap+WIDTH)/2,(gap-WIDTH)/2
        metal = [(-EXTENT,-outer),(-inner,inner),(outer,EXTENT)]
        for a,b in metal:
            x=a+(b-a)*unit[::2]
            for alpha,power in [(0,1.3),(.013,.65),(.025,.88)]:
                emit(x,mask_y+alpha,power)
            dx = x[::5,None]+.015*unit[None,::66]
            emit(dx,mask_y+.025*unit[None,::66],.36)
        if closed>0:
            emit(right+WIDTH*(unit[::7]-.5),mask_y+.013,closed*1.14)
        # Registration pins. A path marker is shown only in the tagged setup.
        for center in (left,right):
            if marking>0:
                emit(center+.048*cos(theta),mask_y+.012+.048*sin(theta),marking)
                emit(center+.061*cos(theta),mask_y+.012+.061*sin(theta),marking*.47)

        if detector<1.:
            # Huygens wavelets on a perspective mesh, with a slow phase clock.
            def wave(center):
                r=np.hypot(row,cross-center)
                envelope=np.sinc(WIDTH*(cross-center)/(r*WAVE))
                obliquity=(row/r)**.62
                return obliquity*envelope*cos((TAU/WAVE)*r-phase)

            field=(wave(left)+amplitude*wave(right))/(1.+amplitude)
            depth=(row/RANGE)
            y=mask_y+(screen_y-mask_y)*depth
            z=.061*field*abs(sin(PI*depth))**.53
            strength=(.19+.57*np.abs(field))*(1.-detector)
            emit(cross,y+z,strength)

        # Show each exposure relative to its own peak intensity.
        prob = exposure(sample,gap,visibility)
        baseline=-.681+.016*detector
        target=baseline+(.188+.052*detector)*prob
        emit(sample,baseline,.53)
        emit(sample,target,1.18)
        emit(sample,target+.003,.73)
        tick=unit[None,::100]
        emit(sample[::11,None],baseline+(target[::11,None]-baseline)*tick,.54)
        # A travelling cursor links a measured location and its probability.
        cursor=int((.5+.493*sin(t*.707))*(len(sample)-1))
        x0=sample[cursor]
        emit(x0+.012*cos(theta),target[cursor]+.012*sin(theta),.79)
        emit(x0,baseline+(target[cursor]-baseline)*unit[::3],.65)

        # Rotate the detection screen into the plane of the image.
        height=.003+.845*detector
        bottom=screen_y+.011*sin(1.23*t)*detector
        for edge in (bottom,bottom+height):
            emit(sample,edge,.57)
        for side in (-EXTENT,EXTENT):
            emit(side,bottom+height*unit,.68*detector)

        if detector>0:
            # Accumulated counts accelerate. New settings replace the exposure.
            count=min(len(chance),int(1+31199*ramp(17.92,29.8)**3.40))
            if gap>.241 or (visibility<1 and visibility>0):
                pos=hits(prob)
            else:
                pos=stripes if visibility==1 else plain
            # Different measurement settings are distinct runs.
            wipe=sum(np.exp(-((t-a)/.33)**2) for a in (30.06,36.,42.6,48.))
            reveal=detector*(1.-.91*wipe)
            y=bottom+height*(.5+.47*offset[:count])
            emit(pos[:count],y,1.30*breadth[:count]*reveal)
            # A brief ripple around the latest hit helps reveal single events.
            j=count-1
            pulse=(t*4.)%1.
            radius=.008+.047*pulse
            focus=reveal*(1.-ramp(23.1,26.))
            emit(pos[j]+radius*cos(theta),y[j]+radius*sin(theta),focus*(1-pulse))
            if count<1060:
                emit(pos[:count,None]+.004*cos(theta[None,::16]),
                     y[:,None]+.004*sin(theta[None,::16]),1.2*reveal*(1.-ease((count-290)/770)))
        # Keep the contour detail while preventing small regions from saturating.
        out=np.vstack(packets)
        if len(out)>85000:
            out=out[::2].copy()
            out[:,2]*=2.
        if len(out)<40000:
            out=np.vstack((out,out))
            out[:,2]*=.5
        out[:,2]*=min(1.63,23400/max(1.,out[:,2].sum()))
        return out
    return frame


META=('Double-Slit','Две щели',[
    ('Откуда берутся полосы?','Свет','Свет проходит через две узкие щели.','Почему между светлыми полосами темно?'),
    ('Одна щель','Дифракция','Закроем правую щель. Свет расходится.','График внизу показывает интенсивность.'),
    ('Две щели','Интерференция','Поля складываются. Гребень и впадина','могут полностью погасить друг друга.'),
    ('По одному фотону','Детектор','Повернём экран. Каждая точка на нём','отмечает одно срабатывание детектора.'),
    ('Тысячи попаданий','Накопление','Точки появляются по одной. Вместе','они проявляют полосы интерференции.'),
    ('Снова одна щель','Новая серия','Оставим открытой только левую щель.','Вместо узких полос видим широкое пятно.'),
    ('Обе щели открыты','Новая серия','Если пути неразличимы, складываются','амплитуды. Полосы появляются снова.'),
    ('Какой путь?','Метки пути','Сделаем пути полностью различимыми.','В суммарной картине полосы исчезнут.'),
    ('Раздвигаем щели','Без меток','Убираем метки пути и раздвигаем щели.','Полосы становятся ближе друг к другу.'),
    ('От точек к волнам','Итог','Волны описывают распределение шансов.','Один фотон оставляет одну отметку.')])

LINKS=['https://web.mit.edu/viz/EM/visualizations/notes/modules/guide14.pdf#page=19',
       'https://cua.mit.edu/news/famous-double-slit-experiment-holds-up-when-stripped-to-its-quantum-essentials',
       'https://digitalcommons.unl.edu/physicsfacpub/105/']
STARTS=[76,83,102,38,139,49,18,95,53,108]

