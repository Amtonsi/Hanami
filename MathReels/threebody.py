"""Newtonian three-body choreography in dimensionless units. G=m=1."""
import numpy as np
from scipy.integrate import solve_ivp

TAU = np.pi*2
PERIOD = 6.32591398
X = [.97000436,-.24308753]
Q = np.array([X,[-X[0],-X[1]],[0.,0.]])
SPEED = [.466203685,.43236573]
EIGHT = np.array([SPEED,SPEED,[-2*SPEED[0],-2*SPEED[1]]])
SCATTER = np.array([[.29145313,.61734530],[.43435591,.18684238],[-.72580904,-.80418768]])

def newton(t,state):
    q,v=state.reshape(2,3,2)
    a=np.zeros_like(q)
    for i,j in [(0,1),(1,2),(2,0)]:
        d=q[j]-q[i]
        pull=d/(d@d)**1.5
        a[i]+=pull
        a[j]-=pull
    return np.r_[v.ravel(),a.ravel()]

def integrate(v,duration):
    start=np.r_[Q.ravel(),v.ravel()]
    times=np.linspace(0,duration,16001)
    answer=solve_ivp(newton,(0,duration),start,t_eval=times,
                     method='DOP853',rtol=3e-11,atol=2e-13)
    assert answer.success
    q,u=answer.y.T.reshape(-1,2,3,2).transpose(1,0,2,3)
    r=np.linalg.norm(q-np.roll(q,1,axis=1),axis=2)
    energy=.5*(u*u).sum((1,2))-(1/r).sum(axis=1)
    assert np.ptp(energy)<1e-6
    return q,u

def smooth(x,a,b):
    f=np.clip((x-a)/(b-a),0,1)
    return f*f*(3-2*f)

def make():
    from scipy.interpolate import PchipInterpolator
    eight,_=integrate(EIGHT,PERIOD)
    escape,_=integrate(SCATTER,16.)
    assert np.max(abs(eight[-1]-Q))<2e-6
    clock=PchipInterpolator([30,37,41,43,45,46,48,54,60],
                             [0.,3.6,4.95,5.32,5.51,5.65,6.,8.55,11.43])
    # The moving frame keeps all three bodies on the same scale.
    bounds=np.abs(escape).max((1,2))
    knots=np.arange(0.,15.,.125)
    extent=np.array([max(.97,np.max(bounds[max(0,int(1e3*u)-450):int(1e3*u)+451])) for u in knots])
    scale=PchipInterpolator(knots,.672/extent)
    u=np.linspace(0,1,1185,dtype='f')
    v=np.linspace(-1,1,13,dtype='f')[:,None]
    ring=np.linspace(0,TAU,993,dtype='f')
    lon=np.arange(23,dtype='f')[:,None]*TAU/23
    lat=np.linspace(-1.57,1.57,157,dtype='f')
    band=np.linspace(0,TAU,273,dtype='f')
    latitude=np.linspace(-1.35,1.35,10,dtype='f')[:,None]

    def frame(t):
        names=[]
        def part(x,y,w):
            px,py,pw=np.broadcast_arrays(x,y,w)
            names.append(np.column_stack((px.ravel(),py.ravel(),pw.ravel())).astype('f'))
        first=t<30.
        now=(t-30.)*PERIOD/10. if first else float(clock(t))
        # The eight is periodic. The second experiment begins afresh.
        if first:
            age=PERIOD*(.322+.05*np.sin(.45*t))*(1-smooth(t,28.,30.))
            table=eight
            samples=((now-age*u)/PERIOD%1)*16000
        else:
            age=min(now,1.55+.45*np.cos(.52*t)+6*smooth(t,46.,53.))
            table=escape
            samples=(now-age*u)*1000
        n=np.maximum(0,samples).astype('i')
        frac=(samples-n)[:,None,None]
        path=table[n]+frac*(table[n+1]-table[n])
        zoom=.736+(float(scale(0))-.736)*smooth(t,27.,30.) if first else float(scale(now))
        turn=(.39*np.sin(t*.281)+.182)*np.cos(t*np.pi/60.) if first else .06*np.sin(t*.25)*(1.-np.exp(-now))
        cs,sn=np.cos(turn),np.sin(turn)
        x=zoom*(path[:,:,0]*cs-path[:,:,1]*sn)
        y=zoom*(path[:,:,0]*sn+path[:,:,1]*cs)
        # Close approaches are resolved by shrinking the glyphs.
        dist=np.hypot(x[0]-np.roll(x[0],1),y[0]-np.roll(y[0],1))
        r=min(.086, .095*np.sqrt(zoom),.358*dist.min())
        weight=smooth(age,0.,.42)
        for k in range(3):
            X,Y=x[:,k],y[:,k]
            # The central filament follows the integrated path exactly.
            dx,dy=np.gradient(X),np.gradient(Y)
            ds=np.hypot(dx,dy)+1.e-10
            width=.15*np.maximum(0,np.sin(np.pi*u))**.91
            width*=(.38+.62*np.sqrt(zoom))*weight
            twist=TAU*(u*1.6+.48*v+.082*t+.17*k)
            spread=width*v*np.cos(twist)
            hx=X-spread*dy/ds
            hy=Y+spread*dx/ds
            brightness=.21+.08*np.sin(twist)
            part(hx,hy,weight*brightness*(1.-u*.72))
            part(X,Y,weight*(1.9-1.42*u))

            # Project the visible grid of each spinning sphere.
            cx,cy=X[0],Y[0]
            omega=t*(.92+.19*k)+k
            a=lon+omega
            bx=np.cos(a)*np.cos(lat)
            by=np.sin(lat)
            bz=np.sin(a)*np.cos(lat)
            rot=.44*np.cos(.27*t)+k*1.14
            cr,sr=np.cos(rot),np.sin(rot)
            part(cx+r*(cr*bx-sr*by),cy+r*(cr*by+sr*bx),.18+.50*np.maximum(bz,0))
            bx=np.cos(band)*np.cos(latitude)
            by=np.sin(latitude)
            part(cx+r*(cr*bx-sr*by),cy+r*(cr*by+sr*bx),.39)
            part(cx+r*np.cos(ring),cy+r*np.sin(ring),.62)
            # One, two and three thin rings distinguish the equal masses.
            for j in range(k+1):
                a=ring*.69+omega+j*.13
                R=r*(1.10+.083*j)
                part(cx+R*np.cos(a),cy+R*np.sin(a),.33)

        # The dotted triangle shows the three instantaneous separations.
        segment=u[::5]
        for k in range(3):
            x0,y0=x[0,k],y[0,k]
            x1,y1=x[0,k-1],y[0,k-1]
            part(x0+(x1-x0)*segment,y0+(y1-y0)*segment,
                 .24+.48*(1-weight)+.21*np.cos(TAU*(segment*3.-.5*t)))
        pts=np.vstack(names)
        pts[:,2]*=1.-smooth(abs(pts[:,0]),.86,.94)
        pts[:,2]*=1.-smooth(abs(pts[:,1]),.72,.79)
        pts=pts[(abs(pts[:,0])<.94)&(abs(pts[:,1])<.79)]
        pts[:,2]*=24500./pts[:,2].sum()
        return pts
    return frame

META=('Three-Body','Задача трёх тел',[
    ('Одна орбита на троих?','G = 1','Три тела движутся по одной восьмёрке.','Почему они не сталкиваются?'),
    ('Взаимное притяжение','Равные массы','Каждое тело притягивают два других.','Сумма этих сил меняет его скорость.'),
    ('Орбита-восьмёрка','Сдвиг T / 3','Тела проходят один и тот же путь','со сдвигом на треть периода.'),
    ('Точка пересечения','T ≈ 6,326','В центр восьмёрки тела приходят','по очереди. Время дано в единицах модели.'),
    ('Что задаёт орбиту?','Опыт 1','Восьмёрка возникает при особом выборе','координат и начальных скоростей.'),
    ('Другие скорости','Опыт 2','Вернём тела в начальные точки.','Изменим только векторы скоростей.'),
    ('Линия размыкается','Три траектории','Пути расходятся. При сближении сила','притяжения растёт, и тела ускоряются.'),
    ('Тесная встреча','Время замедлено','Тела обмениваются энергией. Суммарная','энергия системы остаётся постоянной.'),
    ('Пара и беглец','Орбитальная энергия','Два тела образуют связанную пару.','Третье получает энергию для ухода.'),
    ('Два разных исхода','Время ускорено','Пара продолжает вращаться. Третье тело','удаляется с положительной энергией.')])
LINKS=['https://www.scholarpedia.org/article/Three_body_problem',
       'https://www.math.ualberta.ca/~bowman/publications/nbody.pdf#page=10',
       'https://physicsbook.gatech.edu/3_or_More_Body_Interactions']
STARTS=[7,13,39,65,21,10,75,27,83,106]

