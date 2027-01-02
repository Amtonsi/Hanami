"""Torque-free wing nut. Distances, times and density are model units."""
import numpy as np
from numpy import sin, cos, pi, sqrt
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

def thickness(u,v):
    # Cross section of a tapered wing with a rolled edge.
    rim=np.sqrt(np.clip(1.-((abs(v)-.79).clip(0)/.21)**2,0.,1.))
    return (.072-.026*u)*rim*(1.+.18*v**2)

def width(u):
    crown=1.-((u-.754).clip(0)/.246)**2
    return (.073+.104*u)*sqrt(crown.clip(0))

def mass_model():
    # Integrate the symmetric solid over its x,z quadrant profile.
    x,z=np.mgrid[.0005:.741:.001,-.1595:.482:.001]
    ro=np.interp(z,[-.16,-.144,-.121,.126,.15],
                   [.224,.241,.241,.208,.18])
    inner=sqrt(np.maximum(0.,.109**2-x*x))
    outer=sqrt(np.maximum(0.,ro**2-x*x))*(z<.15)
    u=((x-.135)*.8+(z+.072)*.6)/.606
    n=-(x-.135)*.6+(z+.072)*.8
    v=n/np.maximum(width(u),1e-8)
    wing=thickness(u,v)*(u>=0)*(u<1)
    h=np.maximum(outer,wing)
    h=np.maximum(inner,h)
    dz=h-inner
    z0=np.sum(z*dz)/dz.sum()
    xx=np.sum(x*x*dz)
    zz=np.sum((z-z0)**2*dz)
    yy=np.sum((h**3-inner**3)/3)
    moments=np.array([yy+zz,xx+zz,xx+yy])
    return z0,moments/moments.max()

def predict(I,omega):
    def equations(t,state):
        w=state[:3]
        angular=I*w
        dw=np.cross(angular,w)/I
        q=state[3:]
        ds=-np.dot(q[1:],w)
        dq=q[0]*w+np.cross(q[1:],w)
        return np.r_[dw,.5*ds,.5*dq]
    state=np.r_[omega,1.,0.,0.,0.]
    clock=np.arange(1801)/30
    sol=solve_ivp(equations,[0.,60.],state,t_eval=clock,
                  method='DOP853',rtol=2e-10,atol=2e-12)
    w=sol.y[:3].T
    q=sol.y[3:].T
    # q maps the principal frame into inertial space.
    Q=Rotation.from_quat(np.roll(q,-1,axis=1))
    L=Q.apply(I*w)
    T=.5*(I*w*w).sum(axis=1)
    assert np.abs(L-L[0]).max()<1.e-6
    assert np.abs(T-T[0]).max()<1.e-6
    axis=L[0]/np.linalg.norm(L[0])
    align=Q.as_matrix()[:,:,2]@axis
    return Q.as_matrix().astype('f'),axis.astype('f'),align

def hull(z0):
    pieces=[]
    def add(x,y,z,nx,ny,nz,power):
        stack=np.broadcast_arrays(x,y,z-z0,nx,ny,nz,power)
        pieces.append(np.stack(stack,axis=-1).reshape(-1,7))
    # Turned collar, tapered hub, top chamfer and recessed bore.
    a=2*pi*np.arange(210)[None,:]/210
    R=[.109,.115,.224,.241,.241,.208,.18,.115,.109,.109]
    Z=[-.154,-.16,-.16,-.144,-.121,.126,.15,.15,.144,-.154]
    for i,k in enumerate([2,10,5,4,36,6,9,3,14]):
        u=np.linspace(0,1,k)[:,None]
        dr=R[i+1]-R[i]
        dz=Z[i+1]-Z[i]
        r=R[i]+u*dr
        z=Z[i]+u*dz
        n=np.hypot(dr,dz)
        accent=1.+1.8*((u==0)|(u==1))
        add(r*cos(a),r*sin(a),z,dz*cos(a)/n,dz*sin(a)/n,
            -dr/n,accent*(.63 if i==4 else .86))
    # Thread crest and flank follow a real helical path.
    s=np.linspace(0,1,1520)[None,:]
    r=np.linspace(.095,.109,4)[:,None]
    phi=14*pi*s
    add(r*cos(phi),r*sin(phi),.27*s-.141+.5*(r-.095),
        -cos(phi),-sin(phi),.33,1.04)
    def surface(u,angle,sign):
        v=sin(angle)
        d=width(u)*v
        x=sign*(.135+.8*.606*u-.6*d)
        y=thickness(u,v)*np.sign(cos(angle))
        z=-.072+.6*.606*u+.8*d
        return np.stack((x,y,z),axis=-1)
    for sign in (-1,1):
        for rails in (False,True):
            if rails:
                u=np.linspace(.054,.999,314)[:,None]
                t=np.arcsin(np.array([-.979,-.79,.79,.979]))
                angle=np.r_[t,pi-t][None,:]
                weight=1.44
            else:
                u=np.linspace(.054,.999,100)[:,None]
                angle=np.linspace(0,2*pi,157)[None,:]
                weight=.83+1.24*(u>.981)+.48*abs(sin(angle))
            p=surface(u,angle,sign)
            du=surface(u+.0001,angle,sign)-p
            da=surface(u,angle+.0001,sign)-p
            normal=np.cross(da,du)*sign
            normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-14)
            add(*p.transpose(2,0,1),*normal.transpose(2,0,1),weight)
    data=np.vstack(pieces).astype('f')
    return data[:,:3].T.copy(),data[:,3:6].T.copy(),data[:,6].copy()

def ease(t,a,b):
    f=np.clip((t-a)/(b-a),0.,1.)
    return f*f*(3.-2.*f)

def make():
    z0,I=mass_model()
    omega=np.array([.055,0.,2.8])
    poses,L,alignment=predict(I,omega)
    xyz,normals,weights=hull(z0)
    # L stays fixed. The camera only tracks the centre of mass.
    view=Rotation.from_euler('xz',[-60,-12],degrees=True).as_matrix().astype('f')
    axis=view@L
    Q=view@poses
    tip=np.linspace(.93,.994,7,dtype='f')
    outer=.135+.8*.606*tip
    height=-.072+.6*.606*tip-z0
    arcs=np.linspace(0.,2.9,710,dtype='f')[:,None]
    theta=np.linspace(0.,2*pi,298,dtype='f')[:,None]
    ruler=np.linspace(-.75,.75,963,dtype='f')
    def frame(t):
        k=min(1800,round(t*30))
        m=Q[k]
        graph=ease(t,33,36)
        yy=.077*graph
        size=1.04-.105*graph
        u=size*m
        x,y,z=u@xyz
        nx,ny,nz=m@normals
        shadow=np.clip(.26*nx+.61*ny+.46*nz,-1.,1.)
        energy=weights*(1.-shadow)*(.17+.85*ease(nz,-.08,.12))
        # Smoothly veil the rear surface through the lattice.
        parts=[]
        def draw(x,y,power):
            packed=np.broadcast_arrays(x,y,power)
            pts=np.stack(packed,axis=-1).reshape(-1,3)
            parts.append(pts.astype('f',copy=False))
        draw(x,y+yy,energy)
        # Wingtip histories sample earlier solutions of Euler's equations.
        previous=np.maximum(0.,k-30*arcs)
        j=previous.astype(int)
        f=(previous-j)[:,:,None]
        history=Q[j[:,0],:2,:]*(1.-f)+Q[np.minimum(1800,j[:,0]+1),:2,:]*f
        for sign in (-1,1):
            trail=size*(sign*history[:,:,0,None]*outer+history[:,:,2,None]*height)
            fade=(1.-arcs/2.9)**1.5*ease(previous,0.,4.)
            draw(trail[:,0],yy+trail[:,1],.71*fade)
        # The inertial reference is dashed, the bore direction solid.
        guide=ease(t,5.,7.)
        dashed=np.mod(np.arange(len(ruler)),24)<15
        ref=ruler*(1.-.142*graph)
        draw(ref*axis[0],yy+ref*axis[1],1.22*guide*dashed)
        length=.74-.108*graph
        arrow=(ruler+.75)*length/1.5
        draw(arrow*m[0,2],yy+arrow*m[1,2],1.26*guide)
        rr=np.linspace(.009,.022,6,dtype='f')
        draw(length*m[0,2]+rr*cos(theta),yy+length*m[1,2]+rr*sin(theta),guide*.76)
        extras=ease(t,11,13)*(1.-ease(t,18.,20.))
        for i in [0,1]:
            draw(ruler*m[0,i],yy+ruler*m[1,i],extras*1.41*dashed)
        if graph>0:
            s=np.linspace(max(0,k-809),k,1210)
            x=np.linspace(-.835,.835,1210)
            y=-.648+.088*np.interp(s,np.arange(len(alignment)),alignment)
            draw(x,-.648,.47*graph)
            draw(x,y,2.24*graph)
            draw(.835+rr*cos(theta),y[-1]+rr*sin(theta),1.04*graph)
        out=np.vstack(parts)
        out[:,2]*=1.-ease(abs(out[:,1]),.76,.79)
        out=out[np.abs(out[:,1])<.79]
        out[:,2]*=24700./out[:,2].sum()
        return out
    return frame

META=('Dzhanibekov','Эффект Джанибекова',[
 ('Кто перевернул гайку?','Свободный полёт','Гайку раскрутили и отпустили.','Почему она вдруг кувыркается?'),
 ('Внешнего толчка нет','Момент сил равен 0','Пунктир задаёт направление момента','импульса. Оно остаётся неизменным.'),
 ('Три главные оси','Геометрия гайки','Масса распределена неодинаково.','У каждой оси свой момент инерции.'),
 ('Средняя из трёх','Ось резьбы','У этой модели момент инерции вокруг','оси резьбы лежит между двумя другими.'),
 ('Малое отклонение','Неустойчивость','Вращение почти вдоль этой оси','неустойчиво. Малый наклон растёт.'),
 ('Кувырок','Смена ориентации','Точка отмечает один конец оси гайки.','После кувырка он смотрит в другую сторону.'),
 ('Как заметить переворот?','Косинус угла','График показывает, куда смотрит метка','относительно пунктира. Знак меняется.'),
 ('Что сохраняется?','Уравнения Эйлера','В модели нет трения. При перевороте','энергия вращения остаётся прежней.'),
 ('А две другие оси?','Устойчивость','У осей с наибольшим и наименьшим','моментами инерции вращение устойчиво.'),
 ('Эффект Джанибекова','1985 год','Владимир Джанибеков заметил этот','эффект в полёте на орбите Земли.')])
LINKS=['https://ethz.ch/content/dam/ethz/special-interest/mavt/mechanical-systems/mm-dam/documents/Notes/Dynamics_LectureNotes.pdf#page=180',
       'https://www.sciencedirect.com/science/article/pii/S0997753824000780',
       'https://www.cambridge.org/core/journals/aeronautical-journal/article/enhancement-of-the-attitude-dynamics-capabilities-of-the-spinning-spacecraft-using-inertial-morphing/3FE9E0A25F69D9409EC627AF690F5D1E']
STARTS=[118,38,23,28,44,161,173,50,151,87]
