"""Tesseract. Orthogonal 4D transformations, pinhole projection and a wire trail."""
from itertools import combinations,product
import numpy as np

TAU=2*np.pi
sin,cos=np.sin,np.cos


def smooth(s,a,b):
    x=np.clip((s-a)/(b-a),0.,1.)
    return x*x*(3.-2.*x)


def topology():
    # A vertex has one sign for each coordinate of four-space.
    V=np.array(list(product([-1.,1.],repeat=4)),dtype='f')
    edges=[]
    for i,j in combinations(range(len(V)),2):
        axes=np.flatnonzero(V[i]!=V[j])
        if len(axes)==1:
            edges.append((i,j,axes[0]))

    # A square has two free coordinates and two fixed signs.
    faces=[]
    for u,v in combinations(range(4),2):
        for i,p in enumerate(V):
            if p[u]<0 and p[v]<0:
                a,b=1<<(3-u),1<<(3-v)
                faces.append((i,i+a,i+b,i+a+b,u,v))
    assert len(edges)==32 and len(faces)==24
    return V,np.array(edges).T,np.array(faces).T


def turn(a,b,phase):
    c,s=cos(phase),sin(phase)
    return c*a-s*b,s*a+c*b


def attitude(t,V):
    # The first six seconds wind back to a single edge.
    t=t%60.
    def ramp(a,b):
        return smooth(t,a,b)[:,None]

    collapse=1.-ramp(3.54,6.42)
    dy=collapse+ramp(7.23,11.67)
    dz=collapse+ramp(12.05,16.79)
    dw=collapse+ramp(18.14,22.69)
    time=t[:,None]
    spin=np.where(time>35,time-60.,time)

    # In the final passage both perpendicular rotations run together.
    helix=(collapse+ramp(47.7,51.25))
    free=ramp(21.3,25.9)-ramp(52.,55.48)
    first_spin=ramp(21.3,23.5)-ramp(30.,33.)
    single=ramp(41.55,43.32)-ramp(47.7,51.25)
    xw=helix*(spin*1.22+.61+np.where(time<35.,-TAU,3*TAU))
    xw+=first_spin*.46*sin(.98*time)+single*(time-42.)*.88
    yz=helix*(spin*.696-.77+np.where(time<35.,0.,TAU))
    yaw=.56+.32*sin(time*TAU/10.)
    lean=.391+.175*cos(time*TAU/12.)
    x,y,z,w=V.T
    x=x+time*0.
    y,z,w=y*dy,z*dz,w*dw
    # These two rotations conserve x^2+y^2+z^2+w^2.
    x,w=turn(x,w,xw)
    y,z=turn(y,z,yz)
    z,w=turn(z,w,.16*free*(1.-ramp(40.,42.))*sin(.53*time))
    # A camera inside 4D projects onto a 3D hyperplane.
    lens=3.04/(3.04-w)
    x,y,z=x*lens,y*lens,z*lens
    x,z=turn(x,z,yaw*dz)
    y,z=turn(y,z,lean*dz)
    x,y=turn(x,y,.16*sin(time*TAU/15.))
    # An orthographic 3D view keeps converging lines easy to read.
    # A soft norm bounds the silhouette as projected vertices pass one another.
    ext=(np.sum((x/.91)**14+(y/.737)**14,axis=1,keepdims=True))**(1/14.)
    scale=.997/ext
    axes=np.stack((np.ones_like(dy),dy,dz,dw),axis=-1)[:,0,:]
    return np.stack((x*scale,y*scale),axis=-1).astype('f'),axes.astype('f'),z


def make():
    vertices,(A,B,K),(I,J,L,M,U,V)=topology()
    # Membership in a cubical cell is the sign of one fixed coordinate.
    cells=[]
    for axis in (3,1,0,2):
        for side in (-1.,1.):
            cells.append(vertices[:,axis]==side)
    cells=np.array(cells,dtype='f')
    cell_edge=cells[:,A]*cells[:,B]
    cell_face=cells[:,I]*cells[:,J]*cells[:,L]*cells[:,M]

    # Sample vertex stars, edges and the translucent leaflets on square faces.
    ang=np.arange(392,dtype='f')*2.39996323
    disk=np.sqrt(np.linspace(.001,1,392,dtype='f'))
    star=np.column_stack((cos(ang)*disk,sin(ang)*disk))
    angle=TAU*np.linspace(0.,1.,166,dtype='f')
    halo=np.column_stack((cos(angle),sin(angle)))
    edge_u=np.linspace(0.,1.,491,dtype='f')[None,:,None]
    a=np.linspace(.055,.945,8,dtype='f')[None,:,None]
    b=np.linspace(.003,.997,87,dtype='f')[None,None,:,None]
    ages=np.linspace(0.,1.,20,dtype='f')
    along=np.linspace(0.,1.,49,dtype='f')[None,None,:,None]
    tooth=np.arange(20,dtype='f')[:,None,None,None]
    along=along+.012*((tooth*.61803)%1.-.5)

    def frame(t):
        traces=[]
        def record(p,w):
            arr=np.empty((p[...,0].size,3),dtype='f')
            arr[:,:2]=p.reshape(-1,2)
            arr[:,2]=np.broadcast_to(w,p.shape[:-1]).ravel()
            traces.append(arr)
        # Expose an arc of projected motion. The foremost curve is exact.
        finale=1.-smooth(t,3.8,6.)+smooth(t,42.,49.9)
        times=t-ages*(.32+.51*finale)
        tracks,axes,depth=attitude(times,vertices)
        pos=tracks[0]
        exists=axes[0]
        # Select one cube at a time by fixing a coordinate.
        center=(t-36.)/.75-.5
        lit=np.exp(-6.*(np.arange(8)-center)**2)
        focus=smooth(t,35.65,36.18)*(1.-smooth(t,41.8,42.4))
        lit*=focus
        edge_focus=lit@cell_edge
        face_focus=lit@cell_face
        # The measure of each expanding dimension controls its ink weight.
        visible=exists[K]
        surface=exists[U]*exists[V]
        # Dense moving arcs across each edge give the skeleton its line weight.
        start,stop=pos[A,None,:],pos[B,None,:]
        p=start+(stop-start)*edge_u
        echo=sin(TAU*(edge_u[...,0]-.432*t)+K[:,None])
        brightness=.65+.22*echo**6+.14*np.tanh(depth[0,A,None])
        wire=(1.-.64*focus)+1.62*edge_focus
        record(p,visible[:,None]*wire[:,None]*brightness)

        # Bilinear traces between opposite projected edges of each square.
        s=pos[I,None,:]*(1.-a)+pos[J,None,:]*a
        e=pos[L,None,:]*(1.-a)+pos[M,None,:]*a
        square=s[:,:,None,:]*(1.-b)+e[:,:,None,:]*b
        pulse=smooth(t,29.3,31.)*(1.-smooth(t,35.18,36.))
        leaf=.13+.33*pulse*(.5+.5*cos(4.5*t+V*1.38+U))
        record(square,(surface*(leaf+.82*face_focus))[:,None,None])

        # Bright vertices and a running count of the eight corner pairs.
        beat=.5+.5*cos(4.83*t-np.arange(16)*.76)
        mark=smooth(t,23.34,24.47)*(1.-smooth(t,29.,30.))
        size=.010+.004*beat+.009*mark
        points=pos[:,None,:]+size[:,None,None]*star[None,:,:]
        record(points,.51+.37*mark)
        radius=size+.005+.021*mark*beat
        record(pos[:,None,:]+radius[:,None,None]*halo[None,:,:],.24+.61*mark)

        # Each thread is an edge at a slightly earlier simulation time.
        start=tracks[:,A,None,:]
        stop=tracks[:,B,None,:]
        veil=start+along*(stop-start)
        falloff=(1.-ages[:,None])**1.36
        weight=(.325+.40*finale)*falloff*axes[:,K]
        record(veil,weight[:,:,None])
        cloud=np.vstack(traces)
        cloud[:,2]*=23200./cloud[:,2].sum()
        return cloud
    return frame


META=('Fourth-Dimension','Четвёртое измерение',[
    ('Почему куб внутри куба?','Тессеракт','Кажется, что кубы проходят друг сквозь','друга. Посмотрим, откуда они взялись.'),
    ('Отрезок становится квадратом','1D → 2D','Сдвинем отрезок вдоль новой оси.','Его концы начертят ещё два ребра.'),
    ('Квадрат становится кубом','2D → 3D','Теперь сдвинем квадрат перпендикулярно','его плоскости. Получится куб.'),
    ('Куб становится тессерактом','3D → 4D','Добавим четвёртую ось w и сдвинем куб','вдоль неё. На экране видна проекция.'),
    ('Шестнадцать вершин','2 × 2 × 2 × 2','У вершины четыре координаты. Для каждой','есть два значения, всего 16 комбинаций.'),
    ('Рёбра и грани','32 и 24','Из каждой вершины выходят четыре ребра.','У тессеракта 24 квадратные грани.'),
    ('Восемь кубов','8 ячеек','Выделим кубы по очереди. Закрепляем','одну координату, остальные три свободны.'),
    ('Поворот в плоскости xw','Вращение','Меняются координаты x и w. Длины рёбер','в четырёхмерном пространстве сохраняются.'),
    ('Двойное вращение','xw и yz','Можно вращаться в двух ортогональных','плоскостях сразу с разными скоростями.'),
    ('Почему кубы пересекаются?','Проекция','Так накладываются их проекции. В 4D','противоположные ячейки остаются раздельны.')])

LINKS=['https://mathworld.wolfram.com/Tesseract.html',
       'https://www.math.brown.edu/cdaly2/visualization.html',
       'https://www.math.brown.edu/tbanchof/howison/newbanchoff/references/pdfs/SciAm-0486.pdf#page=3']
STARTS=[69,45,61,68,15,23,85,65,56,157]

