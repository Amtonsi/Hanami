"""Two identical double pendulums. Angles measured from the downward vertical."""
from math import sin,cos,pi
import numpy as np
from PIL import ImageDraw
from .display import font
G=9.81
def derivative(z):
    a,b,u,v=z
    c,s=cos(a-b),sin(a-b)
    p=-2*G*sin(a)-s*v*v
    q=-G*sin(b)+s*u*u
    return u,v,(p-c*q)/(2-c*c),(2*q-c*p)/(2-c*c)

def exact_pair(offset):
    dt=1/960
    q=np.array([135.,135.+offset,0.,0.])*pi/180
    path=[]
    for i in range(12*960+1):
        a,b=q[:2]
        path.append([sin(a),-cos(a),sin(a)+sin(b),-cos(a)-cos(b)])
        k1=np.array(derivative(q))
        k2=np.array(derivative(q+.5*dt*k1))
        k3=np.array(derivative(q+.5*dt*k2))
        k4=np.array(derivative(q+dt*k3))
        q+=dt*(k1+2*k2+2*k3+k4)/6.
    return np.array(path)

def many(z):
    a,b,u,v=z
    c,s=np.cos(a-b),np.sin(a-b)
    p=-2*G*np.sin(a)-s*v*v
    q=-G*np.sin(b)+s*u*u
    return np.array((u,v,(p-c*q)/(2-c*c),(2*q-c*p)/(2-c*c)))

def evolve(z,dt):
    k1=many(z)
    k2=many(z+dt*.5*k1)
    k3=many(z+dt*.5*k2)
    k4=many(z+dt*k3)
    z+=dt/6*(k1+2*k2+2*k3+k4)

def ease(t):
    x=np.clip(t,0.,1.)
    return x*x*(3-2*x)
def make():
    pair=[exact_pair(d) for d in (0.,.01)]
    ds=np.linalg.norm((pair[0]-pair[1])[:,2:],axis=1)
    grid=np.linspace(0,1,1000)
    ring=2*pi*grid
    # Fan of initial directions for an independent ensemble.
    z0=np.zeros((4,100000),'f8')
    z0[0]=135*pi/180
    z0[1]=np.linspace(117.,153.,z0.shape[1])*pi/180
    z=z0.copy()
    stamp=0
    def frame(t):
        nonlocal stamp
        pieces=[]
        def draw(x,y,w):
            arr=np.column_stack([*np.broadcast_arrays(x,y,w)])
            pieces.append(arr.astype('f'))
        def line(x,y,X,Y,w):
            draw(x+(X-x)*grid,y+(Y-y)*grid,w)
        def disc(x,y,r,w,hollow=False):
            u=np.linspace(0,1,3200)
            a=u*2*pi*46
            radius=r*(.87+.13*u if hollow else np.sqrt(u))
            draw(x+radius*np.cos(a),y+radius*np.sin(a),w)
        def tracks(index,scale,ox,oy,power):
            for j,path in enumerate(pair):
                u,v,x,y=path[index]*scale
                x+=ox;y+=oy;u+=ox;v+=oy
                line(ox,oy,u,v,power*.89)
                line(u,v,x,y,power*.91)
                disc(u,v,.013,power*.57)
                disc(x,y,.035,power*.95,j==1)
                tail=path[max(0,index-3400):index+1,2:]*scale
                phase=np.linspace(0,1,len(tail))
                for k in range(-2,3):
                    draw(ox+tail[:,0]+.0012*k,oy+tail[:,1],power*.27*phase)
            disc(ox,oy,.015,power*.86)
        if t<24.8:
            morph=ease((t-11.)/2.)
            p=1-ease((t-23.4)/1.4)
            u=t if t<=12 else 4.5+3*(t-12)/12.
            if t>11.4 and t<12.6:
                u=(1-ease((t-11.4)/1.2))*min(t,12)+ease((t-11.4)/1.2)*max(u if t>12 else 4.5,4.5)
            i=int(np.clip(round(u*960),0,11520))
            size=.385-.153*morph
            center=.30*morph
            for r in (size,2*size):
                draw(r*np.cos(ring),center+r*np.sin(ring),.17*p)
            tracks(i,size,0,center,p)
            if morph>0.:
                v=morph*p
                line(-.82,-.67,.82,-.67,v*.45)
                line(-.82,-.67,-.82,-.24,v*.29)
                j=np.arange(0,i+1,2)
                yy=-.67+ds[j]*.107
                draw(-.82+1.64*j/11520,yy,v*.5)
                disc(-.82+1.64*i/11520,-.67+ds[i]*.107,.018,v*.97)
        if t>=23.4:
            fade=ease((t-23.4)/1.4)
            target=max(0,round((t-24.)*90))
            if stamp>target:z[:]=z0;stamp=0
            while stamp<target:
                evolve(z,1/360)
                stamp+=1
            a,b=z[:2]
            x,y=np.sin(a)+np.sin(b),-np.cos(a)-np.cos(b)
            # Rotate the view of the ensemble, preserving the Cartesian endpoints.
            view=.21*sin(.36*t)*ease((t-28.)/5.)
            size=.385
            X=size*(x*cos(view)-y*sin(view))
            Y=size*(y*cos(view)+x*sin(view))
            draw(X,Y,.32*fade*(.75+.25*np.sin(b)))
            # Trace selected rods to distinguish local motion from density.
            sample=np.linspace(0,len(a)-1,62,dtype=int)
            m=np.linspace(0,1,200)[None,:]
            u=size*np.sin(a[sample]-view)[:,None]
            v=-size*np.cos(a[sample]-view)[:,None]
            draw((m*u).ravel(),(m*v).ravel(),fade*.096)
            draw((u+m*(X[sample,None]-u)).ravel(),
                 (v+m*(Y[sample,None]-v)).ravel(),fade*.155)
            i=int(99999*ease((t-24)/36))
            disc(X[i],Y[i],.021,fade*.88)
            for r in (.385,.77):draw(r*np.cos(ring),r*np.sin(ring),.18*fade)
        return np.vstack(pieces)
    return frame

def annotate(im,t):
    if 13<t<23.5:
        ImageDraw.Draw(im).text((1080,2175),'Расстояние между грузами  /  0–12 с',font=font(41),anchor='mm',fill=53)
META=('Chaos-Theory','Теория хаоса',[
 ('Когда траектории разойдутся?','Разница 0,01°','У каждого маятника два звена по метру.','На старте грузы разделяет всего 0,175 мм.'),
 ('Первый метр','Через 6,01 с','В этой паре расстояние впервые превысило','метр. Оба маятника стартовали из покоя.'),
 ('Замедленный повтор','В 4 раза медленнее','Чёрный и полый круги отмечают грузы.','Внизу растёт график расстояния между ними.'),
 ('Одни и те же уравнения','Шаг 1/960 с','Изменён только угол нижнего звена.','Массы одинаковы, трения нет.'),
 ('Новый опыт','100 000 маятников','Начальный угол верхних звеньев равен 135°.','Для нижних берём углы от 117° до 153°.'),
 ('Веер траекторий','100 000 точек','Точка показывает положение нижнего груза.','Каждый маятник движется самостоятельно.'),
 ('Складки','Плотность точек','Соседние точки расходятся с разной','скоростью. На сгибах линия темнеет.'),
 ('Пересечения','Положение и скорость','Грузы могут оказаться в одной точке,','но двигаться в разных направлениях.'),
 ('Граница прогноза','Чувствительность','Малая ошибка в начальном угле меняет','долгосрочный прогноз отдельного движения.'),
 ('Детерминированный хаос','Без случайных сил','Законы движения остались прежними.','Весь рисунок начался с разброса углов.')])
LINKS=['https://www.cfm.brown.edu/people/dobrush/am34/Mathematica/ch3/dpendulum.html']
STARTS=[14,18,80,6,47,37,110,118,29,100]

