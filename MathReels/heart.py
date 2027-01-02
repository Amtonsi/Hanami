"""Schematic frontal cardiac cutaway. Patient right is on the left of the image."""
import numpy as np
from numpy import sin, cos, pi

def smooth(x,a,b):
    v=np.clip((x-a)/(b-a),0.,1.)
    return v*v*(3.-2.*v)

def seq(n):
    return np.linspace(0,1,n,dtype='f')

def spline(nodes,t):
    # Interpolate centre lines with a Catmull-Rom spline.
    a=np.asarray(nodes,dtype='f')
    s=t*(len(a)-1)
    k=np.clip(s.astype(int),0,len(a)-2)
    u=(s-k)[...,None].astype('f')
    p,q=a[k],a[k+1]
    m=(q-a[np.maximum(0,k-1)])*.5
    n=(a[np.minimum(len(a)-1,k+2)]-p)*.5
    return p+(q-p)*u*u*(3-2*u)+u*(1-u)*((1-u)*m-u*n)

def make():
    rng=np.random.default_rng(1284)
    meshes=[]
    def add(part,x,y,z,w):
        data=np.stack(np.broadcast_arrays(x,y,z,w),axis=-1).reshape(-1,4)
        meshes.append((part,data.astype('f')))
    def tube(part,nodes,r,R,w=.46,n=164,sides=8):
        t=seq(n)
        x,y,z=spline(nodes,t).T
        dx,dy=np.gradient(x),np.gradient(y)
        scale=np.hypot(dx,dy)+1e-8
        u=2*pi*seq(sides+1)[:-1,None]
        rad=r+(R-r)*t
        add(part,x-rad*dy/scale*cos(u),y+rad*dx/scale*cos(u),
            z+rad*sin(u),w*(.18+.82*cos(u)**6))
        for k,radius in [(0,r),(-1,R)]:
            if radius<.011:continue
            u=2*pi*seq(74)
            add(part,x[k]-radius*dy[k]/scale[k]*cos(u),
                y[k]+radius*dx[k]/scale[k]*cos(u),z[k]+radius*sin(u),.33*w)

    # A tapered ventricular wall with helical superficial muscle fibres.
    shell=[(.235,-.730,.003,.004),(.175,-.672,.133,.107),
           (.09,-.528,.308,.245),(.018,-.34,.442,.316),
           (-.038,-.135,.495,.341),(-.045,.055,.466,.304),
           (-.059,.208,.344,.212),(-.066,.259,.095,.072)]
    def muscle(t,a,w):
        cx,h,b,d=spline(shell,t).T
        f=1.+.017*sin(7*a+6*t)+.012*sin(13*a-8*t)
        add(0,cx+b*f*cos(a),h+.032*cos(a)*sin(pi*t),
            d*sin(a),w*(.12+1.87*abs(cos(a))**8))
    t=seq(288)
    a=seq(43)[:-1,None]*2*pi+.92*sin(2.7*t)-1.9*t
    muscle(t,a,.39)
    h=seq(23)[1:-1]
    cx,y,b,d=spline(shell,h).T[:,:,None]
    a=seq(216)*2*pi
    add(0,cx+b*cos(a),y+.032*cos(a)*sin(pi*h[:,None]),d*sin(a),.105)
    # Four chambers. The right ventricle wraps round the septum.
    def chamber(part,rows,z):
        x,y,r,d=spline(rows,seq(194)).T
        a=seq(23)[:-1,None]*2*pi
        add(part,x+r*cos(a),y,d*sin(a)+z,.11+.8*cos(a)**8)
        x,y,r,d=spline(rows,seq(15)[1:-1]).T[:,:,None]
        v=2*pi*seq(114)
        add(part,x+r*cos(v),y,d*sin(v)+z,.12)
    chamber(1,[(-.29,.315,.005,.006),(-.31,.267,.13,.087),
               (-.338,.178,.174,.149),(-.338,.073,.165,.13),
               (-.3,-.03,.12,.074),(-.26,-.066,.061,.037)],-.028)
    chamber(2,[(-.245,-.065,.077,.055),(-.221,-.13,.187,.119),
               (-.19,-.235,.198,.155),(-.133,-.361,.163,.098),
               (-.059,-.451,.092,.057),(.015,-.5,.008,.01)],.018)
    chamber(3,[(.227,.312,.003,.004),(.235,.257,.122,.082),
               (.237,.15,.167,.122),(.235,.059,.151,.116),
               (.224,-.014,.089,.056)],-.138)
    chamber(4,[(.212,-.014,.09,.062),(.179,-.099,.16,.116),
               (.184,-.247,.167,.136),(.211,-.4,.136,.11),
               (.219,-.55,.069,.061),(.219,-.623,.004,.004)],-.047)
    # Venous inflow from above and below.
    svc=[(-.386,.649,-.13),(-.39,.51,-.14),(-.37,.28,-.109),(-.357,.214,-.075)]
    ivc=[(-.389,-.49,-.164),(-.371,-.288,-.178),(-.42,-.071,-.141),(-.409,.064,-.107)]
    tube(5,svc,.072,.077,n=230,sides=12)
    tube(5,ivc,.08,.063,n=218)
    # Ascending aorta, arch, descending aorta and three great branches.
    arch=[(.064,-.078,-.127),(-.073,.209,-.088),(-.101,.437,-.072),
          (-.028,.544,-.084),(.123,.565,-.148),(.239,.458,-.2),
          (.235,.245,-.246),(.173,-.094,-.265),(.147,-.565,-.258)]
    tube(6,arch,.103,.08,.74,388,14)
    for x,y,off in [(-.058,.529,-.091),(.028,.56,.003),(.114,.562,.076)]:
        tube(6,[(x,y,-.132),(x+.27*off,.64,-.132),(x+off,.746,-.123)],
             .036,.031,.54,98)
    # Pulmonary trunk crosses the aorta in front and divides.
    trunk=[(-.13,-.114,.033),(-.066,.079,.084),(.031,.229,.129),(.118,.35,.105)]
    tube(7,trunk,.076,.085,.73,201,12)
    for side in (-1,1):
        tube(7,[trunk[-1],(.176*side,.383,-.06),
                (.354*side,.393,-.162),(.573*side,.35,-.18)],.063,.043,.47,188)
        for h in (.101,.217):
            tube(8,[(side*.563,h+.042,-.221),(.41*side,h+.024,-.214),
                    (.221,h,-.199)],.038,.029,.5,123)
    # Coronary arteries lie on the curved outer surface.
    def coronary(nodes,w):
        x,y=spline(nodes,seq(260)).T
        wall=np.asarray(shell)
        cx,r,d=[np.interp(y,wall[:,1],wall[:,j]) for j in (0,2,3)]
        z=d*np.sqrt(np.maximum(.015,1.-((x-cx)/(r+.001))**2))
        for side in (-1,1):
            add(9,x+.006*side,y,z+.01,w)
    main=[(-.025,.203),(.165,.042),(.145,-.101),(.098,-.215),
          (.123,-.357),(.175,-.533),(.214,-.691)]
    coronary(main,.91)
    guide=spline(main,seq(1001))
    coronary([(-.146,.21),(-.233,.13),(-.342,.009),(-.461,-.099),(-.396,-.248)],1.13)
    for i in range(7):
        y=.014-i*.082
        side=(-1)**i
        reach=.144 if i<5 else .077
        x=np.interp(y,guide[::-1,1],guide[::-1,0])
        coronary([(x,y),(x+.064*side,y-.049),(x+reach*.81*side,y-.07),
                  (x+reach*side,y-.137)],.373)
    # Two opposed lungs and a bifurcating vascular bed.
    for side in (-1,1):
        u=seq(215)
        cy=.397-.75*u
        width=.02+.151*np.maximum(0.,sin(pi*u**1.29))**.32
        cx=side*(.694+.042*u)
        for a in 2*pi*seq(14)[:-1]:
            add(10,cx+width*cos(a),cy+.062*cos(a)*side*u**4,width*sin(a),.15+.37*cos(a)**8)
        for i in range(9):
            level=.36-.066*i
            line=[(.538*side,.348,-.16),(.61*side,.283,-.14),
                  ((.675+.032*sin(i))*side,level*.83,-.04),
                  ((.715+.089*cos(i))*side,level-.084,.02)]
            x,y,z=spline(line,seq(138)).T
            add(10,x,y,z,.44)
            if i>2:
                for s in (-1,1):
                    add(10,x[82:]+.043*s*seq(56),y[82:]-.039*seq(56),z[82:],.24)

    # Electrical impulse starts high in the right atrium.
    impulses=[]
    def circuit(nodes,start,duration):
        u=seq(352)
        points=spline(nodes,u)
        impulses.append((points,start+u*duration))
    start=(-.381,.253,.061)
    av=(-.118,.017,.081)
    circuit([start,(-.339,.119,.052),av],0,.155)
    circuit([start,(-.16,.22,.02),(.12,.21,.03),(.296,.078,.036)],0,.163)
    circuit([av,(-.046,-.091,.066),(.025,-.32,.08),(.092,-.483,.049)],.22,.13)
    for side in (-1,1):
        for j in range(3):
            bend=.235+.04*j
            circuit([(.092,-.483,.049),(.118+side*.11,-.502,.034),
                    (side*bend,-.296,.035+.036*j),(side*(bend+.073),-.129,.065)],.34,.137)

    # Each bolus is a bundle of short Lagrangian paths through one gate.
    paths=[]
    def flow(group,nodes,phase,interval,spread=.024):
        u=seq(800)
        x,y,z=spline(nodes,u).T
        dx,dy=np.gradient(x),np.gradient(y)
        normal=np.sqrt(dx*dx+dy*dy)+1e-8
        first=rng.random(630,dtype='f')
        shift=rng.normal(size=630).astype('f')*spread
        paths.append((group,x,y,z,dx/normal,dy/normal,first,shift,phase,interval))
    flow(0,svc+[(-.319,.122,.018)],0,1.)
    flow(0,ivc+[(-.32,.15,.013)],0,1.)
    flow(0,[(-.33,.142,.01),(-.257,-.063,.02),(-.248,-.226,.06),
            (-.106,-.347,.045)],.51,.49)
    for side in (-1,1):
        flow(1,[(-.13,-.32,.07)]+trunk+[(.33*side,.39,-.15),(.623*side,.31,-.116)],.2,.29)
        flow(2,[(.588*side,.218,-.141),(.224,.163,-.09),(.218,.086,.02)],0,1.)
    flow(2,[(.255,.153,-.06),(.215,-.015,.01),(.189,-.235,.01),
            (.236,-.409,.018)],.51,.49)
    flow(3,[(.212,-.362,.037)]+arch,.2,.29)

    # Cache rigid geometry. Deformation and projection are evaluated each frame.
    static=np.vstack([block for _,block in meshes]).astype('f')
    index=np.repeat([part for part,_ in meshes],[len(block) for _,block in meshes])
    if len(static)>60400:
        keep=np.linspace(0,len(static)-1,60400).astype(int)
        static=static[keep]
        index=index[keep]
    X,Y,Z,W=static.T
    vent=np.clip((.056-Y)*2.9,0,1)
    atrial=((index==1)|(index==3)).astype('f')
    organ=(index!=10).astype('f')
    cx=np.where(index==2,-.174,np.where(index==4,.178,.028)).astype('f')
    # Relative visibility doubles as a soft section through the front wall.
    palette=np.array([
      [1,.31,.29,.26,.29,.67,.95,.9,.57,1.25,0],
      [.11,1,1,1,1,.41,.38,.43,.31,.09,0],
      [.07,1.25,1.13,.14,.12,1.,.12,.28,.08,0,.03],
      [.08,.44,1.33,.23,.17,.27,.12,1.5,.51,0,1.12],
      [.08,.19,.16,1.57,1.23,.12,.16,.18,1.38,0,1.13],
      [.07,.12,.12,.36,1.33,.14,1.37,.32,.11,0,0],
      [.08,.79,.96,.79,.96,.36,.53,.44,.28,0,0],
      [.11,1,1,1,1,.22,.24,.21,.19,0,0],
      [.11,.75,1,.75,1,.21,.29,.28,.18,0,0],
      [1,.31,.29,.26,.29,.67,.95,.9,.57,1.25,0]],'f')
    def frame(t):
        # Cycle is slowed for reading the valves and the conduction paths.
        cycle=(t*(2./3.))%1.
        atr=smooth(cycle,.025,.13)*(1.-smooth(cycle,.15,.33))
        sys=smooth(cycle,.207,.421)*(1.-smooth(cycle,.44,.605))
        gate=smooth(cycle,.157,.198)*(1.-smooth(cycle,.503,.56))
        ejection=smooth(cycle,.217,.254)*(1.-smooth(cycle,.45,.5))
        phase=t/6.
        j=int(np.clip(phase+.094,0,9))
        factor=smooth(phase,j-.094,j+.094)
        focus=palette[max(0,j-1)]*(1.-factor)+palette[j]*factor
        focus[0]=.27+.73*focus[0]
        # Ventricular shortening and torsion, atrial contraction first.
        x=X-(X-cx)*(.16*sys*vent+.109*atr*atrial)*organ
        y=Y+sys*vent*.094*organ-atr*atrial*(Y-.08)*.15
        z=Z*(1.-.104*vent*sys*organ)
        yaw=.26*cos(.443*t)+.059*sin(1.03*t)
        angle=yaw+.111*sys*vent*organ
        Xs=x*cos(angle)+z*sin(angle)
        Zs=z*cos(angle)-x*sin(angle)
        Ys=y-.069*Zs*sin(t*.366)
        shade=W*focus[index]*(1.+.63*Zs)
        parts=[np.stack((Xs,Ys,shade),axis=1)]
        def draw(x,y,z,w):
            u=x*cos(yaw)+z*sin(yaw)
            v=y-.069*(z*cos(yaw)-x*sin(yaw))*sin(t*.366)
            parts.append(np.stack(np.broadcast_arrays(u,v,w),axis=-1).reshape(-1,3))
        # Two atrioventricular gates and two outflow valves in section.
        for a,b,width,opened in [(-.26,-.06,.09,1-gate),(.218,-.018,.092,1-gate),
                                 (-.073,.064,.06,ejection),(.044,-.033,.048,ejection)]:
            u=seq(164)
            direction=-1. if width>.08 else 1.
            for side in (-1,1):
                alpha=.14+1.12*opened
                x=a+width*side*(1-u*cos(alpha))
                y=b+direction*width*(u*sin(alpha)+.117*sin(pi*u))
                power=.65+1.49*np.exp(-((t-39)/3.52)**2)
                for dy in (0.,.003):
                    dz=-.108 if a>0 else .015
                    draw(x,y+dy,dz,power*(1-.83*focus[0]))
        # Individual cells cross the valves only during the open phases.
        for group,px,py,pz,dx,dy,shift,jitter,start_time,duration in paths:
            highlight=smooth(t,6*group+11,6*group+13)*(1-smooth(t,6*group+17,6*group+19))
            clock=(cycle-start_time)/duration
            if clock<0 or clock>1:continue
            s=(clock*1.52-shift*.52) if duration<1. else (clock+shift)%1.
            k=(s.clip(0,1)*799).astype(int)
            opacity=np.clip(7*s,0,1)*np.clip(7*(1-s),0,1)
            draw(px[k]+dy[k]*jitter,py[k]-dx[k]*jitter,pz[k],
                 opacity*(.09+2.35*highlight)*(1-.83*focus[0]))
        show=smooth(t,41.,42.75)*(1-smooth(t,53.35,54.95))
        for p,arrival in impulses:
            amp=np.exp(-((cycle-arrival*.71)/.053)**2)
            draw(*p.T,show*(.16+4.71*amp))
        if show>0:
            a=2*pi*seq(274)
            beat=.017+.086*cycle
            draw(start[0]+beat*cos(a),start[1]+beat*sin(a),.081,show*np.exp(-cycle*7)*2)
        out=np.vstack(parts).astype('f')
        out[:,0]*=1.008
        out[:,1]*=.985
        out[:,2]*=23900./max(float(out[:,2].sum()),1.)
        return out
    return frame

META=('Human-Heart','Сердце человека',[
 ('Один удар','Модель в разрезе','Почему кровь движется в одну сторону?','Проследим её путь через сердце.'),
 ('Четыре камеры','Вид спереди','Предсердия принимают кровь.','Желудочки выталкивают её в артерии.'),
 ('Правая половина','Полые вены','Кровь из тела идёт в правое предсердие,','затем в правый желудочек.'),
 ('Малый круг','Лёгочная артерия','Правый желудочек отправляет кровь','в лёгкие. Там кровь получает кислород.'),
 ('Возвращение','Лёгочные вены','Кровь поступает в левое предсердие,','а затем в левый желудочек.'),
 ('Большой круг','Аорта','Левый желудочек сокращается. Кровь','через аорту идёт к органам тела.'),
 ('Клапаны','Цикл замедлен','Перепад давления двигает створки.','Закрытые клапаны мешают обратному току.'),
 ('Начало импульса','Синусовый узел','Импульс возникает в правом предсердии.','Он вызывает сокращение предсердий.'),
 ('Проводящая система','К желудочкам','После короткой задержки сигнал идёт','к желудочкам. Они сокращаются.'),
 ('Собственное питание','Коронарные артерии','Сердечной мышце тоже нужен кислород.','Кровь к ней поступает из ветвей аорты.')])
LINKS=['https://www.nhlbi.nih.gov/health/heart',
       'https://www.nhlbi.nih.gov/health/heart/heart-beats',
       'https://www.nhlbi.nih.gov/health/heart/blood-flow']
STARTS=[44,61,81,94,175,86,232,144,153,103]

