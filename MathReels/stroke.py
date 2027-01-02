"""Stroke recognition. Procedural pen strokes with fixed material coordinates."""
import numpy as np
from numpy import pi, sin, cos

def seq(n):
    return np.linspace(0,1,n,dtype='f')

def ramp(v,a,b):
    f=np.clip((v-a)/(b-a),0.,1.)
    return f*f*(3.-2.*f)

def curve(points,n):
    p=np.asarray(points,'f')
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    u=seq(n)*lengths[-1]
    i=np.clip(np.searchsorted(lengths,u)-1,0,len(p)-2)
    s=((u-lengths[i])/(lengths[i+1]-lengths[i]+1.e-10))[:,None]
    a,b=p[i],p[i+1]
    m=(b-p[np.maximum(0,i-1)])*.5
    k=(p[np.minimum(len(p)-1,i+2)]-a)*.5
    m*=np.minimum(1,np.linalg.norm(b-a,axis=1)/np.linalg.norm(m,axis=1).clip(1.e-7))[:,None]
    k*=np.minimum(1,np.linalg.norm(b-a,axis=1)/np.linalg.norm(k,axis=1).clip(1.e-7))[:,None]
    return a+(b-a)*s*s*(3-2*s)+s*(1-s)*((1-s)*m-s*k)

class Pen:
    def __init__(self):
        self.items=[]
    def add(self,x,y,z,w):
        self.items.append(np.stack(np.broadcast_arrays(x,y,z,w),axis=-1).reshape(-1,4))
    def stroke(self,p,w=.75,z=0,n=500):
        x,y=curve(p,n).T
        self.add(x,y,z,w)
    def oval(self,x,y,a,b,w=.6,z=0,n=348):
        angle=seq(n)*2*pi
        self.add(x+a*cos(angle),y+b*sin(angle),z,w)
    def ring(self,x,y,r,w=.62,n=640):
        self.oval(x,y,r,r,w,n=n)
    def camera(self,azimuth,elevation):
        p=np.vstack(self.items).astype('f')
        if len(p)>73120:
            p=p[np.linspace(0,len(p)-1,73120).astype(int)]
        if len(p)<42000:
            index=np.arange(42000)%len(p)
            p=p[index]
            p[:,3]/=np.bincount(index)[index]
        x,y,z,w=p.T
        X=x*cos(azimuth)+z*sin(azimuth)
        D=z*cos(azimuth)-x*sin(azimuth)
        Y=y*cos(elevation)-D*sin(elevation)
        scale=1./(1.-.094*D)
        power=w*np.clip(1.+.84*D,.38,1.56)
        power*=22800./max(power.sum(),1.)
        return np.stack((scale*X,scale*Y,power),axis=1).astype('f')

def anatomy(g):
    # Curved sulci, drawn from the longitudinal fissure to the temporal poles.
    rim=[(.012,.481),(.066,.595),(.197,.638),(.286,.589),(.398,.578),
         (.462,.507),(.539,.476),(.581,.385),(.657,.3),(.666,.182),
         (.719,.083),(.687,-.012),(.699,-.121),(.618,-.206),(.596,-.316),
         (.524,-.356),(.47,-.474),(.385,-.506),(.308,-.579),(.19,-.581),
         (.078,-.54),(.019,-.437),(.025,-.274),(.012,-.123),(.023,.036),
         (.009,.169),(.023,.301),(.012,.481)]
    sulci=[
        [(.281,.589),(.319,.501),(.273,.421),(.193,.433),(.157,.399),(.187,.334)],
        [(.015,.424),(.102,.466),(.154,.538),(.216,.538)],
        [(.459,.503),(.41,.429),(.431,.32),(.366,.281),(.273,.319)],
        [(.023,.291),(.1,.293),(.151,.236),(.264,.21),(.31,.142)],
        [(.578,.376),(.489,.303),(.486,.213),(.414,.139),(.403,.068)],
        [(.649,.191),(.574,.188),(.529,.103),(.488,.072)],
        [(.019,.151),(.104,.158),(.154,.091),(.129,.037),(.18,-.034),(.286,-.029)],
        [(.018,-.081),(.106,-.151),(.246,-.136),(.331,-.058),(.333,.027),(.242,.082)],
        [(.683,-.027),(.569,.018),(.45,-.034),(.42,-.128),(.341,-.186),(.224,-.211)],
        [(.612,-.193),(.544,-.148),(.568,-.087)],
        [(.518,-.352),(.434,-.303),(.467,-.22),(.538,-.212)],
        [(.022,-.239),(.111,-.232),(.207,-.312),(.319,-.294),(.356,-.347)],
        [(.383,-.504),(.35,-.443),(.238,-.43),(.159,-.359),(.091,-.394)],
        [(.302,-.576),(.229,-.52),(.173,-.497)]]
    for side in (-1,1):
        for i,path in enumerate([rim]+sulci):
            x,y=curve(path,1720 if i==0 else 242).T
            D=np.hypot((x-.303)/.422,y/.675)
            z=.252*np.sqrt(np.maximum(0.,1.-D**2))
            dx,dy=np.gradient(x),np.gradient(y)
            b=seq(6)[:,None]
            shift=.023*b/np.hypot(dx,dy).clip(1.e-6)
            shade=(.104+.61*(b==0))*(1.16 if i==0 else .87)
            for direction in (-1,1):
                X=x+direction*shift*dy
                Y=y-direction*shift*dx
                Y+=side*.014*sin(13*x+7*y)
                g.add(side*X,Y,z+.037*b,shade)

def cortex(g,t,side_view):
    for side in (-1,1):
        for j in range(7):
            u=seq(358)
            xx=.052+.371*u-.229*u*cos(j*.89)+.03*u*sin(j+14*u)
            yy=-.477+.502*u+.503*u*cos(j*.74)+.031*sin(9*u+j)*u
            xx*=1.-.41*(yy/.67)**2
            zz=.294*np.sqrt(np.maximum(.023,1-((xx-.277)/.425)**2-(yy/.73)**2))
            pulse=np.exp(-((u-(t*.55)%1.)/.114)**2)
            g.add(side*xx,yy,zz,(.116+1.23*pulse)*(.81-.29*side_view))

def face(g,t,amount,talk=False):
    # The same face is used for an asymmetric smile and speech.
    sag=ramp(amount,.18,.61)
    u=seq(460)
    for side in (-1,1):
        jaw=[(0,.676),(.18,.65),(.304,.563),(.39,.412),(.39,.235),
             (.362,.06),(.343,-.071),(.269,-.265),(.098,-.421),(0,-.441)]
        x,y=curve(jaw,695).T
        g.add(side*x,y,.07+.139*(1.-x/.4),.84)
        # Fine engraved hatching at the temples and cheek bones.
        k=seq(13)[1:,None]
        g.add(side*x*(1.-.117*k),y-.021*k,.084+.118*k,.082)
        g.stroke([(side*.363,.098),(side*.429,.132),(side*.446,.065),
                  (side*.392,-.088),(side*.345,-.11)],.73,-.03,231)
        g.stroke([(side*.181,-.382),(side*.2,-.55),(side*.44,-.632),
                  (side*.599,-.706)],.66,0,391)
        g.stroke([(side*.34,-.6),(side*.23,-.683),(0,-.728)],.48,.06,278)
        g.stroke([(side*.061,.204),(side*.146,.247),(side*.248,.24),
                  (side*.315,.196)],.94,.18,254)
        g.stroke([(side*.058,.187),(side*.144,.22),(side*.226,.219),
                  (side*.315,.196)],.41,.18,247)
        blink=1.-.933*np.cos(1.22*t+.94)**116
        cx=side*.178
        for sign in (-1,1):
            lid=(.051 if sign>0 else -.031)*blink
            g.add(side*(.072+.209*u),.112+lid*sin(pi*u)+.007*u,.214,.68)
        opening=min(1.,.8+blink)
        g.oval(cx,.126,.041*opening,.039*blink,.73,.218,203)
        for radius in np.linspace(.002,.021,7):
            g.oval(cx+.008*sin(1.2*t),.124,radius,radius*blink,.58,.22,67)
        g.stroke([(side*.025,.083),(side*.039,.011),(side*.078,-.051),
                  (side*.054,-.082),(side*.024,-.081)],.43,.272,212)
        g.stroke([(side*.062,-.079),(side*.135,-.114),
                  (side*.179,-.193-.075*sag*(side==1))],.176,.199,199)
    a=seq(407)*2.-1.
    smile=.088*a*a
    if talk:
        smile=.012*a*a
    else:
        smile-=.182*sag*np.maximum(a,0.)**1.49
    opening=.021+.064*(.5+.5*sin(t*9.6)*sin(t*3.1)) if talk else .016
    lip=-.212+smile+.007*sin(6.7*a)
    for k in seq(11):
        y=lip+(.5-k)*(1-a*a)**.65*opening
        g.add(.164*a,y,.231+.021*(1-a*a),.16 if 0<k<1 else .84)
    g.add(.164*a,lip-(.035+.51*opening)*(1.-a*a),.232,.52)
    g.add(.164*a,lip+(.025+.5*opening)*(1-a*a)-.01*np.exp(-a*a*46),.226,.46)
    # A swept hair contour follows the skull.
    p=seq(18)[:,None]
    x=-.373+.736*u
    y=.357+.188*sin(pi*u)+.036*sin(2*pi*u)
    g.add(x,y+p*(.104+.082*sin(pi*u)),.053+p*.041,.12+.17*(p==0))

def arms(g,t,u):
    # A frontal figure holding both arms out. One forearm drifts down.
    face(g,t,0.)
    for v in g.items:
        v[:,:3]*=.365
        v[:,1]+=.303
    g.stroke([(-.208,.058),(-.193,-.127),(-.154,-.378),(-.169,-.532),
              (.169,-.532),(.154,-.378),(.193,-.127),(.208,.058)],.76,.04,963)
    for side in (-1,1):
        angle=.27+.026*sin(2.5*t)
        if side>0:angle-=1.17*ramp(u,.14,.79)
        a,b=cos(angle),sin(angle)
        def local(dx,dy):
            return side*(.182+a*dx-b*dy),.012+b*dx+a*dy
        r=seq(573)
        width=.044+.032*(1-r)+.009*sin(3*pi*r)
        for v in seq(20)[:,None]*2*pi:
            x,y=local(r*.51,width*sin(v))
            g.add(x,y,.069+width*cos(v),.107+.35*sin(v)**8)
        x,y=local(.26,.0)
        g.oval(x,y,.029,.03,.17,.08,132)
        x,y=curve([(.5,.041),(.569,.062),(.618,.054),(.63,.021),
                   (.623,-.041),(.571,-.057),(.5,-.043)],351).T
        g.add(*local(x,y),.082,.77)
        for finger in range(4):
            h=.042-.026*finger
            length=[.081,.094,.084,.063][finger]
            x,y=curve([(.614,h+.012),(.616+length,h+.011),
                       (.62+length,h-.009),(.614,h-.012)],151).T
            g.add(*local(x,y),.088,.78)
        x,y=curve([(.54,.054),(.573,.1),(.61,.118),(.6,.094),(.585,.06)],150).T
        g.add(*local(x,y),.063,.78)

def speech(g,t,u):
    face(g,t,0.,True)
    for v in g.items:
        v[:,:3]*=.618
        v[:,0]-=.488
    a=seq(515)
    k=seq(23)[:,None]
    width=.084+.133*np.exp(-((a-.513)/.212)**2)
    breakage=ramp(u,.17,.73)
    carrier=sin(35*a-6*t+1.88*k)
    phase=8*a+sin(11*a-3*t)+3*k
    power=1.-breakage*np.exp(-((a-.64)/.158)**2)
    ripples=carrier*sin(phase)*sin(pi*a)*width*power
    g.add(-.244+1.12*a,-.126+ripples,.031*cos(phase),.246*power)
    for k in range(9):
        x=.026+.082*k
        g.stroke([(x,.21),(x,.21+.092*abs(sin(t*4.+k*1.1))*power[40*k])],.39,.02,65)

def eye(g,t,u):
    # An iris made of short radial fibres, with an interrupted field.
    a=2*pi*seq(1780)
    x=.811*cos(a)
    for k in seq(8):
        scale=1.+k*.156
        y=sin(a)*(.34+.054*sin(a))*scale
        g.add(x*(1.+.03*k),y,-.019*k,.85 if k==0 else .13)
    for r in (.105,.117,.287,.303):
        g.oval(0,.043,r,r,.73,.114,1154)
    phi=seq(416)[:,None]*2*pi
    radius=.108+seq(85)*.181
    alpha=phi+.018*sin(phi*81+radius*36+t)
    g.add(radius*cos(alpha),.043+radius*sin(alpha),.134-radius*.052,
          .16+.22*sin(phi*127)**6)
    r=seq(21)[:,None]*.104
    g.add(r*cos(a[::6]),.043+r*sin(a[::6]),.15,.42)
    for item in g.items:
        x=item[:,0]
        loss=ramp(u,.19,.714)
        item[:,3]*=1.-.952*loss*ramp(x,-.073,.161)

def watch(g,t,u):
    # A running second hand and hairspring on the same axis.
    for i in seq(17):
        g.oval(0,0,.62+.054*i,.62+.054*i,.14+.32*(i==0),.09*i,1272)
    a=np.arange(60)[:,None]*pi/30
    major=np.arange(60)[:,None]%5==0
    d=.583-seq(87)*np.where(major,.089,.036)
    g.add(d*sin(a),d*cos(a),.067,np.where(major,.911,.389))
    g.ring(0,0,.472,.19,1371)
    g.ring(0,0,.066,.74,291)
    spring=seq(1833)*22*pi
    r=.16*spring/(22*pi)
    phase=spring+.195*sin(t*4.8)
    g.add(r*cos(phase),-.235+r*sin(phase),.049,.28)
    for k in seq(9):
        g.ring(0,-.235,.163+k*.025,.231,398)
    sec=28.+6.*u
    for i,(angle,length,width) in enumerate((
            ((10+8/60+sec/3600)*pi/6,.311,.033),
            ((8+sec/60)*pi/30,.421,.024),(sec*pi/30,.567,.005))):
        x=seq(471)*length*1.25-length*.25
        y=(seq(13)[:,None]-.5)*width*(1-x/length)**.51
        g.add(x*sin(angle)+y*cos(angle),x*cos(angle)-y*sin(angle),.108,.344)

def artery(g,t,u,bleed):
    # A cross-section of a pulsatile blood vessel.
    x=seq(606)*1.71-.855
    a=seq(42)[:,None]*2*pi
    def axis(x):
        return .132*sin(3.42*x-.49)-(.128 if bleed else 0.)
    def radius(x):
        return .202+.009*sin(2*pi*t-3*x)+.013*sin(9*x)
    opened=ramp(u,.09,.63)
    r=radius(x)
    fracture=(np.exp(-((x-.04)/.097)**6)*opened if bleed else 0.)
    y=axis(x)+r*cos(a)
    shade=.087+.57*cos(a)**12
    g.add(x,y,r*sin(a),shade*(1.-fracture*(cos(a)>.28)))
    k=seq(74)[:,None]
    bar=seq(144)*2*pi
    x=.825*(2*k-1)
    g.add(x,axis(x)+radius(x)*cos(bar),radius(x)*sin(bar),
          .079*(1.-(np.exp(-((x-.04)/.112)**6)*opened*(cos(bar)>.28) if bleed else 0.)))
    rng=np.random.default_rng(59)
    if bleed:
        # A growing collection around a ruptured vessel.
        a=rng.uniform(-pi,pi,13000)
        q=np.sqrt(rng.random(13000))
        x=.043+q*cos(a)*opened*.334
        y=.024+opened*(.334+q*sin(a)*.273)
        w=opened*(.32+.17*cos(32*q))
        g.add(x,y,q*.127*sin(8*a),w)
        p=seq(306)[:,None]
        side=np.sin(141*p)
        v=(rng.random((306,1))+t*.78)%1.
        z=seq(19)*.011
        d=(v+.019-z).clip(0,1)
        g.add(.035+side*(.028+d**2*.32),.004+.552*d*opened,
              .089*sin(20*p),opened*.683*(1-d))
    else:
        # Red cells accumulate near the narrowing in the lumen.
        a=rng.uniform(0,2*pi,18023)
        b=rng.random(18023)**.48
        width=.15+.85*opened
        x=-.012+.191*b*cos(a)*opened
        y=axis(x)+radius(x)*(1.-width*(1.+b*sin(a)))
        g.add(x,y,.067*sin(39*b+a),(.19+.59*b**4)*opened)
    # Streamlines carry flattened, rotating erythrocytes.
    s=rng.random((159,1))
    lane=rng.uniform(-.704,.704,s.shape)
    travel=t
    if not bleed:
        h=np.clip((u-.09)/.54,0,1)
        travel-=3.24*(h**3-.5*h**4)+6*max(0.,u-.63)
    distance=(s+(.42-.08*lane**2)*travel-.018*cos(travel*2*pi))%1.
    x=distance*1.692-.846
    visible=1. if bleed else 1.-opened*ramp(x,-.25,-.17)
    z=rng.uniform(-.121,.121,s.shape)
    spin=2*pi*s+travel*(.42-.08*lane**2)*5
    a=2*pi*seq(89)
    dx=.043*cos(a)
    dy=.015*sin(a)*(1.-.52*cos(2*a))
    g.add(x+dx*cos(spin)-dy*sin(spin),
          axis(x)+lane*radius(x)+dy*cos(spin)+dx*sin(spin),
          z,visible*.65*sin(pi*distance)**.59)
    for i in (-1,1):
        a=seq(843)
        g.add(-.855+1.71*a,axis(-.855+1.71*a)+i*.301,
              -.035,.093+.61*np.exp(-((a-(t*.39)%1.)/.17)**2))

def telephone(g,t,u):
    # An emergency dialler. The receiver sits inside a pulsing ring.
    for s in (-1,1):
        x,y=curve([(0,.661),(.261,.661),(.34,.634),(.357,.548),
                   (.357,-.563),(.332,-.636),(.281,-.66),(0,-.66)],1233).T
        a=seq(17)[:,None]
        g.add(s*x*(1.+.069*a),y*(1.+.041*a),.048-.067*a,.14+.46*(a==0))
    g.oval(0,.582,.068,.008,.71,.043,197)
    g.ring(-.104,.581,.013,.72,99)
    g.stroke([(-.086,-.596),(.086,-.596)],.84,.041,223)
    for i in range(4):
        phase=(t*.442+.25*i)%1.
        r=.138+.193*phase
        g.ring(0,-.238,r,.71*(1.-phase)**1.5,917)
    x,y=curve([(-.101,.086),(-.079,.104),(-.042,.059),(-.065,.024),
               (-.011,-.042),(.038,-.062),(.064,-.037),(.106,-.076),
               (.088,-.099),(.055,-.105),(-.043,-.055),(-.101,.034),
               (-.101,.086)],695).T
    g.add(x,y-.238,.048,.848)
    for k in seq(9):
        h=.009*(k-.5)
        g.stroke([(-.248,.307+h),(-.194+h,.355+h),(-.194+h,.114)],.52,.052,191)
        g.oval(-.008,.235,.062+h,.119+h,.52,.052,447)
        g.stroke([(.136,.323+h),(.179,.355+h),(.251+h,.32),
                  (.247+h,.269),(.192,.236+h),(.249+h,.214),(.257+h,.151),
                  (.199,.11+h),(.131,.139+h)],.52,.052,363)

def make():
    brain=Pen()
    anatomy(brain)
    def shot(j,t):
        u=(t-6*j)/6.
        g=Pen()
        azimuth=.169*sin(.62*t)
        elevation=.083*cos(.91*t)
        if j in (0,8):
            g.items.extend(brain.items)
            cortex(g,t,j==8)
            azimuth=(.396 if j==0 else .579)*sin(.719*t)
            elevation=.284*cos(t*.728)
        elif j==1:
            face(g,t,u)
        elif j==2:
            arms(g,t,u)
        elif j==3:
            speech(g,t,u)
        elif j==4:
            eye(g,t,u)
        elif j==5:
            watch(g,t,u)
        elif j in (6,7):
            artery(g,t,u,j==7)
        else:
            telephone(g,t,u)
        return g.camera(azimuth,elevation)
    def frame(t):
        j=min(9,int((t+.442)//6))
        nxt=shot(j,t)
        if j==0 or t-j*6>=.442:
            return nxt
        mix=ramp(t-j*6,-.442,.442)
        prev=shot(j-1,t)
        prev[:,2]*=1.-mix
        nxt[:,2]*=mix
        p=np.vstack([prev,nxt])
        p=p[np.linspace(0,len(p)-1,78000).astype(int)]
        p[:,2]*=22800./p[:,2].sum()
        return p
    return frame

META=('Brain-Stroke','Как распознать инсульт',[
 ('Счёт идёт на минуты','Россия · 103 или 112','Как распознать инсульт?','При любом из признаков вызовите скорую.'),
 ('Лицо','Улыбка','Попросите человека улыбнуться.','Один уголок рта внезапно опустился?'),
 ('Руки','Слабость','Попросите поднять обе руки.','Одна рука слабеет и опускается?'),
 ('Речь','Простая фраза','Вдруг стало трудно выговорить слова','или понять, что говорит собеседник?'),
 ('Другие признаки','Внезапные симптомы','Внезапно ухудшилось зрение','или стало трудно держать равновесие?'),
 ('Запомните время','Для бригады скорой','Отметьте время появления симптомов.','Вызовите скорую. Не садитесь за руль.'),
 ('Ишемический инсульт','Закупорка сосуда','Сгусток крови перекрывает артерию.','Участок мозга теряет доступ к кислороду.'),
 ('Геморрагический инсульт','Кровоизлияние','Сосуд разрывается. Кровь из него','может сдавливать ткани мозга.'),
 ('Мировая статистика','Оценка WSO · 2021','В 2021 году от инсульта умерли','около 7,25 млн человек во всём мире.'),
 ('Звоните сразу','Россия · 103 или 112','Вызывайте скорую немедленно,','даже если симптомы уже прошли.')])
LINKS=['https://www.who.int/news-room/fact-sheets/detail/stroke',
       'https://www.cdc.gov/stroke/signs-symptoms/index.html',
       'https://pubmed.ncbi.nlm.nih.gov/39629687/',
       'https://mchs.gov.ru/deyatelnost/bezopasnost-grazhdan/kak-pravilno-vyzvat-skoruyu_5']
STARTS=[79,138,165,192,215,236,291,276,95,330]

