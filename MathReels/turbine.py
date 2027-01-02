"""Two-spool turbofan cutaway. Schematic geometry, time-dilated shaft motion."""
import numpy as np

TAU = 2*np.pi


def ease(x):
    u=np.clip(x,0.,1.)
    return u*u*(3.-2.*u)


def _engine():
    """Axial position, polar section, point energy and assembly cues."""
    parts=[]
    rng=np.random.default_rng(991)
    def put(x,r,a,w,time,shaft=0,dx=0.,dr=0.,duration=.52):
        x,r,a,w,time=np.broadcast_arrays(x,r,a,w,time)
        data=np.column_stack([v.ravel() for v in (x,r,a,w,time)]).astype('f')
        data[:,3]*=rng.uniform(.84,1.16,len(data))
        y=data[:,1]*np.cos(data[:,2])
        z=data[:,1]*np.sin(data[:,2])
        parts.append((data[:,0].copy(),y,z,data[:,3].copy(),data[:,4].copy(),
                      shaft,dx,dr,duration))

    def ring(x,r,t,shaft=0,w=.58,dx=.0,cut=False):
        a=np.linspace(2.66,6.76,int(200+468*r)) if cut else np.linspace(0,TAU,int(236+676*r))
        put(x,r,a,w,t,shaft,dx)

    def shell(profile,t,shaft=0,cut=False,w=.5,dx=.0,n=32):
        for x,r in profile:
            ring(x,r,t,shaft,w,dx,cut)
        edges=np.array(profile)
        for (x0,r0),(x1,r1) in zip(edges,edges[1:]):
            u=np.linspace(0,1,3+int(np.hypot(x1-x0,r1-r0)*106))[None,:]
            a=np.linspace(2.66,6.76,n) if cut else np.arange(n)*TAU/n
            g=a[:,None]
            level=w*(.24+.61*(np.arange(n)%7==0))[:,None]
            put(x0+u*(x1-x0),r0+u*(r1-r0),g,level,t,shaft,dx)

    def studs(x,r,t,shaft,count=22,size=.019):
        # Hexagonal heads on both ends of a short shank.
        a=np.arange(count)[:,None]*TAU/count
        p=np.arange(25)*TAU/24
        f=size*np.cos(np.pi/6)/np.cos((p% (np.pi/3))-np.pi/6)
        for dd in (0.,.021):
            put(x+dd,r+f*np.cos(p),a+f*np.sin(p)/r,1.13,t+.218*a/TAU,shaft,.32,0.,.23)
        put(x+np.linspace(-.04,.012,9),r,a,1.89,t+.218*a/TAU,shaft,.32,0.,.23)

    def vanes(x,hub,tip,chord,count,t,spread,shaft,guide=False,fan=False):
        # Threads run along the pressure and suction surfaces, with washout
        # from root to tip. Two edge curves pin the silhouette of each foil.
        sign=-1 if guide else 1
        m=82 if fan else 34
        s=np.linspace(0.,1.,m)
        u=np.linspace(0.,1.,30 if fan else 14)
        S,U=np.meshgrid(s,np.linspace(0,1,13 if fan else 5))
        E,V=np.meshgrid(np.linspace(0,1,12 if fan else 4),u)
        S=np.r_[S.ravel(),E.ravel()]
        U=np.r_[U.ravel(),V.ravel()]
        r=hub+(tip-hub)*S
        c=chord*(.86+.16*S+.12*np.sin(np.pi*S))
        twist=sign*(.91-.54*S)
        center=x+chord*(.28 if fan else .13)*S**2
        sweep=(.365 if fan else .119)*(S*S-.11*S)
        a=np.arange(count)[:,None]*TAU/count
        delay=t+spread*np.arange(count)[:,None]/count
        for face in (-1,1):
            thickness=face*.17*np.sqrt(U)*(1.-U)
            camber=sign*.112*np.sin(np.pi*U)+thickness
            ax=center+c*((U-.5)*np.cos(twist)-camber*np.sin(twist))
            arc=sweep+c*((U-.5)*np.sin(twist)+camber*np.cos(twist))
            lit=.134+.62*((S==1)|(U==0)|(U==1))+.108*(face==1)
            put(ax,r,a+arc/r,lit*(.81 if guide else 1.28),delay,shaft,
                .33 if guide else .0,.0 if guide else (.49 if fan else .69),
                .41 if fan else .55)
        if not guide:
            p=np.linspace(0,TAU,26)
            put(x+.29*chord*np.cos(p),hub-.018,a+.043*np.sin(p),.91,
                delay,shaft,0.,.49 if fan else .69,.41 if fan else .55)

    # A continuous LP shaft inside the shorter hollow HP shaft.
    shell([(-2.54,.077),(1.99,.077),(2.03,.053)],-.65,1,w=1.68,n=38)
    shell([(-1.54,.131),(-1.49,.154),(.69,.154),(.74,.131)],-.14,2,w=1.18,dx=.95,n=14)
    for i,x in enumerate((-2.22,1.96,-1.51,.71)):
        t=.08+.531*i
        b=.108 if i<2 else .18
        for q in (-1,1):
            shell([(x-.047,b+.04*q),(x+.047,b+.04*q)],t+.135*q,1+i//2,w=.72,dx=.49*q,n=9)
        a=np.arange(17)[:,None]*TAU/17
        p=np.linspace(0,TAU,27)
        for theta in (0.,1.57):
            put(x+.028*np.cos(p),b+.028*np.sin(p)*np.cos(theta),
                a+.026*np.sin(p)*np.sin(theta)/b,.88,t+.061*a,1+i//2,0.,1.8,.39)

    # HP and LP turbine wheels, bolted webs, individual blades and nozzle rows.
    for i in range(7):
        x=.425+.236*i
        r=.326-.012*i
        tip=.586+.048*i
        shaft=2 if i<2 else 1
        t=3.+i*.345
        shell([(x-.081,.17),(x-.052,r-.049),(x-.051,r),(x+.054,r),
               (x+.058,r-.039),(x+.074,.167)],t,shaft,w=.55,dx=1.47,n=18)
        studs(x+.061,r-.057,t+.19,shaft,16,.011)
        vanes(x,r,tip,.119,29-i,6.+.365*i,.354,shaft)
        vanes(x-.119,r-.019,tip,.102,24-i,9.+.35*i,.26,0,True)
        shell([(x-.12,tip+.024),(x+.095,tip+.044)],9.15+.36*i,cut=True,n=12,dx=.61)
    shell([(1.98,.287),(2.17,.29),(2.51,.18),(2.76,.016)],11.14,w=.59,dx=.53,n=25)

    # Three booster stages on the LP shaft, followed by seven HP stages.
    for i in range(10):
        x=-2.061+.158*i
        r=.228+i*.009
        tip=.889-i*.038
        shaft=1 if i<3 else 2
        t=12.+.233*i
        shell([(x-.063,.157),(x-.043,r),(x+.046,r),(x+.061,.157)],t,shaft,w=.45,dx=-.73,n=13)
        vanes(x,r,tip,.086,19+i,t+.084,.192,shaft)
        vanes(x+.078,r,tip-.017,.071,17+i,t+.199,.14,0,True)
        ring(x,tip+.028,t+.24,w=.39,dx=-.71,cut=True)
    shell([(-2.18,.962),(-1.46,.798),(-.501,.548)],14.27,cut=True,w=.49,dx=-.44,n=23)

    # Annular combustor, fuel rails and nozzle ends.
    for i in range(6):
        x=-.46+.126*i
        shell([(x,.56),(x+.056,.63),(x+.117,.614)],15+i*.21,cut=True,w=.67,n=24,dx=.48)
        ring(x,.34,15.2+i*.21,w=.51,dx=.59)
        a=np.arange(32)[:,None]*TAU/32
        p=np.linspace(0,TAU,19)
        put(x+.048+.021*np.cos(p),.521,a+.033*np.sin(p),.54,15.21+i*.21)
    a=np.arange(20)[:,None]*TAU/20
    for i in range(5):
        p=np.linspace(0,TAU,43)
        put(-.452+.023*i,.431+.057*np.cos(p),a+.127*np.sin(p),.91,16.36+a*.105,0,-.41)
    put(-.42,np.linspace(.435,.782,46),a,.66,16.54+a*.104,0,0.,.44)
    ring(-.42,.79,17.22,w=.7,cut=True)
    # Wide-chord fan, spinner, cowl lip and open-sided nacelle.
    shell([(-3.02,.009),(-2.94,.119),(-2.69,.248),(-2.39,.338),
           (-2.19,.331)],17.91,1,w=.88,dx=-.61,n=41)
    studs(-2.414,.286,18.06,1,26)
    vanes(-2.357,.327,1.64,.384,20,18.24,1.23,1,fan=True)
    shell([(-2.81,1.682),(-2.948,1.709),(-2.98,1.788),(-2.86,1.86),
           (-2.36,1.889),(-1.16,1.813),(-.43,1.585)],19.93,cut=True,w=.67,dx=-.72,n=53)
    for i in range(4):
        ring(-2.966+i*.009,1.73+i*.025,20.11,w=.7,dx=-.48)
    shell([(1.95,.967),(2.26,.881),(2.544,.739)],20.27,cut=True,w=.67,dx=.54,n=32)
    return parts


def _stream(t):
    # Trace particles in the annulus, split at the core inlet.
    u=np.linspace(0.,1.,624,dtype='f')[None,:]
    i=np.arange(164,dtype='f')[:,None]
    a=i*2.4
    core=(i%3)==0
    f=.5+.445*np.sin(i*17.437)
    end=2.45+1.82*ease((t-27)/2.)
    x=-3.65+(end+3.65)*u
    r=np.where(core,
        np.interp(x,[-3.6,-2.37,-.5,.32,1.93,2.52,4.27],[.42,.37,.34,.33,.31,.19,.02])
        +f*np.interp(x,[-3.6,-2.37,-.5,.32,1.93,2.52,4.27],[.543,.556,.17,.211,.546,.50,.61]),
        np.interp(x,[-3.6,-2.37,-.5,2.52,4.27],[1.13,1.02,.86,1.02,.76])+.58*f)
    fire=ease((t-24)/.72)*np.exp(-((x+.03)/.43)**2)*core
    r+=.028*np.sin(x*9.-t*7.+a)+fire*.066*np.sin(a*11.+x*23.-t*18.)
    theta=a+.139*np.sin(4*x-t*3.)+.31*x
    front=-3.73+2.52*(t-21.)
    streak=(1.-np.mod(4*u+i*.618-t*(.79+.15*f),1.))**5
    w=(.104+1.97*streak+fire*(2.1+4.*streak))*ease((front-x)/.78)*np.maximum(0.,np.sin(np.pi*u))**.43
    w*=np.where(core,1.-ease((x+.1)/.87)*(1.-ease((t-24)/.72)),1.)
    return np.broadcast_to(x,w.shape),r*np.cos(theta),r*np.sin(theta),w


def make():
    parts=_engine()
    titles=("ω = 2π f","I = ∫ r² dm","u = ωr","ṁ = ρ A v","πc = p₂ / p₁",
            "Δh = cp ΔT","P = τ ω","B = ṁb / ṁc","P = ṁ Δh","F ≈ ṁ Δv")
    def camera(t):
        t=float(t)
        # Side cutaway, oblique turbine view, front fan and return to the jet.
        cues=[0,2.8,5.3,7.75,10.1,12.4,15.6,18.,20.73,23.,26.,28.1,30.]
        k=np.searchsorted(cues,t,side='right')-1
        k=min(k,len(cues)-2)
        u=ease((t-cues[k])/(cues[k+1]-cues[k]))
        def track(keys):return keys[k]+u*(keys[k+1]-keys[k])
        yaw=np.deg2rad(track([72,38,21,59,36,14,27,39,86,19,33,15,43]))
        C,S=np.cos(yaw),np.sin(yaw)
        roll=.17*np.sin(t*.771)-.07
        pitch=.21*np.cos(.687*t)
        cr,sr=np.cos(roll),np.sin(roll)
        cp,sp=np.cos(pitch),np.sin(pitch)
        return C,S,cr,sr,cp,sp
    # Anticipate entering parts, so that a new bolt never changes the scale
    # of the whole engine on the exact frame when its opacity leaves zero.
    limits=[]
    for x,y,z,w,start,shaft,dx,dr,duration in parts:
        limits.append((abs(x).max(),np.hypot(y,z).max(),start[0],start[-1]+duration,abs(dx),dr))
    limits.extend([(3.65,1.79,21.,21.,0.,0.),(4.27,1.67,27.,29.,0.,0.)])
    times=np.arange(901)/30
    X,R,start,stop,dx,dr=np.asarray(limits).T
    bounds=[]
    for t in times:
        C,S,cr,sr,cp,sp=camera(t)
        a=max(abs(cr*C+sr*sp*S),abs(sr*C-cr*sp*S))
        b=min(abs(cr*C+sr*sp*S),abs(sr*C-cr*sp*S))
        k=1.-ease((t-stop+.24)/.24)
        x,r=X+dx*k,R*(1.+dr*k)
        cover=np.maximum(a*x+np.sqrt(1-a*a)*r,b*x+np.sqrt(1-b*b)*r)
        bounds.append(np.max(cover[start<=t]))
    padded=np.pad(bounds,19,mode='edge')
    peaks=np.maximum.reduce([padded[i:i+901] for i in range(39)])
    window=np.hanning(33)
    smooth=np.convolve(np.pad(peaks,16,mode='edge'),window/window.sum(),'valid')
    def frame(t):
        t=float(t)
        C,S,cr,sr,cp,sp=camera(t)
        depth_fade=ease((t-17.85)/2.6)*S**4
        phi=.31*t+1.13*max(0,t-21)**2/(1.+.24*max(0,t-21))
        turns=(0.,phi,1.726*phi)
        points=[]
        def project(x,y,z,w):
            depth=C*z-S*x
            X=C*x+S*z
            Y=cp*y-sp*depth
            r=cr*X-sr*Y
            s=sr*X+cr*Y
            g=w*np.clip(.78+.239*depth,.23,1.55)
            g*=1.-.951*depth_fade*ease((x+2.26)/.34)
            points.append(np.stack((r,s,g),axis=-1).reshape(-1,3).astype('f',copy=False))
        for x,y,z,w,start,shaft,dx,dr,duration in parts:
            if t<start[0]:continue
            fade=1. if t>=start[-1]+duration else ease((t-start)/duration)
            turn=turns[shaft]+.34*(1.-fade)
            length=1.+dr*(1.-fade)
            a,b=np.cos(turn)*length,np.sin(turn)*length
            density=1.-ease((t-6.)/5.)*.65*ease((x+2.32)/.25)
            surface=.54+.46*ease((b*y+a*z+.1)/.58)
            project(x+dx*(1.-fade),a*y-b*z,b*y+a*z,w*fade*(density*surface+1.54*np.sin(np.pi*fade)))
        if t>21:project(*_stream(t))
        data=np.concatenate(points)
        xy=data[:,:2]
        xy*=.911/np.interp(t,times,smooth)
        data[:,2] *= 1.43+.93*depth_fade
        stage=min(9,int(t//3))
        return data,titles[stage],f"t = {t:.2f} s",f"{stage+1:02d} / 10"
    return frame


