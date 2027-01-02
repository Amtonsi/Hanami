"""An animated cutaway, inspired by ITER. All lengths and timings are illustrative.
The highlighted trajectories represent populations, not simulated particle tracks.
https://www.iter.org/machine | https://www.iter.org/science
"""
import numpy as np
from numpy import pi, sin, cos

TAU = 2*pi


def ramp(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def seq(n):
    return np.arange(n, dtype='f')/n


def loop(a, v, k=1):
    # A D cross-section with the nearly straight leg facing the solenoid.
    r = .432 + .189*k*cos(v+.37*sin(v))
    y = .284*k*sin(v)
    return r, y, a


def xyz(r,y,a):
    return np.array(np.broadcast_arrays(r*sin(a),y,r*cos(a)), 'f').reshape(3,-1)


def make():
    rng = np.random.default_rng(1704)
    groups, pieces = [], []

    def stroke(r,y,a,p):
        cloud = xyz(r,y,a)
        power = np.broadcast_to(p, cloud[0].shape)
        pieces.append(np.vstack((cloud,power)).astype('f'))

    def pack(stage,start,span,lift,slide=0.,turn=0.,angle=0.):
        points = np.concatenate(pieces,axis=1)
        pieces.clear()
        x,y,z,w = points
        az = np.arctan2(x,z)
        if stage in (2,3,4,5,6):
            # A ninety-degree inspection opening on the observer's side.
            opening = ramp((.812-np.abs(az))/.054)
        else:
            opening = 0
        groups.append((stage,start,span,lift,slide,turn,angle,points,opening))

    ring = TAU*seq(1280)
    # Annular foundation, paired anchor flanges and individual hex heads.
    for y in (-.534,-.501,-.478):
        for r in (.15,.68,.745):
            stroke(r,y,ring,.45)
    for a in TAU*seq(90):
        stroke(.15+.59*seq(115),-.479,a,.15)
        stroke(.745,-.534+.056*seq(18),a,.38)
    pack(0,-.55,1.23,-.13,turn=.23)
    for j in range(3):
        for a in TAU*(seq(15)+j/45):
            for y in (-.473,-.455):
                t = TAU*seq(30)
                stroke(.703+.012*cos(t),y,a+.017*sin(t),.69)
            stroke(.703,-.475+.022*seq(10),a,.46)
            stroke(.61,-.48+.126*seq(34),a,.42)
        pack(0,.28+.13*j,.64,.094)
    for j in range(6):
        y = -.438+j*.148
        for r in (.071,.105):
            u = seq(2220)
            stroke(r,y+.138*u,TAU*12*u,.52 if r>.1 else .17)
        for dy in (0,.138):
            stroke(.108,y+dy,TAU*seq(224),1.1)
        for a in TAU*seq(14):
            stroke(.11,y+.14*seq(46),a,.46)
        pack(1,.67+.277*j,.87,.38,turn=.83)

    # Nine toroidal sectors, double shell and curved port collars.
    for j in range(9):
        a = (j+1)*TAU/9
        v = TAU*seq(466)
        for f in (-.494,.494):
            for k in (.94,1.01):
                stroke(*loop(a+f*TAU/9,v,k),.75)
        for f in seq(12):
            stroke(*loop(a+(f-.5)*TAU/9,v),.183)
        for v0 in TAU*seq(28):
            stroke(*loop(a+(seq(93)-.5)*.69,v0),.205)
        for r in (.617,.66,.673):
            stroke(r,.049*sin(v[::4]),a+.092*cos(v[::4]),.73)
        for u in TAU*seq(17):
            stroke(.617+.055*seq(19),.049*sin(u),a+.092*cos(u),.29)
        pack(2,3+.243*j,.97,.154,.20,.085,a)

    # Seams around curved blanket tiles and the lower divertor cassettes.
    for j in range(9):
        a = (j+1)*TAU/9
        for col in range(6):
            edge = a+(col-3)*TAU/54
            for row in range(13):
                v0 = -1.07+row*.405
                for dx in (.006,.107):
                    stroke(*loop(edge+dx,v0+.365*seq(29),.878),.41)
                for dv in (0,.365):
                    stroke(*loop(edge+.006+.101*seq(14),v0+dv,.878),.39)
                stroke(*loop(edge+.016+.079*seq(11),v0+.065,.872),.19)
        pack(3,6+j*.172,.83,.182,.088,.06,a)
        for u in seq(48):
            v = 4.22+seq(42)*.939
            stroke(*loop(a+(u-.5)*.691,v,.852+.063*cos(9*v)),.69)
        pack(3,7.58+j*.095,.62,.20,.04,0,a)

    # The inner legs are straightened by the nonlinear poloidal angle.
    for j in range(18):
        a = (j+1)*TAU/18
        v = TAU*seq(620)
        for k in (1.246,1.39):
            for b in (-.054,.054):
                stroke(*loop(a+b,v,k),.93)
            stroke(*loop(a,v,k),.265)
        for b in (-.052,.052):
            for k in (1.28,1.32,1.36):
                stroke(*loop(a+b,v,k),.26)
        for b in TAU*seq(72):
            stroke(*loop(a-.053+.106*seq(13),b,1.393),.43)
        pack(4,9+j*.122,.87,.149,.138,.10,a)

    # Six external poloidal field rings and a transparent cryostat cage.
    for i,(r,y) in enumerate(((.322,-.427),(.632,-.344),(.726,-.147),
                               (.732,.138),(.64,.345),(.345,.431))):
        for b in TAU*seq(6):
            stroke(r+.019*cos(b),y+.021*sin(b),ring,.47)
        for a in TAU*seq(56):
            b = TAU*seq(19)
            stroke(r+.021*cos(b),y+.023*sin(b),a,.45)
        pack(5,12+.178*i,.86,.139,turn=.25)
    for j in range(4):
        arcs = TAU*(j+seq(350))/4
        for y in np.linspace(-.46,.493,12):
            stroke(.794,y,arcs,.115 if abs(y)<.41 else .39)
        for a in arcs[::17]:
            stroke(.794,-.46+seq(214)*.953,a,.136)
            for y in (-.46,.493):
                stroke(.205+.59*seq(89),y,a,.117)
        pack(6,13.35+.224*j,.92,.076,.076,.04,(j+.5)*pi/2)

    # Small projected flow pulses follow bent pipe runs outside the blanket.
    heat = []
    for sign in (-1,1):
        a = sign*.91
        for bank in range(3):
            pts = np.array([[.594,.112,a],[.682,.133,a],[.705,.20,a],
                            [.742,.25,a],[.757,.382,a],[.777,.431,a],
                            [.779,.431,sign*1.79],[.794,.37,sign*1.83],
                            [.794,-.372,sign*1.83],[.741,-.413,sign*1.74],
                            [.693,-.413,a],[.654,-.22,a],[.562,-.167,a]],'f')
            t = seq(1740)
            r,y,b = [np.interp(t,np.linspace(0,1,len(pts)),p) for p in pts.T]
            heat.append(xyz(r+.009*bank,y-.011*bank,b+.016*bank))
    pipes = np.concatenate(heat,axis=1)
    tube = np.tile(seq(1740),6)

    # Helical traces wind on nested closed magnetic surfaces.
    theta = TAU*seq(2280)[None,:]
    phase = TAU*seq(25)[:,None]
    salt = rng.uniform(0,TAU,28060).astype('f')
    radial = rng.beta(2,2,len(salt)).astype('f')
    orbit = rng.uniform(0,TAU,len(salt)).astype('f')
    events = 675
    launch, lat, velocity = rng.random((3,events,1),dtype='f')
    age = seq(20)[None,:]
    labels = ('B = ∇ × A','∇ · B = 0','Q = mcΔT','F = q(v × B)',
              'Φ = ∫ B · dA','E = 3kT/2','r = mv⊥ / |qB|',
              'D + T → ⁴He + n','E = Δmc²','Q = mcΔT')

    def frame(t):
        yaw = .11*(t-22) + .073*sin(.67*t)
        pitch = .383 + .109*cos(.41*t) + .133*ramp((t-14)/3)
        cy,sy,cp,sp = cos(yaw),sin(yaw),cos(pitch),sin(pitch)
        cut = ramp((t-15)/1.58)
        burn = ramp((t-15.9)/2.06)
        field = ramp((t-18)/1.19)
        hot = ramp((t-27)/1.35)
        acc = []

        def project(x,y,z,w):
            # Rotate about the vertical axis. The far half recedes in light.
            horizontal = cy*x - sy*z
            d = sy*x + cy*z
            vertical = cp*y - sp*d
            depth = sp*y + cp*d
            size = .953/(1-.079*depth)
            a = np.empty((len(x),3),'f')
            a[:,0] = horizontal*size
            a[:,1] = vertical*size
            a[:,2] = w * (.704+.46*depth)
            acc.append(a)

        fades = [1,.97- .52*burn,1-.67*ramp((t-6)/2)-.21*burn,
                 1-.45*ramp((t-9)/2)-.31*burn,
                 1-.62*burn,1-.51*burn,1-.72*cut]
        for i,start,span,h,offset,rot,angle,pts,mask in groups:
            if t<=start:
                continue
            f = ramp((t-start)/span)
            x,y,z,w = pts
            if f<1:
                u = 1-f
                c,s = cos(u*rot),sin(u*rot)
                x,z = c*x+s*z+u*offset*sin(angle),c*z-s*x+u*offset*cos(angle)
                y = y+u*h
            w = w * (fades[i]*ramp(f*3))
            if cut and i>=2:
                w = w * (1-cut*mask)
            project(x,y,z,w)

        if burn:
            # An emissive core with a feathered, rotating plasma edge.
            tor = salt + t*.70
            pol = orbit + (1.38-.67*radial)*t
            k = (.13+.495*radial)*(.31+.69*burn)
            power = burn*(1.32-.91*radial)*(1+.42*sin(4*tor-3*t))
            project(*xyz(*loop(tor,pol,k)),power)
        if field:
            v = 3*theta+phase-1.72*t
            k = .649+.079*sin(phase*5)
            bright = (.5+.5*cos(6*theta+phase-4.68*t))**12
            w = field*(.65+2.14*bright)
            project(*xyz(*loop(theta,v,k)),w.ravel())

        if t>21:
            # Pairs approach one site, then a curved charged trace stays
            # inside. Straight neutral streaks carry energy to the blanket.
            fusion = ramp(t-21)
            escape = ramp(t-24)
            u = (launch+t*.69)%1
            a = (lat-.5)*TAU
            v = velocity*TAU
            start = xyz(*loop(a,v,.255))
            progress = np.clip((u-.37)*1.66,0,1)
            intensity = fusion*np.sin(pi*u)**2
            for s in (-1,1):
                d = np.maximum(.37-u,0)
                target = xyz(*loop(a+s*.25*d,v+s*1.8*d,.255))
                project(*target,(intensity*7).ravel())
            p = progress*(1-.26*age)
            alpha = xyz(*loop(a+p*.44,v+5*p,.255+.18*p))
            project(*alpha,(intensity*(1-age)*3.8).ravel())
            if escape:
                stop = xyz(*loop(a+.15*cos(v),v,.88))
                ray = (p*(1-.11*age)).reshape(1,events,-1)
                pos = start[:,:,None]+(stop-start)[:,:,None]*ray
                w = intensity*(1-age)*escape*progress*7
                project(*pos.reshape(3,-1),w.ravel())
        if hot:
            pulse = (.5+.5*cos(TAU*(4*tube-1.32*t)))**8
            project(*pipes,hot*(1.26+5.47*pulse))

        data = np.concatenate(acc)
        n = min(int(t//3),9)
        return data,labels[n],f"t = {t:05.2f} s",f"{n+1:02d} / 10"

    return frame

