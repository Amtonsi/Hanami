"""Polarization, Phi+. Animated geometric motifs and an illustrative series of paired trials."""
import numpy as np

TAU = np.pi * 2


def smooth(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def turn(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c*x-s*y, s*x+c*y


def records():
    # A conditional example, balanced to exhibit the ideal probabilities.
    # Every dot in a new column represents another pair of photons.
    rng = np.random.default_rng(108)
    groups = []
    for angle in [45, 0, 45, 90]:
        prob = np.cos(np.deg2rad(angle))**2
        n = round(8*prob)
        same = np.arange(8) < n
        a = np.repeat([False, True], 8)
        b = a ^ ~np.tile(same, 2)
        order = rng.permutation(16)
        groups.append((a[order], b[order]))
    return groups


def make():
    samples = records()
    thread = np.arange(43, dtype='f')[:, None]
    u = TAU*(np.arange(847, dtype='f')[None, :] + (thread*.618034)%1)/847.
    v = TAU*thread/43.
    circle = np.linspace(0, TAU, 961, dtype='f')
    c, s = np.cos(circle), np.sin(circle)
    dx = np.linspace(-.75, .75, 16, dtype='f')[:, None]
    time = np.linspace(0, 1, 799, dtype='f')
    polar = 2.399963*np.arange(371, dtype='f')
    norm = np.sqrt((np.arange(371, dtype='f')+.5)/371.)
    disk = norm*np.cos(polar), norm*np.sin(polar)

    def frame(t):
        parts = []
        def put(x, y, energy):
            x, y, w = np.broadcast_arrays(x, y, energy)
            parts.append(np.column_stack((x.ravel(), y.ravel(), w.ravel())).astype('f', copy=False))

        def phase(a, b):
            return float(smooth((t-a)/(b-a)))

        # The braids symbolize a joint state. They are not photon paths.
        def braid(side, split, finale, alpha):
            p = u + .33*t + side*.45
            twist = (3+int(finale))*p + v + .72*np.sin(t*.8)
            ring = .418 + .136*np.cos(3*p+side*.52+t*.37)
            r = ring + .087*np.cos(twist) + .043*np.cos(v)
            azimuth = 2*p + .12*np.sin(v+.4*t)
            x, y = r*np.cos(azimuth), r*np.sin(azimuth)
            z = .188*np.sin(3*p+side*.52+t*.37) + .104*np.sin(twist)
            y, z = turn(y, z, .62*np.sin(.66*t)+.18)
            x, z = turn(x, z, .36*np.cos(.91*t))
            x, y = turn(x, y, .49*t+side*.11)
            lens = (1.-.49*split)/(1.-.23*z)
            x = x*lens + side*.441*split
            y = y*lens + .124*split
            weight = .21+.109*np.sin(v-.83*t)
            high = np.cos(4*p-1.42*t+side*v)**12
            put(x, y, alpha*(weight+.28*high)*(1.+.62*z))

        split = phase(5.96, 11.84)
        if t < 14.1:
            for side in (-1, 1):
                braid(side, split, False, 1.-phase(11.9,14.1))
        if t > 53.42:
            for side in (-1, 1):
                braid(side, 1.-phase(53.42,56.5), True, phase(53.42,54.89))

        # A calibrated dial: the two opposite pointers belong to one axis.
        def analyzer(side, angle, alpha, raised):
            x, y = .442*side, .124+.105*raised
            r = .367-.041*raised
            scale = r*phase(11.83,13.43)
            for k, brightness in [(1.,.55),(.987,.21),(.904,.22),(.774,.42)]:
                put(x+scale*k*c, y+scale*k*s, alpha*brightness)
            j = np.arange(120)[:,None]
            a = j*(TAU/120.)
            length = np.where(j%10==0, .068, np.where(j%5==0,.052,.025))
            rho = scale*(.967-length*np.linspace(0.,1.,14))
            put(x+rho*np.cos(a), y+rho*np.sin(a), alpha*.42)
            # Fine elliptical strands, projected through the face of the dial.
            phi = TAU*thread[:30]/30.
            a = u[:30,:659]*(847/659.)
            q = a+side*.65*t
            xr = .707*np.cos(q)*(1.+.055*np.sin(2*phi+side*t))
            yr = (.43+.12*np.sin(2*q+side*t))*np.sin(q)*np.cos(phi+t*.71)
            zr = .47*np.sin(q)*np.sin(phi+t*.71)
            yr, zr = turn(yr, zr, .83*np.sin(2*q+side*t*.53))
            X, Y = turn(xr, yr, angle)
            put(x+scale*X, y+scale*Y, alpha*(.152+.095*zr))
            axis = np.linspace(-.90,.90,610)
            for d in (-.009,0.,.009):
                X,Y = turn(axis, d, angle)
                put(x+scale*X, y+scale*Y, alpha*.86)
            for end in (-1.,1.):
                X,Y = turn(.892*end+.045*disk[0],.045*disk[1], angle)
                put(x+scale*X, y+scale*Y, alpha*.62)

        # The right-hand analyzer turns through successive relative settings.
        if 11.83 < t < 42.54:
            alpha = phase(11.83,13.61)*(1.-phase(41.55,42.54))
            offset = phase(12.,17.59)
            left = (1.-offset)*(-1.32+.25*np.sin(t*1.1))
            right = np.pi/4*(1.-phase(23.97,24.89))
            right += np.pi/4*(phase(29.97,30.89)+phase(35.97,36.89))
            right += (1.-offset)*1.84
            analyzer(-1,left,alpha,phase(16.6,18.3))
            analyzer(1,right,alpha,phase(16.6,18.3))

        def tokens(bits, cx, cy, alpha, radius):
            # A closed circle and a hollow circle denote binary outcomes.
            x = cx + radius*c[::4]
            y = cy + radius*s[::4]
            put(x, y, .75*alpha)
            put(cx+radius*.80*disk[0], cy+radius*.80*disk[1],
                bits[:,None]*alpha*.95)

        def strip(a, b, delta, alpha, single):
            f = np.arange(16)[:,None]
            progress = smooth((delta-.91-.238*f)/.43)
            if single:
                x = .5*dx
                tokens(a,x-.436,-.278,alpha*progress,.019)
                tokens(b,x+.436,-.278,alpha*progress,.019)
            else:
                tokens(a,dx,-.276,alpha*progress,.03)
                tokens(b,dx,-.503,alpha*progress,.03)
                trail = np.linspace(.0,1.,79)
                match = (a==b)[:,None]
                line = -.323-.134*trail
                put(dx, line, alpha*match*progress*.71)
                put(dx, line[::7], alpha*(~match)*progress*.86)
            # Two independent traces behind the local records
            for side, bits in [(-1,a),(1,b)]:
                x = .75*(2.*time-1.)
                h = 2.*bits[np.minimum((time*16).astype(int),15)]-1.
                y = -.638+.029*h if side<0 else -.724+.029*h
                if single:
                    x = .5*x+side*.436
                    y = -.465+.073*h
                put(x, y, alpha*.79*smooth((delta-.91-3.808*time)/.28))
                boundaries = (np.flatnonzero(bits[1:] != bits[:-1])+1)[:,None]
                center = -.465 if single else (-.638 if side<0 else -.724)
                height = .073 if single else .029
                px = .75*(boundaries/8.-1.)
                if single:
                    px = .5*px+side*.436
                py = center+height*np.linspace(-1.,1.,72 if single else 30)
                put(px, py, alpha*.84*smooth((delta-.91-.238*boundaries)/.28))

        for k, (a,b) in enumerate(samples):
            start = 18.+6.*k
            if start <= t < start+6.:
                opacity = 1.-phase(start+5.51,start+6.)
                strip(a,b,t-start,opacity,k==0)

        # Relative analyzer angle along x, probability of equal results along y.
        if 41.55 < t < 48.56:
            alpha = phase(41.55,42.32)*(1.-phase(47.76,48.56))
            cursor = phase(42.2,47.4)
            x = 1.52*time-.76
            angle = np.pi*.5*time
            prob = np.cos(angle)**2
            y = .94*prob-.47
            seen = smooth((cursor-time+.016)/.017)
            put(x, -.47, alpha*.75)
            put(-.76, .94*time-.47, alpha*.74)
            for p in (0.,.5,1.):
                put(x[::7], .47-.94*p, alpha*.33)
                put(-.76+1.52*p, .94*time[::7]-.47, alpha*.33)
            # The dark centre line is exact. The surrounding ruled surface is ornament.
            v0 = TAU*thread/43.
            ripple = np.sin(np.pi*time)*np.sin(v0)*np.cos(time*8.-t*.85)
            put(x,y+.103*ripple,alpha*seen*.115)
            put(x,y,alpha*seen*2.7)
            put(x,y+.003,alpha*seen*.97)
            put(x,y-.003,alpha*seen*.97)
            head = .94*np.cos(np.pi*.5*cursor)**2-.47
            mark = -.76+1.52*cursor
            put(mark,-.47+(head+.47)*time,alpha*.29*(head+.47))
            put(mark+.021*disk[0],head+.021*disk[1],alpha*1.07)
            for p in (0.,.5,1.):
                put(-.76+1.52*p+.036*c,.47-.94*p+.036*s,alpha*.21)

        if 47.76 < t < 54.91:
            # Classical comparison: carry previously recorded values to a common ledger.
            alpha = phase(47.76,48.63)*(1.-phase(53.47,54.91))
            a,b = samples[2]
            k = np.arange(16)[:,None]
            travel = smooth((t-48.57-.14*k)/1.69)
            for side, bits in [(1,a),(-1,b)]:
                y = side*(.54-.438*travel)
                tokens(bits,dx,y,alpha,.032)
                u0=np.linspace(0.,1.,164)
                path=side*(.54-.438*u0)
                packet=np.exp(-56.*(travel-u0)**2)
                put(dx,path,alpha*(.23+.46*packet))
                phi=np.linspace(0, TAU, 9)[:,None,None]
                arcs=.017*np.cos(6.*u0+phi+t*2.3)*np.sin(np.pi*u0)
                put(dx+arcs, path, alpha*packet*.22)
            good = (a==b)[:,None]
            joined = smooth((travel-.91)/.09)
            put(dx,.063*np.linspace(-1.,1.,77),alpha*good*joined*.83)
            put(dx,.063*np.linspace(-1.,1.,11),alpha*(~good)*joined*.86)
        return np.vstack(parts)

    return frame


def annotate(scene,t):
    # Image coordinates use the same projection as sweep.vert.
    if not 42.12<t<47.89: return
    from PIL import ImageDraw
    from .display import font
    d=ImageDraw.Draw(scene)
    ink=int(255-222*min(1.,(t-42.12)*3.,(47.89-t)*3.))
    for v in (0.,.5,1.):
        x=1080+1045*(-.76+1.52*v)
        y=1354-1045*(.94*v-.47)
        d.text((x,1938),str(round(v*90))+'°',font=font(46),fill=ink,anchor='mm')
        d.text((216,y),str(round(v*100))+'%',font=font(43),fill=ink,anchor='rm')
    d.text((1080,2040),'Разность углов',font=font(42),fill=ink,anchor='mm')
