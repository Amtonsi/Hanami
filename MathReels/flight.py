"""Flight, a pen-and-ink study of a fictional vintage aircraft."""
import numpy as np

TAU = np.pi * 2


def ease(t, start, end):
    u = min(1., max(0., (t-start)/(end-start)))
    return u*u*(3.-2.*u)


def make():
    rng = np.random.default_rng(4118)
    pieces = []
    rotors = []

    def dots(x, y, z, ink=.18):
        matrix = np.broadcast_arrays(x, y, z, ink)
        cloud = np.column_stack([v.ravel() for v in matrix]).astype('f')
        cloud[:, 3] *= rng.uniform(.86, 1.14, len(cloud))
        pieces.append(cloud)

    def wire(a, b, ink=.36, spacing=.00215):
        vec = np.subtract(b, a)
        u = np.linspace(0, 1, max(2, int(np.linalg.norm(vec)/spacing)))
        dots(*(np.array(a)[:, None]+vec[:, None]*u), ink)

    def circle(x, y, z, r, ink=.32, samples=163):
        angle = TAU*np.arange(samples)/samples
        dots(x+r*np.cos(angle), y+r*np.sin(angle), z, ink)

    # Aluminium skin, long stringers and seams on the tapering rear fuselage
    zs = [-.78, -.74, -.63, -.41, -.18, .16, .37, .44, .49, .54, .57, .58]
    rs = [0., .023, .033, .059, .084, .093, .088, .078, .066, .053, .03, 0.]
    def fuselage(z, a, ink):
        r = np.interp(z, zs, rs)
        x = r*np.sin(a)
        y = 1.11*r*np.cos(a) + .043*np.maximum(0., -z-.10)
        dots(x, y, z, ink)
    fuselage(np.linspace(-.78,.58,487)[:,None], TAU*np.arange(18)/18, .17)
    fuselage(np.linspace(-.736,.49,33)[:,None], TAU*np.arange(132)/132, .134)
    fuselage(rng.uniform(-.68,.56,4850), rng.uniform(0,TAU,4850), .086)
    for z in [.38,.435,.486,.534,.567]:
        fuselage(z, np.linspace(0, TAU, 170), .31)
    # Glazed cockpit rising above the nose
    for side in (-1, 1):
        for z in [.198,.249,.33,.406]:
            wire((side*.088,.035,z),(side*.047,.125-.14*(z-.20),z),.52)
        for h in range(3):
            wire((side*.047,.125-h*.005,.198),(side*.047,.096-h*.005,.406),.37)
        wire((side*.088,.035,.198),(side*.088,.035,.406),.37)
        wire((side*.047,.096,.406),(0,.068,.486),.45)
        for z in np.arange(-.362,.14,.088):
            a = np.linspace(0,TAU,48)
            dots(side*np.interp(z,zs,rs), .013+.013*np.cos(a), z+.018*np.sin(a), .46)
    for z in [.198,.249,.33,.406]:
        h=.125-.14*(z-.20)
        wire((-.047,h,z),(.047,h,z),.43)
    wire((0,.125,.198),(0,.096,.406),.39)
    wire((0,.096,.406),(0,.068,.486),.45)

    def foil(span, chord, side, tail, power):
        chord = np.asarray(chord)
        radius = .31 if tail else 1.
        taper = 1.-.56*span
        tip = np.sqrt(np.maximum(.001,1.-np.maximum(0.,(span-.923)/.077)**2))
        width = (.174 if tail else .347)*taper*tip
        mid = (-.591 if tail else .118) - (.064 if tail else .061)*span
        z = mid+width*(.50-chord)
        y = (.039 if tail else -.009) + (.006 if tail else .079)*span
        thickness = width*.085*np.sqrt(np.maximum(0.,4*chord*(1.-chord)))*(1.32-.64*chord)
        for sign in (-1.,1.):
            dots(side*radius*span, y+sign*thickness, z, power*.86)

    for side in [-1, 1]:
        for tail in [False, True]:
            division = 142 if tail else 396
            length = np.linspace(.035,.999,division)[:,None]
            foil(length, [0.,.07,.23,.48,.735,.764,1.], side, tail, .246)
            ribs = np.linspace(.092,.985,10 if tail else 26)[:,None]
            foil(ribs, np.linspace(.01,.99,39 if tail else 78), side, tail,.157)
            size = 325 if tail else 1435
            foil(rng.uniform(.088,.99,size),rng.uniform(.02,.97,size),side,tail,.078)

    # A tall swept, rounded fin with a hinged rudder
    def fin(u, v, ink):
        leading = np.interp(u,[0,.21,.6,.87,.97,1.],[-.35,-.48,-.55,-.601,-.638,-.677])
        trailing = np.interp(u,[0,.29,.88,.97,1.],[-.761,-.758,-.727,-.707,-.677])
        depth = leading + np.asarray(v)*(trailing-leading)
        dots(0.,.032+.238*u,depth,ink)
    fin(np.linspace(0.,1.,127)[:,None], [0.,.22,.55,.69,.74,1.],.47)
    fin(np.linspace(.07,.995,16)[:,None], np.linspace(0.,1.,89),.174)
    wire((0,.256,-.666),(0,.16,.073),.18)
    wire((0,.096,.073),(0,.16,.073),.37)

    # Engine cowlings, small radial grids and individual spinning blades
    for idx, x in enumerate([-.593,-.278,.278,.593]):
        front = .342 if abs(x)>.4 else .41
        axis = -.039+.079*abs(x)
        az = np.arange(22)*TAU/22
        z = np.linspace(-.047, front, 128)[:,None]
        r = .062*np.interp(z,[-.047,.062,front-.087,front],[.16,.71,1.,.945])
        dots(x+r*np.cos(az),axis+r*np.sin(az),z,.193)
        for dz in [0,.006,.024,.059,.089,.133]:
            circle(x,axis,front-dz,.059,.272,123)
        for radius in [.014,.026,.043,.053]:
            circle(x,axis,front,radius,.27,100)
        rr=np.linspace(.014,.053,19)[:,None]
        dots(x+rr*np.cos(az),axis+rr*np.sin(az),front,.23)
        rr=np.linspace(0,.022,10)[:,None]
        dots(x+rr*np.cos(az),axis+rr*np.sin(az),front+.044-.023*(rr/.022)**2,.43)
        a=np.arange(3)*TAU/3
        r=np.linspace(.016,.143,91)[:,None,None]
        w=.011*np.sin(np.pi*(r-.016)/.127)**.47
        cross=np.linspace(-1.,1.,6)[None,:,None]
        u,v=np.broadcast_arrays(r, w*cross-.007*(r/.143)**2)
        blade=np.stack(np.broadcast_arrays(u*np.cos(a)-v*np.sin(a),
                                           u*np.sin(a)+v*np.cos(a)),axis=-1)
        rotors.append((x,axis,front+.029,blade.reshape(-1,2).astype('f')))
        for rr in [.105,.126,.14,.143]:
            circle(x,axis,front+.03,rr,.059,217)

    plane=np.concatenate(pieces)
    # The falling object is represented only by a solid outer silhouette.
    s = np.linspace(-.5,.5,119)[:,None]
    width = np.interp(s,[-.5,-.476,-.43,-.35,-.21,.06,.33,.495,.5],
                      [0.,.077,.129,.173,.188,.181,.078,.073,.019])
    lateral = np.linspace(-1.,1.,35)[None,:]*width
    outline = np.column_stack((lateral.ravel(),np.broadcast_to(s,lateral.shape).ravel()))
    h=np.linspace(.237,.5,36)[:,None]
    fan=np.linspace(-1.,1.,52)[None,:]*(.093+.084*(h-.237)/.263)
    shadow=np.vstack([outline,np.column_stack((fan.ravel(),np.broadcast_to(h,fan.shape).ravel()))]).astype('f')
    moving=np.empty((sum(len(p[-1]) for p in rotors),4),'f')
    moving[:,3]=.233

    def frame(t):
        # Slowly change viewpoint from a front-quarter view into a broadside
        yaw = -.52 - 1.39*ease(t,-1.7,8.48)
        pitch = -.35 - .19*np.sin(t*.9) - .39*ease(t,5.6,8.7)
        roll = -.14*np.cos(t*.71)-.058
        sy,cy=np.sin(yaw),np.cos(yaw)
        sp,cp=np.sin(pitch),np.cos(pitch)
        sr,cr=np.sin(roll),np.cos(roll)
        basis = np.array([[cy,0,-sy],[-sy*sp,cp,-cy*sp],[sy*cp,sp,cy*cp]],'f')
        basis[:2] = np.array([[cr,-sr],[sr,cr]],'f') @ basis[:2]
        follow=ease(t,5.,9.26)
        size=(.951+.104*ease(t,1.4,4.7))*(1.-.72*follow)
        height=.05+.042*np.sin(t*.93)+.921*follow
        center=-.061+.097*ease(t,0.,5.)+.52*follow
        fade=1.-ease(t,7.30,8.57)
        out=[]
        if fade>0.:
            j=0
            for i,(x,y,z,blade) in enumerate(rotors):
                phase=t*(14.3+i*.31)+i*1.41
                si,co=np.sin(phase),np.cos(phase)
                row=moving[j:j+len(blade)]
                row[:,:2]=blade @ np.array([[co,si],[-si,co]],'f')+[x,y]
                row[:,2]=z
                j+=len(blade)
            body=np.vstack((plane,moving))
            cloud=body[:,:3] @ basis.T
            scale=size/(1.-.184*cloud[:,2])
            cloud[:,0]=center+cloud[:,0]*scale
            cloud[:,1]=height+cloud[:,1]*scale
            cloud[:,2]=body[:,3]*fade*size*(1.09+.28*cloud[:,2])
            cloud[:,2]*=np.clip((.782-np.abs(cloud[:,1]))/.082,0.,1.)
            out.append(cloud[np.abs(cloud[:,1])<.78])
        if t>=4.94:
            # One continuous shape, turning as the viewpoint tracks it
            emerge = ease(t,4.94,5.46)
            approach = ease(t,5.12,8.62)
            recede = ease(t,8.62,11.66)
            angle=1.36*(1.-ease(t,5.,7.97))+.077*np.sin(t*2.7)*(1.-recede)
            si,co=np.sin(angle),np.cos(angle)
            length=.182+.152*approach-.174*recede
            point=np.empty((len(shadow),3),'f')
            point[:,:2]=shadow @ np.array([[co,si],[-si,co]],'f')*length
            point[:,0]+=.032*(1.-approach)+.099*np.sin(approach*np.pi)
            point[:,1]+=-.031-.285*ease(t,4.94,6.51)+.319*approach-.243*recede
            point[:,2]=(.58+2.42*approach)*emerge
            out.append(point)
        return np.vstack(out)
    return frame


