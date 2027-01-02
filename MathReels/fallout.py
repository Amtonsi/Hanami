"""A fictional town. Animation time and spatial units are illustrative only."""
import numpy as np
from .flight import make as aircraft

tau=np.pi*2
sin,cos=np.sin,np.cos
def smooth(x,a,b):
    f=np.clip((x-a)/(b-a),0.,1.)
    return f*f*(3.-2.*f)

def make():
    rng=np.random.default_rng(87322)
    flight=aircraft()
    # Permanent samples give windows and walls a stable silhouette.
    blocks=[]
    def edge(a,b,light=1.,step=.0035):
        d=np.subtract(b,a)
        n=max(3,int(np.linalg.norm(d)/step))
        pts=np.array(a)+d*np.arange(n)[:,None]/n
        blocks.append(np.c_[pts,np.full(n,light)])
    for i in range(-8,9):
        for j in range(-4,5):
            if i*i/72+j*j/26>1:continue
            if (i==0 and abs(j)<2) or rng.random()<.14:continue
            x=i*.101+rng.normal()*.009
            z=j*.124+rng.normal()*.01
            h=.032+.21*rng.random()**2
            w=rng.uniform(.022,.039)
            corners=np.array([[-w,-w],[w,-w],[w,w],[-w,w]])+[x,z]
            if j>1:h*=.54
            for (a,b),(c,d) in zip(corners,np.roll(corners,1,axis=0)):
                edge((a,0,b),(a,h,b),.62)
                edge((a,h,b),(c,h,d),.89)
                if b>=z or a>=x:
                    for y in np.arange(.014,h-.004,.021):
                        edge((a,y,b),(c,y,d),.21,.005)
            if h>.14:edge((x,h,z),(x,h+.043,z),.7,.002)
    for i in range(-8,8):
        edge((i*.101+.05,0,-.55),(i*.101+.05,0,.53),.31)
    for j in range(-4,5):
        edge((-.85,0,j*.124+.057),(.85,0,j*.124+.057),.28)
    X,Y,Z,W=np.vstack(blocks).astype('f').T
    dist=np.hypot(X,Z)
    grain=rng.random(len(X),dtype='f')
    U=lambda n:rng.random(n,dtype='f')
    # A rotating, corrugated ring of billows and a second central dome.
    count=54000
    a=tau*U(count)
    b=tau*U(count)
    noise=U(count)
    layer=U(count)
    ra=U(count)
    # Twisted updraft filaments join the underside of the cap.
    h=U(24600)
    phi=tau*U(len(h))
    rw=U(len(h))
    # Dust and fine streaks have independent trajectories.
    ash=U(13500)
    offset=U(len(ash))
    lift=U(len(ash))
    ring=np.linspace(0,tau,1700,dtype='f')
    arc=np.linspace(0.,1.,400,dtype='f')
    # Architectural section of a safe interior, with two staircases.
    blocks.clear()
    def line(x,y,u,v,p=.93,step=.0011):
        edge((x,y,0),(u,v,0),p,step)
    def rect(x,y,u,v,p=.93):
        line(x,y,u,y,p);line(x,y,x,v,p);line(u,y,u,v,p);line(x,v,u,v,p)
    for y in [-.58,-.32,-.06,.2,.46]:
        rect(-.57,y-.011,.57,y+.011)
        for x in (-.57,-.19,.19,.57):
            if y!=.46:rect(x-.012,y,x+.012,y+.24,.74)
        if y>=-.32 and y<.46:
            for x in [-.49,-.367,.273,.395]:
                rect(x,y+.075,x+.088,y+.189,.58)
                line(x+.044,y+.075,x+.044,y+.189,.38)
            for k in range(10):
                x=-.15+k*.03
                line(x,y+k*.025,x+.03,y+k*.025,.72)
                line(x+.03,y+k*.025,x+.03,y+k*.025+.025,.72)
    for k in range(17):
        line(-.79+k*.012,-.586,-.79+k*.012,-.331,.32,.003)
        line(.79-k*.012,-.586,.79-k*.012,-.331,.32,.003)
    line(-.82,-.32,.82,-.32)
    rect(-.25,.475,.25,.54)
    line(.12,.54,.12,.716);line(.04,.67,.2,.67)
    for x in (-.07,0,.07):
        line(x,-.56,x,-.471,1.3)
        line(x,-.483,x-.028,-.526,1.)
        line(x,-.483,x+.028,-.526,1.)
    sx,sy,sz,sw=np.vstack(blocks).astype('f').T

    def frame(t):
        result=[]
        def ink(x,y,w):
            x,y,w=np.broadcast_arrays(x,y,w)
            mask=(np.abs(x)<.946)&(np.abs(y)<.812)&(w>1.e-6)
            result.append(np.stack((x[mask],y[mask],w[mask]),axis=1).astype('f'))
        if t<12.15:
            plane=flight(t)
            plane[:,2]*=1.-smooth(t,11.9,12.15)
            result.append(plane)
        town=smooth(t,6.65,10.)*(1.-smooth(t,46.6,49.05))
        if town>0:
            yaw=.13+.33*sin(t*.139)
            pitch=.135+.105*smooth(t,17.,24.)+.27*smooth(t,39.,47.)
            floor=-.525-.175*(1.-smooth(t,7.1,11.))+.16*smooth(t,38.,47.)
            # The travelling front leaves a broken skyline behind it.
            hit=smooth(t-6.1*dist,17.1,18.55)
            crumble=hit*(1.-.86*dist**3)
            tilt=crumble*Y*(.3+grain*.59)
            x=X+np.sign(X)*tilt*.46
            y=Y*(1.-crumble*.94)+grain*.019*crumble
            z=Z+np.sign(Z)*tilt*.42
            depth=x*sin(yaw)+z*cos(yaw)
            flash=1.-.93*np.exp(-((t-12.47)/.50)**2)
            ink(x*cos(yaw)-z*sin(yaw),floor+y-pitch*depth,
                W*town*flash*(.62+depth*.39)*(.94-.46*crumble))
            # Concentric ellipses across the ground, drawn at different ages.
            if 16.65<t<25.1:
                for k in range(12):
                    r=(t-16.65-k*.061)*.164
                    if 0.<r<1.17:
                        strength=(1.-smooth(r,.72,1.17))*(1.-k*.064)
                        ink(r*cos(ring),floor+pitch*r*sin(ring),strength*.68)
            if 18<t<48.8:
                # Wind lifts several independent ribbons of street dust.
                u=(offset+.24*t)%1
                fade=smooth(t,18.,24.)*(1.-smooth(t,44.,48.8))
                x=(np.floor(ash*11)-5)*.148
                x+=u*.076*sin(9.*u+3.*x+t)+.087*u
                y=floor+u*(.21+.096*sin(19*x))+.18*(lift-.5)
                ink(x,y,fade*.33*(1-u)**1.3)
        if 11.88<t<48.:
            # Expanding luminous centre is represented by white space.
            onset=smooth(t,11.88,12.84)
            rise=smooth(t,14.,33.)
            spread=smooth(t,15.,37.)
            fade=1.-smooth(t,35.,47.8)
            wind=.425*smooth(t,31.,48.)
            r=(.026+.224*smooth(t,12.,16.8))*(1.-spread*.23)
            cy=-.235+.685*rise
            swirl=b+.51*t+1.1*sin(4*a+t*.28)+.28*sin(a*7-t*.85)
            az=a+.31*sin(.47*t)+.21*cos(swirl)
            detail=sin(11*a+2*swirl)+.5*sin(25*a-4*swirl+t*.33)
            detail+=.19*sin(46*a+5*swirl+t*.6)+.14*cos(14*swirl)
            radius=r*(.91+.116*detail+.12*noise)
            ringR=.417*spread
            rho=ringR+radius*cos(swirl)
            y=cy+radius*sin(swirl)
            dome=layer<.31
            rho[dome]=(.96*r+.11*spread)*np.sqrt(ra[dome])
            y[dome]=cy+radius[dome]*np.sqrt(1.-ra[dome])+.067*spread
            x=wind+rho*cos(az)
            z=rho*sin(az)
            y+=.043*spread*sin(3*az+t*.32)-.112*z
            y+=smooth(t,34,48)*(.16*noise-.08)
            shade=(.14+.26*(sin(swirl+.4)*.5+.5)+.185*noise)*(.83+.37*z)
            ink(x,y,shade*fade*onset*(.54+.46*rise))
            if t<17.8:
                for k in range(8):
                    rr=.028+.052*k+.18*(t-12)
                    if rr>0:
                        ink(rr*cos(ring),-.235+rr*sin(ring),
                            onset*np.exp(-.4*k)*.97*(1.-smooth(t,12.75,16.)))
                ray=np.floor(ash*124)*tau/124
                rad=.03+.66*offset**3*smooth(t,11.88,13.43)+.15*lift
                ink(rad*cos(ray),-.235+rad*sin(ray),
                    onset*.64*(1.-smooth(t,12.6,15.25))*(1.-offset))
            # The updraft narrows at its waist, then rolls into the cap.
            u=(h-.111*t)%1.
            radius=.039+.107*(1.-u)**3+.209*u**5
            theta=phi+.88*t+7*u+sin(7*u+t)
            radius*=.62+.42*rw+.25*sin(5*theta+3*u+t)
            drift=wind*u+.035*sin(8*u+t*.62)*u
            x=drift+radius*cos(theta)
            y=-.516+u*(cy+.54)-radius*.121*sin(theta)
            ink(x,y,.345*smooth(t,13.,19.)*fade*(.75+rw*.4))
        if t>34:
            # Fallout drifts over the skyline, then outside the shelter.
            s=smooth(t,34,41.)
            f=(lift+.095*t+.031*offset*sin(t))%1.
            x=1.86*ash-.96+.22*f+.034*sin(19*lift+.72*t)
            y=.80-1.54*f
            shelter=smooth(t,46.6,49.3)
            shield=np.where((abs(x)<.59)&(y<.49),1.-shelter,1.)
            ink(x,y,(.14+.49*offset**8)*s*shield*sin(f*np.pi)**.72)
            if shelter>0:
                x=sx*(.96+.04*shelter)
                ink(x,sy,sw*shelter*.79)
                for cx in (-.07,0.,.07):
                    ink(cx+.017*cos(ring[::7]),-.448+.017*sin(ring[::7]),.6*shelter)
                for k in range(7):
                    pulse=(k/7+.32*t)%1.
                    r=.18*pulse+.022
                    angle=arc*1.72-.86
                    for sign in (-1,1):
                        ink(.12+sign*r*cos(angle),.65+r*sin(angle),
                            (1-pulse)*smooth(t,53.35,55.)*.86)
        return np.vstack(result)
    return frame

