"""Paired overhead cams and two poppet valves per bore. Coordinates in crank units."""
from functools import lru_cache
import numpy as np

pi = np.pi
tau = 2*pi
sin,cos = np.sin,np.cos
bank = np.repeat([-1.,1.],6)[:,None]
j = np.tile(np.arange(6),2)[:,None]
phi = np.deg2rad([0.,120.,240.,240.,120.,0.])[j]
az = bank*pi/6
axis_z = (j-2.5)*.98 + bank*.085
hero = (bank == -1) & (j == 2)


def ramp(v):
    u = np.clip(v,0.,1.)
    return u*u*(3.-2.*u)


@lru_cache(maxsize=2)
def geometry(detail):
    parts = []
    def span(n):
        return np.linspace(0.,1.,n*detail,endpoint=False)
    def line(x,y,z,w,stretch=0.):
        # stretch interpolates between the fixed seat and the moving retainer
        points = np.broadcast_arrays(x,y,z,w,stretch)
        parts.append(np.stack(points,axis=-1).astype('f'))
    def collect():
        shape = np.vstack(parts).T.copy()
        parts.clear()
        return shape
    def rim(y,r,n,w,x=0.,z=0.,k=0.):
        u = tau*span(n)
        line(x+r*cos(u),y,z+r*sin(u),w,k)
    def tube(x,z,y0,y1,r,n,w,k=0.):
        u = span(n)
        a = u*int(n**.5)*tau
        line(x+r*cos(a),y0+(y1-y0)*u,z+r*sin(a),w,k)
    def collar(y,r,w):
        t = 4*span(100)
        a = np.floor(t)*pi/2
        d = (t%1.-.5)*1.78*r
        line(r*cos(a)-d*sin(a),y,r*sin(a)+d*cos(a),w)

    # A thin honed cylinder, two flanges and a pair of sealing grooves.
    for y,r,w in [(.865,.419,.42),(.898,.419,.24),(1.88,.417,.23),
                  (1.926,.426,.43),(1.977,.406,.64),(1.981,.437,.46)]:
        rim(y,r,107,w)
    u=span(384)
    angle=u*2.39996323*384*detail
    line(.417*cos(angle),.87+1.106*u,.417*sin(angle),.125)
    for a in tau*np.arange(8)/8:
        line(.417*cos(a),.88+1.09*span(20),.417*sin(a),.19)
    sleeve=collect()

    # Cylinder head, deck, four studs, valve guides and ports.
    for y,r,w in [(1.985,.435,.52),(2.018,.435,.25),(2.28,.435,.37)]:
        collar(y,r,w)
    for x in (-.371,.371):
        for z in (-.371,.371):
            tube(x,z,1.95,2.326,.023,39,.32)
            rim(2.33,.047,21,.65,x,z)
            rim(2.29,.047,16,.47,x,z)
    for side in (-1.,1.):
        x=.215*side
        rim(1.982,.143,48,.67,x)
        rim(2.29,.106,39,.47,x)
        tube(x,0.,2.14,2.318,.038,35,.54)
        # Quarter elbow from the valve seat towards the manifold flange.
        u=span(126)
        a=u*pi/2
        b=u*11*tau
        line(side*(.435-(.22+.087*cos(b))*cos(a)),
             1.99+(.16+.089*cos(b))*sin(a),.095*sin(b),.26)
        a=tau*span(30)
        line(side*.435,2.15+.09*cos(a),.095*sin(a),.65)
    block=collect()

    # Threaded plug, insulator, terminal, center electrode and earth strap.
    tube(0,0,1.968,2.274,.052,86,.48)
    tube(0,0,2.272,2.404,.086,44,.53)
    tube(0,0,2.40,2.65,.046,54,.36)
    for h in np.arange(2.47,2.64,.033):
        rim(h,.062,18,.53)
    tube(0,0,2.66,2.736,.026,25,.7)
    line(0,1.95+.045*span(12),0,.87)
    line(.041,1.932+.05*span(11),0,.9)
    line(.041*span(10),1.932,0,.9)
    plug=collect()

    # Valve faces, tulips and stems. The helical spring shortens under the cam.
    for y,r,n in [(1.981,.138,59),(1.994,.138,50),(2.002,.119,37),
                  (2.616,.079,30),(2.637,.077,30),(2.578,.074,32)]:
        rim(y,r,n,.84,k=1.)
    u=span(86)
    a=9*tau*u
    r=.022+.106*(1.-u)**3
    line(r*cos(a),2.+.095*u,r*sin(a),.52,1.)
    tube(0,0,2.042,2.627,.018,108,.62,1.)
    u=span(258)
    a=6.5*tau*u
    line(.079*cos(a),2.293+.285*u,.079*sin(a),.72,u)
    valve=collect()

    # Local cam profile. Its nose is down at the midpoint of the stroke.
    a=tau*span(97)-pi
    r=.093+.073*np.maximum(0.,cos(np.minimum(pi,abs(a)*2.)))**2
    for z in [-.058,.058]:
        line(r*sin(a),-r*cos(a),z,.82)
    u=span(81)
    line(.052*cos(tau*5*u),.052*sin(tau*5*u),.98*(u-.5),.45)
    for z in (-.47,.47):
        a=tau*span(22)
        line(.068*cos(a),.068*sin(a),z,.68)
    cam=collect()
    return sleeve,block,plug,valve,cam

def heads(theta,stage,focus=0.):
    """Return world-space samples. Positive phase starts with intake TDC."""
    if 7. <= stage <= 24.:
        return np.empty((0,4),dtype='f')
    close=focus>=.99999
    use=hero[:,0] if close else slice(None)
    B,J,Z=bank[use],j[use],axis_z[use]
    angle=az[use]
    phase=(theta+phi[use]-angle+(J>=3)*tau)%(2*tau)
    gain=np.where(hero[use],1.,1.-focus)
    sleeve,block,plug,valve,cam=geometry(1)
    groups=[]
    c,s=cos(angle),sin(angle)

    def put(piece,order,x0=0.,lift=0.,rotation=None):
        if 5.<stage<7.:
            opened=ramp((stage-5.-.125*(4-order)-.034*J)/1.23)
        elif 24.<stage<30.:
            opened=1.-ramp((stage-24.-.855*order-.17*J-.13*(B+1.))/1.45)
        else:
            opened=0.
        amount=ramp((1.-opened)*1.6)
        if np.max(amount)<=0.:
            return
        x,y,z,w,k=piece
        if rotation is not None:
            ca,sa=cos(rotation),sin(rotation)
            x,y=x*ca-y*sa,2.73+x*sa+y*ca
        x=x+x0
        y=y-lift*k+opened*(.65+.24*order)
        points=np.empty((len(J),len(w),4),dtype='f')
        points[:,:,0]=c*x+s*y
        points[:,:,1]=c*y-s*x
        points[:,:,2]=Z+z+.095*(J-2.5)*opened
        points[:,:,3]=gain*amount*w
        groups.append(points.reshape(-1,4))

    put(sleeve,0)
    put(block,1)
    put(plug,3)
    for side,center in [(-1.,pi/2),(1.,7*pi/2)]:
        beta=.5*(phase-center)
        # A half-speed shaft lifts each valve once per two crank revolutions.
        lift=.073*np.maximum(0.,2*cos(beta)**2-1.)**2*(cos(beta)>0.)
        put(valve,2,.215*side,lift)
        put(cam,4,.215*side,rotation=beta)
    return np.vstack(groups) if groups else np.empty((0,4),dtype='f')

