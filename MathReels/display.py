"""XY scope. One frame clock drives the picture, reversals, trace and code."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import moderngl as gl
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
W,H=2160,2616
QUAD="""#version 330
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}"""
POINT="""#version 330
in float energy;
out float level;
void main(){
    vec2 q=gl_PointCoord-.5;
    float d2=dot(q,q);
    level=energy*(exp(-19.*d2)+.048*exp(-6.*d2));
}"""
def read(name):
    return (root/name).read_text(encoding='utf8')
def screen():
    ctx=gl.create_standalone_context(require=330)
    def surface(dtype):
        tex=ctx.texture((W,H),1,dtype=dtype)
        tex.repeat_x=tex.repeat_y=False
        fbo=ctx.framebuffer([tex])
        fbo.clear()
        return tex,fbo
    base,raw=surface('f2')
    history=[surface('f2'),surface('f2')]
    _,out=surface('f1')
    prog=ctx.program(vertex_shader=read('sweep.vert'),fragment_shader=POINT)
    buf=ctx.buffer(reserve=1024*1024*12,dynamic=True)
    vao=ctx.vertex_array(prog,[(buf,'3f','point')])
    def quad(name):
        p=ctx.program(vertex_shader=QUAD,fragment_shader=read(name))
        return p,ctx.vertex_array(p,[])
    memory,store=quad('beam.frag')
    memory['fresh']=0
    memory['previous']=1
    tone,finish=quad('resolve.frag')
    last=-50
    def draw(points,n,gain,white,radius):
        nonlocal last
        cloud=np.ascontiguousarray(points,dtype='f4')
        assert len(cloud) and cloud.shape[1]==3 and np.isfinite(cloud).all()
        assert len(cloud)<=1048576
        buf.write(cloud)
        prog['gain']=float(gain)
        raw.use()
        ctx.clear()
        ctx.enable(gl.BLEND|gl.PROGRAM_POINT_SIZE)
        ctx.blend_func=gl.ONE,gl.ONE
        vao.render(gl.POINTS,vertices=len(cloud))
        ctx.disable(gl.BLEND)
        current,target=history[n%2]
        target.use()
        base.use(0)
        history[1-n%2][0].use(1)
        memory['elapsed']=1./30 if last+1==n else 1.
        last=n
        store.render(vertices=3)
        out.use()
        current.build_mipmaps(max_level=7)
        current.filter=(gl.LINEAR_MIPMAP_LINEAR,gl.LINEAR)
        current.use(0)
        tone['negative']=float(white)
        tone['radius']=radius
        finish.render(vertices=3)
        return Image.frombytes('L',(W,H),out.read(components=1,alignment=1))
    return draw

def wave(n,flashes):
    negative=False
    for begin,end in flashes:
        negative|=begin<=n<end
        if n==begin and n>0:return True,504.
        if n==end:return False,504.
        if begin>0 and n==begin-1:return True,153.
        if n==end-1:return False,153.
    return negative,1400.

@lru_cache(None)
def font(size,bold=False,math=False):
    names=('seguisym.ttf','DejaVuSans.ttf') if math else (
        ('consolab.ttf','DejaVuSansMono-Bold.ttf') if bold else ('consola.ttf','DejaVuSansMono.ttf'))
    for name in names:
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    raise OSError('Font unavailable')

def letter(im,meta,values,white,radius):
    d=ImageDraw.Draw(im)
    subtitle,left,right=values
    title,series,statement=meta
    def write(x,y,s,size,level,align='l',bold=False,math=False,limit=980):
        inv=white!=((x-540)**2+(y-654)**2>radius*radius)
        back=255 if inv else 0
        if any("А"<=c<="я" for c in s):math=False
        face=font(2*size,bold,math)
        if face.getlength(s)>2*limit:
            face=font(int(4*size*limit/face.getlength(s)),bold,math)
        d.text((2*x,2*y),s,font=face,anchor=align+'m',fill=abs(back-level),
               stroke_width=3,stroke_fill=back)
    write(49,48,title,32,248,bold=True,limit=691)
    write(1031,48,series,24,212,'r',limit=274)
    write(49,94,statement,26,224,math=True)
    write(49,137,subtitle,23,189,math=True)
    write(49,1258,left,24,211,math=True,limit=468)
    write(1031,1258,right,24,211,'r',math=True,limit=468)

def sound(samples,n,points,state):
    # Read complex moments of the actual plotted points.
    x,y,w=points[::17].T
    z=x.astype('f8')+1j*y
    w=w/(float(np.sum(w))+1.e-12)
    shape=np.array([np.sum(w*abs(z)),np.sum(w*z),
                    np.sum(w*z*z),np.sum(w*z**3),np.sum(w*z**4)])
    weights=shape*np.array([.24,.29,.23,.17,.11])
    weights[0]+=.038
    k=np.arange(1600)
    a=(k+1)/1600
    u=2.*np.pi*55.*(1600*n+k)/48000
    stereo=np.zeros(1600,dtype=complex)
    for j,order in enumerate((1,-2,3,-5,7)):
        amp=state[j]+a*(weights[j]-state[j])
        stereo+=amp*np.exp(1j*order*u)
    state[:]=weights
    left=len(samples)-1600*n-k-1
    tail=np.sin(.5*np.pi*np.clip((left-480)/6240,0,1))**2
    samples[1600*n:1600*(n+1)]=np.column_stack((stereo.real,stereo.imag))*tail[:,None]


