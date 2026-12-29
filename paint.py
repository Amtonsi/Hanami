from garden import *
ctx=gl.create_standalone_context(require=330)
def font(sz,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/consola'+('b' if b else '')+'.ttf',sz)
def atlas():
    im=Image.new('L',(512,256))
    d=ImageDraw.Draw(im)
    chars='abcdefghijklmnopqrstuvwxyz1234567890{}[]#<>+-=*/();.,@&!$%_:=~^?|'
    jp='桜花春風木夕空日山月光雨夢霞散雪水紅夜雲恋愛心咲影海時音'
    for i in range(128):
        if i%7==2 and Path('C:/Windows/Fonts/msgothic.ttc').is_file():
            f=ImageFont.truetype('C:/Windows/Fonts/msgothic.ttc',22)
            s=jp[(i//7)%len(jp)]
        else:f,s=font(30,True),chars[i%len(chars)]
        l,t,r,b=d.textbbox((0,0),s,font=f)
        d.text((i%16*32+16-(l+r)/2,i//16*32+16-(t+b)/2),s,font=f,fill=255)
    tex=ctx.texture(im.size,1,im.tobytes())
    tex.build_mipmaps()
    return tex
letters=atlas()
target=ctx.texture((W,H),4,dtype='f2')
target.repeat_x=target.repeat_y=False
depth=ctx.depth_renderbuffer((W,H))
scene=ctx.framebuffer([target],depth)
output=ctx.simple_framebuffer((W,H),components=3)
quad="""#version 330
out vec2 uv;
void main(){
uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
gl_Position=vec4(uv*2.-1.,0.,1.);
}"""
def plane(file):
    p=ctx.program(vertex_shader=quad,fragment_shader=Path(__file__).with_name(file).read_text('utf-8-sig'))
    return p,ctx.vertex_array(p,[])
sky,back=plane('sky.frag')
post,fx=plane('fx.frag')
shader=ctx.program(vertex_shader=Path(__file__).with_name('tree.vert').read_text('utf-8-sig'),fragment_shader=Path(__file__).with_name('tree.frag').read_text('utf-8-sig'))
buffer=ctx.buffer(pts.tobytes())
tree=ctx.vertex_array(shader,[(buffer,'4f 4f 4f 4f 4f','pos','ink','cue','root','bud')])
def render(t,night=False):
    scene.use()
    scene.clear(0,0,0,1,depth=1)
    ctx.enable_only(0)
    for p in (sky,shader,post):p['T']=t
    shader['night']=int(night)
    if not night:back.render(vertices=3)
    ctx.enable_only(gl.PROGRAM_POINT_SIZE|gl.DEPTH_TEST|gl.BLEND)
    ctx.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
    letters.use(0)
    for shadow in (1,0):
        shader['shadow']=shadow
        tree.render(mode=gl.POINTS)
    ctx.enable_only(0)
    target.build_mipmaps(max_level=6)
    target.use(0)
    output.use()
    fx.render(vertices=3)
    return Image.frombytes('RGB',(W,H),output.read(components=3))
