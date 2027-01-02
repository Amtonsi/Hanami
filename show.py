"""Vertical reels. Each excerpt comes from the same source tree as the scene."""
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from bisect import bisect_right
import textwrap, re, time, os, heapq
import av
from PIL import Image, ImageDraw, ImageFont, ImageColor

BASE=Path(__file__).resolve().parent
OUT=BASE/'Готово'
OUT.mkdir(exist_ok=True)
FPS=30
@lru_cache(None)
def font(size):
    for face in ('consola.ttf','DejaVuSansMono.ttf'):
        try:return ImageFont.truetype(face,size)
        except OSError:pass
    raise OSError('Install Consolas or DejaVu Sans Mono')

def tokens(line):
    for m in re.finditer(r'''//.*|#.*|"[^"]*"|'[^']*'|\b\w+\b|\s+|.''',line):
        w=m[0]
        if not w.strip():continue
        color='#DAE2EF'
        if w.startswith(('#','//')):color='#8894A9'
        elif w[0] in '"\'':color='#ABD2BC'
        elif w[0].isdigit():color='#FFD4AD'
        elif w in 'def for if as else elif in import return class from and or not uniform out inout const void break while'.split():color='#F1AAD3'
        elif w in 'float vec2 vec3 vec4 int bool mat2 mat3 mat4'.split():color='#BEB3F3'
        elif line[m.end():].startswith('('):color='#9BD3FD'
        elif not w.isidentifier():color='#A5B5D0'
        yield m.start(),w,color

def tint(rgb,k):
    return tuple(round(9+(v-9)*k) for v in ImageColor.getrgb(rgb))

class Panel:
    def __init__(self,folder,cues,accent,total,z,paper=False):
        self.paper=paper
        self.z=z
        self.color=accent
        self.total=total
        self.times=[round(t*FPS) for t,*_ in cues]+[total]
        self.pages=[]
        for _,name,a,b in cues:
            src=(folder/name).read_text(encoding='utf-8-sig').expandtabs(4).splitlines()
            assert 1<=a<=b<=len(src) and b-a<12,(name,a,b)
            first=max(1,min((a+b-10)//2,len(src)-11))
            lines=src[first-1:first+11]
            indent=min(len(s)-len(s.lstrip()) for i,s in enumerate(lines,first) if a<=i<=b and s.strip())
            lines=[s[min(indent,len(s)-len(s.lstrip())):] for s in lines]
            active=[n for n in range(a,b+1) if src[n-1].strip() not in ('','}','{',');')]
            self.pages.append((name,first,lines,active,a,b))
    @lru_cache(4)
    def page(self,idx,focus):
        z=self.z
        name,first,lines,_,a,b=self.pages[idx]
        paper=self.paper
        rule='#D7DAE0' if paper else '#233044'
        def shade(c,k):
            if not paper:return tint(c,k)
            gray={'#8894A9':88,'#8691A6':92,'#F1AAD3':9,'#9BD3FD':20,
                  '#BEB3F3':22,'#95A3BA':65,'#A5B5D0':52}.get(c,31)
            value=round(255-(255-gray)*(.45+.55*k))
            return (value,)*3
        im=Image.new('RGB',(1080*z,612*z),'white' if paper else '#060912')
        d=ImageDraw.Draw(im)
        def rect(x,y,X,Y,c):
            d.rectangle((x*z,y*z,X*z-1,Y*z-1),fill=c)
        def label(x,y,txt,c,size,anchor='lm'):
            d.text((x*z,y*z),txt,font=font(size*z),fill=c,anchor=anchor)
        rect(0,0,1080,2,self.color)
        rect(0,70,1080,71,rule)
        rect(0,542,1080,543,rule)
        label(36,37,name,self.color if paper else '#E7ECF5',27)
        label(1040,37,'Python' if name.endswith('.py') else 'GLSL',self.color,24,'rm')
        for i,s in enumerate(lines,first):
            y=98+(i-first)*38
            if i==focus:
                rect(0,y-18,1080,y+19,'#EDEFF1' if paper else tint(self.color,.18))
                rect(0,y-18,6,y+19,self.color)
            k=1 if i==focus else .87 if a<=i<=b else .46
            label(83,y,str(i),self.color if i==focus else shade('#8691A6',k),21,'rm')
            face=font(27*z)
            if face.getlength(s)>934*z:
                face=font(max(1,int(27*z*934*z/face.getlength(s))))
            step=face.getlength('0')
            for col,w,c in tokens(s):
                d.text((114*z+step*col,y*z),w,font=face,fill=shade(c,k),anchor='lm')
        return im
    def draw(self,n):
        z=self.z
        idx=bisect_right(self.times,n)-1
        active=self.pages[idx][3]
        row=(n-self.times[idx])*len(active)//(self.times[idx+1]-self.times[idx])
        im=self.page(idx,active[row]).copy()
        d=ImageDraw.Draw(im)
        d.text((36*z,577*z),f'frame {n+1:04} / {self.total:04}',font=font(22*z),fill='#41444A' if self.paper else '#B6C1D4',anchor='lm')
        d.text((1040*z,577*z),f'{n//1800:02}:{n//30%60:02}:{n%30:02}',font=font(22*z),fill='#41444A' if self.paper else '#B6C1D4',anchor='rm')
        d.rectangle((302*z,575*z,884*z,579*z),fill='#DBDDE1' if self.paper else '#273248')
        d.rectangle((302*z,575*z,(302+582*(n+1)/self.total)*z,579*z),fill=self.color)
        return im

def packets(file,stream,out):
    for p in file.demux(stream):
        if p.dts is not None:
            t=p.dts*p.time_base
            p.stream=out
            yield t,p

def combine(path,src,target):
    with av.open(str(path)) as v,av.open(str(src)) as m,av.open(str(target),'w',options={'movflags':'+faststart'}) as out:
        a,b=v.streams.video[0],m.streams.audio[0]
        assert abs(float(a.duration*a.time_base-b.duration*b.time_base))<.06
        vs,bs=out.add_stream_from_template(a),out.add_stream_from_template(b)
        for _,p in heapq.merge(packets(v,a,vs),packets(m,b,bs),key=lambda v:v[0]):out.mux(p)

def render(frames,name,folder,cues,accent,total,z=1,audio=None):
    start=time.monotonic()
    dst=OUT/(name+'-Code.mp4')
    tmp=BASE/(name+'.part.mp4')
    p=Panel(folder,cues,accent,total,z)
    top=(306 if name.startswith('Phase') else 231 if 'Afterglow' in name else 251)*z
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as out:
        s=out.add_stream('libx264',rate=FPS)
        c=s.codec_context
        c.width,c.height,c.pix_fmt=1080*z,1920*z,'yuv420p'
        c.colorspace=c.color_trc=c.color_primaries=1
        c.options={'crf':'14' if z==1 else '16','threads':'5','preset':'veryfast','g':'60'}
        for n,im in enumerate(frames):
            assert im.size==(1080*z,1920*z)
            frame=im.crop((0,top,1080*z,top+1308*z))
            im.paste(frame,(0,0))
            im.paste(p.draw(n),(0,1308*z))
            if n in (0,98,295,total-1):
                im.resize((540,960),3).save(BASE/f'{name}-{n}.png')
            vf=av.VideoFrame.from_image(im).reformat(format='yuv420p',dst_colorspace='ITU709')
            vf.pts,vf.time_base=n,Fraction(1,FPS)
            out.mux(s.encode(vf))
            if n%60==0:print(name,n,total,round(time.monotonic()-start,1),flush=True)
        assert n+1==total
        out.mux(s.encode(None))
    if audio:
        joined=BASE/(name+'.audio.mp4')
        combine(tmp,audio,joined)
        tmp=joined
    with av.open(str(tmp)) as f:
        assert f.streams.video[0].frames==total and len(f.streams.audio)==int(bool(audio))
    tmp.replace(dst)
    print('Ready',dst,flush=True)

def export(src,name,folder,cues,accent):
    with av.open(str(src)) as f:
        s=f.streams.video[0]
        assert s.average_rate==FPS
        s.thread_type='AUTO'
        frames=(fr.reformat(format='rgb24',src_colorspace='ITU709').to_image() for fr in f.decode(s))
        render(frames,name,folder,cues,accent,s.frames,s.width//1080,src if f.streams.audio else None)

