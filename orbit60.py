"""Monochrome minute films, rendered entirely from mathematical geometry."""
import sys, time, importlib
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_right
import numpy as np
from PIL import Image,ImageDraw
import av
from show import Panel, OUT, BASE
from MathReels.display import screen,font,root,sound
from selection import KEYS

N=1800
RATE=30
LUT=bytes(round(16+v*219/255) for v in range(256))
class Edition:
    def __init__(self,name,kind,hw):
        self.master=kind=='master'
        self.small=kind=='hd'
        self.w,self.h=(1080,1920) if self.small else (2160,3840)
        suffix={'hd':'-Code.mp4','uhd':'-4K-Code.mp4','master':'-4K-Master.mkv'}[kind]
        self.path=OUT/(name+suffix)
        self.tmp=BASE/(name+'-pending'+suffix)
        self.container=av.open(str(self.tmp),'w',options={} if self.master else {'movflags':'+faststart','movie_timescale':'48000'})
        self.video=self.container.add_stream('h264_nvenc' if hw and not self.master else 'libx264',rate=RATE)
        c=self.video.codec_context
        c.width,c.height=self.w,self.h
        c.pix_fmt='gray' if self.master else 'yuv420p'
        c.time_base=Fraction(1,30)
        c.color_range=2 if self.master else 1
        c.colorspace=c.color_trc=c.color_primaries=1
        if self.master:c.options={'qp':'0','preset':'ultrafast','threads':'2','g':'60'}
        elif hw:c.options={'preset':'p3','tune':'hq','rc':'constqp','qp':'10','g':'60','bf':'0'}
        else:c.options={'preset':'veryfast','crf':'10','threads':'4','g':'60'}
        c.open()
        self.audio=self.container.add_stream('pcm_f32le' if self.master else 'aac',rate=48000)
        self.audio.codec_context.layout='stereo'
        if not self.master:self.audio.codec_context.bit_rate=256000
    def send(self,n,pic,sig):
        stream=self.container
        pic.pts,pic.time_base=n,Fraction(1,RATE)
        stream.mux(self.video.encode(pic))
        row=np.ascontiguousarray(sig.reshape(1,-1) if self.master else sig.T)
        af=av.AudioFrame.from_ndarray(row,format='flt' if self.master else 'fltp',layout='stereo')
        af.pts,af.time_base,af.sample_rate=n*1600,Fraction(1,48000),48000
        stream.mux(self.audio.encode(af))
    def finish(self):
        self.container.mux(self.video.encode(None))
        self.container.mux(self.audio.encode(None))
        self.container.close()
        self.tmp.replace(self.path)

def title(im,film,part,stage):
    d=ImageDraw.Draw(im)
    def write(x,y,txt,size,limit,bold=True,right=False):
        face=font(size*2,bold)
        if face.getlength(txt)>limit*2:
            face=font(int(size*4*limit/face.getlength(txt)),bold)
        d.text((x*2,y*2),txt,font=face,fill=12 if bold else 38,anchor='rm' if right else 'lm',stroke_width=3,stroke_fill=255)
    heading,source,top,low=part
    write(46,51,film,34,786)
    write(1034,51,f'{stage+1:02} / 10',24,157,False,True)
    write(46,114,heading,30,613)
    write(1034,114,source,25,355,False,True)
    write(46,1192,top,34,988)
    write(46,1243,low,34,988)


def pixels(img):
    full=av.VideoFrame.from_ndarray(np.asarray(img),format='gray')
    limited=av.VideoFrame(2160,3840,'yuv420p')
    limited.planes[0].update(img.point(LUT).tobytes())
    for plane in limited.planes[1:]:
        np.frombuffer(plane,dtype='u1').fill(128)
    half=limited.reformat(width=1080,height=1920,interpolation='BICUBIC')
    return full,limited,half

def build(key,proof=False,trial=False):
    module=importlib.import_module('MathReels.'+key)
    name,heading,timeline=module.META
    assert len(timeline)==len(module.STARTS)==10
    model=module.make()
    draw=screen()
    cues=[(6*i,getattr(module,'SOURCES',[key]*10)[i]+'.py',a,a+7) for i,a in enumerate(module.STARTS)]
    panel=Panel(root,cues,'#161616',N,2,paper=True)
    state=np.zeros(5,complex)
    pcm=np.zeros((N*1600,2),'f')
    title_cache={}
    saved_panel=[None,None]
    def editor(n):
        idx=bisect_right(panel.times,n)-1
        lines=panel.pages[idx][3]
        row=(n-panel.times[idx])*len(lines)//(panel.times[idx+1]-panel.times[idx])
        key=(idx,lines[row])
        if saved_panel[0]!=key:
            saved_panel[:]=[key,panel.page(*key).convert('L')]
        im=saved_panel[1].copy()
        d=ImageDraw.Draw(im)
        d.text((72,1154),f'frame {n+1:04} / {N:04}',font=font(44),fill=67,anchor='lm')
        d.text((2080,1154),f'{n//1800:02}:{n//30%60:02}:{n%30:02}',font=font(44),fill=67,anchor='rm')
        d.rectangle((604,1150,1768,1158),fill=220)
        d.rectangle((604,1150,604+1164*(n+1)/N,1158),fill=22)
        return im
    def image(n):
        pos=model(n/30.)
        scene=draw(pos,n,getattr(module,'GAIN',1.),True,1400.)
        j=n//180
        if j not in title_cache:
            txt=Image.new('L',(2160,2616),255)
            title(txt,heading,timeline[j],j)
            title_cache[j]=(txt.crop((0,0,2160,280)),txt.crop((0,2302,2160,2616)))
        top,bottom=title_cache[j]
        scene.paste(top);scene.paste(bottom,(0,2302))
        if hasattr(module,'annotate'):module.annotate(scene,n/30.)
        sound(pcm,n,pos,state)
        if hasattr(module,"mechanism_sound"):module.mechanism_sound(pcm,n)
        if hasattr(module,'freq'):
            pitch=float(module.freq(n/30.))
            phase=np.arange(1600)+1600*n
            wave=np.sin(2*np.pi*pitch*phase/48000)
            env=np.minimum(1,np.minimum(phase%288000,(287999-phase%288000))/3200)
            pcm[1600*n:1600*(n+1)]+=(.034*env*wave)[:,None]
        im=Image.new('L',(2160,3840),255)
        im.paste(scene)
        im.paste(editor(n),(0,2616))
        return im
    if proof:
        for i in range(10):
            im=image(i*180+90)
            im.resize((486,864),Image.Resampling.LANCZOS).save(BASE/(name+f'-chapter{i}.png'))
        return
    if trial:name+='-trial'
    try:
        editions=[Edition(name,kind,'--cpu' not in sys.argv) for kind in ('master','uhd','hd')]
    except Exception as e:
        print('Hardware encoding unavailable, using x264',str(e),flush=True)
        editions=[Edition(name,kind,False) for kind in ('master','uhd','hd')]
    count=30 if trial else N
    start=time.monotonic()
    def encode(n,img):
        for out,pic in zip(editions,pixels(img)):
            out.send(n,pic,pcm[n*1600:(n+1)*1600])
    pool=ThreadPoolExecutor(1)
    previous=None
    for n in range(count):
        img=image(n)
        if n in (0,52,292,381,count-1):img.save(BASE/f'{name}-render-{n}.png',compress_level=1)
        if previous:previous.result()
        previous=pool.submit(encode,n,img)
        if n%60==0:print(name,n,count,round(time.monotonic()-start,1),flush=True)
    previous.result()
    pool.shutdown()
    for out in editions:out.finish()
    np.save(BASE/(name+'-pcm.npy'),pcm)
    print('Ready',name,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    for key in [x for x in sys.argv[1:] if x in KEYS] or list(KEYS):
        build(key,'--proof' in sys.argv,'--trial' in sys.argv)

