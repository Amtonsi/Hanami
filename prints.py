"""Encode from native 2160x3840 frames. No previous MP4 is used as an input."""
import av, time
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from show import BASE, OUT, Panel
from PIL import Image
import numpy as np

class Print:
    def __init__(self,name,kind,audio):
        self.master=kind=='master'
        self.small=kind in ('small','mobile')
        self.size=(486,864) if kind=='mobile' else (1080,1920)
        suffix={'mobile':'-Mobile-Code.mp4','master':'-4K-Master.mkv','small':'-Code.mp4','4k':'-4K-Code.mp4'}[kind]
        self.path=OUT/(name+suffix)
        self.tmp=BASE/(name+'-temp'+suffix)
        self.out=av.open(str(self.tmp),'w',options={} if self.master else {'movflags':'+faststart','movie_timescale':'48000'})
        self.s=self.out.add_stream('libx264rgb' if self.master else 'libx264',rate=30)
        c=self.s.codec_context
        c.width,c.height=self.size if self.small else (2160,3840)
        c.pix_fmt='rgb24' if self.master else 'yuv420p'
        if self.master:
            c.options={'preset':'ultrafast','qp':'0','threads':'2','g':'60'}
        else:
            c.colorspace=c.color_trc=c.color_primaries=1
            c.options={'preset':'veryfast','crf':'9','threads':'3' if self.small else '5','g':'60','x264-params':'aq-mode=3:deblock=-1,-1'}
        self.samples=audio
        if audio is not None:
            self.a=self.out.add_stream('pcm_f32le' if self.master else 'aac',rate=48000)
            self.a.codec_context.layout='stereo'
            if not self.master:self.a.codec_context.bit_rate=256000
    def send(self,n,im):
        if self.small:
            im=im.resize(self.size,Image.Resampling.LANCZOS)
        pic=av.VideoFrame.from_image(im)
        if not self.master:pic=pic.reformat(format='yuv420p',dst_colorspace='ITU709')
        pic.pts,pic.time_base=n,Fraction(1,30)
        self.out.mux(self.s.encode(pic))
        if self.samples is not None:
            samples=self.samples[n*1600:(n+1)*1600]
            pcm=np.ascontiguousarray(samples.reshape(1,-1) if self.master else samples.T)
            af=av.AudioFrame.from_ndarray(pcm,format='flt' if self.master else 'fltp',layout='stereo')
            af.pts,af.time_base,af.sample_rate=n*1600,Fraction(1,48000),48000
            self.out.mux(self.a.encode(af))
    def finish(self):
        self.out.mux(self.s.encode(None))
        if self.samples is not None:self.out.mux(self.a.encode(None))
        self.out.close()
        self.tmp.replace(self.path)

def films(name,frames,folder,cues,count,accent,y,samples=None,lossless=False,mobile=False,paper=False):
    start=time.monotonic()
    panel=Panel(folder,cues,accent,count,2,paper=True) if paper else Panel(folder,cues,accent,count,2)
    editions=[Print(name,k,samples) for k in (['master','4k','small'] if lossless else ['4k','small'])]
    if mobile:editions.append(Print(name,"mobile",samples))
    pending=[]
    with ThreadPoolExecutor(max_workers=len(editions)) as executor:
        for n,im in enumerate(frames):
            assert im.size==(2160,3840)
            im.paste(im.crop((0,2*y,2160,2*y+2616)),(0,0))
            im.paste(panel.draw(n),(0,2616))
            if n in (0,52,292,381,count-1):
                im.save(BASE/f'{name}-render-{n}.png',compress_level=1)
            for job in pending:job.result()
            pending=[executor.submit(ed.send,n,im) for ed in editions]
            if n%30==0:print(n,count,round(time.monotonic()-start,1),flush=True)
        for job in pending:job.result()
        assert n+1==count
    for ed in editions:ed.finish()
    print('Ready',name,time.monotonic()-start,flush=True)
