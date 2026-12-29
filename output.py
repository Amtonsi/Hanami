from pathlib import Path
from fractions import Fraction
import os
import time
import uuid
import av
import numpy as np
from panel import frame

def soundtrack(path,start):
    rate=48000
    need=rate*30
    if start<0:raise ValueError('Начало фрагмента должно быть не меньше нуля')
    offset=round(start*rate)
    with av.open(str(path)) as src:
        if not src.streams.audio:raise ValueError('Нет аудиодорожки')
        convert=av.AudioResampler(format='fltp',layout='stereo',rate=rate)
        blocks=[]
        total=0
        for f in src.decode(audio=0):
            for part in convert.resample(f):
                if total+part.samples>offset:
                    blocks.append(part.to_ndarray()[:,max(0,offset-total):])
                total+=part.samples
            if total>=offset+need:break
        if not blocks:raise ValueError('Фрагмент за пределами записи')
    samples=np.concatenate(blocks,axis=1)[:,:need].copy()
    if samples.shape[1]<need-rate//10:raise ValueError('От выбранной точки до конца трека меньше 30 секунд')
    if samples.shape[1]<need:samples=np.pad(samples,((0,0),(0,need-samples.shape[1])))
    samples[:,:12000]*=np.linspace(0,1,12000)
    samples[:,-48000:]*=np.linspace(1,0,48000)
    samples*=min(1.,.88/max(.001,float(np.max(np.abs(samples)))))
    return samples

def export(path,night=False,music=None,start=0,progress=None,preview=False):
    path=Path(path)
    temporary=path.with_name('.'+uuid.uuid4().hex+'.mp4')
    if path.exists():raise FileExistsError('Укажите новое имя файла')
    audio=soundtrack(music,start) if music else None
    try:
        with av.open(str(temporary),'w',options={'movflags':'+faststart'}) as mux:
            video=mux.add_stream('libx264',rate=30)
            video.width,video.height,video.pix_fmt=1080,1920,'yuv420p'
            video.options={'preset':'veryfast','crf':'15','threads':'5','g':'60'}
            video.codec_context.colorspace=1
            video.codec_context.color_trc=1
            video.codec_context.color_primaries=1
            if audio is not None:
                track=mux.add_stream('aac',rate=48000)
                track.layout='stereo'
                track.bit_rate=256000
            for n in range(900):
                pic=frame(n,night)
                if preview and n==744:pic.save(path.with_suffix('.png'))
                f=av.VideoFrame.from_image(pic).reformat(format='yuv420p',dst_colorspace='ITU709')
                f.time_base=Fraction(1,30)
                f.pts=n
                mux.mux(video.encode(f))
                if audio is not None:
                    chunk=np.ascontiguousarray(audio[:,n*1600:(n+1)*1600])
                    af=av.AudioFrame.from_ndarray(chunk,format='fltp',layout='stereo')
                    af.sample_rate=48000
                    af.pts=n*1600
                    af.time_base=Fraction(1,48000)
                    mux.mux(track.encode(af))
                if progress and (n%10==0 or n==899):progress(n+1)
            mux.mux(video.encode(None))
            if audio is not None:mux.mux(track.encode(None))
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
