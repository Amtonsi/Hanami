from paint import *
import re
from bisect import bisect_right
source=Path(__file__).with_name('garden.py').read_text(encoding='utf-8-sig').splitlines()
shader_lines=Path(__file__).with_name('tree.vert').read_text(encoding='utf-8-sig').splitlines()
phases=[
    (0.,'old_tree','growing trunk','base=','leaders='),
    (2.8,'limb','growing branches','length=np','return line'),
    (6.7,'sprig','branching','turn=sign','sprig(end'),
    (8.9,'blossom_cloud','forming buds','count=int','dz=r'),
    (12.6,'blossom_cloud','blooming','light=(.16','tint=['),
    (16.4,'blossom_cloud','releasing petals','release=rng','release,(x'),
    (20.9,'main','petals falling','float a=max','s*=1.+'),
    (26.1,'main','rendering','rot+=5.','gl_Position=vec4(p.xy')]
def line_number(lines,fragment):
    return next(i for i,line in enumerate(lines) if fragment in line)
face=font(23)
small=font(20)
info=font(21)
header=font(24)

def rgb(c,g):
    return tuple(round(6+(v-6)*g) for v in c)
def code_line(d,txt,y,g):
    x=112
    step=min(14,942/max(len(txt),1))
    use=font(int(step/.56)) if step<13.8 else face
    for word in re.findall(r'#.*|".*?"|\w+|\s+|.',txt):
        color=(185,201,208)
        if word.startswith('#') or '"""' in txt:color=(133,146,161)
        elif word.startswith('"'):color=(157,205,161)
        elif word in ['def','class','for','as','if','in','return','is','from','not','import','None','self','else','and','True','False']:color=(185,164,224)
        elif word[0].isdigit():color=(161,220,190)
        elif word in ['=', '+','-','*','/','<','>']:color=(151,161,172)
        elif word[0].isalpha() and (word+'(' in txt or word in ('np','t','y','x')):color=(141,205,211)
        if word.strip():d.text((x,y),word,rgb(color,g),font=use,anchor='lm')
        x+=len(word)*step

track=[]
for start,fn,status,first,last in phases:
    lines=shader_lines if fn=='main' else source
    track.append((start,fn,status,lines,line_number(lines,first),line_number(lines,last)))
def make_panel(night):
    keep=(pts[:,9]>=5) if night else (pts[:,9]!=9)
    born=np.sort(pts[keep,8])
    base=(6,6,11)
    @lru_cache(16)
    def section(idx,no):
        start,name,status,lines,*_=track[idx]
        label='tree.vert' if name=='main' else 'garden.py'
        art=Image.new('RGB',(1080,612),base)
        d=ImageDraw.Draw(art)
        d.line((0,0,1080,0),(55,68,74),2)
        d.line((0,67,1080,67),(33,34,42),1)
        d.line((0,548,1080,548),(34,35,43),1)
        d.text((36,37),label,(190,197,210),font=header,anchor='lm')
        d.text((36+d.textlength(label,header),37),' > '+name+'()',(137,208,216),font=header,anchor='lm')
        d.text((1044,37),status,(144,213,172),font=info,anchor='rm')
        for a in range(-6,8):
            y=273+a*34
            m=no+a
            if m<1 or m>len(lines) or y<78:continue
            g=[1,.88,.75,.64,.51,.35,.15,.045][abs(a)]
            if a==0:
                d.rectangle((0,y-17,1079,y+16),(8,26,26))
                d.rectangle((0,y-17,4,y+16),(109,230,175))
            d.text((84,y),str(m),rgb((151,224,185) if a==0 else (104,108,129),g),font=small,anchor='rm')
            code_line(d,lines[m-1],y,g)
        return art
    def show(n):
        t=n/30

        idx=bisect_right([x[0] for x in track],t)-1
        start,name,status,lines,first,last=track[idx]
        end=track[idx+1][0] if idx+1<len(track) else 30
        no=first+1+int((last-first+1)*(t-start)/(end-start))
        while no>1 and len(lines[no-1].strip())<6:no-=1
        art=section(idx,no).copy()
        d=ImageDraw.Draw(art)
        x=1044-d.textlength(status,info)-23
        d.ellipse((x-7,30,x+7,44),rgb((110,224,172),.68+.32*math.cos(5*t)))
        x=113+14*len(lines[no-1])
        if x<1060 and n%24<16:d.rectangle((x,260,x+9,285),(119,214,174))
        d.text((36,581),f'frame {n+1:03}/900',(182,188,204),font=info,anchor='lm')
        m=round((n+1)/900*29)
        d.text((256,581),'['+'#'*m+'-'*(29-m)+']',(103,99,121),font=small,anchor='lm')
        d.text((256,581),'['+'#'*m,(170,145,216),font=small,anchor='lm')
        count=np.searchsorted(born,t-.2)
        d.text((1044,581),f'{count:,} / {len(born):,} glyphs',(194,198,212),font=info,anchor='rm')
        return art
    return show


panels=[make_panel(False),make_panel(True)]
def frame(n,night=False):
    im=Image.new('RGB',(1080,1920))
    im.paste(render(n/30,night))
    im.paste(panels[int(night)](n),(0,1308))
    return im
