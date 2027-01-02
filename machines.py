"""Two 30-second cutaway animations. Labels follow the physical process."""
import sys,importlib
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from show import BASE,Panel
from prints import films
from MathReels.display import screen,root,font,sound

SCRIPT = {'fusion': ('Tokamak',
            'Термоядерный реактор',
            0.64,
            [('Соленоид', 'Меняющееся поле центральной катушки', 'наводит ток в плазме.'),
             ('Вакуумная камера',
              'Секторы образуют герметичное кольцо.',
              'Из камеры откачивают воздух.'),
             ('Защита стенок',
              'Бланкет принимает энергию нейтронов.',
              'Дивертор отводит тепло и примеси.'),
             ('Тороидальное поле',
              'Магниты создают поле вдоль кольца.',
              'Заряды спирально огибают силовые линии.'),
             ('Полоидальные катушки',
              'Внешние катушки задают форму плазмы.',
              'Криостат изолирует холодные магниты.'),
             ('Нагрев',
              'Ток, радиоволны и пучки нейтральных атомов',
              'нагревают плазму до 150 миллионов °C.'),
             ('Удержание',
              'Поля катушек и тока плазмы складываются.',
              'Силовые линии закручиваются в спираль.'),
             ('Синтез',
              'Ядра дейтерия и трития сливаются.',
              'Ядро гелия остаётся и нагревает плазму.'),
             ('Перенос энергии',
              'Нейтрон без заряда покидает плазму.',
              'Он уносит около 80 % энергии реакции.'),
             ('Отвод тепла', 'Вода уносит тепло из бланкета.', 'На ITER это тепло рассеивают.')])}

def label(img,name,step,formula,stage):
    d=ImageDraw.Draw(img)
    def ink(x,y,text,size=27,strong=False,right=False,width=980,math=False):
        if 'ṁ' in text:math=False
        face=font(2*size,strong,math)
        if face.getlength(text)>width*2:
            face=font(int(size*4*width/face.getlength(text)),strong,math)
        v=12 if strong else 37
        d.text((2*x,2*y),text,font=face,fill=v,
               anchor='rm' if right else 'lm',stroke_width=3,stroke_fill=255)
    title,a,b=step
    ink(46,51,name,32,True,width=630)
    ink(1034,51,f'{stage+1:02} / 10',24,right=True)
    ink(46,113,title,29,True,width=588)
    ink(1034,113,formula,26,right=True,width=370,math=True)
    ink(46,1194,a,30,True)
    ink(46,1244,b,30,True)

def build(key,proof=False):
    name,title,gain,steps=SCRIPT[key]
    draw=screen()
    frame=importlib.import_module('MathReels.'+key).make()
    samples=np.zeros((900*1600,2),'f')
    state=np.zeros(5,dtype=complex)
    def picture(n):
        pts,formula,*_=frame(n/30.)
        exposure=np.interp(n,[0,110,245,360,518,682,899],[4.8,3.4,2.9,2.25,2.4,1.88,1.72]) if key=="fusion" else .59
        # Keep the entire viewport in the white region, including the corners.
        img=draw(pts,n,exposure*1.14,True,1400.)
        label(img,title,steps[n//90],formula,n//90)
        sound(samples,n,pts,state)
        return img
    cues=importlib.import_module('MathReels.'+key+'_cues').CUES
    if proof:
        panel=Panel(root,cues,'#111317',900,2,paper=True)
        for n in (0,135,360,659,899):
            im=Image.new('RGB',(2160,3840),'white')
            im.paste(picture(n))
            im.paste(panel.draw(n),(0,2616))
            im.resize((648,1152),Image.Resampling.LANCZOS).save(BASE/f'{name}-paper-{n}.png')
        return
    def frames():
        for n in range(900):
            img=Image.new('RGB',(2160,3840))
            img.paste(picture(n))
            yield img
    films(name,frames(),root,cues,900,'#111317',0,samples,lossless=True,paper=True)
    np.save(BASE/(name+'-pcm.npy'),samples)

if __name__=='__main__':
    for key in [x for x in sys.argv[1:] if x in SCRIPT] or list(SCRIPT):
        build(key,'--proof' in sys.argv)


