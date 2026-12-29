"""Локальная студия анимации сакуры."""
from pathlib import Path
import sys, os, traceback, tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import ImageTk, Image
base='#101116'
ink='#f8f4f6'
gray='#b2b1bb'
pink='#ff94bb'
green='#86e0bf'
class StudioWindow:
    def __init__(self,root):
        self.root=root
        root.title('Hanami   /   Сакура')
        root.configure(bg=base)
        root.resizable(False,False)
        self.busy=self.cancel=False
        self.mode=tk.IntVar(value=1)
        self.seconds=tk.DoubleVar(value=24.8)
        self.audio=tk.StringVar()
        self.offset=tk.StringVar(value='0')
        self.status=tk.StringVar(value='Готово к экспорту')
        self.w=round(min(387,(root.winfo_screenheight()-160)*9/16))
        self.h=round(self.w*16/9)
        self.view=tk.Label(root,bg='#000000',bd=0)
        self.view.grid(row=0,column=0,padx=(22,0),pady=22)
        box=tk.Frame(root,bg=base,width=360)
        box.grid(row=0,column=1,padx=30,pady=18)
        def label(text,fg=gray,sz=10,bold=False,gap=0):
            tk.Label(box,text=text,bg=base,fg=fg,font=('Segoe UI',sz,'bold' if bold else 'normal')).pack(anchor='w',pady=(gap,2))
        def button(parent,text,callback,primary=False):
            return tk.Button(parent,text=text,command=callback,bg=pink if primary else '#252631',fg=base if primary else ink,activebackground=green,activeforeground=base,relief='flat',borderwidth=0,font=('Segoe UI',11,'bold'),cursor='hand2',padx=14,pady=8)
        label('H A N A M I',pink,21,True)
        label('Сакура   /   1080 × 1920   /   30 кадров/с   /   30 с',ink)
        label('Сцена',gap=14)
        line=tk.Frame(box,bg=base)
        line.pack(fill='x')
        for n,text in enumerate(('Красное солнце','Ночная сакура')):
            tk.Radiobutton(line,variable=self.mode,value=n,command=self.preview,indicatoron=0,selectcolor='#63354e',activebackground='#442738',bg='#252631',fg=ink,activeforeground=ink,relief='flat',bd=0,font=('Segoe UI',10),padx=12,pady=8,cursor='hand2',text=text).pack(side='left',expand=True,fill='x',padx=(0,2))
        self.position=tk.StringVar()
        tk.Label(box,bg=base,fg=gray,font=('Segoe UI',10),textvariable=self.position).pack(anchor='w',pady=(15,0))
        tk.Scale(box,from_=0,to=29.967,resolution=.03333,showvalue=False,variable=self.seconds,orient='horizontal',bg=base,troughcolor='#34343d',activebackground=pink,highlightthickness=0,bd=0,sliderlength=15,width=13,command=self.preview).pack(fill='x',pady=(5,7))
        label('Музыка',gap=6)
        audio=tk.Frame(box,bg=base)
        audio.pack(fill='x')
        self.track=tk.StringVar(value='Без музыки')
        button(audio,'Открыть',self.select).pack(side='left')
        tk.Label(audio,textvariable=self.track,width=23,anchor='w',bg=base,fg=ink,font=('Segoe UI',10)).pack(side='left',padx=7)
        button(audio,'×',self.clear).pack(side='right')
        row=tk.Frame(box,bg=base)
        row.pack(fill='x',pady=(12,19))
        tk.Label(row,text='Начало фрагмента, с',bg=base,fg=gray,font=('Segoe UI',10)).pack(side='left')
        tk.Entry(row,textvariable=self.offset,width=9,bg='#252631',fg=ink,insertbackground=ink,font=('Consolas',13),relief='flat',justify='center').pack(side='right',ipady=5)
        self.go=button(box,'Сохранить MP4',self.save,True)
        self.go.pack(fill='x')
        self.bar=ttk.Progressbar(box,maximum=900)
        self.bar.pack(fill='x',pady=(15,5))
        tk.Label(box,textvariable=self.status,bg=base,fg=green,font=('Segoe UI',10),wraplength=345).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.preview()
    def preview(self,*args):
        if self.busy:return
        n=min(round(30*self.seconds.get()),899)
        self.position.set(f'Просмотр     {n/30:.1f} с')
        photo=ImageTk.PhotoImage(frame(n,bool(self.mode.get())).resize((self.w,self.h),Image.Resampling.LANCZOS))
        self.view.configure(image=photo)
        self.view.image=photo
    def select(self):
        if self.busy:return
        name=filedialog.askopenfilename(filetypes=[('Звуковые файлы','*.mp3 *.m4a *.wav *.aac *.flac *.ogg'),('Все файлы','*.*')])
        if name:
            self.audio.set(name)
            self.track.set(Path(name).name[:23])
            self.offset.set('0')
    def clear(self):
        if not self.busy:
            self.audio.set('')
            self.track.set('Без музыки')
            self.offset.set('0')
    def close(self):
        if self.busy:self.cancel=True
        else:self.root.destroy()
    def progress(self,n):
        self.status.set(f'Кадр {n} из 900')
        self.bar['value']=n
        self.root.update()
        if self.cancel:raise InterruptedError
    def save(self):
        if self.busy:
            self.cancel=True
            return
        dest=filedialog.asksaveasfilename(defaultextension='.mp4',filetypes=[('Видео MP4','*.mp4')],initialfile='Hanami.mp4')
        if not dest:return
        self.cancel=False
        self.busy=True
        self.go.config(text='Остановить экспорт')
        try:
            export(dest,bool(self.mode.get()),self.audio.get(),float(self.offset.get().replace(',','.')),self.progress)
            self.status.set('Сохранено  ·  '+Path(dest).name)
        except InterruptedError:self.status.set('Экспорт остановлен')
        except Exception as e:
            self.status.set('Не удалось сохранить видео')
            messagebox.showerror('Hanami',str(e))
        finally:
            self.busy=False
            self.go.config(text='Сохранить MP4')
            self.preview()

if __name__=='__main__':
    test=len(sys.argv)>1 and sys.argv[1]=='--check'
    try:
        from output import frame,export,soundtrack
        root=tk.Tk()
        root.withdraw()
        window=StudioWindow(root)
        if test:
            window.mode.set(1)
            window.preview()
            root.update()
            import av
            assert av.codec.Codec('libx264','w') and av.codec.Codec('aac','w')
            if len(sys.argv)>3:assert soundtrack(sys.argv[3],0).shape==(2,1440000)
            Path(sys.argv[2]).write_text('GUI, two OpenGL scenes, AVC and AAC OK','utf8')
            root.destroy()
        else:
            root.deiconify()
            root.mainloop()
    except Exception:
        if test:Path(sys.argv[2]).write_text(traceback.format_exc(),'utf8')
        else:messagebox.showerror('Hanami',traceback.format_exc())
        sys.exit(1)
