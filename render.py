import time,argparse
from output import export
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--music')
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--night',action='store_true')
    p.add_argument('--poster',action='store_true')
    a=p.parse_args()
    t=time.time()
    def report(n):
        if n%50==1 or n==900:print(n,round(time.time()-t,1),flush=True)
    export(a.output,a.night,a.music,a.start,report,a.poster)
