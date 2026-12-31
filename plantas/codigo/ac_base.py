# Papel, manchas, trazos y pie en acuarela para toda la página. Uso: python fondo.py [carpeta]
import numpy as np, sys, os
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
OUT=sys.argv[1] if len(sys.argv)>1 else 'ac'; os.makedirs(OUT,exist_ok=True)
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
G=lambda m,s:gaussian_filter(m,s,mode='wrap')
class C:
    def __init__(s,w,h,dark,seed=0):
        s.w,s.h,s.dark,s.k=w,h,dark,seed*100
        s.Y,s.X=np.mgrid[0:h,0:w].astype(np.float32)
        s.pap=np.array([22,21,15] if dark else [253,250,240],np.float32)/255
        s.c=np.ones((h,w,3),np.float32)*s.pap
        s.n1=s.fbm(1.8,6,4,500);s.n2=s.fbm(1.5,6,5,220);s.n3=s.fbm(1.5,4,6,90);s.paper=.6*s.fbm(.6,2.2,1,22)+.4*s.fbm(1.0,5,2,60)
    def fbm(s,b,lo,seed,hi):
        r=np.random.default_rng(seed+s.k);n=np.fft.rfft2(r.standard_normal((s.h,s.w)))
        f=np.hypot(np.fft.fftfreq(s.h)[:,None],np.fft.rfftfreq(s.w)[None]);f[0,0]=1
        a=f**-b;a[f>1/lo]=0;a[f<1/hi]=0;a[0,0]=0;o=np.fft.irfft2(n*a,s=(s.h,s.w)).astype(np.float32);return o/(o.std()+1e-9)
    P=dict(ink=(.085,.08,.075),yel=(1,.80,.10),och=(.86,.52,.10),crim=(.80,.03,.22))
    D=dict(ink=(.93,.90,.79),yel=(1,.79,.13),och=(.90,.50,.12),crim=(.86,.07,.27))
    def glaze(s,d,c):
        d=np.clip(d,0,3)
        if not s.dark: s.c=s.c*np.array(s.P[c],np.float32)**d[...,None];return
        a=(1-np.exp(-1.25*d))[...,None];co=np.array(s.D[c],np.float32)
        if c=='yel': co=co*a+(1-a)*np.array((.80,.36,.06),np.float32)
        s.c=s.c*(1-a)+co*a
    def dy(s,y): return (s.Y-y+s.h/2)%s.h-s.h/2
    def dx(s,x): return (s.X-x+s.w/2)%s.w-s.w/2
    def moon(s,x,y,r,c):
        q=np.hypot(s.X-x,s.dy(y))+.5*s.n3;m=ss(r+.8,r-.8,q);e=m*np.clip(1-G(m,2.5),0,1)*2;l=((s.X-x)*.6+s.dy(y)*.8)/r
        s.c=s.c*(1-m[...,None])+s.pap*m[...,None]
        s.glaze((m*(.45+.45*ss(-.5,.9,l))+.45*e)*1.1,c);k=(m*(.75 if s.dark else .4)*ss(0,1,l))[...,None];s.c=s.c*(1-k)+np.array((.05,.045,.04),np.float32)*k
    def spiral(s,cx,cy,r,rot,flat,c1,c2,k,turn=3.6):
        t=np.radians(rot);x=s.X-cx;y=s.dy(cy);xr=x*np.cos(t)+y*np.sin(t);yr=(-x*np.sin(t)+y*np.cos(t))/flat
        rr=np.hypot(xr,yr)/r;th=np.arctan2(yr,xr);a=np.cos(2*(th-turn*np.log(rr+.08))+.35*s.n3)
        env=np.exp(-(rr*1.55)**2)*ss(1.5,.9,rr);a=ss(-.2,.9,a+.25*s.n3)*env*(1-np.exp(-(rr/.13)**2))
        s.glaze(k*1.7*a*(1+.35*s.n3)*(1-.15*s.paper),c1);s.glaze(k*.7*np.exp(-(rr*1.9)**2)*(1+.3*s.n2),c2)
    def spat(s,n,x0,x1,rad,c,k,seed,mask=None):
        r=np.random.default_rng(seed+s.k);im=Image.new('L',(s.w,s.h));d=ImageDraw.Draw(im)
        for _ in range(n):
            x=x0+(x1-x0)*r.uniform()**1.6;y=r.uniform(12,s.h-12);q=min(rad*r.pareto(2.2)*.55+rad*.35,rad*3.2);e=r.uniform(.8,1.2)
            d.ellipse([x-q*e,y-q,x+q*e,y+q],fill=int(r.uniform(120,255)))
        m=G(np.asarray(im,np.float32)/255,.5);s.glaze(m*k*(1.2+.4*s.n2)*(1 if mask is None else mask),c)
    def cloud(s,m,k=1.0):
        # yellow wash with ochre and crimson bleeding in, pigment pooled at the rim
        e=m*np.clip(1-G(m,7),0,1)*2;g=1-.12*s.paper
        s.glaze(k*(m*(.50+.20*s.n2)+.32*e*(.6+.5*np.clip(s.n2,-1,1)))*g,'yel')
        b=np.clip(.25+.6*s.fbm(1.9,8,60,300),0,1.1)*G(m,9);s.glaze(k*.38*b*g,'och')
        b=np.clip(s.fbm(1.9,8,61,280)*.65-.05,0,1.2)*ss(.1,.95,G(m,10));s.glaze(k*.50*b*g,'crim')
    def rgba(s,cut=None):
        c=np.clip(s.c,0,1);p=s.pap;d=c-p
        a=np.max(np.where(d<0,-d/p,d/(1-p)),axis=2);a=np.where(a<.012,0,a);A=a[...,None]
        rgb=np.clip(np.where(A>0,p+d/np.maximum(A,1e-3),p),0,1)
        if cut is not None:a=a*cut
        return Image.fromarray((np.dstack([rgb,np.clip(a,0,1)])*255+.5).astype(np.uint8),'RGBA')
def save(im,n,q=72): im.save(f'{OUT}/{n}.webp',quality=q,method=6,alpha_quality=45 if q<60 else 80)
