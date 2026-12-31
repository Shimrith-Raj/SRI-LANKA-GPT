"""Original lo-fi beat, synthesised here (no samples, no licence needed) -> build/beat.wav"""
import numpy as np,wave,json,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sr=44100;dur=json.load(open('build/timing.json'))['dur'];n=int(dur*sr);L=np.zeros(n+sr*4);R=L.copy();rg=np.random.default_rng(7);b=60/80
def add(x,t,g=1,pan=0):
    a=int(t*sr)
    if a>=n:return
    x=x[:len(L)-a];L[a:a+len(x)]+=x*g*(1-pan*.5);R[a:a+len(x)]+=x*g*(1+pan*.5)
T=lambda d:np.arange(int(d*sr))/sr
def key(m,d):
    t=T(d);f=440*2**((m-69)/12)*(1+.0025*np.sin(2*np.pi*4.6*t));ph=2*np.pi*np.cumsum(np.broadcast_to(f,t.shape))/sr
    return (np.sin(ph+.9*np.exp(-t*5)*np.sin(2*ph))+.25*np.sin(2*ph)*np.exp(-t*3))*np.minimum(1,t/.012)*np.exp(-t*1.0)*np.minimum(1,(d-t)/.15)
kick=lambda:np.sin(2*np.pi*np.cumsum(46+75*np.exp(-T(.35)*30))/sr)*np.exp(-T(.35)*10)
def noise(d,k,lo):
    x=rg.standard_normal(int(d*sr));f=np.fft.rfft(x);q=np.fft.rfftfreq(len(x),1/sr);f*=1/(1+(lo/np.maximum(q,1))**4)/(1+(q/7500)**4);x=np.fft.irfft(f,len(x));return x/abs(x).max()*np.exp(-T(d)[:len(x)]*k)
CH=[(50,[65,69,72,76]),(55,[65,69,71,76]),(48,[64,67,71,74]),(45,[64,67,72,76])];bar=0
while bar*4*b<dur:
    t0=bar*4*b;r,c=CH[bar%4]
    for j,m in enumerate(c): add(key(m,3.6*b),t0+j*.018,.11,(j-1.5)*.3);add(key(m,1.2*b),t0+2.5*b+j*.012,.06,(1.5-j)*.3)
    for s in(0,1.5,2.5): add(key(r-12,1.3*b),t0+s*b,.3)
    if bar>0 or dur<20:
        for s in(0,1.75,2.5): add(kick(),t0+s*b,.62)
        for s in(1,3): add(noise(.22,20,900)+.4*np.sin(2*np.pi*190*T(.22))*np.exp(-T(.22)*28),t0+s*b+.012,.3)
    for s in range(8): add(noise(.06,75,5000),t0+s*b/2+(b*.09 if s%2 else 0),.1 if s%2 else .06,.4)
    if bar%2: 
        for j,m in enumerate([c[3]+12,c[2]+12,c[1]+12]): add(key(m,.9*b),t0+(1+j*.75)*b,.05,.5-j*.4)
    bar+=1
x=np.stack([L,R])[:,:n];x+=rg.standard_normal(x.shape)*.0012
f=np.minimum(1,np.minimum(np.arange(n)/(.05*sr),(n-np.arange(n))/(1.5*sr)));x*=f;x=np.tanh(x*1.3);x/=abs(x).max()
w=wave.open('build/beat.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((x.T*32000).astype('<i2').tobytes())
