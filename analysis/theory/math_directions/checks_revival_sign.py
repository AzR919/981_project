import numpy as np
from scipy.integrate import solve_ivp
sig=lambda z:1/(1+np.exp(-z)); dsig=lambda z:sig(z)*sig(-z)
def flow(g,m,beta,kl):
    b2=g*g+.25
    def h(z):
        x=dsig(z)
        if kl=='fwd': x=x+beta*(0.5-sig(z))
        if kl=='rev': x=x-beta*dsig(z)*z
        return x
    return lambda t,y:[m*h(y[0])-(1-m)*h(y[1])*g, -m*h(y[0])*g+(1-m)*h(y[1])*b2]
print("5. time for pB to reach 0.25 from a symmetric collapsed state u0=v0=d (gamma=2, m=0.99, beta=1):")
for kl in ('fwd','rev'):
    out=[]
    for d in (8,12,16,20):
        ev=lambda t,y:sig(y[1])-0.25; ev.terminal=True
        r=solve_ivp(flow(2.0,0.99,1.0,kl),[0,1e40],[float(d),-float(d)],method='LSODA',rtol=1e-9,atol=1e-14,events=ev)
        out.append(r.t_events[0][0] if len(r.t_events[0]) else np.inf)
    print("   %s: d=8,12,16,20 ->"%kl,["%.3g"%t for t in out], " ratios per +4:",["%.2f"%(out[i+1]/out[i]) for i in range(3)], "(e^4=54.6)")

# 6. sign descent (Adam-like): w += lr*sign(grad), REINFORCE weights, from the uniform start
print("6. sign descent from w=0, m=0.9, lr=1e-3, 200k steps: final pB by gamma")
for g in (0.4,0.6,1.0,1.3,1.45,1.55,1.7,2.0):
    w=np.zeros(2); a=np.array([1.,0.]); b=np.array([g,.5]); m=0.9; lo=1.0
    for t in range(200000):
        u=w@a; s=-(w@b)
        grad=m*dsig(u)*a-(1-m)*dsig(s)*b
        w+=1e-3*np.sign(grad); lo=min(lo,sig(-(w@b)))
    print("   gamma=%.2f  pA=%.3f  pB=%.3g  lowest pB=%.3g"%(g,sig(w@a),sig(-(w@b)),lo))
