"""Numerical checks of the prior-knowledge results (section 6 of MATH_DIRECTIONS.md).
Two-prompt model, exact expected flow, REINFORCE weights h = sigma'.
K = u0 + s0/gamma is the knowledge metric; R = gamma*m/((1-m)|b|^2)."""
import numpy as np, itertools
from scipy.integrate import solve_ivp
sig=lambda z:1/(1+np.exp(-z)); h=lambda z:sig(z)*sig(-z)
def traj(g,m,u0,s0,T=1e13):
    b2=g*g+.25
    f=lambda t,y:[m*h(y[0])-(1-m)*h(y[1])*g, -m*g*h(y[0])+(1-m)*b2*h(y[1])]
    return solve_ivp(f,[0,T],[u0,s0],method='LSODA',rtol=1e-10,atol=1e-13,dense_output=False)
R=lambda g,m:g*m/((1-m)*(g*g+.25))
starts=[(u,s) for u in (-1,0,1,2,4) for s in (-2,0,1,2,4)]

print("A. L = gamma*u + s never decreases (all runs below):",end=' ')
ok=True
for g,m in itertools.product((0.3,0.7,0.9,1.5,2.0),(0.9,0.99)):
    for u0,s0 in starts:
        r=traj(g,m,u0,s0,1e8); L=g*r.y[0]+r.y[1]; ok&=bool((np.diff(L)>=-1e-7).all())
print(ok)

print("B. depth bound for gamma<1: v(t) <= max(v0, 0, gamma*(log 4R - K)/(1-gamma))")
viol=0;n=0;rows=[]
for g,m in itertools.product((0.3,0.5,0.7,0.9),(0.9,0.99)):
    for u0,s0 in starts:
        r=traj(g,m,u0,s0); vmax=(-r.y[1]).max(); K=u0+s0/g
        bound=max(-s0,0,g*(np.log(4*R(g,m))-K)/(1-g)); n+=1; viol+=vmax>bound+1e-6
        if (u0,s0)==(0,0): rows.append((g,m,vmax,bound))
print("   violations: %d of %d starts"%(viol,n))
for g,m,vmax,bound in rows: print("   uniform start gamma=%.1f m=%.2f: deepest v=%.2f (pB=%.1e), bound %.2f (pB>=%.1e)"%(g,m,vmax,sig(-vmax),bound,sig(-bound)))

print("C. protection for any gamma>0: if K >= max(0, log 4R) and s0>=0 then pB(t) >= 1/2 for all t")
viol=0;n=0;tight=[]
for g,m in itertools.product((0.5,0.9,1.5,2.0,3.0),(0.9,0.99)):
    need=max(0,np.log(4*R(g,m)))
    for u0 in (0,1,2,4,6,8):
        for s0 in (0,0.5,1,2,4,8):
            K=u0+s0/g
            r=traj(g,m,u0,s0); smin=r.y[1].min()
            if K>=need: n+=1; viol+=smin<-1e-6
            tight.append((g,m,K-need,smin>=-1e-6))
print("   violations: %d of %d starts that satisfy the condition"%(viol,n))
t=np.array([(x[2],x[3]) for x in tight]); below=t[t[:,0]<0]
print("   starts that miss the condition: %d, of which %d still stay above 1/2 (the condition is sufficient, not necessary)"%(len(below),int(below[:,1].sum())))
for lo,hi in ((-8,-4),(-4,-2),(-2,-1),(-1,0)):
    sel=below[(below[:,0]>=lo)&(below[:,0]<hi)]
    if len(sel): print("     K - log4R in [%d,%d): %d of %d stay above 1/2"%(lo,hi,int(sel[:,1].sum()),len(sel)))

print("D. collapse region for gamma>1: u,v>=0 and v-u >= D** is invariant and v grows without bound")
viol=0;n=0
for g,m in itertools.product((1.2,1.5,2.0,3.0),(0.9,0.99)):
    b2=g*g+.25
    Dss=max(np.log(4*(1-m)*(g-.5)**2/(m*(g-1))),np.log(4*(1-m)*b2/(m*g)),np.log(4*(1-m)*g/m),0)
    for u0 in (0,1,3):
        for extra in (0.0,1.0):
            v0=u0+Dss+extra; r=traj(g,m,u0,-v0); v=-r.y[1]; u=r.y[0]; n+=1
            viol+= not ((np.diff(v)>=-1e-7).all() and (v-u>=Dss-1e-6).all() and v[-1]>v0+5)
print("   violations: %d of %d starts on or inside the region"%(viol,n))

print("E. time for the minority to fall to 1/2 when the condition fails: T ~ (e^u0/m)*(e^(s0/gamma)-1)")
for g,m,u0,s0 in ((2.0,0.99,0,2),(2.0,0.99,0,4),(2.0,0.99,2,4),(2.0,0.99,4,4),(1.5,0.99,2,3),(3.0,0.9,1,6)):
    b2=g*g+.25
    f=lambda t,y:[m*h(y[0])-(1-m)*h(y[1])*g, -m*g*h(y[0])+(1-m)*b2*h(y[1])]
    ev=lambda t,y:y[1]; ev.terminal=True; ev.direction=-1
    r=solve_ivp(f,[0,1e15],[u0,s0],method='LSODA',rtol=1e-10,atol=1e-13,events=ev)
    T=r.t_events[0][0] if len(r.t_events[0]) else np.inf
    print("   gamma=%.1f m=%.2f u0=%d s0=%d: exact %.3g, formula %.3g"%(g,m,u0,s0,T,np.exp(u0)/m*(np.exp(s0/g)-1)))
