import numpy as np, itertools, math
from scipy.integrate import solve_ivp
sig=lambda z:1/(1+np.exp(-z))
dsig=lambda z:sig(z)*sig(-z)

# ---- 1. W_G(p) closed form (Bernstein polynomial) vs brute-force enumeration of GRPO advantages
def W_closed(G,p):
    return sum(math.comb(G,k)*math.sqrt(k*(G-k))*p**(k-1)*(1-p)**(G-k-1) for k in range(1,G))/G
def W_brute(G,p):
    # E[ (1/G) sum_i A_i * s_i ] where grad log pi = (1/p) gradp if correct, -(1/(1-p)) gradp if wrong
    tot=0
    for r in itertools.product([0,1],repeat=G):
        r=np.array(r,float); pr=np.prod(np.where(r==1,p,1-p)); sd=r.std()
        if sd==0: continue
        A=(r-r.mean())/sd
        tot+=pr*np.mean(A*np.where(r==1,1/p,-1/(1-p)))
    return tot
for G in (2,4,8):
    for p in (0.01,0.3,0.9):
        assert abs(W_closed(G,p)-W_brute(G,p))<1e-9,(G,p)
print("1. W_G closed form matches enumeration; W_8(0)=",W_closed(8,1e-12),"sqrt(7)=",7**.5,
      " W_64(0.3)*sqrt(.21)=",W_closed(64,.3)*math.sqrt(.21))

# ---- two-prompt flow, REINFORCE (W=1): a=(1,0), b=(g,1/2)
def flow(g,m,beta=0.0,kl=None,uref=0.0,sref=0.0):
    b2=g*g+.25
    def hA(u):
        h=dsig(u)
        if kl=='fwd': h=h+beta*(sig(uref)-sig(u))
        if kl=='rev': h=h-beta*dsig(u)*(u-uref)
        return h
    def hB(s):
        h=dsig(s)
        if kl=='fwd': h=h+beta*(sig(sref)-sig(s))
        if kl=='rev': h=h-beta*dsig(s)*(s-sref)
        return h
    def f(t,y):
        u,s=y; return [m*hA(u)-(1-m)*hB(s)*g, -m*hA(u)*g+(1-m)*hB(s)*b2]
    return f
def run(f,y0,T):
    ev=lambda t,y:y[1]; ev.terminal=True; ev.direction=1
    return solve_ivp(f,[0,T],y0,method='LSODA',rtol=1e-9,atol=1e-12,events=ev)

# ---- 2. direction of divergence on the collapsed branch: w -> log(t) * a, i.e. v - g*u -> const
g,m=2.0,0.9
r=solve_ivp(flow(g,m),[0,1e12],[0,0],method='LSODA',rtol=1e-10,atol=1e-13,t_eval=[1e4,1e6,1e8,1e10,1e12])
print("2. gamma=2 collapsed branch: t, u, v, v-gamma*u, log10 pB*t^gamma:")
for t,u,s in zip(r.t,*r.y): print("   %.0e u=%.3f v=%.3f v-g*u=%.4f  %.3f"%(t,u,-s,-s-g*u,np.log10(sig(s))+g*np.log10(t)))

# ---- 3. escape time below the threshold: t_esc ~ rho_init^(1/(1-gamma)) at fixed u0
print("3. escape time from the tail, start u0=6, v0=u0+delta (m=0.9):")
for g in (0.5,0.8):
    ts=[]
    ds=[2,3,4,5] if g==0.5 else [1,1.5,2,2.5]
    for d in ds:
        rr=run(flow(g,m),[6.0,-(6.0+d)],1e30); ts.append(rr.t_events[0][0])
    sl=np.polyfit(ds,np.log(ts),1)[0]
    print("   gamma=%.1f  t_esc=%s  slope dlog t/d delta=%.3f  predicted 1/(1-gamma)=%.3f"%(g,["%.2e"%t for t in ts],sl,1/(1-g)))

# ---- 4. revival from a collapsed state at gamma=2 (collapsed branch exists): forward vs reverse KL
print("4. revival from u0=8, v0=16 (pB=1e-7), gamma=2, m=0.99, ref at pA_ref=pB_ref=0.5:")
m=0.99
for kl,beta in (('fwd',1.0),('fwd',0.1),('rev',1.0),('rev',0.1),(None,0)):
    f=flow(2.0,m,beta,kl)
    rr=solve_ivp(f,[0,1e16],[8.0,-16.0],method='LSODA',rtol=1e-9,atol=1e-13,t_eval=[1e2,1e4,1e6,1e9,1e12,1e16])
    print("   %s beta=%s  pB at t=1e2,1e4,1e6,1e9,1e12,1e16: %s   final pA=%.4f"%(kl,beta,["%.1e"%sig(s) for s in rr.y[1]],sig(rr.y[0][-1])))
