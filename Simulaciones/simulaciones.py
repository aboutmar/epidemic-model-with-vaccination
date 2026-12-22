"""Simulaciones y figuras del Proyecto de EDO (tema 1: modelo SIRV con vacunación).
Genera fig1.png, fig2.png, fig3.png. Requiere numpy, scipy y matplotlib."""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
beta=0.4; gam=1/21; d=1/(75*365); nu=1/31; alpha=0.9; theta=1/(5*365)
def Rs(sig,phi):
    R0=beta/(d+gam)
    Rv=R0*(d+theta+sig*phi-d*alpha*(1-sig))/(d+theta+phi)
    return R0,Rv
def ABC(sig,phi):
    A=-sig*beta**2*(d+nu+gam)/(d+nu)
    B=sig*beta**2-beta*(d+theta+sig*(d+gam+phi))-beta*gam/(d+nu)*(d+theta+sig*phi)
    C=(d+theta+sig*phi-d*alpha*(1-sig))*beta-(d+gam)*(d+theta+phi)
    return A,B,C
def roots(sig,phi):
    A,B,C=ABC(sig,phi); D=B*B-4*A*C
    if D<0: return []
    r=sorted([(-B+np.sqrt(D))/(2*A),(-B-np.sqrt(D))/(2*A)])
    return [x for x in r if 0<x<=1]

import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
BL="#1f5fa8"; RD="#c0392b"; GR="#7f8c8d"
# ---------- Fig 1 bifurcation
fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for a,phi,ttl in ((ax[0],0.2,"(a) φ = 0,2 → bifurcación hacia adelante"),(ax[1],0.05,"(b) φ = 0,05 → bifurcación hacia atrás")):
    ss=np.linspace(0.0005,0.22,4000); rv=[];hi=[];lo=[]
    for s in ss:
        r=roots(s,phi); rv.append(Rs(s,phi)[1])
        hi.append(max(r) if r else np.nan); lo.append(min(r) if len(r)==2 else np.nan)
    rv=np.array(rv);hi=np.array(hi);lo=np.array(lo)
    a.plot(rv,hi,color=RD,lw=2.2,label="EEP estable (X⁺)")
    a.plot(rv,lo,color=GR,lw=2,ls="--",label="EEP inestable (X⁻)")
    a.plot([0.3,1],[0,0],color=BL,lw=2.2,label="DFE estable (X₀)")
    a.plot([1,2.0],[0,0],color=BL,lw=2,ls="--",label="DFE inestable")
    a.axvline(1,color="k",lw=.6,ls=":")
    a.set_xlim(0.3,2.0); a.set_ylim(-0.01,0.34); a.set_xlabel("Rvac"); a.set_title(ttl,fontsize=10.5,loc="left")
    if phi==0.05:
        sc=0.08913055; Rc=Rs(sc,phi)[1]
        a.axvspan(Rc,1,color="#f5b7b1",alpha=.35,lw=0)
        a.axvline(Rc,color="k",lw=.6,ls=":")
        a.annotate(f"Rc ≈ {Rc:.3f}".replace(".",","),xy=(Rc,0.11),xytext=(0.36,0.2),arrowprops=dict(arrowstyle="->",lw=.8),fontsize=9)
        a.text((Rc+1)/2,0.31,"biestabilidad",ha="center",fontsize=9,color=RD)
        s=0.1; a.plot([Rs(s,phi)[1]],[0.19147],"o",color="k",ms=4); a.plot([Rs(s,phi)[1]],[0.02489],"o",color="k",ms=4)
        a.annotate("σ = 0,1\nRvac = 0,922",xy=(Rs(s,phi)[1],0.19147),xytext=(1.08,0.12),arrowprops=dict(arrowstyle="->",lw=.8),fontsize=9)
    else:
        a.text(1.02,0.012,"Rc = 1",fontsize=9,ha="left",va="bottom")
    a.set_ylabel("Prevalencia endémica I*") if phi==0.2 else None
ax[0].legend(frameon=False,fontsize=8.5,loc="upper left")
plt.tight_layout(); plt.savefig("fig1.png",dpi=200); plt.close()
# ---------- Fig 2 time series bistability
sig,phi=0.1,0.05
S0=(theta+d*(1-alpha))/(d+theta+phi)
def rhs(t,y):
    S,I,R=y
    return [(1-alpha)*d-d*S-beta*S*I-phi*S+theta*(1-S-I-R)+nu*R,
            beta*S*I+sig*beta*(1-S-I-R)*I-(d+gam)*I, gam*I-(d+nu)*R]
T=4000; t=np.linspace(0,T,2001)
fig,ax=plt.subplots(1,2,figsize=(10,4),gridspec_kw={"width_ratios":[1.5,1]})
I0s=[0.005,0.02,0.035,0.0389,0.040,0.06,0.10,0.20]
for I0 in I0s:
    sol=solve_ivp(rhs,[0,T],[S0-I0,I0,0],t_eval=t,rtol=1e-10,atol=1e-14,method="LSODA")
    I=sol.y[1]; endem=I[-1]>1e-3
    ax[0].plot(t/365,I,color=RD if endem else BL,lw=1.6,alpha=.9)
ax[0].axhline(0.19147,color=RD,ls=":",lw=1); ax[0].axhline(0.02489,color=GR,ls="--",lw=1)
ax[0].text(T/365*0.98,0.197,"I* = 0,191 (X⁺, estable)",ha="right",fontsize=8.5,color=RD)
ax[0].text(T/365*0.98,0.031,"I = 0,025 (X⁻, inestable)",ha="right",fontsize=8.5,color=GR)
ax[0].set_xlabel("tiempo (años)"); ax[0].set_ylabel("fracción de infectados I(t)")
ax[0].set_title("(a) Trayectorias para distintos I(0)",fontsize=10.5,loc="left"); ax[0].set_ylim(0,0.22)
ax[0].text(9.2,0.075,"→ X⁺\n(endemia)",color=RD,fontsize=9,ha="right"); ax[0].text(9.2,0.003,"→ X₀ (erradicación)",color=BL,fontsize=9,ha="right",va="bottom")
I0g=np.concatenate([np.linspace(0.001,0.037,12),np.linspace(0.037,0.041,60),np.linspace(0.041,0.12,40)]); fin=[]
for I0 in I0g:
    sol=solve_ivp(rhs,[0,40000],[S0-I0,I0,0],rtol=1e-9,atol=1e-14,method="LSODA"); fin.append(sol.y[1,-1])
ax[1].plot(I0g*100,np.array(fin)*100,color="k",lw=1.8)
ax[1].axvline(3.91,color=GR,ls="--",lw=1); ax[1].text(4.2,10,"umbral\nI(0) ≈ 3,91 %",fontsize=9,color=GR)
ax[1].set_xlabel("I(0) (%)"); ax[1].set_ylabel("I(∞) (%)"); ax[1].set_title("(b) Estado final según I(0)",fontsize=10.5,loc="left")
plt.tight_layout(); plt.savefig("fig2.png",dpi=200); plt.close()
# ---------- Fig 3 parameter plane
phis=np.linspace(0.01,0.2,400)
s1=[brentq(lambda s:ABC(s,p)[2],0.001,0.5) for p in phis]
def scrit(p,s1p):
    f=lambda s:(lambda A,B,C:B*B-4*A*C)(*ABC(s,p))
    ss=np.linspace(0.0005,s1p,3000); v=[f(s) for s in ss]; out=None
    for i in range(len(ss)-1):
        if v[i]*v[i+1]<0 and ABC(ss[i],p)[1]>0: out=brentq(f,ss[i],ss[i+1])
    return out
sc=[scrit(p,s) for p,s in zip(phis,s1)]
e1=np.array([100*(1-s) for s in s1]); ec=np.array([np.nan if s is None else 100*(1-s) for s in sc],dtype=float)
# phi* where backward disappears
ph_star=None
for p,c in zip(phis,sc):
    if c is None: ph_star=p;break
print("phi* approx",ph_star)
fig,ax=plt.subplots(figsize=(7.5,4.6))
ax.fill_betweenx(phis,0,e1,color="#f5b7b1",alpha=.6,lw=0)   # endemic (low efficacy)
ec_f=np.where(np.isnan(ec),e1,ec)
ax.fill_betweenx(phis,e1,ec_f,color="#f9e0a6",alpha=.9,lw=0) # bistable
ax.fill_betweenx(phis,ec_f,100,color="#cfe3f5",alpha=.8,lw=0)
ax.plot(e1,phis,color=RD,lw=1.8); ax.plot(ec_f,phis,color=BL,lw=1.8)
ax.axvline(100*(1-1/(beta/(d+gam))),color="k",lw=.8,ls=":"); ax.text(88.0,0.195,"1 − 1/R₀ = 88,1 %",rotation=90,fontsize=8.5,va="top",ha="right")
ax.plot([90],[0.05],"o",color="k",ms=6); ax.annotate("σ = 0,1; φ = 0,05\n(Rvac = 0,92 < 1, pero hay endemia posible)",xy=(90,0.05),xytext=(91.6,0.085),arrowprops=dict(arrowstyle="->",lw=.8),fontsize=8.5)
ax.text(87.0,0.12,"Rvac > 1\nendemia",fontsize=10,color=RD,ha="center")
ax.text(93.0,0.0215,"biestabilidad",fontsize=9.5,color="#9a6b00",ha="center")
ax.text(95.5,0.12,"erradicación\ngarantizada",fontsize=10.5,color=BL,ha="center")
ax.set_xlim(86,98); ax.set_ylim(0.01,0.2); ax.set_xlabel("eficacia de la vacuna 1 − σ (%)"); ax.set_ylabel("tasa de vacunación φ (1/día)")
ax.set_title("Regiones de comportamiento en el plano (eficacia, φ)",fontsize=10.5,loc="left")
plt.tight_layout(); plt.savefig("fig3.png",dpi=200); plt.close()
