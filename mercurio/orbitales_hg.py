# Bryan Cantero, 2026. Licencia MIT.
# pip install pyscf==2.15.1 basis-set-exchange==0.12 ; python orbitales_hg.py  (unos 2 minutos)
# Escribe orbitales-datos.js (lo que dibuja la página) y orbitales_hg.csv (la tabla).
# Orbitales del Hg con y sin relatividad (PySCF 2.15.1, basis-set-exchange 0.12)
import numpy as np, os, time, json
import basis_set_exchange as bse
from pyscf import gto, scf
EH=27.211386; A0=0.529177211
b=gto.basis.parse(bse.get_basis('x2c-TZVPPall',elements=['Hg'],fmt='nwchem',header=False))
base=[]; seen=set()
for sh in b:
    for p in sh[1:]:
        k=(sh[0],round(p[0],10))
        if k not in seen: seen.add(k); base.append([sh[0],[p[0],1.0]])

from pyscf.gto import mole
z=mole.dyall_nuc_mod(80) ; print('zeta nuclear',z)
def run(extra, rel, charge, dm=None):
    bas=list(base)
    if extra:
        for l in (0,1,2):
            emin=min(x[1][0] for x in base if x[0]==l)
            bas+= [[l,[emin/2.5**k,1.0]] for k in (1,2,3)]
    m=gto.M(atom='Hg',basis={'Hg':bas},charge=charge,spin=charge%2,verbose=0)
    if rel: m.set_nuc_mod(0,z)
    f=scf.UHF(m) if charge else scf.RHF(m)
    if rel: f=f.sfx2c1e()
    f.conv_tol=1e-9; f.max_cycle=80
    f.kernel(); return m,f
R={}; t=time.time()
for extra,rel in ((0,1),(1,0),(1,1)):
    m0,f0=run(extra,rel,0); m1,f1=run(extra,rel,1); R[extra,rel]=(m0,f0,m1,f1)
    print('difusas',extra,'rel',rel,'conv',f0.converged,f1.converged,'nao',m0.nao,'E %.4f'%f0.e_tot,'IP dSCF eV %.3f'%((f1.e_tot-f0.e_tot)*EH),
      'eps (eV)',np.round(f0.mo_energy[34:41]*EH,3),'S2 %.4f'%f1.spin_square()[0], round(time.time()-t),'s',flush=True)

from pyscf.symm import sph
r=np.concatenate([[1e-5],np.geomspace(2e-4,40,6000)])
trap=lambda y,x: float(np.sum((y[1:]+y[:-1])*np.diff(x))/2)
def collect(m,C,E,pick):
    L=[];M=[]
    for s in range(m.nbas):
        l=m.bas_angular(s)
        for c in range(m.bas_nctr(s)):
            for k in range(2*l+1): L.append(l);M.append(k)
    L=np.array(L);M=np.array(M); d=np.array([.36,.48,.8]); ao=m.eval_gto('GTOval_sph',np.outer(r,d)); S=m.intor('int1e_ovlp')
    Y=np.concatenate([np.array(v).reshape(2*l+1,-1)[:,0] for l,v in enumerate(sph.real_sph_vec(d[None],4))])
    res={};cnt={};seen=set()
    for i in range(C.shape[1]):
        w=[C[L==l,i]@S[np.ix_(L==l,L==l)]@C[L==l,i] for l in range(5)]; l=int(np.argmax(w))
        key=(l,round(E[i],4))
        if key in seen: continue
        seen.add(key); n=cnt.get(l,l); cnt[l]=n+1; name=f'{n+1}'+'spdfg'[l]
        if name not in pick: continue
        n2,k=max((C[(L==l)&(M==k),i]@S[np.ix_((L==l)&(M==k),(L==l)&(M==k))]@C[(L==l)&(M==k),i],k) for k in range(2*l+1))
        sel=(L==l)&(M==k); R_=ao[:,sel]@C[sel,i]/np.sqrt(n2)/Y[l*l+k]
        P=R_*r; norm=trap(P*P,r); P=P/np.sqrt(norm); q=P*P
        big=np.abs(P)>2e-3*np.abs(P).max(); s=np.sign(P[big]); rb=r[big]; 
        if s[0]<0: P=-P
        nod=rb[1:][s[1:]!=s[:-1]]
        res[name]=dict(l=l,e=E[i]*EH,rm=trap(q*r,r)*A0,rmax=float(r[np.argmax(q)]*A0),nodes=(nod*A0).tolist(),pur=w[l],norm=norm,P=P)
    return res
occ=['1s','2s','2p','3s','3p','3d','4s','4p','4d','4f','5s','5p','5d','6s']; D={}
for rel in (0,1):
    m0,f0,m1,f1=R[1,rel]
    D[rel]=collect(m0,f0.mo_coeff[:,:40],f0.mo_energy[:40],occ)
    D[rel].update(collect(m1,f1.mo_coeff[0],f1.mo_energy[0],['6p']))
names=occ+['6p']
for k in names:
    a,b_=D[0][k],D[1][k]
    print(k,'E %.2f %.2f eV'%(a['e'],b_['e']),'<r> %.4f %.4f A (%.1f%%)'%(a['rm'],b_['rm'],100*(b_['rm']/a['rm']-1)),'rmax %.3f %.3f'%(a['rmax'],b_['rmax']),'nodos',len(a['nodes']),len(b_['nodes']),'pur %.4f %.4f norm %.3f %.3f'%(a['pur'],b_['pur'],a['norm'],b_['norm']))
def nair(l): s=1e8/l**2; return 1+8.34254e-5+2.406147e-2/(130-s)+1.5998e-4/(38.9-s)
lev={'1S0':0,'3P0':37645.080,'3P1':39412.300,'3P2':44042.977,'1P1':54068.781,'7s3S1':62350.456,'7s1S0':63928.243,'6d(3/2)2':71333.182,'6d(3/2)1':71336.164,'6d(5/2)2':71396.220,'6d(5/2)3':71431.311}
for w in [2536.517,2967.280,3650.153,4046.563,4358.328,5460.735,5769.598,5790.663]:
    v=w*nair(w); print(w,'E=%.4f eV'%(12398.41984/v),[f'{a}->{c}' for a in lev for c in lev if abs(lev[a]-lev[c]-1e8/v)<.4])
print({k:round(v/8065.543937,4) for k,v in lev.items()},'IP',84184.1/8065.543937)
g=np.concatenate([[1e-5],np.geomspace(4e-4,30,260)])
sg=lambda x,n=4: [float(f'{v:.{n}g}') for v in x]
out=dict(r=sg(g*A0,5),names=names,o={k:dict(l=D[0][k]['l'],e=[round(D[s][k]['e'],2) for s in (0,1)],rm=sg([D[s][k]['rm'] for s in (0,1)],5),nodes=[sg(D[s][k]['nodes']) for s in (0,1)],P=[sg(np.interp(g,r,D[s][k]['P'])/np.sqrt(A0)) for s in (0,1)]) for k in names})

for k in names:
    want=int(k[0])-out['o'][k]['l']-1
    out['o'][k]['nodes']=[x[:want] for x in out['o'][k]['nodes']]
    assert all(len(x)==want for x in out['o'][k]['nodes']),k
open('orbitales-datos.js','w').write('self.HG_ORBITALES='+json.dumps(out,separators=(',',':'))+';\n')
import csv
with open('orbitales_hg.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['orbital','energia_sin_rel_eV','energia_X2C_eV','radio_medio_sin_rel_A','radio_medio_X2C_A','cambio_radio_pct'])
    for k in names:
        a,b_=D[0][k],D[1][k]; w.writerow([k,round(a['e'],2),round(b_['e'],2),round(a['rm'],4),round(b_['rm'],4),round(100*(b_['rm']/a['rm']-1),1)])
