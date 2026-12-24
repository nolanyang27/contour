"""GNM head -> half head in the site's coordinates (cm, x to the lips, y up, z sideways), with jaw / part / round morphs."""
import numpy as np, trimesh, sys, pickle
from gnm.shape import gnm_numpy as g
D=np.load('/root/w/data/gnm_head.npz'); m=g.GNM.from_custom_file('/root/w/data/gnm_head.npz'); ex=np.load('/root/w/data/expr.npz')
names=[str(n) for n in D['expression_names']]; Gn=[str(x) for x in D['vertex_group_names']]; G=dict(zip(Gn,D['vertex_groups']>.5)); mi=D['mirror_indices']
P=lambda s:np.array([n.startswith(s) for n in names])
idn=np.load('/root/w/data/ids.npy'); pick=[int(a) for a in (sys.argv[1] if len(sys.argv)>1 else '3').split(',')]
idn=idn[pick].mean(0)*float(sys.argv[2] if len(sys.argv)>2 else .9)
f32=lambda a:np.asarray(a,np.float32)
sym=lambda v:(v+v[mi]*[-1,1,1])/2
def site(v): return np.stack([v[:,2]*100-3.9+OFF[0],(v[:,1]-.2319)*100-1.25+OFF[1],-v[:,0]*100],1)
base=np.asarray(m(identity=f32(idn))).astype(float)
B=D['expression_basis'].astype(float)
# lids
c=np.zeros(383); c[P('left_eye')]=ex['WINK_LEFT'][P('left_eye')]; c[P('right_eye')]=ex['WINK_RIGHT'][P('right_eye')]
dl=np.tensordot(c,B,1); w=np.zeros(len(base))
for side in ('left','right'):
    e=base[G[side+'_eye']].mean(0); d=np.linalg.norm((base-e)*[.8,1.25,0],axis=1); w=np.maximum(w,np.clip((.0235-d)/.011,0,1))
w=w*w*(3-2*w); base=base+dl*(1.24*w[:,None])
# fuller lids over the eyeball, a calmer mouth
for side,sx in (('left',1),('right',-1)):
    e=base[G[side+'_eye']].mean(0)+np.array([0,.0015,.012]); r=np.linalg.norm((base-e)*[.75,1.15,.35],axis=1); base[:,2]+=.0024*np.exp(-(r/.0088)**2)*G['skin']
    e2=base[G[side+'_eye']].mean(0); q=base-e2; base[:,1]-=.0036*np.exp(-(q[:,0]/.0105)**2-((q[:,1]+.001)/.0075)**2)*(q[:,2]>0)*G['skin']
base[:,0]*=.965
base=sym(base)
OFF=np.zeros(2); lipmid=base[G['upper_lip']]; OFF=np.array([9.55-(lipmid[:,2].max()*100-3.9),0.]); 
UL,LL=G['upper_lip'],G['lower_lip']; seam=(base[UL][np.abs(base[UL][:,0])<.004][:,1].min()+base[LL][np.abs(base[LL][:,0])<.004][:,1].max())/2; OFF[1]=-1.28-((seam-.2319)*100-1.25)
print('offset',OFF)
low=P('lower_face'); Bl=B[low]
lt,ut,sk=G['lower_teeth_and_gums'],G['upper_teeth_and_gums'],G['skin_exterior']
hinge=np.array([0,(2.9+1.25-OFF[1])/100+.2319,(0.5+3.9-OFF[0])/100])
def rot(v,a):
    y,z=v[:,1]-hinge[1],v[:,2]-hinge[2]; c_,s_=np.cos(a),np.sin(a)   # open: chin goes down and back
    o=v.copy(); o[:,1]=hinge[1]+y*c_-z*s_; o[:,2]=hinge[2]+z*c_+y*s_; return o-v
def solve(cons,lam=.0002,prior=None):
    A=[];b=[]; p=np.zeros(low.sum()) if prior is None else prior
    for idx,t,wt in cons:
        X=Bl[:,idx].reshape(len(Bl),-1).T*wt/np.sqrt(idx.sum()); A.append(X); b.append((t*wt/np.sqrt(idx.sum())).ravel()-X@p)
    A=np.vstack(A);b=np.concatenate(b); e=p+np.linalg.solve(A.T@A+lam**2*np.eye(A.shape[1]),A.T@b)
    r=A@(e-p)-b; print('fit rms mm',np.sqrt((r**2).sum()/len(cons))*1e3,'|e|max',abs(e).max()); return np.tensordot(e,Bl,1)
mid=np.abs(base[:,0])<.006
sm=np.tensordot(ex['SMILE_WIDE'][low],Bl,1); calm=solve([(lt,np.zeros((lt.sum(),3)),2.),(ut,np.zeros((ut.sum(),3)),1.),(UL|LL,np.stack([0*base[UL|LL][:,0],.0022*np.clip((np.abs(base[UL|LL][:,0])-.014)/.01,0,1),0*base[UL|LL][:,0]],1),4.)],lam=.0012,prior=ex['SMILE_WIDE'][low]*float(sys.argv[3] if len(sys.argv)>3 else .3))
calm=(calm+calm[mi]*[-1,1,1])/2; calm[G['teeth']|G['gums']|G['tongue']]=0; base=base+calm
sy=(base[UL&mid][:,1].min()+base[LL&mid][:,1].max())/2
skn=G['skin']; ax=np.abs(base[:,0]); ss=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
# lips: a full red part with a clear border and a soft bow
reach=np.clip(1-(ax/.0245)**2,0,1); up=sy+.0092*reach**.75+.0010*np.exp(-((ax-.006)/.004)**2)-.0008*np.exp(-(ax/.003)**2); dn=sy-.0112*reach**.8
yy=base[:,1]; front=ss(.108,.116,base[:,2])*skn
inside=ss(up+.0009,up-.0016,yy)*ss(dn-.0014,dn+.0022,yy)*reach**.5
belly=np.where(yy>sy,np.exp(-((yy-(sy+.45*(up-sy)))/.0045)**2),np.exp(-((yy-(sy+.5*(dn-sy)))/.0058)**2))
LIP=front*ss(up+.0004,up-.0012,yy)*ss(dn-.0010,dn+.0014,yy)*np.clip(reach*4,0,1)
base[:,2]+=front*(.0010*inside+np.where(yy>sy,.0031,.0032)*belly*reach**.6)
# a narrower mouth, softer corners
mw=np.exp(-(((base-[0,sy,.128])/[.036,.017,.026])**4).sum(1)); base[:,0]*=1-.115*mw*skn
for side in ('left','right'):
    e=base[G[side+'_eye']].mean(0); q=base-e; k_=.13*np.exp(-(q[:,0]/.021)**4-(q[:,1]/.013)**4)*skn*(q[:,2]>-.006); base[:,0]+=k_*q[:,0]; base[:,1]+=k_*q[:,1]
# lids: a domed upper lid with a gentle crease above it
for side in ('left','right'):
    e=base[G[side+'_eye']].mean(0); dx=(base[:,0]-e[0])/.0145; dy=base[:,1]-e[1]; f=(base[:,2]>e[2])*skn
    arc=.0084-.0046*dx**2; base[:,2]-=f*.0027*np.exp(-((dy-arc)/.0015)**2)*np.exp(-dx**4); base[:,2]+=f*.0031*np.exp(-((dy-arc*.42)/.0042)**2)*np.exp(-dx**4)
# a slimmer neck
nk=ss(.205,.175,base[:,1])*ss(.115,.140,base[:,1]); base[:,0]*=1-.15*nk
# structure: cheekbones, hollow below them, jaw line, chin, slimmer nose
def push(c,r,v):
    c=np.array(c); 
    for sg in ((1,-1) if c[0] else (1,)):
        d=np.exp(-(((base-c*[sg,1,1])/np.array(r))**2).sum(1))*skn; base[:]+=d[:,None]*np.array(v)*[sg,1,1]
FACE=float(sys.argv[4]) if len(sys.argv)>4 else 1.
push([.053,.276,.092],[.016,.010,.022],np.array([.0022,0,.0020])*FACE)
push([.050,.246,.086],[.014,.014,.022],np.array([-.0017,0,-.0009])*FACE)
push([.052,.216,.050],[.016,.011,.022],np.array([.0030,-.0010,0])*FACE)
push([.036,.203,.086],[.016,.008,.020],np.array([.0014,-.0008,.0010])*FACE)
push([0,.200,.122],[.016,.010,.020],np.array([0,-.0008,.0026])*FACE)
nz=G['nose_region']*1.; base[:,0]*=1-.23*ss(.292,.262,base[:,1])*ss(.112,.124,base[:,2])*ss(.244,.250,base[:,1])
push([0,.2620,.1440],[.010,.009,.012],np.array([0,.0016,-.0022])*FACE)
push([0,.292,.128],[.006,.012,.012],np.array([0,0,.0012])*FACE)
# calm brow: smooth the skin between and above the eyes
import scipy.sparse as sp
q_=D['quads']; E_=np.concatenate([q_[:,[0,1]],q_[:,[1,2]],q_[:,[2,3]],q_[:,[3,0]]]); A_=sp.coo_matrix((np.ones(len(E_)),(E_[:,0],E_[:,1])),(len(base),)*2).tocsr(); A_=((A_+A_.T)>0).astype(float); A_=sp.diags(1/np.maximum(np.asarray(A_.sum(1)).ravel(),1))@A_
wb=ss(.312,.322,base[:,1])*ss(.09,.10,base[:,2])*skn; wb=np.maximum(wb,.9*ss(.024,.016,ax)*ss(.302,.309,base[:,1])*ss(.09,.10,base[:,2])*skn)
wc=.5*ss(.028,.036,ax)*ss(.235,.245,base[:,1])*ss(.29,.28,base[:,1])*skn*ss(.02,.05,base[:,2])
wt=.8*np.exp(-(((base-[0,.266,.140])/[.009,.010,.012])**2).sum(1))*skn; wc=np.maximum(wc,wt)
for side in ('left','right'):
    e=base[G[side+'_eye']].mean(0); wc=np.maximum(wc,.8*np.exp(-((base[:,0]-e[0])/.014)**2-((base[:,1]-e[1]+.0125)/.0055)**2)*skn*ss(.08,.09,base[:,2]))
for _ in range(22): base+= (np.maximum(wb,wc)*.5)[:,None]*(A_@base-base)
# proportions: a shorter middle of the face and chin, a slightly wider skull; the mouth itself stays where it is
yt=(base[:,1]-.2319)*100-1.25+OFF[1]; base[:,0]*=1.022+.026*ss(-1.,4.,yt); base[:,1]+=(-.85*ss(1.2,5.3,yt)+.36*ss(-2.6,-5.4,yt))/100
base[:,1]-=.0026*np.exp(-((yt-1.2)/1.0)**2)*skn*ss(.06,.09,base[:,2]); base[:,1]-=.006*ss(-6.5,-11.,yt)
ulm=UL&mid; llm=LL&mid; ulmid=ulm
def off(ix,d): return np.repeat([d],ix.sum(),0)
ANG=.16; J=solve([(lt,rot(base[lt],ANG),1.),(ut,np.zeros((ut.sum(),3)),1.),(ulmid,off(ulmid,[0,-.0006,-.0008]),.6)],lam=.0004)
ulm=UL&mid; llm=LL&mid
def off(ix,d): return np.repeat([d],ix.sum(),0)
Pt=solve([(lt,off(lt,[0,0,0]),1.),(ulm,off(ulm,[0,.0022,0]),1.),(llm,off(llm,[0,-.0058,.0]),1.)],lam=.0006)
pk=ex['PUCKER'][low]; 
cr=(UL|LL)&(base[:,0]>.0185); cl=(UL|LL)&(base[:,0]<-.0185)
Rd=solve([(lt,off(lt,[0,0,0]),1.5),(ulm,off(ulm,[0,.0004,.0042]),1.),(llm,off(llm,[0,-.0004,.0046]),1.),(cr,off(cr,[-.0075,0,.002]),.8),(cl,off(cl,[.0075,0,.002]),.8)],lam=.0008,prior=pk*1.3)
J,Pt,Rd=[(a+a[mi]*[-1,1,1])/2 for a in (J,Pt,Rd)]
for n,a in (('jaw',J),('part',Pt),('round',Rd)): print(n,'upper lip mm',(a[ulm].mean(0)*1e3).round(2),'lower lip',(a[llm].mean(0)*1e3).round(2),'max',np.linalg.norm(a,axis=1).max()*1e3, 'corner', (a[G['upper_lip']&(np.abs(base[:,0])>.0185)].mean(0)*1e3).round(2))
pickle.dump(dict(base=base,J=J,Pt=Pt,Rd=Rd,OFF=OFF,ANG=ANG),open('/root/w/data/b1.pkl','wb'))

# half meshes
S=np.array([-1,1,1])
def half(mask,vsets,it,keep=None,masks=None,whole=None):
    q=D['triangles']; q=q[mask[q].all(1)]
    if keep is not None: q=q[keep(q)]
    o=np.unique(q); mp=np.full(len(base),-1); mp[o]=np.arange(len(o)); q=mp[q]
    out=[]
    if masks is not None:
        F=q; V6=np.concatenate([masks[o][:,None],0*masks[o][:,None],0*masks[o][:,None]],1)
        for _ in range(it): V6,F=trimesh.remesh.subdivide_loop(V6,F,iterations=1)
        ex_=V6[:,0]
    for v in vsets:
        V,F=v[o],q
        for _ in range(it): V,F=trimesh.remesh.subdivide_loop(V,F,iterations=1)
        out.append(V)
    # keep x>=0 (the far half once turned), snap the middle
    x=out[0][:,0]; c=out[0][F][:,:,0]
    if whole=='piece':
        import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
        lab=cc(sp.coo_matrix((np.ones(len(F)*2),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),(len(x),)*2))[1]; far=np.array([x[lab==k].mean() for k in range(lab.max()+1)])
        F=F[far[lab[F[:,0]]]>0]
    elif whole=='cut': F=F[(c>0).any(1)]
    else: F=F[(c>-1e-5).all(1)]
    u=np.unique(F); mp=np.full(len(x),-1); mp[u]=np.arange(len(u)); F=mp[F]; out=[v[u].copy() for v in out]; midv=np.abs(out[0][:,0])<1e-5
    for v in out: v[midv,0]=0
    if whole:
        for v in out: v[:,0]=np.maximum(v[:,0],.00012 if whole=='piece' else 0)
    if masks is not None: half.mask=ex_[u]
    return out,F,midv
def roots(out,F,up):
    # crowns are open where the gum should cover them: close each with a short root, so that the cut shows a solid tooth
    e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; key=np.sort(e,1); _,ix,ct=np.unique(key,axis=0,return_index=True,return_counts=True); nxt={int(a):int(b) for a,b in e[ix[ct==1]]}; v=out[0]; new=[]; nf=[]; k=len(v)
    while nxt:
        a=next(iter(nxt)); loop=[a]
        while loop[-1] in nxt: loop.append(nxt.pop(loop[-1]))
        loop=loop[:-1]; R=v[loop]; c=R.mean(0); m=len(loop); rings=[R]
        for t,w in ((.35,.92),(.7,.7),(.95,.35)): rings.append(c+(R-c)*[w,0,w]+[0,up*.0062*t+c[1]*0,0]+[0,1,0]*(R-c)*(1-t))
        rings.append(np.repeat([c+[0,up*.0062,0]],m,0)); base_=k; new+=rings; k+=m*len(rings)
        for r in range(len(rings)-1):
            for i in range(m): p,q_=base_+r*m+i,base_+r*m+(i+1)%m; nf+=[[q_,p,p+m],[q_,p+m,q_+m]]
    v=np.vstack([v]+new); v[:,0]=np.maximum(v[:,0],.00012); return [v],np.vstack([F,nf])
def nrm(V,F,midv):
    n=np.zeros_like(V); a=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for k in range(3): np.add.at(n,F[:,k],a)
    n[midv,0]=0; return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
sets=[base,base+J,base+Pt,base+Rd]
parts={}
lipin=lambda q:(sk[q].all(1))|((base[q][:,:,2]>.112).all(1))
for name,mask,it,keep in (('skin',G['skin'],1,lipin),('sock',G['mouth_sock'],1,None),('upper',ut&G['teeth'],1,None),('lower',lt&G['teeth'],1,None),('ugum',ut&G['gums'],1,None),('lgum',lt&G['gums'],1,None),('tongue0',G['tongue'],1,None)):
    vs,F,mv=half(mask,sets if name in('skin','sock') else [base],it,keep,LIP if name=='skin' else None,{'upper':'piece','lower':'piece','ugum':'cut','lgum':'cut'}.get(name)); 
    if name in('upper','lower'): vs,F=roots(vs,F,1 if name=='upper' else -1); mv=np.zeros(len(vs[0]),bool)
    ns=[nrm(v,F,mv) for v in vs]
    vs=[site(v) for v in vs]; ns=[np.stack([n[:,2],n[:,1],-n[:,0]],1) for n in ns]
    soft=None
    if name=='skin':
        import scipy.sparse as sp
        N=len(vs[0]); E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); A=sp.coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(N,N)).tocsr(); A=((A+A.T)>0).astype(float); A=sp.diags(1/np.asarray(A.sum(1)).ravel())@A
        soft=ns[0].copy()
        for _ in range(26):
            soft=.4*soft+.6*(A@soft); soft[mv,2]=0; soft/=np.linalg.norm(soft,axis=1,keepdims=True)
    parts[name]=dict(lip=np.clip(half.mask,0,1) if name=='skin' else None,soft=soft,v=vs,n=ns,f=F,mid=mv); print(name,len(vs[0]),len(F),mv.sum(),vs[0].min(0).round(2),vs[0].max(0).round(2))
pickle.dump(parts,open('/root/w/data/parts.pkl','wb'))
