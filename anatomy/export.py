"""parts.pkl -> data/head.bin + head.json, with baked ambient occlusion."""
import pickle,numpy as np,json,sys
from multiprocessing import Pool
import bpy
from mathutils.bvhtree import BVHTree
P=pickle.load(open('/root/w/data/parts.pkl','rb'))
M=np.array([1,1,-1])
def world(names):
    V=[];F=[];k=0
    for n in names:
        v=P[n]['v'][0];f=P[n]['f']
        for s in ((0,) if names[0] in('upper','lower') else (0,1)): V.append(v*M if s else v);F.append((f[:,::-1] if s else f)+k);k+=len(v)
    return np.concatenate(V),np.concatenate(F)
rng=np.random.default_rng(1); u=(np.arange(56)+.5)/56; ph=np.arange(56)*2.39996
H=np.stack([np.sqrt(u)*np.cos(ph),np.sqrt(u)*np.sin(ph),np.sqrt(1-u)],1)
def job(a):
    name,occ,dist,lo,hi=a; V,F=world(occ); T=BVHTree.FromPolygons(V.tolist(),F.tolist()); v=P[name]['v'][0][lo:hi];n=P[name]['n'][0][lo:hi]; out=[]
    for p,q in zip(v,n):
        t=np.cross(q,[0,0,1] if abs(q[2])<.9 else [1,0,0]); t/=np.linalg.norm(t); b=np.cross(q,t); D=H@np.stack([t,b,q]); o=p+q*.02; c=0
        for d in D:
            h=T.ray_cast(o.tolist(),d.tolist(),dist)[3]
            if h is not None: c+=1-(h/dist)
        out.append(1-c/len(D))
    return out
if __name__=='__main__':
    cfg=dict(skin=(['skin'],4.),sock=(['sock','ugum','lgum'],1.5),upper=(['upper','ugum','sock'],1.2),lower=(['lower','lgum','sock'],1.2),ugum=(['ugum','upper'],1.2),lgum=(['lgum','lower'],1.2))
    jobs=[];
    for n,(o,d) in cfg.items():
        N=len(P[n]['v'][0]); s=np.linspace(0,N,max(2,N//2000+1)).astype(int); jobs+=[(n,o,d,a,b) for a,b in zip(s[:-1],s[1:])]
    with Pool(4) as p: R=p.map(job,jobs,chunksize=1)
    ao={}
    for j,r in zip(jobs,R): ao.setdefault(j[0],[]).extend(r)
    # calm the light around the lips and lids, where single corners of the mesh would show as jagged spots
    import scipy.sparse as sp
    F=P['skin']['f'];v=P['skin']['v'][0];N=len(v);E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);A=sp.coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(N,N)).tocsr();A=((A+A.T)>0).astype(float);A=sp.diags(1/np.asarray(A.sum(1)).ravel())@A
    a=np.array(ao['skin'])
    for _ in range(5): a=.4*a+.6*(A@a)
    e=np.exp(-((np.abs(v[:,2])-2.97)/1.5)**4-((v[:,1]-4.7)/.6)**4)*(v[:,0]>5.5); a=np.maximum(a,.62*e)   # closed lids meet in a soft line, not a black one
    ao['skin']=a
    pickle.dump(ao,open('/root/w/data/ao.pkl','wb')); info={};buf=b''
    def put(a):
        global buf; b=a.tobytes(); at=len(buf); buf+=b+b'\0'*(-len(b)%4); return at
    for n in cfg:
        p=P[n]; v=p['v'][0]; lo,hi=v.min(0),v.max(0); e=dict(lo=lo.tolist(),hi=hi.tolist(),vertices=len(v),indices=int(p['f'].size))
        e['pos']=put(np.round((v-lo)/(hi-lo)*65535).astype(np.uint16)); e['nor']=put(np.round(p['n'][0]*127).astype(np.int8)); e['soft']=put(np.round(p['soft']*127).astype(np.int8)) if p['soft'] is not None else None; e['lip']=put(np.round(p['lip']*255).astype(np.uint8)) if p.get('lip') is not None else None; a=np.array(ao[n]); e['ao']=put(np.round(np.clip(a,0,1)*255).astype(np.uint8))
        e['idx']=put(p['f'].astype(np.uint16)); e['morphs']=[]
        for k in range(1,len(p['v'])):
            dv=p['v'][k]-v; sc=float(np.abs(dv).max()); e['morphs'].append(dict(scale=sc,pos=put(np.round(dv/sc*32767).astype(np.int16)),nor=put(np.round((p['n'][k]-p['n'][0])/2*127).astype(np.int8))))
        info[n]=e; print(n,len(v),'ao',a.min().round(2),a.mean().round(2))
    # the edge of the cut: ordered loop of the middle of the skin
    s=P['skin'];f=s['f'];m=s['mid'];E=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);E=E[m[E].all(1)]
    adj={}
    for a,b in E: adj.setdefault(int(a),[]).append(int(b));adj.setdefault(int(b),[]).append(int(a))
    ends=[k for k,x in adj.items() if len(x)==1]; chains=[];seen=set()
    for st in ends:
        if st in seen: continue
        c=[st];seen.add(st)
        while True:
            nx=[x for x in adj[c[-1]] if x not in seen]
            if not nx: break
            c.append(nx[0]);seen.add(nx[0])
        chains.append(c)
    for c in chains: print(len(c),s['v'][0][c[0]].round(2),s['v'][0][c[-1]].round(2))
    chains.sort(key=len,reverse=True); info['chains']=chains[:2]
    fl=np.load('/root/w/data/field.npy'); info['field']=dict(at=put(np.round((fl+1)/32*65535).astype(np.uint16)),n=len(fl),lo=-1,hi=31,box=[-20,-23,46])
    out='/root/w/site/web/data/'; open(out+'head.bin','wb').write(buf); json.dump(info,open(out+'head.json','w')); print(len(buf))
