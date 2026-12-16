# Internal module. The standalone command requires archived research files.
# Use run.py for the supported detection workflow.
"""Twelve identical downstream rules on two halos, isolated from research originals."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import argparse,hashlib,importlib.util,json,shutil,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'GENERALIZATION_TRIAL_HALO02_HALO05'
XYZ=['x_kpc','y_kpc','z_kpc'];VEL=['vx_kms','vy_kms','vz_kms']
SCALES=[64,256,1024,4096,8192]
GRAPHS={'G5':dict(neighbours=16,link=5.,dv=70.,cosine=.8),
        'G8':dict(neighbours=32,link=8.,dv=90.,cosine=.5)}
GEOMETRY={'TIGHT':dict(axis=1.8,f1=.65,residual=40.,span=8.),
          'MID':dict(axis=1.6,f1=.60,residual=60.,span=8.),
          'BROAD':dict(axis=1.4,f1=.55,residual=60.,span=8.)}
SHARED=dict(cell_kpc=.75,scales=SCALES,maximum_local_radius_kpc=35.,local_velocity_difference_kms=90.,
    local_velocity_cosine=.5,minimum_local_support=24,minimum_axis_offset_widths=1.5,
    minimum_distinct_scale_support_growth=1.25,confirming_adjacent_scales=2,
    minimum_region_cells=20,minimum_region_particles=100,
    minimum_cell_graph_length_kpc=15.,minimum_particle_graph_length_kpc=15.,
    growth_radius_kpc=3.,growth_seed_neighbours=3,growth_velocity_difference_kms=60.,
    growth_is_single_step=True,locked_selection_preserved=True)

def sha(p):
    z=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):z.update(b)
    return z.hexdigest()

def dump(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def prepare():
    originals={}
    for h in ('02','05'):
        dest=ROOT/'inputs'/f'Halo_{h}';dest.mkdir(parents=True,exist_ok=True)
        for name in ('previous.csv.gz','locked.csv.gz','previous_labels.csv.gz','pymgc3_reference.csv.gz'):
            p=PREVIOUS/'inputs'/f'Halo_{h}'/name;originals[str(p)]=sha(p)
            if not (dest/name).exists():shutil.copy2(p,dest/name)
            assert sha(dest/name)==sha(p)
    folder=ROOT/'source_code';folder.mkdir(exist_ok=True)
    for name in ('original_plot_results.py','pipeline_io.py'):
        p=PREVIOUS/'source_code'/name;originals[str(p)]=sha(p)
        if not (folder/name).exists():shutil.copy2(p,folder/name)
    originals.update(json.loads((PREVIOUS/'original_hashes.json').read_text()))
    dump(ROOT/'original_hashes.json',originals)
    dump(ROOT/'settings.json',dict(shared=SHARED,graph_variants=GRAPHS,geometry_variants=GEOMETRY,growth_variants=[False,True],rules=12))

def graph(cx,cv,settings):
    k=min(settings['neighbours']+1,len(cx));dist,nb=cKDTree(cx).query(cx,k=k,workers=2)
    a=np.repeat(np.arange(len(cx)),k-1);b=nb[:,1:].ravel();d=dist[:,1:].ravel()
    uv=cv/np.maximum(np.linalg.norm(cv,axis=1,keepdims=True),1e-12)
    ok=(d<=settings['link'])&(a!=b)&(np.linalg.norm(cv[a]-cv[b],axis=1)<=settings['dv'])&(np.einsum('ij,ij->i',uv[a],uv[b])>=settings['cosine'])
    pairs=np.unique(np.sort(np.column_stack([a[ok],b[ok]]),axis=1),axis=0)
    dd=np.linalg.norm(cx[pairs[:,0]]-cx[pairs[:,1]],axis=1)
    return coo_matrix((np.r_[dd,dd],(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(cx),len(cx))).tocsr()

def features(cx,cv,labels,query_mask,counts,h,gname):
    out=np.full((len(cx),len(SCALES),6),np.nan,dtype=np.float32)
    sizes=np.bincount(labels);particles=np.bincount(labels,weights=counts)
    groups=np.unique(labels[query_mask]);groups=groups[(sizes[groups]>=20)&(particles[groups]>=100)]
    done=0;started=time.perf_counter()
    for group in groups:
        ids=np.flatnonzero(labels==group);queries=np.flatnonzero((labels==group)&query_mask)
        x=cx[ids];v=cv[ids];k=min(max(SCALES),len(ids));tree=cKDTree(x)
        uv=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        for start in range(0,len(queries),32):
            qs=queries[start:start+32];d,nb=tree.query(cx[qs],k=k,distance_upper_bound=35.,workers=2)
            nb=np.minimum(nb,len(ids)-1)
            xx=x[nb]-cx[qs,None];vv=v[nb]-cv[qs,None]
            qu=cv[qs]/np.maximum(np.linalg.norm(cv[qs],axis=1,keepdims=True),1e-12)
            vd=np.linalg.norm(vv,axis=2)
            allowed=(d<=35.)&(vd<=90.)&((np.einsum('bki,bi->bk',uv[nb],qu)>=.5)|(vd<1e-10))
            for col,scale in enumerate(SCALES):
                take=min(k,scale);w=allowed[:,:take].astype(float);dx=xx[:,:take];dv=vv[:,:take]
                n=w.sum(1);den=np.maximum(n,1)
                mx=np.einsum('bk,bki->bi',w,dx)/den[:,None];mv=np.einsum('bk,bki->bi',w,dv)/den[:,None]
                dx=dx-mx[:,None];dv=dv-mv[:,None]
                c=np.einsum('bk,bki,bkj->bij',w,dx,dx,optimize=True)/den[:,None,None]
                cvel=np.einsum('bk,bki,bkj->bij',w,dv,dv,optimize=True)/den[:,None,None]
                cross=np.einsum('bk,bki,bkj->bij',w,dx,dv,optimize=True)/den[:,None,None]
                eig,vec=np.linalg.eigh(c);eig=np.maximum(eig,0.);axis=vec[:,:,-1]
                ridge=np.maximum(eig[:,-1]*1e-4,1e-8);beta=np.linalg.solve(c+ridge[:,None,None]*np.eye(3),cross);bt=beta.swapaxes(1,2)
                residual=cvel-bt@cross-cross.swapaxes(1,2)@beta+bt@c@beta
                offset=np.sqrt(np.maximum(np.sum(mx*mx,1)-np.einsum('bi,bi->b',mx,axis)**2,0))/np.maximum(np.sqrt(eig[:,1]+eig[:,0]),.25)
                out[qs,col]=np.column_stack([np.sqrt(eig[:,2]/np.maximum(eig[:,1],1e-12)),eig[:,2]/np.maximum(eig.sum(1),1e-12),4*np.sqrt(eig[:,2]),np.sqrt(np.maximum(np.trace(residual,axis1=1,axis2=2),0)),offset,n])
        done+=len(queries)
        if len(queries)>1000:print(f'Halo {h} {gname}: measured {done:,} cells, {time.perf_counter()-started:.0f}s',flush=True)
    return out

def grow(cx,cv,seed,weak):
    good=np.flatnonzero(seed);result=seed.copy()
    if len(good)<3:return result
    cand=np.flatnonzero(weak&~seed)
    if not len(cand):return result
    d,near=cKDTree(cx[good]).query(cx[cand],k=3,workers=2)
    compatible=np.linalg.norm(cv[cand,None]-cv[good[near]],axis=2)<=60.
    result[cand[(d[:,-1]<=3.)&compatible.all(1)]]=True
    return result

def screen_regions(g,cx,counts,seed):
    ii=np.flatnonzero(seed);keep=np.zeros(len(seed),bool);region=np.full(len(seed),-1,int);stats=[]
    if not len(ii):return keep,region,stats
    sub=g[ii][:,ii];_,labels=connected_components(sub,directed=False)
    for a in range(labels.max()+1):
        jj=np.flatnonzero(labels==a);ids=ii[jj];N=int(counts[ids].sum())
        if len(ids)<20 or N<100:continue
        local=sub[jj][:,jj];d=dijkstra(local,directed=False,indices=0);d=dijkstra(local,directed=False,indices=int(np.argmax(d)))
        length=float(np.quantile(d,.95)-np.quantile(d,.05));order=np.argsort(d);w=counts[ids][order];cdf=np.cumsum(w)-.5*w
        q=np.interp(np.array([.05,.95])*w.sum(),cdf,d[order]);mass_length=float(q[1]-q[0]);accepted=length>=15. and mass_length>=15.
        stats.append(dict(region=a,cells=len(ids),N=N,cell_length=length,particle_length=mass_length,accepted=accepted))
        if accepted:keep[ids]=True;region[ids]=a
    return keep,region,stats

def plot(h,name,frame,path):
    import matplotlib.pyplot as plt
    sys.path.insert(0,str(ROOT/'source_code'));spec=importlib.util.spec_from_file_location('factory',ROOT/'source_code/original_plot_results.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    fig,ax=m.make_figure(frame[XYZ].to_numpy(float),h,name);fig.savefig(path,dpi=200);plt.close(fig)

def run_halo(h):
    started=time.perf_counter();out=ROOT/'trials'/f'Halo_{h}';out.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(ROOT/'inputs'/f'Halo_{h}'/'previous.csv.gz');old=pd.read_csv(ROOT/'inputs'/f'Halo_{h}'/'locked.csv.gz')
    assert f.phase_row_index.is_unique and old.phase_row_index.is_unique
    x=f[XYZ].to_numpy(float);v=f[VEL].to_numpy(float);assert np.isfinite(x).all() and np.isfinite(v).all()
    _,inv=np.unique(np.floor(x/.75).astype(np.int64),axis=0,return_inverse=True);counts=np.bincount(inv)
    cx=np.column_stack([np.bincount(inv,weights=x[:,j])/counts for j in range(3)])
    cv=np.column_stack([np.bincount(inv,weights=v[:,j])/counts for j in range(3)])
    oldmask=f.phase_row_index.isin(old.phase_row_index).to_numpy();oldcells=np.zeros(len(cx),bool);oldcells[np.unique(inv[oldmask])]=True
    assert np.array_equal(oldmask,oldcells[inv])
    diag=pd.read_csv(ROOT/'inputs'/f'Halo_{h}'/'previous_labels.csv.gz',usecols=['phase_row_index','candidate_id']).set_index('phase_row_index').loc[f.phase_row_index].candidate_id.to_numpy(str)
    summary=[];retention=[]
    for gn,gs in GRAPHS.items():
        g=graph(cx,cv,gs);_,labels=connected_components(g,directed=False)
        cache=out/(gn+'_features.npz');signature=sha(ROOT/'sweep.py')+sha(ROOT/'inputs'/f'Halo_{h}'/'previous.csv.gz')
        meta=out/(gn+'_cache.json')
        if cache.exists() and meta.exists() and json.loads(meta.read_text())['signature']==signature:
            feature=np.load(cache)['features']
        else:
            feature=features(cx,cv,labels,~oldcells,counts,h,gn);np.savez_compressed(cache,features=feature,labels=labels,particle_to_cell=inv);dump(meta,dict(signature=signature))
        for sn,settings in GEOMETRY.items():
            passing=(feature[:,:,0]>=settings['axis'])&(feature[:,:,1]>=settings['f1'])&(feature[:,:,2]>=settings['span'])&(feature[:,:,3]<=settings['residual'])&(feature[:,:,4]<=1.5)&(feature[:,:,5]>=24)
            seed=np.any(passing[:,1:]&passing[:,:-1]&(feature[:,1:,5]>=1.25*feature[:,:-1,5]),axis=1)
            weak=np.any(passing,axis=1)
            for usegrowth in (False,True):
                name=gn+'_'+sn+('_FILL' if usegrowth else '_CORE')
                active=grow(cx,cv,seed,weak) if usegrowth else seed
                rescued,regions,stats=screen_regions(g,cx,counts,active)
                mask=oldmask|rescued[inv];result=f.loc[mask].copy();result['trial']=name
                result['selection_basis']=np.where(oldmask[mask],'locked_acceptance','multiscale_rescue')
                result['rescue_region_id']=regions[inv][mask]
                result.to_csv(out/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
                pd.DataFrame(stats).to_csv(out/(name+'_regions.csv'),index=False)
                plot(h,'Shared trial '+name,result,out/(name+'.png'))
                for cid in np.unique(diag):
                    a=diag==cid;retention.append(dict(halo=h,trial=name,candidate=cid,N_previous=int(a.sum()),N_locked=int((a&oldmask).sum()),N_trial=int((a&mask).sum())))
                setting=SHARED|dict(graph=gs,geometry=settings,one_step_fill=usegrowth)
                summary.append(dict(halo=h,trial=name,N_previous=len(f),N_locked=int(oldmask.sum()),N=int(mask.sum()),recovered=int((mask&~oldmask).sum()),accepted_rescue_regions=int(sum(s['accepted'] for s in stats)),settings=setting))
                assert result.phase_row_index.is_unique and set(old.phase_row_index).issubset(set(result.phase_row_index))
                print(f'Halo {h} {name}: N={len(result):,}, recovered={int((mask&~oldmask).sum()):,}',flush=True)
    dump(out/'summary.json',dict(halo=h,trials=summary,elapsed_seconds=time.perf_counter()-started))
    pd.DataFrame(retention).to_csv(out/'component_retention.csv',index=False)
    print(f'Halo {h} finished 12 shared trials in {time.perf_counter()-started:.0f}s',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run'],required=True);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run_halo,['02','05']))

if __name__=='__main__':main()
