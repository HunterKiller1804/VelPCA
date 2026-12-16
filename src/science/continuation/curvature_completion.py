# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Seeded, cross-validated local curve continuation of the original PCA+velocity result.

Only XYZ, VXYZ and the original selection are used. PyMGC3 and progenitor or
abundance labels never enter selection. All accepted rows are actual input
particles; no interpolation points are written to the output catalogue.
"""
from __future__ import annotations
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,time,shutil,warnings,hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
ROOT=Path(__file__).resolve().parent
DEFAULTS=dict(cell_kpc=1.25,velocity_cell_kms=20.,patch_neighbours=96,patch_radius_kpc=20.,
 minimum_train=12,minimum_validation=8,velocity_window_kms=80.,pole_cosine=.90,
 minimum_span_kpc=8.,maximum_width_kpc=3.0,minimum_length_width_ratio=3.,
 maximum_velocity_cv_kms=45.,width_floor_kpc=.45,width_factor=1.5,
 velocity_floor_kms=12.,velocity_factor=1.5,maximum_velocity_error_kms=55.,
 endpoint_extrapolation_kpc=3.,minimum_votes=2,query_models=8,
 maximum_distance_from_original_kpc=18.,minimum_velocity_tangent_cosine=0.,ridge=.002,batch_size=192,workers=6)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def cells(x,v,c):
 keys=np.c_[np.floor(x/c['cell_kpc']),np.floor(v/c['velocity_cell_kms'])].astype(np.int32)
 _,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv)
 return (np.column_stack([np.bincount(inv,weights=x[:,j])/n for j in range(3)]),np.column_stack([np.bincount(inv,weights=v[:,j])/n for j in range(3)]))
def solve(design,response,w,ridge):
 mat=np.einsum('bki,bk,bkj->bij',design,w,design);rhs=np.einsum('bki,bk,bkj->bij',design,w,response)
 return np.linalg.solve(mat+ridge*np.eye(mat.shape[1])[None],rhs)
def strong_anchor_mask(x,v,original,c):
 """Preserve every original row, but only extended supported groups may grow."""
 ids=np.flatnonzero(original)
 if len(ids)<c.get('minimum_anchor_particles',200):return np.zeros(len(x),bool)
 cx,cv=cells(x[ids],v[ids],c)
 if len(cx)<20:return np.zeros(len(x),bool)
 # Same cell key convention as cells(), retained here to map valid groups back.
 keys=np.c_[np.floor(x[ids]/c['cell_kpc']),np.floor(v[ids]/c['velocity_cell_kms'])].astype(np.int32)
 _,inv=np.unique(keys,axis=0,return_inverse=True);counts=np.bincount(inv)
 k=min(17,len(cx));dist,nb=cKDTree(cx).query(cx,k=k,workers=c['workers'])
 aa=np.repeat(np.arange(len(cx)),k-1);bb=nb[:,1:].ravel();dd=dist[:,1:].ravel()
 ok=(dd<=5)&(np.linalg.norm(cv[aa]-cv[bb],axis=1)<=70)&(np.sum(unit(cv[aa])*unit(cv[bb]),axis=1)>=.8)
 pairs=np.unique(np.sort(np.c_[aa[ok],bb[ok]],axis=1),axis=0);length=np.linalg.norm(cx[pairs[:,0]]-cx[pairs[:,1]],axis=1)
 graph=coo_matrix((np.r_[length,length],(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(cx),len(cx))).tocsr()
 _,labels=connected_components(graph,directed=False);n=np.bincount(labels);mass=np.bincount(labels,weights=counts);trusted=np.zeros(len(cx),bool)
 for label in np.flatnonzero((n>=20)&(mass>=c.get('minimum_anchor_particles',200))):
  jj=np.flatnonzero(labels==label);g=graph[jj][:,jj];d=dijkstra(g,directed=False,indices=0);d=dijkstra(g,directed=False,indices=int(np.argmax(d)))
  if np.quantile(d,.95)-np.quantile(d,.05)>=15:trusted[jj]=True
 result=np.zeros(len(x),bool);result[ids]=trusted[inv];return result
def fit_models(x,v,c,degree=2,log=print):
 cx,cv=cells(x,v,c);tree=cKDTree(cx);k=min(c['patch_neighbours'],len(cx))
 models={key:[] for key in ['center','velocity','axis','scale','beta_x','beta_v','width','vwidth','tmin','tmax','valid','train_count','validation_count','tangent_alignment']}
 if c.get('gap_only',False):models['gap_mask']=[]
 poles=unit(np.cross(cx,cv));bs=c['batch_size'];started=time.perf_counter()
 for start in range(0,len(cx),bs):
  q=cx[start:start+bs];qv=cv[start:start+bs];b=len(q);dist,idx=tree.query(q,k=k,workers=c['workers'])
  dx=cx[idx]-q[:,None];vv=cv[idx]
  allowed=(dist<=c['patch_radius_kpc'])&(np.linalg.norm(vv-qv[:,None],axis=2)<=c['velocity_window_kms'])&(np.sum(poles[idx]*poles[start:start+b,None],axis=2)>=c['pole_cosine'])
  w=allowed.astype(float);n=np.maximum(w.sum(1),1);mean=np.einsum('bk,bki->bi',w,dx)/n[:,None];centered=dx-mean[:,None]
  cov=np.einsum('bk,bki,bkj->bij',w,centered,centered)/n[:,None,None];eigen,vec=np.linalg.eigh(cov);axis=vec[:,:,-1]
  t=np.einsum('bki,bi->bk',dx,axis);scale=np.maximum(np.sqrt(np.maximum(eigen[:,-1],0)),2.)
  u=t/scale[:,None];design=np.stack([u**j for j in range(degree+1)],axis=2)
  # Whole moment cells, not individual duplicated particles, are held out.
  train=allowed & (idx%3!=0);validation=allowed & ~train
  bx=solve(design,dx,train.astype(float),c['ridge']);bv=solve(design,vv-qv[:,None],train.astype(float),c['ridge'])
  for _ in range(2):
   err=np.linalg.norm(dx-np.einsum('bki,bij->bkj',design,bx),axis=2)
   with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
    sig=np.maximum(np.nanmedian(np.where(train,err,np.nan),axis=1),.3)
   sig=np.nan_to_num(sig,nan=.3) # Empty training patches remain invalid by counts.
   rw=train*np.minimum(1,2.5*sig[:,None]/np.maximum(err,1e-8))
   bx=solve(design,dx,rw,c['ridge']);bv=solve(design,vv-qv[:,None],rw,c['ridge'])
  err=np.linalg.norm(dx-np.einsum('bki,bij->bkj',design,bx),axis=2)
  verr=np.linalg.norm(vv-qv[:,None]-np.einsum('bki,bij->bkj',design,bv),axis=2)
  deriv=bx[:,None,1,:]+(2*u[:,:,None]*bx[:,None,2,:] if degree==2 else 0)
  align=np.abs(np.sum(unit(deriv)*unit(vv),axis=2))
  with warnings.catch_warnings():
   warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
   width=np.nanquantile(np.where(validation,err,np.nan),.90,axis=1);vwidth=np.nanquantile(np.where(validation,verr,np.nan),.90,axis=1)
   alignment=np.nanmedian(np.where(validation,align,np.nan),axis=1)
   lo=np.nanquantile(np.where(allowed,t,np.nan),.05,axis=1);hi=np.nanquantile(np.where(allowed,t,np.nan),.95,axis=1);span=hi-lo
  valid=(train.sum(1)>=c['minimum_train'])&(validation.sum(1)>=c['minimum_validation'])&(span>=c['minimum_span_kpc'])&(width<=c['maximum_width_kpc'])&(span/np.maximum(2*width,1)>=c['minimum_length_width_ratio'])&(vwidth<=c['maximum_velocity_cv_kms'])&(alignment>=c['minimum_velocity_tangent_cosine'])
  # Refit on all observed anchor cells after independent validation.
  bx=solve(design,dx,w,c['ridge']);bv=solve(design,vv-qv[:,None],w,c['ridge'])
  data=dict(center=q,velocity=qv,axis=axis,scale=scale,beta_x=bx,beta_v=bv,width=width,vwidth=vwidth,tmin=lo,tmax=hi,valid=valid,train_count=train.sum(1),validation_count=validation.sum(1),tangent_alignment=alignment)
  if c.get('gap_only',False):
   step=c.get('gap_bin_kpc',1.);nbins=int(np.ceil(2*c['patch_radius_kpc']/step))+3
   bins=np.clip(np.floor((t+c['patch_radius_kpc'])/step).astype(int),0,nbins-1)
   good=allowed&(err<=np.maximum(width[:,None]*1.25,.4))&(verr<=40)
   occupancy=np.zeros((b,nbins),np.int16);bi=np.broadcast_to(np.arange(b)[:,None],bins.shape)
   np.add.at(occupancy,(bi[good],bins[good]),1)
   occ=occupancy>=2
   grid=np.broadcast_to(np.arange(nbins),(b,nbins));left=np.maximum.accumulate(np.where(occ,grid,-999),axis=1);right=np.minimum.accumulate(np.where(occ,grid,999)[:,::-1],axis=1)[:,::-1]
   gap=(right-left-1)*step
   data['gap_mask']=(~occ)&(left>=0)&(right<nbins)&(gap>=c.get('minimum_gap_kpc',2.))&(gap<=c.get('maximum_gap_kpc',25.))
  for key,a in data.items():models[key].append(a)
 models={key:np.concatenate(a) for key,a in models.items()}
 log(f"Fit {len(cx):,} local models; {models['valid'].sum():,} pass independent geometry/velocity validation ({time.perf_counter()-started:.1f}s)")
 return models
def continue_selection(x,v,selected,original,c,degree=2,log=print,models=None):
 if degree not in [1,2]:raise ValueError('Supported curve degree is 1 or 2.')
 if np.shape(x)!=np.shape(v) or np.ndim(x)!=2 or np.shape(x)[1]!=3:raise ValueError('XYZ and velocity must be matched N-by-3 arrays.')
 if len(selected)!=len(x) or len(original)!=len(x):raise ValueError('Selection masks must match the input row count.')
 if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('Non-finite coordinates or velocities.')
 anchors=strong_anchor_mask(x,v,original,c) if c.get('anchor_screen',False) else original
 if c.get('anchor_screen',False):log(f'Protected originals: {original.sum():,}; strong growth anchors: {anchors.sum():,}')
 if anchors.sum()<max(c['minimum_train']+c['minimum_validation'],25):return selected.copy(),{'new_particles':0,'valid_models':0,'reason':'No sufficiently supported growth anchors'}
 fitting=selected & (~original|anchors)
 m=fit_models(x[fitting],v[fitting],c,degree,log) if models is None else models
 valid=np.flatnonzero(m['valid'])
 if len(valid)<c['minimum_votes']:return selected.copy(),{'new_particles':0,'valid_models':len(valid)}
 m={key:value[valid] for key,value in m.items()};tree=cKDTree(m['center']);seedtree=cKDTree(x[anchors])
 near=seedtree.query(x,workers=c['workers'])[0];candidate=np.flatnonzero(~selected & (near<=c['maximum_distance_from_original_kpc']))
 accepted=np.zeros(len(x),bool);vote_all=np.zeros(len(x),np.uint8);bs=10000;k=min(c['query_models'],len(valid))
 for start in range(0,len(candidate),bs):
  ids=candidate[start:start+bs];distance,ii=tree.query(x[ids],k=k,workers=c['workers']);dx=x[ids,None]-m['center'][ii]
  t=np.sum(dx*m['axis'][ii],axis=2);u=t/m['scale'][ii];design=np.stack([u**j for j in range(degree+1)],axis=2)
  xp=np.einsum('bki,bkij->bkj',design,m['beta_x'][ii]);vp=np.einsum('bki,bkij->bkj',design,m['beta_v'][ii])+m['velocity'][ii]
  err=np.linalg.norm(dx-xp,axis=2);verr=np.linalg.norm(v[ids,None]-vp,axis=2)
  deriv=m['beta_x'][ii][...,1,:]+(2*u[:,:,None]*m['beta_x'][ii][...,2,:] if degree==2 else 0)
  alignment=np.abs(np.sum(unit(deriv)*unit(v[ids,None]),axis=2))
  allowed=(distance<=c['patch_radius_kpc'])&(t>=m['tmin'][ii]-c['endpoint_extrapolation_kpc'])&(t<=m['tmax'][ii]+c['endpoint_extrapolation_kpc'])&(err<=np.maximum(c['width_floor_kpc'],c['width_factor']*m['width'][ii]))&(verr<=np.clip(c['velocity_factor']*m['vwidth'][ii],c['velocity_floor_kms'],c['maximum_velocity_error_kms']))&(alignment>=c['minimum_velocity_tangent_cosine'])
  if c.get('gap_only',False):
   bins=np.clip(np.floor((t+c['patch_radius_kpc'])/c.get('gap_bin_kpc',1.)).astype(int),0,m['gap_mask'].shape[1]-1)
   allowed &= m['gap_mask'][ii,bins]
  votes=allowed.sum(1);accepted[ids]=votes>=c['minimum_votes'];vote_all[ids]=votes
 result=selected|accepted
 return result,{'new_particles':int(accepted.sum()),'valid_models':len(valid),'tested_candidates':len(candidate),'votes':vote_all}
def run(h,name,degree,iterations,c,seed_override=None):
 d=np.load(ROOT/f'inputs/Halo_{h}/phase_space_and_baselines.npz');x=d['xyz'];v=d['velocity'];original=d['g5'] if seed_override is None else seed_override;selected=original.copy();records=[]
 out=ROOT/f'experiments/{name}/Halo_{h}';out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
 shutil.copy2(Path(__file__),out/'curvature_completion_source.py');source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 for it in range(iterations):
  print(f'{name} Halo {h}: pass {it+1}, {selected.sum():,} selected',flush=True)
  selected,rec=continue_selection(x,v,selected,original,c,degree,lambda s:print(s,flush=True));votes=rec.pop('votes',None);rec['pass']=it+1;records.append(rec)
  np.savez_compressed(out/'selection.npz',selected=selected,added=selected&~original)
  np.savez_compressed(out/f'selection_pass{it+1:02d}.npz',selected=selected,added=selected&~original)
  (out/'run.json').write_text(json.dumps(dict(halo=h,variant=name,degree=degree,iterations=records,settings=c,source_sha256=source_hash,particles=int(selected.sum()),elapsed_seconds=time.perf_counter()-started,inputs='XYZ,VXYZ,original G5 selection only; no PyMGC3, chemistry or progenitor labels'),indent=2))
  print(f'Added {rec["new_particles"]:,}; total {selected.sum():,}',flush=True)
  if rec['new_particles']<50:break
 return selected
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--halo',default='10');p.add_argument('--name',required=True);p.add_argument('--degree',type=int,choices=[1,2],default=2);p.add_argument('--iterations',type=int,default=1);p.add_argument('--config',type=Path);a=p.parse_args();c=dict(DEFAULTS)
 if a.config:c.update(json.loads(a.config.read_text()))
 run(a.halo.zfill(2),a.name,a.degree,a.iterations,c)
