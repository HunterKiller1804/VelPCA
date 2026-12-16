# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Require additions to follow the cross-section and velocity of nearby originals."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,numpy as np
from scipy.spatial import cKDTree
import curvature_completion as core
import supported_path_filter as paths
ROOT=Path(__file__).resolve().parent
def supported_mask(x,v,base,proposal,c):
 anchors=core.strong_anchor_mask(x,v,base,c);cx,cv=core.cells(x[anchors],v[anchors],c);ids=np.flatnonzero(proposal&~base)
 good=np.zeros(len(x),bool);bridge=np.zeros(len(x),bool)
 if len(cx)<30 or not len(ids):return good,bridge
 tree=cKDTree(cx);k=min(256,len(cx));bs=512;cpole=core.unit(np.cross(cx,cv))
 for start in range(0,len(ids),bs):
  jj=ids[start:start+bs];q=x[jj];qv=v[jj];d,nb=tree.query(q,k=k,workers=c.get('workers',6));dx=cx[nb]-q[:,None];dv=cv[nb]-qv[:,None]
  tangent=core.unit(qv);t=np.sum(dx*tangent[:,None],axis=2);u=t/10.;design=np.stack([np.ones_like(u),u,u*u],axis=2)
  allowed=(d<=20)&(np.linalg.norm(dv,axis=2)<=50)&(np.sum(cpole[nb]*core.unit(np.cross(q,qv))[:,None],axis=2)>=.9)
  # Equal occupied-cell weights prevent a dense knot dominating the track.
  weights=allowed.astype(float);bx=core.solve(design,dx,weights,.002);bv=core.solve(design,dv,weights,.002)
  for _ in range(2):
   err=np.linalg.norm(dx-np.einsum('bki,bij->bkj',design,bx),axis=2);scale=np.maximum(np.sqrt(np.sum(weights*err*err,axis=1)/np.maximum(weights.sum(1),1)),.35)
   weights=allowed*np.minimum(1,2*scale[:,None]/np.maximum(err,1e-8));bx=core.solve(design,dx,weights,.002);bv=core.solve(design,dv,weights,.002)
  residual=dx-np.einsum('bki,bij->bkj',design,bx);width=np.sqrt(np.sum(weights*np.sum(residual*residual,axis=2),axis=1)/np.maximum(weights.sum(1),1))
  verr=dv-np.einsum('bki,bij->bkj',design,bv);vwidth=np.sqrt(np.sum(weights*np.sum(verr*verr,axis=2),axis=1)/np.maximum(weights.sum(1),1))
  offset=np.linalg.norm(bx[:,0],axis=1);voffset=np.linalg.norm(bv[:,0],axis=1)
  consistent=(allowed.sum(1)>=16)&(offset<=np.maximum(.5,1.6*width))&(voffset<=np.clip(2*vwidth,10,35))
  left=(allowed&(t<-.75)).sum(1)>=3;right=(allowed&(t>.75)).sum(1)>=3
  good[jj]=consistent&((left&right)|(d[:,0]<=3))
  bridge[jj]=consistent&left&right&(d[:,0]>=.75)
 return good,bridge
def final_selection(x,v,base,proposal,safe,c,h='10'):
 path_selected,stats,_=paths.filter_additions(x,v,base,proposal,safe,h)
 good,bridge=supported_mask(x,v,base,proposal,c)
 return base|safe|(path_selected&good)|bridge,stats,good,bridge
def main():
 p=argparse.ArgumentParser();p.add_argument('--halo',default='10');p.add_argument('--name',default='V10_local_supported_completion');a=p.parse_args();h=a.halo.zfill(2)
 d=np.load(ROOT/f'inputs/Halo_{h}/phase_space_and_baselines.npz');base=d['g5'];proposal=np.load(ROOT/f'experiments/V7_supported_coherent_curve/Halo_{h}/selection.npz')['selected'];safe=np.load(ROOT/f'experiments/V8_gap_completion/Halo_{h}/selection.npz')['selected'];c=core.DEFAULTS|json.loads((ROOT/'config_supported_coherent_curve.json').read_text())
 selected,stats,good,bridge=final_selection(d['xyz'],d['velocity'],base,proposal,safe,c,h);out=ROOT/f'experiments/{a.name}/Halo_{h}';out.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out/'selection.npz',selected=selected,added=selected&~base);stats.to_csv(out/'addition_path_geometry.csv',index=False)
 report={'halo':h,'variant':a.name,'particles':int(selected.sum()),'protected_original_particles':int(base.sum()),'final_additions':int((selected&~base).sum()),'local_cross_section_supported_proposals':int(good.sum()),'two_sided_spatial_gap_proposals':int(bridge.sum()),'original_removed':int((base&~selected).sum()),'width_policy':'Width follows nearby original stream cross-section; no narrow-stream-only rule','inference_inputs':'Only XYZ,VXYZ and original G5 selection','proposal':'V7_supported_coherent_curve','safe_gap_fill':'V8_gap_completion'}
 (out/'run.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
