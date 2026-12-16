# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Keep supported extended additions; protect original selection and verified gap fill.

The graph/spine geometry comes from the local snapshot with the requested
100-tracer prefilter and slenderness-only path screen. No original project file is edited or imported in place.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,ast,json,hashlib
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
ROOT=Path(__file__).resolve().parent
def original_functions(h='10'):
 source=ROOT/f'original_code/Halo_{h}/path_filter_original.py';tree=ast.parse(source.read_text())
 fs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['path_thickness','graph_shapes']]
 assert len(fs)==2
 ns=dict(np=np,pd=pd,cKDTree=cKDTree,coo_matrix=coo_matrix,connected_components=connected_components,dijkstra=dijkstra)
 exec(compile(ast.Module(body=fs,type_ignores=[]),str(source),'exec'),ns);return ns['graph_shapes']
def filter_additions(x,v,original,proposed,safe,h='10'):
 ids=np.flatnonzero(proposed&~original);keys=np.floor(x[ids]/.75).astype(np.int64);_,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv)
 kept=np.zeros(len(x),bool)
 if len(n)<17:return original|safe,pd.DataFrame(),kept
 cx=np.column_stack([np.bincount(inv,weights=x[ids,j])/n for j in range(3)]);cv=np.column_stack([np.bincount(inv,weights=v[ids,j])/n for j in range(3)])
 label,stats,paths=original_functions(h)(cx,cv,inv,5.,70.,.8)
 if len(stats):
  stats['accepted_extended_addition']=stats.path_slenderness>=2.5
  accepted=stats.loc[stats.accepted_extended_addition,'graph_group'].to_numpy(int);kept[ids]=np.isin(label[inv],accepted)
 return original|safe|kept,stats,kept
def main():
 p=argparse.ArgumentParser();p.add_argument('--halo',default='10');p.add_argument('--proposed',default='V7_supported_coherent_curve');p.add_argument('--safe',default='V8_gap_completion');p.add_argument('--name',default='V9_supported_paths_and_gaps');a=p.parse_args();h=a.halo.zfill(2)
 d=np.load(ROOT/f'inputs/Halo_{h}/phase_space_and_baselines.npz');x=d['xyz'];v=d['velocity'];base=d['g5'];proposal=np.load(ROOT/f'experiments/{a.proposed}/Halo_{h}/selection.npz')['selected'];safe=np.load(ROOT/f'experiments/{a.safe}/Halo_{h}/selection.npz')['selected']
 final,stats,kept=filter_additions(x,v,base,proposal,safe,h);out=ROOT/f'experiments/{a.name}/Halo_{h}';out.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out/'selection.npz',selected=final,added=final&~base);stats.to_csv(out/'new_region_path_geometry.csv',index=False)
 report={'halo':h,'variant':a.name,'protected_original_particles':int(base.sum()),'raw_curve_proposal_particles':int(proposal.sum()),'safe_gap_additions':int((safe&~base).sum()),'accepted_extended_path_additions':int(kept.sum()),'final_additions':int((final&~base).sum()),'particles':int(final.sum()),'original_particles_removed':int((base&~final).sum()),'minimum_addition_path_particles':100,'minimum_addition_path_slenderness':2.5,'local_graph':{'cell_kpc':.75,'neighbours':16,'maximum_link_kpc':5,'maximum_dv_kms':70,'minimum_velocity_cosine':.8},'inference_inputs':'XYZ,VXYZ,original G5 mask only','upstream_proposal':a.proposed,'upstream_gap_fill':a.safe,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (out/'run.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
