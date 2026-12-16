# Internal module. The standalone command requires archived research inputs.
# Use run.py for the supported detection workflow.
"""Blind curved-path shape screening on a graph of occupied spatial cells.

Uses only positions and velocities. Components and progenitors are diagnostics.
Two shortest-path sweeps approximate a graph diameter, not an exact skeleton or
a physical stream classification. All baseline particles are screened.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,time,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from run_sweep import HERE,ROOT,PIPE,COMP,XYZ,VEL,plot_trial,digest,PURE_CONTROLS


def path_thickness(points,path):
    """Distance to consecutive path segments near each point, not just vertices."""
    _,near=cKDTree(path).query(points,k=min(4,len(path)))
    if near.ndim==1:near=near[:,None]
    best=np.full(len(points),np.inf)
    for col in range(near.shape[1]):
        for shift in [-1,0]:
            a=np.clip(near[:,col]+shift,0,len(path)-2)
            p=path[a];d=path[a+1]-p
            s=np.clip(np.einsum('ij,ij->i',points-p,d)/np.maximum(np.sum(d*d,axis=1),1.e-12),0,1)
            dd=np.linalg.norm(points-p-s[:,None]*d,axis=1)
            best=np.minimum(best,dd)
    return best


def graph_shapes(cx,cv,inverse,link,velocity,cosine=.8):
    dist,nb=cKDTree(cx).query(cx,k=17,workers=4)
    left=np.repeat(np.arange(len(cx)),16);right=nb[:,1:].ravel();dd=dist[:,1:].ravel()
    uv=cv/np.maximum(np.linalg.norm(cv,axis=1,keepdims=True),1.e-12)
    ok=(dd<=link)&(left!=right)&(np.linalg.norm(cv[left]-cv[right],axis=1)<=velocity)&(np.einsum('ij,ij->i',uv[left],uv[right])>=cosine)
    left,right,dd=left[ok],right[ok],dd[ok]
    # Symmetric union of nearest-neighbour proposals. Deduplicate without summing lengths.
    pairs=np.sort(np.column_stack([left,right]),axis=1)
    _,unique=np.unique(pairs,axis=0,return_index=True);pairs=pairs[unique]
    distances=np.linalg.norm(cx[pairs[:,0]]-cx[pairs[:,1]],axis=1)
    graph=coo_matrix((np.r_[distances,distances],(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(cx),len(cx))).tocsr()
    _,labels=connected_components(graph,directed=False)
    counts=np.bincount(labels);particle_counts=np.bincount(labels[inverse])
    descriptors=[];paths={}
    for group in np.flatnonzero(particle_counts>=100):
        idx=np.flatnonzero(labels==group);local=graph[idx][:,idx]
        first=dijkstra(local,directed=False,indices=0)
        a=int(np.argmax(first))
        second,prev=dijkstra(local,directed=False,indices=a,return_predecessors=True)
        b=int(np.argmax(second));chain=[b];current=b
        while current!=a:
            current=int(prev[current]);assert current>=0
            chain.append(current)
        path=cx[idx[np.array(chain[::-1])]]
        if len(path)<2:continue
        thickness=path_thickness(cx[idx],path)
        width=float(np.quantile(thickness,.9))
        robust_length=float(np.quantile(second,.95)-np.quantile(second,.05))
        slenderness=robust_length/max(2.*width,1.5)
        descriptors.append(dict(graph_group=int(group),occupied_cells=len(idx),N_particles=int(particle_counts[group]),
             approximate_diameter_kpc=float(second[b]),robust_length_kpc=robust_length,
             spine_distance_q90_kpc=width,path_slenderness=slenderness,path_nodes=len(path)))
        paths[int(group)]=path
    return labels,pd.DataFrame(descriptors),paths


def main():
    started=time.perf_counter();out=HERE/'PATH_TRIALS';out.mkdir(exist_ok=True)
    source=PIPE/'halo02_V21_FINAL.csv.gz';sourcehash=digest(source)
    final=pd.read_csv(source);ids=final.phase_row_index.to_numpy(int)
    x=final[XYZ].to_numpy(float);v=final[VEL].to_numpy(float)
    key=np.floor(x/.75).astype(np.int64);_,inverse=np.unique(key,axis=0,return_inverse=True)
    count=np.bincount(inverse)
    cx=np.column_stack([np.bincount(inverse,weights=x[:,j])/count for j in range(3)])
    cv=np.column_stack([np.bincount(inverse,weights=v[:,j])/count for j in range(3)])
    # Labels first used below for measuring the outputs, not constructing decisions.
    candidates=pd.read_csv(COMP/'final_catalogue_with_candidate_ids.csv.gz',usecols=['phase_row_index','candidate_id']).set_index('phase_row_index').loc[ids].candidate_id.to_numpy(str)
    patch=pd.read_csv(HERE.parent/'selection_diagnostics/V11_diagnostic_patch_index.csv')
    rows=[];masks={};group_rows=[]
    for link,vel in [(3.,40.),(3.,70.),(5.,40.),(5.,70.)]:
        print(f'Curved graph: link {link} kpc, local velocity difference {vel} km/s',flush=True)
        labels,stats,paths=graph_shapes(cx,cv,inverse,link,vel)
        graphname=f'L{int(link)}_DV{int(vel)}'
        stats.to_csv(out/(graphname+'_group_shapes.csv'),index=False)
        # Individual path points retained for reproducible inspection, never physical labels.
        np.savez_compressed(out/(graphname+'_paths.npz'),**{f'group_{k}':p for k,p in paths.items()})
        for threshold in [4.,5.,6.,7.,8.,10.]:
            name=graphname+f'_S{int(threshold)}'
            accepted=stats.loc[stats.path_slenderness>=threshold,'graph_group'].to_numpy(int)
            mask=np.isin(labels[inverse],accepted);masks[name]=mask
            row=dict(trial=name,N=int(mask.sum()),V11_retained=int(mask[candidates=='PV02_V0011'].sum()),
                     groups_accepted=len(accepted),link_kpc=link,velocity_difference_kms=vel,slenderness_minimum=threshold)
            for cid in PURE_CONTROLS:row[cid+'_retained_percent']=float(100*mask[candidates==cid].mean())
            row['minimum_control_retained_percent']=min(row[cid+'_retained_percent'] for cid in PURE_CONTROLS)
            for p in ['D03','D05','D06','D09']:
                sel=np.isin(ids,patch.loc[patch.diagnostic_patch.eq(p),'phase_row_index'])
                row[p+'_retained_percent']=float(100*mask[sel].mean())
            rows.append(row)
            for group in accepted:
                entry=stats[stats.graph_group.eq(group)].iloc[0].to_dict();entry.update(trial=name);group_rows.append(entry)
            fields=['phase_row_index']+XYZ+VEL+['Rgal_kpc','satellite_file_number','source_particle_row','progenitor_id','feh','alpha_fe','is_original_pca','is_velocity_addition']
            cat=final.loc[mask,fields].copy();cat['baseline_candidate_id']=candidates[mask]
            cat['experimental_graph_group']=labels[inverse][mask];cat['experimental_rule']=name
            cat.to_csv(out/(name+'_catalogue.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=1,mtime=0))
            plot_trial(out,name,x,mask,candidates)
            print(f'{name}: N={mask.sum():,}, V11={row["V11_retained"]:,}, minimum control retention={row["minimum_control_retained_percent"]:.1f}%',flush=True)
    np.savez_compressed(out/'all_trial_masks.npz',phase_row_index=ids,**masks)
    pd.DataFrame(rows).to_csv(out/'trial_summary.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'accepted_group_shapes.csv',index=False)
    component_rows=[]
    for name,mask in masks.items():
        for cid in np.unique(candidates):
            group=candidates==cid
            component_rows.append(dict(trial=name,candidate_id=cid,N_baseline=int(group.sum()),N_retained=int(mask[group].sum()),retained_percent=float(100*mask[group].mean())))
    pd.DataFrame(component_rows).to_csv(out/'component_retention.csv',index=False)
    assert digest(source)==sourcehash
    (out/'validation.json').write_text(json.dumps(dict(status='complete',rules=len(masks),source_hash=sourcehash,
         input_rows=len(final),occupied_cells=len(cx),code_hash=digest(Path(__file__)),position_cell_kpc=.75,
         graph_neighbours=16,minimum_velocity_cosine=.8,minimum_particles=100,
         minimum_width_diameter_floor_kpc=1.5,
         labels_or_progenitors_used_for_decisions=False,elapsed_seconds=time.perf_counter()-started),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
