"""Original chemistry formulas and plots; selection-independent diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parent
COLORS=['#1f77b4','#ff7f0e','#2ca02c']

def keys(frame):
    s=frame.sat_id.to_numpy(dtype=np.int64); p=frame.part_id.to_numpy(dtype=np.int64)
    assert ((s>=0)&(s<2**32)&(p>=0)&(p<2**32)).all()
    return (s.astype(np.uint64)<<np.uint64(32)) | p.astype(np.uint64)

def edges(values,width):
    lo=float(np.min(values));hi=float(np.max(values));pad=.04*(hi-lo)
    first=np.floor((lo-pad)/width)*width;last=np.ceil((hi+pad)/width)*width
    return first+np.arange(int(round((last-first)/width))+1)*width

def probability(counts):
    assert counts.sum()>0
    return counts/counts.sum()

def overlap(a,b):return float(np.minimum(probability(a),probability(b)).sum())

def progenitors(pid,mask):
    ids,n=np.unique(pid,return_counts=True);sid,s=np.unique(pid[mask],return_counts=True)
    selected=dict(zip(sid,s));count=np.array([selected.get(i,0) for i in ids]);q=float(mask.mean())
    frame=pd.DataFrame(dict(progenitor_id=ids,N_k=n,S_k=count))
    frame['R_k']=frame.S_k/frame.N_k;frame['E_k']=frame.R_k/q;frame['C_k']=frame.S_k/int(mask.sum())
    return frame.sort_values(['S_k','progenitor_id'],ascending=[False,True],ignore_index=True)

def plot_one_dim(h,counts,bin_edges,variable):
    fig,ax=plt.subplots(figsize=(8,6))
    labels=[f'Full halo (N={int(counts[0].sum()):,})',f'V10 selected (N={int(counts[1].sum()):,})',f'Excluding V10 (N={int(counts[2].sum()):,})']
    for count,color,label in zip(counts,COLORS,labels):
        density=count/(count.sum()*np.diff(bin_edges));assert np.isclose(np.sum(density*np.diff(bin_edges)),1)
        ax.stairs(density,bin_edges,label=label,color=color,linewidth=2)
    label='[Fe/H]' if variable=='feh' else '[alpha/Fe]'
    ax.set_xlabel(label);ax.set_ylabel('Normalized Density')
    ax.set_title(('MDF' if variable=='feh' else '[alpha/Fe]')+f' Comparison: Halo {h}, 50 < R <= 300 kpc')
    ax.legend();ax.grid(alpha=.3)
    fig.tight_layout()
    name='mdf' if variable=='feh' else 'alpha_fe'
    fig.savefig(ROOT/f'figures/halo{h}_pca_velocity_{name}_plot.png',dpi=300);plt.close(fig)

def plot_joint(h,selected,excluded,xe,ye):
    area=np.diff(xe)[:,None]*np.diff(ye)[None,:]
    hs=[c/(c.sum()*area) for c in [selected,excluded]]
    positives=np.concatenate([c[c>0] for c in hs]);norm=LogNorm(positives.min(),positives.max())
    for count,density,title,suffix in zip([selected,excluded],hs,['V10 selected candidates','Full halo excluding V10'],['stream','excluding_streams']):
        assert np.isclose(np.sum(density*area),1)
        fig,ax=plt.subplots(figsize=(10,7.5))
        mesh=ax.pcolormesh(xe,ye,np.ma.masked_where(density.T<=0,density.T),cmap='plasma',norm=norm,shading='auto')
        ax.set_title(f'Halo {h}: {title}\nJoint [Fe/H] and [alpha/Fe] distribution, N = {int(count.sum()):,}',fontsize=17,fontweight='bold',pad=16)
        ax.set_xlabel('[Fe/H]',fontsize=15);ax.set_ylabel('[alpha/Fe]',fontsize=15);ax.tick_params(labelsize=12)
        ax.set_xlim(xe[0],xe[-1]);ax.set_ylim(ye[0],ye[-1]);ax.grid(alpha=.18)
        colorbar=fig.colorbar(mesh,ax=ax,pad=.025);colorbar.set_label('Probability Density, log scale',fontsize=13);colorbar.ax.tick_params(labelsize=11)
        fig.tight_layout();fig.savefig(ROOT/f'figures/halo{h}_pca_velocity_{suffix}_joint_feh_alpha_fixed_bins.png',dpi=300,bbox_inches='tight');plt.close(fig)
    return dict(vmin=float(norm.vmin),vmax=float(norm.vmax))
