"""Additional per-component diagnostics after the unchanged V10 graph partition."""
from pathlib import Path
import html,json
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
def component_diagnostics(h,frame,root,chem,science,minimum,movies):
 from split_final_candidate_structures import xyz_plot
 parent=pd.read_csv(science/f'Halo_{h}/parent_chemistry.csv',usecols=['sat_id','part_id','feh','alpha_fe'],float_precision='round_trip')
 mapping=json.loads((science/f'Halo_{h}/progenitor_mapping.json').read_text())
 lut={int(s['satellite_file_number']):int(s['progenitor_id']) for s in mapping['sources']}
 pid=parent.sat_id.map(lut);assert not pid.isna().any();pid=pid.to_numpy(np.int64)
 pk=chem.keys(parent);index=pd.Index(pk)
 fe=np.linspace(parent.feh.min(),parent.feh.max(),40);ae=np.linspace(parent.alpha_fe.min(),parent.alpha_fe.max(),40)
 xe=chem.edges(parent.feh.to_numpy(),.05);ye=chem.edges(parent.alpha_fe.to_numpy(),.025)
 rows=[]
 for cid,g in frame.groupby('candidate_id',sort=True):
  out=root/cid;out.mkdir(exist_ok=True)
  g.to_csv(out/(cid+'.csv.gz'),index=False,float_format='%.17g')
  ii=index.get_indexer(chem.keys(g));assert (ii>=0).all()
  mask=np.zeros(len(parent),bool);mask[ii]=True
  chem.progenitors(pid,mask).to_csv(out/'progenitor_contributions.csv',index=False)
  for var,edges in [('feh',fe),('alpha_fe',ae)]:
   n=np.histogram(g[var],edges)[0];assert n.sum()==len(g)
   pd.DataFrame(dict(left=edges[:-1],right=edges[1:],count=n)).to_csv(out/(var+'_histogram.csv'),index=False)
   fig,ax=plt.subplots(figsize=(8,6));ax.stairs(n/(len(g)*np.diff(edges)),edges,color='#1f77b4',linewidth=2)
   ax.set(xlabel='[Fe/H]' if var=='feh' else '[alpha/Fe]',ylabel='Normalized Density',title=f'Halo {h} | {cid} | N={len(g):,}')
   ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/(var+'_distribution.png'),dpi=160);plt.close(fig)
  count=np.histogram2d(g.feh,g.alpha_fe,bins=[xe,ye])[0].astype(np.int64);assert count.sum()==len(g)
  np.savez_compressed(out/'joint_histogram.npz',counts=count,feh_edges=xe,alpha_edges=ye)
  density=count/(len(g)*np.diff(xe)[:,None]*np.diff(ye)[None,:]);pos=density[density>0];lo=float(pos.min());hi=max(float(pos.max()),lo*(1+1e-6))
  fig,ax=plt.subplots(figsize=(8,6))
  mesh=ax.pcolormesh(xe,ye,np.ma.masked_less_equal(density.T,0),cmap='plasma',norm=LogNorm(lo,hi),shading='auto')
  ax.set(xlabel='[Fe/H]',ylabel='[alpha/Fe]',title=f'Halo {h} | {cid} | N={len(g):,}');fig.colorbar(mesh,ax=ax,label='Probability density')
  fig.tight_layout();fig.savefig(out/'joint_feh_alpha.png',dpi=160);plt.close(fig)
  if len(g)>=minimum:
   xyz=g[['x_kpc','y_kpc','z_kpc']].to_numpy()
   xyz_plot(xyz,f'Halo {h} | V10 | {cid}',out/(cid+'.png'),'Algorithmic component, not automatically a physical stream.')
   if movies:
    from make_rotating_candidate_videos import write_mp4
    write_mp4(out/(cid+'.mp4'),xyz,None,f'Halo {h} | {cid}',f'N={len(g):,}','Equal xyz scale; kpc')
  row=dict(candidate_id=cid,n_particles=len(g),original_G5=int(g.is_original_G5.sum()),additions=int(g.is_continuation_addition.sum()),media=len(g)>=minimum);rows.append(row)
  links=[]
  for p in sorted(out.iterdir()):
   if p.suffix in ['.png','.mp4']:links.append(f'<p><a href="{p.name}">{p.name}</a></p>')
   elif p.name!='INDEX.html':links.append(f'<p><a href="{p.name}">{p.name}</a></p>')
  (out/'INDEX.html').write_text('<!doctype html><meta charset="utf-8"><title>'+cid+'</title><h1>'+cid+'</h1><p>Algorithmic graph component. Whole-parent denominators for progenitor R/E/C; chemistry is post-selection.</p>'+''.join(links),encoding='utf-8')
  if len(rows)%10==0:print(f'Halo {h}: component chemistry {len(rows)} done',flush=True)
 pd.DataFrame(rows).to_csv(root.parent/'component_summary.csv',index=False)
def whole_movie(h,xyz,path,label):
 import imageio_ffmpeg
 from matplotlib.animation import FFMpegWriter
 from whole_halo_original import make_figure
 plt.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
 fig,ax=make_figure(xyz,h,label)
 writer=FFMpegWriter(fps=12,codec='libx264',bitrate=3000,extra_args=['-pix_fmt','yuv420p','-threads','2','-movflags','+faststart'])
 with writer.saving(fig,str(path),dpi=100):
  for i in range(96):ax.view_init(elev=30,azim=-60+360*i/96,roll=0);writer.grab_frame()
 plt.close(fig)
 reader=imageio_ffmpeg.read_frames(str(path));meta=next(reader);n=sum(1 for _ in reader)
 assert n==96,'Whole-halo MP4 did not fully decode'

