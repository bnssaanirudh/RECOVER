from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('evidence/tep_v3'); F=P/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
r=pd.read_csv(P/'main_summary.csv')
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
pol=['feedback','restart','hold'];x=np.arange(3)
for i,(mode,label,color) in enumerate([(False,'Fault cleared','#287B8F'),(True,'Fault persists','#CA7B29')]):
 a=r[r.persistent==mode].set_index('policy').loc[pol]
 vals=a.witness/a.outside*100
 bars=ax.bar(x+(i-.5)*.36,vals,.36,label=label,color=color)
 for bar,k,n in zip(bars,a.witness,a.outside):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{k}/{n}',ha='center',fontsize=9)
ax.set_xticks(x,['Continue feedback','Restart feedback','Hold prior action'])
ax.set_ylabel('Recovery-witness rate (%)')
ax.set_ylim(0,46);ax.legend(frameon=False,loc='upper right')
ax.set_title('Paired simulator evaluation: anchors outside nominal band')
ax.text(.015,.96,'58 common anchors per policy and fault mode',transform=ax.transAxes,va='top',fontsize=9,color='#444')
fig.savefig(F/'recovery_witness_rates.png',dpi=220);plt.close(fig)
a=pd.read_csv(P/'witness_atlas.csv')
fig,axs=plt.subplots(1,2,figsize=(9,4.6),layout='constrained')
for ax,mode,title in zip(axs,[False,True],['Fault cleared','Fault persists']):
 m=np.full((5,3),np.nan);f=[1,2,4,5,6];d=[.25,.75,1.5]
 for row in a[a.persistent==mode].itertuples():m[f.index(row.fault),d.index(row.duration)]=row.witnessed/row.outside_anchors
 cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e8e8e8')
 im=ax.imshow(m,vmin=0,vmax=1,cmap=cmap,aspect='auto')
 for i,ff in enumerate(f):
  for j,dd in enumerate(d):
   q=a[(a.persistent==mode)&(a.fault==ff)&(a.duration==dd)]
   if q.empty:txt='N/A';color='#555'
   else:txt=f'{q.witnessed.iloc[0]}/{q.outside_anchors.iloc[0]}';color='white' if m[i,j]<.65 else 'black'
   ax.text(j,i,txt,ha='center',va='center',color=color)
 ax.set_xticks(range(3),d);ax.set_yticks(range(5),f);ax.set_xlabel('Fault duration (simulator hours)');ax.set_ylabel('Fault ID');ax.set_title(title)
fig.colorbar(im,ax=axs,label='Fraction witnessed',shrink=.85)
fig.savefig(F/'witness_atlas.png',dpi=220);plt.close(fig)
