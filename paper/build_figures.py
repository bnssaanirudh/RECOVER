"""Deterministic vector figures generated from archived RECOVER-MTS numeric records.
Run from this repository, or set RECOVER_ROOT to the extracted evidence root.
No generated imagery, no simulated data added; the example trace is selected by
a documented deterministic condition and is illustrative, not representative.
"""
from pathlib import Path
import os,zipfile,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
ROOT=Path(os.environ.get('RECOVER_ROOT',Path(__file__).resolve().parent.parent))
OUT=Path(__file__).resolve().parent
F=OUT/'figures';D=OUT/'plot_data';F.mkdir(exist_ok=True);D.mkdir(exist_ok=True)
ST=ROOT/'stage/results'; FW=ROOT/'final_work'; AUD=ROOT/'inputs/recover_cpu_audit'
N1=ROOT/'inputs/RECOVER_MTS_N1_02c9eae19bed87f5_evidence.zip';N2=ROOT/'inputs/RECOVER_MTS_N2_995272db370790b8_evidence.zip'
navy='#1E5379'; orange='#B34E19'; teal='#137B73'; violet='#7355A3'; muted='#687581'; ink='#253447'; grid='#DCE3E9'; pale='#E7F4F0'; paper='#FFFFFF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':10.5,'axes.titleweight':'bold','axes.edgecolor':'#A5AFB9','axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':9,'ytick.labelsize':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'legend.fontsize':9,'figure.dpi':160,'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans'})
def archive(p,n):
 with zipfile.ZipFile(p) as z:return pd.read_csv(z.open(n))
def save(fig,name,data=None):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
 fig.savefig(F/(name+'.png'),dpi=350,bbox_inches='tight',pad_inches=.09)
 if data is not None:data.to_csv(D/(name+'.csv'),index=False)
 plt.close(fig)
def base(a,axis='y'):
 a.set_axisbelow(True);a.grid(axis=axis,color=grid,lw=.7);a.tick_params(length=3,pad=3)
def pct(a,axis='y',mx=1.02):
 (a.yaxis if axis=='y' else a.xaxis).set_major_formatter(PercentFormatter(1,decimals=0))
 if axis=='y':a.set_ylim(0,mx);a.set_yticks(np.linspace(0,1,5))
 else:a.set_xlim(0,mx);a.set_xticks(np.linspace(0,1,5))
def panel(a,label,title):
 a.set_title(label+'   '+title,loc='left',pad=7)
def legend(fig,items,ncol=2,y=.99):
 fig.legend(handles=items,loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,handlelength=2.2,columnspacing=1.6)
def litem(label,c,marker='o',ls='-'):
 return Line2D([],[],color=c,marker=marker,linestyle=ls,lw=2,markersize=5,label=label)
# 1. Schematic, not observed numerical data. Journal-style line art.
with plt.rc_context({'font.family':'DejaVu Serif','font.size':10,'mathtext.fontset':'dejavuserif','axes.labelsize':10,'axes.edgecolor':'#333333','axes.linewidth':.8,'xtick.color':'#333333','ytick.color':'#333333','text.color':'#222222','axes.labelcolor':'#222222'}):
    fig=plt.figure(figsize=(7.1,2.95))
    gs=fig.add_gridspec(1,2,width_ratios=[1.65,1],left=.09,right=.98,bottom=.17,top=.84,wspace=.31)
    ax=fig.add_subplot(gs[0,0]); bx=fig.add_subplot(gs[0,1])
    pre=np.linspace(-1.0,0,100)
    hist=1.20+.32*np.sin(2.5*np.pi*(pre+1))+.42*(pre+1)
    anchor=hist[-1]; t=np.linspace(0,1,120)
    # Illustrative trajectories all start exactly at the same anchor.
    good=.28+(anchor-.28)*np.exp(-5.6*t)
    fail=1.06+(anchor-1.06)*np.exp(-3.5*t)+.04*np.sin(8*t)
    invalid=anchor+.43*t+1.15*t**2
    ax.axvspan(-1,0,color='#eeeeee',zorder=0)
    ax.axvspan(.73,1,color='#e6e6e6',zorder=0)
    ax.axhline(.65,ls=':',lw=.9,c='#555555')
    ax.axvline(0,ls='--',lw=.9,c='#555555')
    ax.plot(pre,hist,c='#333333',lw=1.55)
    ax.plot(t,good,c='#18586a',lw=1.85)
    ax.plot(t,fail,c='#666666',lw=1.5,ls='--')
    ax.plot(t,invalid,c='#999999',lw=1.5,ls='-.')
    ax.scatter([0],[anchor],s=25,facecolor='white',edgecolor='#222222',zorder=4)
    ax.set(xlim=(-1,1.05),ylim=(0,4.05),xlabel='Time relative to anchor',ylabel='Deviation (schematic)')
    ax.set_xticks([-1,0,.73,1],['−L','0','H−D','H']);ax.set_yticks([.65],[r'$\varepsilon$'])
    ax.text(-.51,3.80,'History',ha='center',fontsize=9)
    ax.text(.865,3.80,'Dwell',ha='center',fontsize=9)
    ax.text(.98,good[-1]+.13,'Witness',ha='right',color='#18586a',fontsize=8.5)
    ax.text(.98,fail[-1]+.14,'Target not met',ha='right',color='#555555',fontsize=8.1)
    ax.text(.69,3.05,'Invalid path',ha='right',color='#666666',fontsize=8.1)
    ax.set_title('(a)  Shared anchor and policy branches',loc='left',fontsize=10.1,fontweight='normal',pad=10)
    # Explicit, illustrative outcomes; not a fabricated experiment.
    bx.set(xlim=(0,5),ylim=(0,4.3));bx.axis('off')
    bx.set_title('(b)  Witness test and query budget',loc='left',fontsize=10.1,fontweight='normal',pad=10)
    xs=[.60,2.05,3.16,4.35]
    for x,l in zip(xs,['Policy',r'$V_j$',r'$T_j$',r'$W_j$']):bx.text(x,3.75,l,ha='center',va='center',fontsize=9.5)
    bx.hlines([4.02,3.49,1.52],.1,4.85,colors='#555555',lw=[.9,.55,.9])
    for y,row in zip([3.10,2.48,1.87],[[r'$\pi_1$', '1','0','0'],[r'$\pi_2$','1','1','1'],[r'$\pi_3$','0','—','0']]):
        for x,l in zip(xs,row):bx.text(x,y,l,ha='center',va='center',fontsize=10,color='#18586a' if y==2.48 else '#222222')
    bx.text(.12,1.08,r'$W_j=V_j\wedge T_j$',fontsize=10)
    bx.text(.12,.55,r'$B=2:\;\max_{j\leq B} W_j=1$',fontsize=10)
    bx.text(.12,.05,'Example order: witness at query 2',fontsize=8.5,color='#555555')
    save(fig,'01_assessment_workflow')
# 2. Real trace, deterministic illustrative choice; keep post-anchor physical reference.
B=pd.read_csv(ST/'E5_clean_branches.csv');A=pd.read_csv(ST/'tank_anchors.csv')
q=B[(B.split=='test_shift')&B.persistent&B.eligible&B.valid]
hits=q[(q.policy=='LQI_light')&q.witness];fails=q[(q.policy=='PI_mid')&~q.witness]
aid=int(min(set(hits.anchor)&set(fails.anchor)));ar=A[A.anchor==aid].iloc[0];fam=int(ar.family)
P=np.load(ST/'tank_parameters.npz');T=np.load(ST/'tank_clean_trajectories.npz');t=np.arange(97)*5
rows=[];fig,ax=plt.subplots(2,1,figsize=(7.1,4.8),sharex=True);fig.subplots_adjust(left=.12,right=.98,bottom=.11,top=.80,hspace=.36)
for pol,idx,col in [('LQI light',7,teal),('PI mid',3,orange)]:
 j=np.flatnonzero((T['anchor']==aid)&T['persistent']&(T['policy']==idx));assert len(j)==1
 st=T['states'][j[0]];u=T['controls'][j[0]];error=np.max(np.abs(st[:,:2]-P['R'][fam,:2]),axis=1)
 success=bool(T['valid'][j[0]] and (error[42:49]<=.7).all() and error[0]>.7)
 assert success==(idx==7)
 ax[0].plot(t,error,color=col,lw=2,label=pol+(' (witness)' if success else ' (unresolved)'))
 ax[1].step(t[:-1],u[:,0],where='post',color=col,lw=1.8,ls='-',label=pol+' / pump 1')
 ax[1].step(t[:-1],u[:,1],where='post',color=col,lw=1.5,ls='--',alpha=.85,label=pol+' / pump 2')
 for i,ti in enumerate(t):rows.append({'anchor':aid,'family':fam,'policy':pol,'time_s':ti,'max_lower_error_cm':error[i],'voltage_1':u[i,0] if i<96 else np.nan,'voltage_2':u[i,1] if i<96 else np.nan,'valid_full_path':bool(T['valid'][j[0]]),'witness':success})
for a in ax:
 a.axvspan(210,240,color='#CDECE3',alpha=.8,zorder=0);a.axvline(240,color=muted,ls=':',lw=1.1);base(a);a.set_xlim(0,480);a.set_xticks([0,120,210,240,360,480])
ax[0].axhline(.7,color=ink,ls='--',lw=1);ax[0].text(477,.72,'0.7 cm target',ha='right',va='bottom',fontsize=8.4)
ax[0].set_ylabel('Max. lower-level error (cm)');panel(ax[0],'(a)','Checked recovery criterion')

ax[1].set_ylabel('Pump command (V)');ax[1].set_xlabel('Seconds after anchor');panel(ax[1],'(b)','Applied control commands')
ax[1].set_ylim(0,10.3)
legend(fig,[litem('LQI light (witness)',teal,'None'),litem('PI mid (unresolved)',orange,'None'),litem('Pump 1',muted,'None','-'),litem('Pump 2',muted,'None','--')],2,.98)
save(fig,'02_witness_trajectory',pd.DataFrame(rows))
# 3 TEP budget: true four matched conditions, no legend inside any plot.
b=archive(N1,'budget_summary.csv');b=b[b.phase.str.startswith('test')].copy()
fig,axs=plt.subplots(2,2,figsize=(7.15,5.1),sharex=True,sharey=True);fig.subplots_adjust(left=.11,right=.98,bottom=.10,top=.85,wspace=.19,hspace=.42)
for i,(ph,mode) in enumerate([('test_seen','cleared'),('test_unseen','cleared'),('test_seen','persistent'),('test_unseen','persistent')]):
 a=axs.flat[i];d=b[(b.phase==ph)&(b['mode']==mode)].sort_values('k');n=int(d.n.iloc[0]);assert len(d)==4
 for method,c,m,ls in [('fixed_rate',navy,'s','--'),('learned_rate',orange,'o','-')]:
  a.plot(d.k,d[method],color=c,marker=m,ls=ls,lw=1.9,markersize=5)
 a.set_xticks([1,2,3,5]);a.set_xlim(.75,5.25);pct(a);base(a)
 panel(a,'('+chr(97+i)+')',f'{ph.split("_")[1].capitalize()} / {mode} (n={n})')
 a.text(4.93,float(d.learned_rate.iloc[-1])+.045,f'{round(d.learned_rate.iloc[-1]*n)}/{n}',ha='right',va='bottom',fontsize=8.5,color=ink)
for a in axs[:,0]:a.set_ylabel('Witness yield')
for a in axs[1,:]:a.set_xlabel('Maximum simulation queries')
legend(fig,[litem('Development-fixed',navy,'s','--'),litem('History-based learned',orange)],2,.98)
save(fig,'03_tep_budget',b)
# 4 TEP coverage: distinguish rows and whole seed groups.
u=archive(N2,'uncertainty_summary.csv');keys=[('test_seen','cleared'),('test_seen','persistent'),('test_unseen','cleared'),('test_unseen','persistent')]
u=pd.concat([u[(u.phase==p)&(u['mode']==m)] for p,m in keys],ignore_index=True)
fig,ax=plt.subplots(1,2,figsize=(7.1,3.55),sharey=True);fig.subplots_adjust(top=.84,bottom=.15,left=.25,right=.98,wspace=.20)
labels=['Seen / cleared','Seen / persistent','Unseen / cleared','Unseen / persistent'];z=np.arange(4);co=[navy,navy,orange,orange]
for j,(a,col,title) in enumerate([(ax[0],'row_coverage','Episode-level coverage'),(ax[1],'all_group_coverage','Whole seed-group coverage')]):
 a.barh(z,u[col],color=co,height=.52,alpha=.91);a.set_ylim(3.55,-.55);pct(a,'x',1.17);a.set_xticks([0,.25,.5,.75,1]);base(a,'x');panel(a,'('+chr(97+j)+')',title)
 for i,v in enumerate(u[col]):
  num=round(v*(u.n.iloc[i] if j==0 else u.seed_groups.iloc[i]));den=int(u.n.iloc[i] if j==0 else u.seed_groups.iloc[i])
  a.text(v+.025,i,f'{num}/{den}',va='center',fontsize=9)
 a.set_yticks(z,labels);a.set_xlabel('Observed coverage')
ax[1].axvline(.9,color=muted,ls='--',lw=1.1)
save(fig,'04_tep_uncertainty',u)
# 5 Tank results: paired comparisons with exact percentages vs forest of cluster contrasts.
b=pd.read_csv(ST/'E4_E5_budget_metrics.csv');b=b[(b.condition=='clean')&(b.budget==2)].copy()
mp=pd.read_csv(ST/'E5_MPC_branches.csv');mp=mp[mp.eligible].groupby(['split','persistent']).witness.agg(['mean','size']).reset_index();mp['method']='nominal_mpc';mp['rate']=mp['mean'];mp['n']=mp['size'];mp['budget']=1
b=pd.concat([b,mp[b.columns.intersection(mp.columns)]],ignore_index=True)
methods=[('dev_greedy','Fixed',navy,'s'),('logistic','Learned',orange,'o'),('random_expected','Random',muted,'^'),('finite_pool_oracle','Pool oracle',teal,'D'),('nominal_mpc','MPC (1 query)',violet,'P')]
fig,axs=plt.subplots(1,2,figsize=(7.25,3.8),gridspec_kw={'width_ratios':[1.20,1]});fig.subplots_adjust(left=.205,right=.98,bottom=.17,top=.79,wspace=.44)
k=[('test_interpolation',0),('test_interpolation',1),('test_shift',0),('test_shift',1)];lab=['Interp. cleared','Interp. persistent','Shift cleared','Shift persistent']
for i,(m,labm,col,mk) in enumerate(methods):
 vals=[float(b[(b.split==s)&(b.persistent==p)&(b.method==m)].rate.iloc[0]) for s,p in k]
 axs[0].scatter(vals,np.arange(4)+(i-2)*.124,color=col,s=27,marker=mk,label=labm,zorder=4)
axs[0].set_yticks(range(4),lab);axs[0].set_ylim(3.5,-.5);pct(axs[0],'x',1.04);base(axs[0],'x');axs[0].set_xlabel('Witness yield');panel(axs[0],'(a)','Matched test anchors')
e=pd.read_csv(ST/'E5_family_bootstrap.csv');e=e[(e.budget==2)&(e.contrast=='logistic minus dev_greedy')].copy()
e=pd.concat([e[(e.split==s)&(e.persistent==p)] for s,p in k],ignore_index=True)
a=axs[1];a.axvline(0,color=muted,lw=1,ls='--')
for i,r in e.iterrows():
 c=orange if r.difference<0 else navy
 a.errorbar(100*r.difference,i,xerr=[[100*(r.difference-r.lo)],[100*(r.hi-r.difference)]],fmt='o',color=c,capsize=3,lw=1.75,ms=5,zorder=3)
 a.text(-83,i+.25,f'{100*r.difference:+.1f} pp',ha='left',fontsize=8,color=c)
a.set_yticks(range(4),lab);a.set_yticklabels([]);a.set_ylim(3.5,-.5);a.set_xlim(-86,12);a.set_xticks([-80,-60,-40,-20,0]);a.set_xlabel('Learned − fixed (pp)');base(a,'x');panel(a,'(b)','Paired family effect')
legend(fig,[litem(label,c,mk,'None') for _,label,c,mk in methods],3,.99)
save(fig,'05_tank_selector',b);e.to_csv(D/'05_tank_paired_effect.csv',index=False)
# 6 Independent PI search: no confusing mixture with policy-pool experiment.
g=pd.read_csv(FW/'gradient_free/seed_summary.csv');g=g[g.split=='test_shift'].copy()
fig,axs=plt.subplots(1,2,figsize=(7.1,3.1),sharex=True,sharey=True);fig.subplots_adjust(left=.11,right=.98,top=.77,bottom=.19,wspace=.20)
for i,(a,p) in enumerate(zip(axs,[False,True])):
 for me,c,mk in [('uniform_random',navy,'s'),('adaptive_perturb',orange,'o')]:
  v=g[(g.persistent==p)&(g.method==me)].groupby('query')['mean'].agg(['mean','min','max']);a.fill_between(v.index,v['min'],v['max'],alpha=.14,color=c,lw=0);a.plot(v.index,v['mean'],color=c,marker=mk,markersize=4,lw=1.9)
 a.set_xlim(.8,8.2);a.set_xticks([1,2,4,6,8]);pct(a);base(a);panel(a,'('+chr(97+i)+')','Persistent fault' if p else 'Cleared fault');a.set_xlabel('Maximum simulation queries')
axs[0].set_ylabel('Cumulative witness yield')
legend(fig,[litem('Uniform log-gain search',navy,'s'),litem('Adaptive perturbation',orange)],2,.98)
save(fig,'06_continuous_search',g)
# 7 Synthetic transfer: directly show loss of discrimination and paired effect (no extrapolated claims).
m=pd.read_csv(AUD/'recomputed_mining.csv');m=m[m['mode']==1].copy();f=pd.read_csv(AUD/'family_effects.csv');q=f[(f['mode']==1)&(f.k==2)&(((f.experiment==3)&(f.method=='robust_tcn_full16'))|((f.experiment==4)&f.method.str.startswith('robust_tcn__')))].copy()
a4=pd.read_csv(FW/'consolidated/gpu4_primary_recomputed.csv');q=pd.concat([q,a4],ignore_index=True);q['label']=['S2a','S2b / 271','S2b / 587','S2b / 991','S2b / mean']
fig,ax=plt.subplots(1,2,figsize=(7.15,3.45));fig.subplots_adjust(left=.18,right=.98,bottom=.18,top=.80,wspace=.65)
mods=['static_logistic','mlp','gru','tcn','transformer'];names=['Logistic','MLP','GRU','TCN','Transformer'];v=m.pivot(index='method',columns='split',values='auroc').loc[mods]
for i,(model,row) in enumerate(v.iterrows()):
 ax[0].plot([row.unseen,row.seen],[i,i],color='#BAC6D0',lw=2);ax[0].scatter(row.seen,i,c=navy,marker='s',s=35,zorder=3);ax[0].scatter(row.unseen,i,c=orange,marker='o',s=35,zorder=3)
ax[0].set_yticks(range(5),names);ax[0].set_ylim(4.5,-.5);ax[0].set_xlim(.60,1.01);ax[0].set_xticks([.6,.7,.8,.9,1.]);ax[0].set_xlabel('AUROC');base(ax[0],'x');panel(ax[0],'(a)','S1 persistent mining')
ax[1].axvline(0,color=muted,ls='--',lw=1)
for i,r in q.iterrows():
 c=teal if i==4 else (orange if i==0 else navy)
 ax[1].errorbar(100*r.delta,i,xerr=[[100*(r.delta-r.lo)],[100*(r.hi-r.delta)]],fmt='D' if i==4 else 'o',color=c,lw=2 if i==4 else 1.4,capsize=3,ms=5)
ax[1].set_yticks(range(5),q.label);ax[1].set_ylim(4.5,-.5);ax[1].set_xlim(-2.65,.55);ax[1].set_xticks([-2.5,-2,-1.5,-1,-.5,0,.5]);ax[1].set_xlabel('Robust TCN − fixed (pp)');base(ax[1],'x');panel(ax[1],'(b)','S2 unseen persistent, B=2')
legend(fig,[litem('Seen family',navy,'s','None'),litem('Unseen family',orange,'o','None')],2,.98)
save(fig,'07_synthetic_transfer',m);q.to_csv(D/'07_synthetic_paired_effect.csv',index=False)
# 8 Robustness: depict the seven actually tested corruption conditions only.
l=pd.read_csv(ST/'E4_closedloop_summary.csv');l=l[(l.split=='test_shift')&l.persistent&(l.policy=='LQI_light')].copy()
s=pd.read_csv(ST/'E3_tank_sensitivity.csv');s=s[(s.split=='test_shift')&s.persistent&(s.policy=='LQI_light')&(s.dwell==30)].copy()
conditions=[(0,0,False,'Clean'),(.2,0,False,'Noise 0.2 cm'),(.5,0,False,'Noise 0.5 cm'),(1,0,False,'Noise 1 cm'),(0,.2,False,'20% missing'),(0,.4,False,'40% missing'),(0,0,True,'Outage'),(.5,.2,True,'Compound')]
l=pd.concat([l[(l.noise_cm==noise)&(l.missing==miss)&(l.outage==out)].assign(label=label) for noise,miss,out,label in conditions],ignore_index=True)
assert len(l)==8
fig,axs=plt.subplots(1,2,figsize=(7.2,3.75),gridspec_kw={'width_ratios':[1.05,1]});fig.subplots_adjust(left=.23,right=.90,bottom=.17,top=.83,wspace=.63)
a=axs[0];yy=np.arange(len(l));a.barh(yy,l.witness_rate,color=[teal if i==0 else navy for i in range(len(l))],height=.54);a.set_yticks(yy,l.label);a.set_ylim(len(l)-.5,-.5);pct(a,'x',1.16);a.set_xticks([0,.25,.5,.75,1]);base(a,'x');a.set_xlabel('Witness yield');panel(a,'(a)','Feedback corruption')
for i,r in l.iterrows():a.text(r.witness_rate+.018,i,f'{r.witness_rate:.0%}',va='center',fontsize=8.4)
v=s.pivot(index='tolerance',columns='horizon',values='rate');a=axs[1];im=a.imshow(v.values,vmin=0,vmax=1,cmap='cividis',aspect='auto')
a.set_xticks(range(3),[str(x) for x in v.columns]);a.set_yticks(range(4),[f'{x:g}' for x in v.index]);a.set_xlabel('Horizon (s)');a.set_ylabel('Tolerance (cm)');panel(a,'(b)','30 s dwell')
for r in range(4):
 for c in range(3):a.text(c,r,f'{v.iloc[r,c]*100:.0f}',ha='center',va='center',color='white' if v.iloc[r,c]<.53 else '#17202B',fontsize=9)
# Mark the main 0.7 cm / 240 s setting.
a.add_patch(Rectangle((.5,.5),1,1,fill=False,edgecolor='white',lw=2));a.add_patch(Rectangle((.54,.54),.92,.92,fill=False,edgecolor=ink,lw=.8))
a.tick_params(length=0)
for sp in a.spines.values():sp.set_visible(False)
cax=fig.add_axes([.925,.17,.018,.66]);cb=fig.colorbar(im,cax=cax,ticks=[0,.25,.5,.75,1]);cb.ax.yaxis.set_major_formatter(PercentFormatter(1));cb.set_label('Witness yield',fontsize=9)
save(fig,'08_observation_and_target_robustness',l);s.to_csv(D/'08_target_sensitivity.csv',index=False)
print('Generated',len(list(F.glob('*.pdf'))),'vector figures. Illustrative trace anchor',aid,'family',fam)
