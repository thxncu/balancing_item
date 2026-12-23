"""Figures 1 and 2 from results/note_bounds.csv and results/note_r2_uk.csv"""
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent/'results'; D=pd.read_csv(R/'note_bounds.csv'); U=pd.read_csv(R/'note_r2_uk.csv',index_col=0); R2=U.R2obs.iloc[0]; U=U.iloc[:,:5]
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); fig,(ax,bx)=plt.subplots(1,2,figsize=(6.3,2.9)); fig.subplots_adjust(wspace=.32,left=.09,right=.96); lo=1.5e-4
for k,m,co,lab in (('oil','o','#1f5a92','Crude oil'),('gas','^','#c46a1b','Natural gas')):
    q=D.label.str.startswith(k); ax.plot(D.remainder[q],D.regression[q],m,ms=3.4,mfc='none',mec=co,mew=.8,label=lab)
ax.plot([lo,1],[lo,1],color='#6B6B6B',lw=.8); ax.axvline(1,color='#6B6B6B',lw=.8,ls='--'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-4,2)
ax.set_xlabel('Bound from the remainder'); ax.set_ylabel('Bound from all records'); ax.legend(loc='lower right'); ax.text(1.9,1.2e-2,'no information',rotation=90,fontsize=7,color='#6B6B6B',va='center')
pos={'Stock':8.1,'Production':2.75,'Imports':10.4,'Exports':4.15,'Refinery intake':13.35}
for (n,y),st,co in zip(U.items(),('-','--','-','-.','-'),('#1f5a92','#b05c12','#4d4d4d','#7a4a9e','#2a7356')):
    bx.plot(U.index,100*y,st,color=co,lw=1.3); bx.text(.98,pos[n],n,fontsize=7,ha='right',va='center',color=co)
bx.axvline(R2,color='#6B6B6B',lw=.8,ls='--'); bx.text(R2+.02,.9,r'$R^2_{\mathrm{obs}}$',color='#6B6B6B',va='center'); bx.set_xlim(0,1); bx.set_ylim(0,14); bx.set_xlabel('Limit $r^2$ on the unrecorded change'); bx.set_ylabel('Largest error share (%)')
for a,l in ((ax,'a'),(bx,'b')): a.text(-.18,1.02,l,transform=a.transAxes,fontsize=10,fontweight='bold')
fig.savefig(R/'figure1.png',dpi=300,bbox_inches='tight'); plt.close(fig)
# Figure 2
import numpy as np
Z=pd.read_csv(R/'note_r2.csv').groupby('label')[['r2min','R2obs']].first().reset_index(); Z['oil']=Z.label.str.startswith('oil'); Z['area']=Z.label.str[-2:]; Z=Z.sort_values('R2obs').reset_index(drop=True)
fig,axs=plt.subplots(1,2,figsize=(6.3,4.3),sharex=True); fig.subplots_adjust(wspace=.3,left=.1,right=.98,bottom=.11,top=.93)
for a,part in zip(axs,(Z.iloc[:22],Z.iloc[22:])):
    y=np.arange(len(part)); a.hlines(y,part.r2min,part.R2obs,color='#9a9a9a',lw=1.6)
    for o,m,l in ((True,'o','Crude oil'),(False,'^','Natural gas')):
        q=(part.oil==o).values; a.plot(part.R2obs[q],y[q],m,ms=4.2,color='black',ls='none',label=l+r', $R^2_{\mathrm{obs}}$'); a.plot(part.r2min[q],y[q],m,ms=4.2,mfc='white',mec='black',ls='none',label=l+r', $r^2_{\min}$')
    a.set_yticks(y,[t+('' if o else ' (gas)') for t,o in zip(part.area,part.oil)]); a.set_xlim(-.03,1.03); a.set_ylim(-.7,21.7); a.set_xlabel('Limit $r^2$')
axs[0].legend(loc='lower right')
for a,l in zip(axs,'ab'): a.text(-.17,1.02,l,transform=a.transAxes,fontsize=10,fontweight='bold')
fig.savefig(R/'figure2.png',dpi=300,bbox_inches='tight')
