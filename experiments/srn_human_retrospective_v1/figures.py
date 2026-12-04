"""Publication artifacts from frozen CSVs and archived paper panels only."""
from pathlib import Path
import json
import fitz
import numpy as np
import pandas as pd
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/srn-retrospective-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

COLORS={'A':'#d94a49','B':'#3668b4','NoContext':'#60646c','alternating':'#9256bd'}
NAMES=['No context information','Additive cue only','Presentation only','Both features']
PAIRS=[(0.,0.),(0.,.75),(.75,0.),(.75,.75)]
FINAL='open-ddf41a448e6f037e40281f5a4f45c59f'


def style():
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.labelsize':10,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})


def image_panel(ax,image,title):
 ax.imshow(image);ax.axis('off');ax.set_title(title,loc='left',fontweight='bold',pad=10)


def model_curve(ax,seq,condition,title):
 rows=seq[(seq.job_id==FINAL)&(seq.condition==condition)&(seq.config_presentation_strength==.75)&(seq.config_cue_strength==.75)&seq.primary]
 for b,block in rows.groupby('block'):
  context=block.context.iloc[0];color=COLORS[context]
  for seed,g in block.groupby('seed'):ax.plot((g.block-1)*9+g.sequence-1,g.loss,color=color,alpha=.25,lw=.7)
  mean=block.groupby('sequence').loss.mean();ax.plot((b-1)*9+mean.index-1,mean,color=color,lw=2)
  ax.axvspan((b-1)*9+.5,b*9+.5,color=color,alpha=.035)
 ax.set(xlabel='Analyzed sequence',title=title,xlim=(1,90));ax.grid(axis='y',alpha=.15)


def save(fig,out,name):
 for ext in ['png','pdf','svg']:fig.savefig(out/(name+'.'+ext),dpi=210,bbox_inches='tight')
 plt.close(fig)


def figures(out,paper):
 out=Path(out);style();seq=pd.read_csv(out/'sequences.csv',low_memory=False);trials=pd.read_csv(out/'trials.csv');ratios=pd.read_csv(out/'fixed_setting_seed_comparisons.csv');audit=json.loads((out/'AUDIT.json').read_text())
 paper_pdf=Path(paper)/'manuscript/manuscript.pdf';doc=fitz.open(paper_pdf);page=doc[14]
 clips={'paper_figure4C':fitz.Rect(376,125,543,225),'paper_figure4B':fitz.Rect(244,125,373,222),'paper_figure4_original':fitz.Rect(74,124,545,308)}
 for name,clip in clips.items():page.get_pixmap(matrix=fitz.Matrix(3.2,3.2),clip=clip).save(out/(name+'.png'))
 refC=plt.imread(out/'paper_figure4C.png');refB=plt.imread(out/'paper_figure4B.png')
 matched=ratios[(ratios.config_learning_rate==.06)&ratios.config_presentation_strength.isin([0,.75])&ratios.config_cue_strength.isin([0,.75])]
 fig=plt.figure(figsize=(14,10));grid=GridSpec(2,2,figure=fig,height_ratios=[1,1.05],hspace=.42,wspace=.30)
 ax=fig.add_subplot(grid[0,0]);image_panel(ax,refC,'A  Original paper: context-linked human learning')
 ax.text(.0,-.12,'Published Figure 4C: response time (ms); observations and fitted curves.\nLeft: Melody first. Right: Maze first. Reproduced from archived manuscript.',transform=ax.transAxes,fontsize=9,color='#515968')
 right=grid[0,1].subgridspec(1,2,wspace=.22);axes=[fig.add_subplot(right[0,i]) for i in range(2)]
 model_curve(axes[0],seq,'alternating_B','B  New SRN: B first');model_curve(axes[1],seq,'alternating_A','A first');axes[0].set_ylabel('Predictive loss (CE)');axes[1].set_ylabel('')
 limits=[ax.get_ylim() for ax in axes];low=min(v[0] for v in limits);high=max(v[1] for v in limits)
 for ax in axes:ax.set_ylim(low,high)
 axes[0].text(0,-.28,'Final combined-feature cell; seeds 22/23. Thin lines: individual seeds.\nRed = A (Maze-like); blue = B (Melody-like). No RT model fitted.',transform=axes[0].transAxes,fontsize=9,color='#515968')
 ax=fig.add_subplot(grid[1,0]);ax.axhline(1,color='#7a8392',ls=':',lw=1);ax.axhline(audit['human_reference_boundary_ratio'],color='#111827',ls='--',lw=1.5,label='Archived human ratio ≈2.03')
 for i,(p,c) in enumerate(PAIRS):
  g=matched[(matched.config_presentation_strength==p)&(matched.config_cue_strength==c)].sort_values('seed');x=i+np.linspace(-.12,.12,len(g));ax.scatter(x,g.boundary_ratio,s=38,color=['#8693a7','#e6a24c','#3f8f8c','#9557b5'][i],edgecolor='white',zorder=3);ax.plot([i-.2,i+.2],[g.boundary_ratio.mean()]*2,color='#1f2937',lw=2)
  ax.text(i,.025,f'n={len(g)} seeds',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,color='#596271')
 ax.set_xticks(range(4),['None','Cue','Presentation','Both']);ax.set_ylim(0,max(matched.boundary_ratio)*1.13);ax.set_ylabel('Alternating / single-context discontinuity');ax.set_title('C  Larger boundary discontinuities, with seed variability',loc='left',fontweight='bold');ax.legend(frameon=False,fontsize=9,loc='upper left');ax.grid(axis='y',alpha=.12)
 ax.text(0,-.25,'Absolute loss boundary: |sequence 2 − preceding sequence 10|.\nEach dot is a seed with both starting orders; bar is the mean.\nHuman and model ratios are descriptive; units and uncertainty differ.',transform=ax.transAxes,fontsize=9,color='#515968')
 ax=fig.add_subplot(grid[1,1])
 for i,(p,c) in enumerate(PAIRS):
  g=matched[(matched.config_presentation_strength==p)&(matched.config_cue_strength==c)]
  for offset,col,color,label in [(-.17,'late_active_gain','#257f79','Practiced context'),(.17,'late_inactive_gain','#b3bdca','Other context')]:
   ax.bar(i+offset,g[col].mean(),width=.29,color=color,label=label if i==0 else None);ax.scatter(i+offset+np.linspace(-.045,.045,len(g)),g[col],s=15,color='#26374b',alpha=.7,zorder=3)
 ax.axhline(0,color='#64748b',lw=.8);ax.set_xticks(range(4),['None','Cue','Presentation','Both']);ax.set_ylabel('Mean CE improvement per block, blocks 8–10');ax.set_title('D  Preferential learning retains substantial transfer',loc='left',fontweight='bold');ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.12)
 ax.text(0,-.25,'Same fixed settings and seeds as panel C (learning rate 0.06).\nAveraged within seed across both orders before seed summaries.\nNo independence is assigned to repeated blocks or control conditions.',transform=ax.transAxes,fontsize=9,color='#515968')
 fig.suptitle('Human-task-matched SRN lab: partial behavioral reproduction',x=.05,y=.99,ha='left',fontweight='bold',fontsize=17)
 fig.text(.05,.015,'Saved-data retrospective • No new training or agent calls • Human source: Gupta & Taylor, archived Figure 4 and registered transition summaries.',fontsize=9,color='#596271')
 save(fig,out,'paper_comparison')
 # All four cells from final completed factorial, including zero-information controls.
 fig,axs=plt.subplots(4,3,figsize=(14,13),gridspec_kw={'width_ratios':[1.15,1.15,.9]});allfinal=seq[(seq.job_id==FINAL)&seq.primary]
 for i,(p,c) in enumerate(PAIRS):
  for j,condition in enumerate(['alternating_B','alternating_A']):
   data=allfinal[(allfinal.config_presentation_strength==p)&(allfinal.config_cue_strength==c)&(allfinal.condition==condition)]
   for b,block in data.groupby('block'):
    color=COLORS[block.context.iloc[0]]
    for seed,g in block.groupby('seed'):axs[i,j].plot((g.block-1)*9+g.sequence-1,g.loss,color=color,lw=.7,alpha=.25)
    g=block.groupby('sequence').loss.mean();axs[i,j].plot((b-1)*9+g.index-1,g,color=color,lw=1.8)
   axs[i,j].set_title(NAMES[i]+' · '+('B first' if j==0 else 'A first'));axs[i,j].set_ylabel('Predictive CE');axs[i,j].grid(axis='y',alpha=.12)
  g=trials[(trials.job_id==FINAL)&(trials.config_presentation_strength==p)&(trials.config_cue_strength==c)]
  order=['NoContext','A_only','B_only','alternating_A','alternating_B'];values=[g[g.condition==x].mean_abs_boundary.mean() for x in order]
  axs[i,2].bar(range(5),values,color=['#8c96a4',COLORS['A'],COLORS['B'],'#9861bd','#b284cf'])
  for k,cond in enumerate(order):axs[i,2].scatter(k+np.linspace(-.08,.08,2),g[g.condition==cond].mean_abs_boundary,s=16,color='#1f2937',zorder=3)
  axs[i,2].set_xticks(range(5),['No cue','A only','B only','Alt A','Alt B'],rotation=25,fontsize=8);axs[i,2].set_title('All-block absolute boundaries');axs[i,2].set_ylabel('CE discontinuity')
 for ax in axs[-1,:2]:ax.set_xlabel('Analyzed sequence')
 fig.suptitle('Every final factorial cell · learning rate 0.06 · seeds 22 and 23',fontweight='bold',fontsize=16);fig.tight_layout(rect=(0,.025,1,.97));fig.text(.03,.008,'All conditions shown; no best-setting selection. Thin curves/dots are individual seeds; thick curves/bars are means. RT and latent-state fits are not modeled.',fontsize=9,color='#596271');save(fig,out,'final_factorial_all_cells')
 # Overall group curves expose any failure to capture the human mixing effect.
 fig,axs=plt.subplots(1,2,figsize=(12,4.8));image_panel(axs[0],refB,'Original paper: human overall learning')
 model=allfinal[(allfinal.config_presentation_strength==.75)&(allfinal.config_cue_strength==.75)].copy();model['group']=model.condition.replace({'alternating_A':'Alternating','alternating_B':'Alternating','A_only':'A only','B_only':'B only','NoContext':'No cue'})
 for label,color in [('No cue',COLORS['NoContext']),('A only',COLORS['A']),('B only',COLORS['B']),('Alternating',COLORS['alternating'])]:
  g=model[model.group==label].groupby(['block','sequence']).loss.mean().reset_index();axs[1].plot((g.block-1)*9+g.sequence-1,g.loss,color=color,label=label,lw=1.8)
 axs[1].set(xlabel='Analyzed sequence',ylabel='Predictive loss (CE)',title='New SRN: combined-feature cell');axs[1].legend(frameon=False,fontsize=9);axs[1].grid(axis='y',alpha=.15)
 fig.suptitle('Same comparison, different observables: human RT versus SRN prediction loss',fontweight='bold',fontsize=13);fig.tight_layout(rect=(0,.07,1,.94));fig.text(.025,.015,'Left: archived Figure 4B (observations and uncertainty). Right: seeds 22/23, no fitted RT mapping. First-block alternating and same-context controls coincide under matched initialization.',fontsize=8.5,color='#596271');save(fig,out,'overall_learning_comparison')
