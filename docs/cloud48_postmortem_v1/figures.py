import pathlib,json,csv,collections
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path(__file__).resolve().parent;e=p/'evidence';rows=list(csv.DictReader(open(e/'COMPARISONS.csv')));m=json.load(open(e/'METRICS.json'))
labels=[r['intervention'].replace('model.','').replace('target.','') for r in rows]
fig,axes=plt.subplots(1,3,figsize=(15,9),gridspec_kw={'width_ratios':[1.5,1,1]})
y=list(range(len(rows)))
axes[0].barh(y,[float(r['C_accuracy'])*100 for r in rows],color=['#149c95' if 'nominal_scale' in r['intervention'] else '#727fa6' for r in rows]);axes[0].axvline(100*3/7,color='black',ls='--',lw=1,label='DEFAULT 42.9%');axes[0].set_yticks(y,labels,fontsize=8);axes[0].invert_yaxis();axes[0].set_xlabel('Mean development C accuracy (%)');axes[0].legend(fontsize=8)
axes[1].barh(y,[int(r['competence_passed']) for r in rows],color='#727fa6');axes[1].set_yticks(y,[]);axes[1].invert_yaxis();axes[1].set_xlim(0,6);axes[1].set_xlabel('Competence checks passed / 6')
axes[2].barh(y,[int(r['joint_passed']) for r in rows],color='#d59438');axes[2].set_yticks(y,[]);axes[2].invert_yaxis();axes[2].set_xlim(0,8);axes[2].set_xlabel('Joint behavioral outcomes / 8')
fig.suptitle('26 completed comparisons: behavioral leads do not establish preserved representations',fontsize=13)
fig.text(.02,.015,'Two initialization seeds; four reused development tasks per seed. Descriptive candidate aggregates; round 45 excluded.\nLower-scale behavioral scores must not be treated as evidence of the owner\'s desired representation splitting.',fontsize=9)
fig.tight_layout(rect=[0,.06,1,.96]);fig.savefig(p/'scientific_results.svg');fig.savefig(p/'scientific_results.png',dpi=140);plt.close(fig)
phases=sorted(m['phase_costs'].items(),key=lambda v:-v[1]['known_tokens']);fig,ax=plt.subplots(figsize=(9,6));ax.barh([k for k,v in phases if v['known_tokens']],[v['known_tokens']/1e6 for k,v in phases if v['known_tokens']],color='#667fa4');ax.invert_yaxis();ax.set_xlabel('Known model tokens (millions)');ax.set_title('Recorded token cost by role phase\nOne unknown call excluded; repeated receipt events deduplicated');fig.tight_layout();fig.savefig(p/'role_costs.svg');plt.close(fig)
