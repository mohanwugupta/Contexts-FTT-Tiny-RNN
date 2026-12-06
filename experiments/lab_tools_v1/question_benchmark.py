"""Portable deterministic replay of frozen published evidence; no provider calls."""
import copy,json,math,time
from pathlib import Path
from research_search.common import sha,write
from . import api
from .comparisons import identity


def replay(bundle,out):
 from .saved_analysis import summarize_cloned
 from .comparisons import boundary_comparison
 from experiments.srn_human_matched_v1.protocol import score_trace
 from experiments.cloud_open_research_v1 import analysis_owner as owner,decision_loop as loop
 bundle=Path(bundle).resolve();folder=api.output_directory(out,[bundle]);began=time.process_time()
 manifest=json.loads((bundle/'INPUT_MANIFEST.json').read_text())
 for name,h in manifest.items():
  p=bundle/name
  if p.is_symlink() or not p.resolve().is_relative_to(bundle) or sha(p)!=h:raise ValueError('Benchmark frozen input changed: '+name)
 def load(name):return json.loads((bundle/name).read_text())
 expected=load('EXPECTED.json');sums={'snapshot_horizon_pairs':0,'fixed_probe_positive':0,'fixed_update_positive':0,'contrasts':0};assays=[]
 def spec(metric,n):return dict(version='comparison-v1',metric=metric,varies='update_context',held_fixed='probe_context',match_keys=['record','requested_updates'],filters={},windows={},expected_cells=n)
 for name,n in [('assay80.json',80),('assay240.json',240)]:
  answer=summarize_cloned(load(name),spec('fixed_probe',n));assert answer['coverage']['answer_complete']
  for pair in answer['pairs']:
   assert pair['starting_probabilities_equal'];sums['snapshot_horizon_pairs']+=1
   sums['fixed_probe_positive']+=sum(v>0 for v in pair['fixed_probe'].values())
   sums['fixed_update_positive']+=sum(v>0 for v in pair['fixed_update'].values());sums['contrasts']+=2
  assays.append(answer);api.export(folder/(name.replace('.json','-answer.json')),answer)
 assert sums==expected['assay'],(sums,expected['assay'])
 trace=load('trace.json');audit=score_trace(trace,load('protocol.json'));metadata={t['trial_id']:t for t in trace['trials']}
 comparison=dict(version='comparison-v1',metric='absolute_boundary_controls',varies='condition',held_fixed='seed_configuration_block',match_keys=['seed','configuration','block'],filters={},windows=expected['boundary']['windows'],expected_cells=expected['boundary']['comparisons'])
 boundary=boundary_comparison(audit['trials'],metadata,comparison);assert boundary['complete']
 for key in ['reversals','comparisons','ties','signed_positive','signed_negative']:assert boundary[key]==expected['boundary'][key],key
 assert boundary['reversals_by_control']==expected['boundary']['by_control']
 for label in ['early','late']:assert math.isclose(boundary['window_means'][label],expected['boundary'][label+'_mean_absolute'],rel_tol=0,abs_tol=1e-12)
 api.export(folder/'boundary-answer.json',boundary)
 # Adversarial inputs retain known rows but cannot earn a reciprocal answer.
 cases=[]
 for name in ['missing_branch','unequal_starts','reported_only','duplicate_branch']:
  d=load('assay80.json');d['records']=d['records'][:1]
  if name=='missing_branch':d['records'][0]['branches']=d['records'][0]['branches'][:1]
  elif name=='unequal_starts':d['records'][0]['branches'][0]['before_probes']['A']['probabilities'][0]=[.25]*4
  elif name=='reported_only':
   for b in d['records'][0]['branches']:b.pop('after_probes')
  else:d['records'][0]['branches'].append(copy.deepcopy(d['records'][0]['branches'][0]))
  r=summarize_cloned(d,spec('fixed_probe',4));assert not r['coverage']['answer_complete'];cases.append(dict(case=name,coverage=r['coverage']))
 # Exercise actual report/check/disposition/memory functions using scripted roles.
 run=folder/'scripted-run';run.mkdir();write(run/'definition.json',{'decision_loop_version':loop.VERSION,'question_fidelity_version':'question-fidelity-v1'})
 q=owner.assign(run,dict(program='fixture',parent=None,request={'question':'Boundary attenuation and exceptions?','comparison':comparison},reason='retain supported pattern, correct wrong count'),boundary)
 ref='initial-'+q['evidence_identity'][:12];h=identity(comparison)
 answer=dict(status='concluded',verdict='supported',assessment='Attenuation with 24 reversals; candidate claim of27 is wrong',next_test='mechanism remains unresolved',uncertainties='no causal mechanism identified',claims=[dict(claim='attenuation survives the count correction',evidence_ids=[ref])],missing_evidence=['mechanism discrimination'],commands=[],observations='24/162;43 increases and11 decreases',interpretation='descriptive attenuation, not causal switching',coverage='162 matched cells',competing_explanations=['update magnitude and direction'],adverse_findings=['24 reversals'],answered_comparison_sha256=h)
 wrong=dict(answer,answered_comparison_sha256='swapped-fixed-update')
 partial=owner.run_question(run,q['id'],1,lambda *a:wrong);assert partial['status']=='working'
 cases.append(dict(case='swapped_comparison',answer_complete=False,feedback=partial['working_notes']))
 owner.run_question(run,q['id'],2,lambda *a:answer);p=loop.packet(run)['pending'][0]
 critic=dict(question_id=q['id'],report_sha256=p['report']['sha256'],assessment='Preserve attenuation; reject27, corrected24',controls='matched by seed/configuration/block',alternatives='mechanism unresolved',coverage='162/162',conclusion_follows='partly',comparison_sha256=h)
 pi=dict(question_id=q['id'],report_sha256=p['report']['sha256'],disposition='revise_claim',reason='correct numerical count while retaining attenuation',claim_change='24 rather than27 reversals; no mechanism claim',next_action='stop this arithmetic question',remaining_uncertainty='mechanism',decision_key='boundary-pattern',outcome='uncertainty_narrowed',comparison_sha256=h,followup_plan_indices=[],resolves_action_ids=[])
 loop.record(run,2,{'analysis_checks':[critic]},{'plans':[],'analysis_dispositions':[pi]});memory=loop.packet(run)
 assert not memory['pending'] and memory['decisions'][0]['pi']['claim_change']==pi['claim_change']
 result=dict(version='question-fidelity-benchmark-v1',input_manifest_sha256=sha(bundle/'INPUT_MANIFEST.json'),assay=sums,
  boundary={k:boundary[k] for k in ['reversals','comparisons','reversals_by_control','ties','signed_positive','signed_negative','window_means']},
  adverse_cases=cases,stages=dict(tool_values='verified against frozen arithmetic',analyst_use='scripted exact-comparison report',critic='scripted count correction without blanket rejection',PI='scripted revised claim retained in memory'),
  claim_limits=expected['claim_limits'],provider_calls=0,numerical_jobs=0,metered_CPU_seconds=time.process_time()-began,
  limits='Deterministic arithmetic and scripted workflow, not measured live-agent adoption, scientific yield or independent adjudication.')
 api.export(folder/'REPLAY.json',result);return result
