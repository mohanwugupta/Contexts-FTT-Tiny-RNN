"""Behavioral observations and operational contract, without a network recipe."""
import copy,json
from pathlib import Path
from experiments.cloud_open_research_v1.contract import PROGRAM_SCHEMA
from experiments.cloud_open_research_v1.planning import schema_for
SEQUENCE=[2,3,0,2,1,3,0,1]
PATTERNS='''Use simple recurrent networks (SRNs) as a minimal model organism to reproduce these behavioral patterns:
People practice the identical sequence of movements in two contexts. Context does not change the correct sequence. Performance improves with practice, but alternating contexts can yield distinct context-linked learning curves rather than a single smooth shared trajectory. Returning to a context can disrupt performance relative to the preceding context. Practice in one context preferentially improves performance in that context, with substantially less improvement in the other. Context dependence can become smaller as practice continues; investigate whether the pattern persists across meaningful training rather than appearing only on the first switch. A single-context comparison should help distinguish ordinary learning changes from changes associated with switching.
Use predictive loss as the performance analogue; accuracy is secondary. Explain the behavior with a minimal SRN and test your account against a plausible alternative. These behavioral observations do not establish that separate internal representations exist. Choose and justify your implementation and learning procedure. No published mechanism, network recipe, winning settings or earlier experimental results are supplied. Preserve adverse and inconclusive outcomes. Do not claim a causal mechanism from endpoint loss, an absolute jump or hidden geometry alone.'''
INTERFACE='''Operational contract (not a proposed scientific mechanism): return executable Python with run(request, output_dir) and predict(request, checkpoint_dir). Use CPU PyTorch/numpy and standard Python already installed. Your model must be a minimal SRN: a shared recurrent hidden state and prediction head, rather than separate context experts or a lookup table. Select its implementation details yourself. No paper source/baseline model is available. Do not import prior lab modules. The task is next-symbol prediction on the provided four-symbol sequence with context labels A/B; its next-symbol targets are identical in both contexts. Input examples contain prefix, position and context; you choose the input representation. request['provided_training_data'] supplies these examples. Read arbitrary settings directly from request, including request.get('seed'); seed all randomness and preserve initialization identity. A fresh parent_checkpoint directory is empty; check a checkpoint FILE exists before loading it. Save a real final checkpoint/configuration, optimizer/RNG/data cursor where feasible, and declare prediction_artifacts or checkpoint so the host can independently score returned four-class probabilities. predict must return {'probabilities': [[p0,p1,p2,p3],...]} matching request['inputs'], without fitting or learning during prediction.
Save raw training history and a report.json with initial_losses and final_losses keyed A/B. For measured training blocks include segments containing start_step,end_step,active_context,active_loss_gain,inactive_loss_gain, computed from matched before/after loss probes. Save initial/boundary diagnostics needed to test your proposed explanation, clearly marking unavailable measurements. Distinguish signed loss increases/decreases from absolute changes and report both directions. Do not manufacture a switch cost by adding a penalty or adjusting logged losses. Keep observations separate from interpretation; special assays are auxiliary evidence. The host scores saved probabilities; it never imports generated code or unpickles its checkpoint. Report effective architecture, input representation, objective, hyperparameters, seeds, dependency versions and omissions in RESEARCH_METADATA.json. Return completed_optimizer_updates_this_run if known; it is a program report, not an independently enforced optimizer meter.
Generated code runs only inside the existing no-network/nonroot sandbox: no installation, subprocess, fork, networking or new threads. The bootstrap already configures single-threaded Torch/BLAS; do not reset interop-thread settings. Avoid plotting libraries inside workers; save data for host rendering. Write only output_dir, bounded64MiB. Use request['budget'] CPU/wall estimates and save before exhaustion. Kernels enforce CPU/wall limits. Failed or unknown calls are not automatically replayed. Source, predictions, measurements and receipts are retained. Prefer cheap discriminating pilots and coherent revisions. Missing evidence should trigger a specific diagnostic or output repair rather than a false scientific conclusion. Ordinary usage remains quota-controlled; no role may change budgets, policies, goals or evaluator.'''
REVIEW=copy.deepcopy(schema_for('open_critic'))
FINAL=copy.deepcopy(REVIEW)
FINAL['properties']['recommended_program']=dict(type='string');FINAL['required'].append('recommended_program')
FINAL['properties']['recommended_job']=dict(type='string');FINAL['required'].append('recommended_job')


def cases():
 return [dict(input=dict(prefix=SEQUENCE[:i+1],position=i,context=context),label=SEQUENCE[i+1]) for context in ['A','B'] for i in range(len(SEQUENCE)-1)]


def safe_prompt(prompt):
 from experiments.known_result_benchmark_v1.lab import safe_b_prompt
 safe_b_prompt(prompt)
 for text in ['six-unit','sigma0.7','weight_scale sets','RICH_CONFIG','POOR_CONFIG','linear_shared_private','srn.sweeps','confirmatory_srn','High_monotonic_seed']:
  if text in prompt:raise ValueError('Prior-study recipe or source leaked into stronger prompt')
 return True


def visible_context(root,store,history,programs):
 from experiments.cloud_open_research_v1 import research_cycle
 board=research_cycle.build(root,store,history);view=research_cycle.context(board)
 completed=[e for e in board['experiments'] if e['status']=='completed' and e['mode']!='evaluate'][-8:]
 visible={e['job_id']:e for e in view['experiments']};missing=[]
 for e in completed:
  v=visible.get(e['job_id']);obs=v.get('observations',{}) if v else {}
  if not v or not any(obs.get(k) for k in ['arms','host_evaluation','reported_scalar_metrics','switching','training_boundary_changes']):missing.append(e['job_id'])
 return dict(evidence_board=view,measurement_visibility=dict(completed_recent_job_ids=[e['job_id'] for e in completed],visible_job_ids=list(visible),unavailable_or_unparsed_measurements=missing,notice='Missing measurements are unknown, not zero and not scientific failure; retrieve listed artifacts or develop an output repair'),programs=programs,history_rounds=len(history))
