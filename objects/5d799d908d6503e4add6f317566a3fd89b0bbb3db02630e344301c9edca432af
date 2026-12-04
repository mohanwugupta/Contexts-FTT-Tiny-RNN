"""Bounded prospective deliberation; accounting and numerical work stay in controller.

Callbacks are trusted adapters, never model-provided code. Every role uses a unique
immutable label. Only reconciled RecoverableRoleError is downgraded to feedback.
"""
import copy
from pathlib import Path
import time

from research_search.common import fingerprint, read, sha, write
from experiments.cloud_native_trial_v1.control import DEFAULT

PROPOSER_ROLES = ('delib_initialization', 'delib_learning', 'delib_capacity', 'delib_alternative')


def instruction_source(role):
    if role in ('delib_initialization', 'delib_capacity'):
        return 'initialization'
    if role in ('delib_learning', 'delib_alternative', 'delib_pool_revision'):
        return 'learning'
    return 'critic' if 'critic' in role else 'coordinator'


def role_instructions(role):
    common = ('All hypotheses and numerical predictions must be prospective before new training. '
              'Use saved facts and distinguish hypotheses from observed evidence. Two seeds support only descriptive inference. '
              'Do not change the scorer, budgets, activation=linear, full P2 prior or single DEFAULT-field constraint. ')
    if role.startswith('delib_pi_'):
        common += 'List addressed_message_ids only for owner message IDs actually answered in reason; use [] for unaddressed messages. Inclusion alone is not an acknowledgment. '
    if role == 'delib_pi_diagnostics':
        return common + ('You are the PI planning saved-evidence queries before independent pitches. '
                         'Return a bounded diagnostic request batch or an empty batch with a reason. Do not select an experiment in this phase.')
    if role in PROPOSER_ROLES:
        focus = {'delib_initialization':'initialization and checkpoint provenance',
                 'delib_learning':'learning dynamics and optimizer mechanisms',
                 'delib_capacity':'representational capacity under linear recurrence',
                 'delib_alternative':'the strongest competing explanation or falsification control'}[role]
        return common + ('Independently pitch one experiment focused on '+focus+'. Supply prediction_spec and bounded saved-only diagnostic_requests. '
                         'Choose the most discriminating feasible single-field intervention, not merely the largest expected gain.')
    if role == 'delib_comparison_critic':
        return common + ('Compare the whole eligible pool publicly. Identify competing explanations, weak predictions, confounds and '
                         'the information each experiment would add. This feedback will go to the single pool revision.')
    if role == 'delib_pool_revision':
        return common + ('Revise the supplied pool once using public critique and diagnostics. Keep each original proposal id. '
                         'Return at most four proposals; never resurrect an unavailable proposer. All revised predictions remain prospective.')
    if role in ('delib_pi_select', 'delib_pi_select_final'):
        return common + ('Select the eligible proposal id with greatest expected information gain, explaining discrimination between '
                         'competing explanations and feasibility, or stop. You may request one additional bounded diagnostic batch only '
                         'when additional_diagnostic_allowed is true. No automatic selection after a query request.')
    if role == 'delib_result_critic':
        return common + 'Evaluate registered prediction assessments before naming a failed prediction. Unassessed predictions have not failed.'
    return common + 'Review results and prediction assessments; retain, abandon, revise or stop. Preserve open questions for future fresh models.'


def _object(fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


def _requests_schema():
    # Diagnostic execution independently validates allowlisted requests and bounds.
    request = _object(dict(kind=dict(type='string', enum=['candidate_summary','checkpoint_metrics','competence_breakdown','bias_controls','paired_gains']),
                           candidate_id=dict(type='string'), update=dict(type=['integer','null'], minimum=0, maximum=330),
                           cue=dict(type=['string','null'], enum=['A','B','C','Mixed-average','NoContext',None])))
    return dict(type='array', items=request, maxItems=4)


def _proposal_schema():
    from .predictions import prediction_schema
    text = dict(type='string')
    config = _object({group:_object({key:dict(type=('boolean' if type(value) is bool else 'integer' if type(value) is int else ['number','null'] if value is None else 'number' if type(value) is float else 'string'))
                                      for key,value in values.items()}) for group,values in DEFAULT.items()})
    config['properties']['model']['properties']['recurrent_norm'] = dict(type=['number','null'])
    return _object(dict(id=text, hypothesis=text, prediction=text, alternative=text, config=config,
                        prediction_spec=prediction_schema(), diagnostic_requests=_requests_schema()))


def schema_for(role):
    text = dict(type='string')
    strings = dict(type='array', items=text, maxItems=12)
    if role in PROPOSER_ROLES:
        return _proposal_schema()
    if role == 'delib_comparison_critic':
        return _object(dict(comparison=text, explanations=strings, feedback=text))
    if role == 'delib_pool_revision':
        return _object(dict(proposals=dict(type='array', items=_proposal_schema(), maxItems=4), reason=text))
    if role == 'delib_result_critic':
        return _object(dict(failed_prediction=text, explanations=strings, cheapest_followup=text, recommendation=text))
    common = dict(reason=text, open_questions=strings, addressed_message_ids=strings)
    if role == 'delib_pi_diagnostics':
        return _object(dict(common, diagnostic_requests=_requests_schema()))
    if role in ('delib_pi_select', 'delib_pi_select_final'):
        return _object(dict(common, action=dict(type='string', enum=['select','diagnostic','stop']),
                            selected=text, diagnostic_requests=_requests_schema(), information_gain=text))
    if role == 'delib_pi_decision':
        return _object(dict(common, decision=dict(type='string', enum=['retain','abandon','revise','stop']), next_hypothesis=text))
    raise ValueError('Unknown deliberation role: '+role)


def _history_summary(history):
    # Mapping retains every round even when the controller bounds long arrays.
    def short(value, limit=240):
        if isinstance(value, str):
            return value if len(value) <= limit else value[:limit]+' [abridged; full record saved]'
        if isinstance(value, dict):
            return {k:short(v,limit) for k,v in value.items()}
        if isinstance(value, list):
            return [short(v,limit) for v in value]
        return value
    result = {}
    for index, entry in enumerate(history):
        packed = {key:short(entry[key]) for key in ('round','status','mechanism_status') if key in entry}
        if entry.get('issues'):
            packed['warnings']={role:{k:short(value[k],120) for k in ('status','reason') if k in value}
                                for role,value in entry['issues'].items() if isinstance(value,dict)}
        proposal = entry.get('proposal')
        if isinstance(proposal,dict):
            packed['proposal'] = {k:short(proposal[k],120) for k in ('id','hypothesis') if k in proposal}
            config=proposal.get('config',{})
            packed['changed_fields'] = {group+'.'+key:value for group,values in config.items()
                                        for key,value in values.items() if DEFAULT.get(group,{}).get(key)!=value}
        value = entry.get('result', {})
        if isinstance(value, dict):
            packed['result'] = {key:value[key] for key in ('candidate','classification','n_independent_seeds','scientific_conclusion') if key in value}
            packed['arms'] = {arm:dict(competence_passed=data.get('competence_passed'), competence_planned=data.get('competence_planned'),
                                        counts={k:v for k,v in data.get('counts',{}).items() if k in ('joint_four_outcome','C_useful','NoContext_useful')})
                              for arm,data in value.get('arms', {}).items()}
        if isinstance(entry.get('decision'),dict):
            packed['decision']={k:short(entry['decision'][k],120) for k in ('decision','reason') if k in entry['decision']}
        if entry.get('prediction_assessment'):
            assessment=entry['prediction_assessment']
            packed['prediction_assessment'] = dict(label=assessment.get('label'), outcomes=[{k:a[k] for k in ('status','supported','paired_median','independent_seeds') if k in a} for a in assessment.get('assessments',[])])
        result[str(index)] = packed
    return result


def frozen_reference_folder(root,round_number,_visited=None):
    """Retain verified original prompt references during mid-round recovery."""
    root=Path(root);folder=root/'rounds'/('%02d'%round_number)
    visited=set() if _visited is None else set(_visited)
    if root.resolve() in visited or len(visited)>=16:
        raise ValueError('Frozen reference migration cycle or depth exceeded')
    visited.add(root.resolve())
    marker=root/'MIGRATION.json'
    if not marker.exists():return folder
    migration=read(marker)
    if migration.get('fresh_phase_epoch'):return folder
    if migration.get('resume_round')!=round_number:return folder
    prior=Path(migration['predecessor'])/'rounds'/('%02d'%round_number)
    if not (prior/'DELIBERATION_INPUT.json').exists():return folder
    if migration.get('owner_authorized') is not True or migration.get('version')!='cloud-development-recovery-v1':
        raise ValueError('Invalid frozen reference migration')
    for name in ('DELIBERATION_INPUT.json','INITIAL_DIAGNOSTICS.json'):
        expected=migration.get('predecessor_hashes',{}).get('rounds/%02d/%s'%(round_number,name))
        if not expected or not (folder/name).is_file() or not (prior/name).is_file() or sha(folder/name)!=expected or sha(prior/name)!=expected:
            raise ValueError('Frozen phase reference changed')
    return frozen_reference_folder(prior.parent.parent,round_number,visited)


def run_round(root, definition, store, runtime, auth_path, round_number, history, seen, deadline, callbacks):
    """Run one bounded pool round; return history_entry without appending history.

    Required callback signatures: call_role(label, role, context),
    classify_proposal(reply), evaluate_candidate(candidate). Optional callbacks:
    diagnostic_packet(), execute_requests(requests), validate_prediction(spec),
    register_predictions(candidate_id,spec), assess_predictions(candidate_id,spec,registration),
    record_event(kind,value) (controller-owned idempotent observability),
    recoverable_role_error (exception class). Unknown accounting errors propagate.
    """
    pool_size = definition.get('proposal_pool_size', 4)
    if type(pool_size) is not int or pool_size not in (2, 4):
        raise ValueError('proposal_pool_size must be 2 or 4')
    root = Path(root)
    folder = root/'rounds'/('%02d' % round_number)
    folder.mkdir(parents=True, exist_ok=True)
    recoverable = callbacks.get('recoverable_role_error')
    if recoverable is None:
        from .controller import RecoverableRoleError
        recoverable = RecoverableRoleError
    issues = {}

    def record(kind, role_name, candidate=None, **details):
        if 'record_event' in callbacks:
            value = dict(round=round_number, role=role_name, protocol='deliberation-v1', **details)
            if candidate is not None:
                value['candidate_id'] = candidate['id']
            callbacks['record_event'](kind, value)

    def check():
        if time.time() >= deadline or (root/'STOP_REQUESTED').exists():
            raise RuntimeError('Deliberation deadline or stop request reached')

    def role(name, context):
        check()
        label = 'round-%02d-%s' % (round_number, name)
        epoch=definition.get('phase_epoch')
        if epoch:
            import re
            if not re.fullmatch('[a-z0-9-]{1,20}',epoch):raise ValueError('Invalid phase epoch')
            label+='-'+epoch
        try:
            reply = callbacks['call_role'](label, name, context)
        except recoverable as error:
            issues[name] = dict(status='rejected_output', reason=str(error))
            return None
        write(folder/(name+'.json'), reply, True)
        return reply

    def diagnostic_requests(requests):
        check()
        if not isinstance(requests, list) or len(requests) > 4:
            return dict(status='invalid_request', reason='At most four saved diagnostic requests allowed')
        if not requests:
            return []
        try:
            if 'execute_requests' in callbacks:
                return callbacks['execute_requests'](requests)
            from .diagnostics import execute_requests, compact_responses
            responses = execute_requests(root, requests, round_number=round_number)
            return compact_responses(root, responses, round_number=round_number, max_chars=4000)
        except (ValueError, TypeError) as error:
            return dict(status='invalid_request', reason=str(error))

    inputs_path = folder/'DELIBERATION_INPUT.json'
    if inputs_path.exists():
        base = read(inputs_path)
    else:
        if 'diagnostic_packet' in callbacks:
            packet = callbacks['diagnostic_packet']()
        else:
            from .diagnostics import build_evidence_packet
            packet = build_evidence_packet(root, history=history)
        base = dict(protocol='bounded-pool-v1', round=round_number, proposal_pool_size=pool_size,
                    history_summary=_history_summary(history), diagnostic_packet=packet,
                    pi_state=read(root/'PI_STATE.json') if (root/'PI_STATE.json').exists() else {},
                    backlog=read(root/'DELIBERATION_BACKLOG.json') if (root/'DELIBERATION_BACKLOG.json').exists() else {})
        if definition.get('memory_protocol')=='bounded-v6':
            admission=definition.get('admission_deadline_epoch',deadline)
            base['planning_window']=dict(deadline=admission if admission<float('inf') else None,completion_deadline=deadline if deadline<float('inf') else None,remaining_wall_seconds_at_snapshot=max(0,int(admission-time.time())) if admission<float('inf') else None,
                note='Original deadline cannot extend. Prefer feasible comparisons using exact completed priors when new background training cannot fit; no repeated training.')
        write(inputs_path, base, True)
    if base.get('proposal_pool_size', pool_size) != pool_size:
        raise ValueError('Frozen proposal pool size changed')
    migration=read(root/'MIGRATION.json') if (root/'MIGRATION.json').exists() else {}
    fresh_epoch=definition.get('phase_epoch') and migration.get('fresh_phase_epoch')==definition.get('phase_epoch')
    reference_folder=folder if fresh_epoch else frozen_reference_folder(root,round_number)

    def finish(status, selection=None, candidate=None, result=None, decision=None, assessment=None):
        entry = dict(round=round_number, status=status, issues=copy.deepcopy(issues))
        for key,value in [('selection',selection),('proposal',candidate),('result',result),('decision',decision),('prediction_assessment',assessment)]:
            if value is not None:
                entry[key] = value
        write(folder/'CONTINUATION.json', dict(history_entry=entry, seen_configs=[candidate['config']] if candidate else []), True)
        write(root/'PI_STATE.json', dict(round=round_number, status=status, selection=selection, decision=decision,
                                       open_diagnostic_questions=(decision or selection or plan or {}).get('open_questions', []),
                                       history_summary=_history_summary([*history,entry])))
        return dict(stop=(selection or {}).get('action')=='stop' or (decision or {}).get('decision')=='stop',
                    history_entry=entry, selected=candidate, selection=selection, result=result)

    # Durable input retains full backlog; prompts carry a compact view without
    # recursively copying earlier PI history into every future round.
    prompt_base = {key:copy.deepcopy(value) for key,value in base.items() if key not in ('pi_state','backlog')}
    prompt_base['pi_state'] = {key:base.get('pi_state',{}).get(key) for key in ('status','open_diagnostic_questions','selection','decision')}
    prompt_base['backlog'] = {item['key']:dict(candidate_id=item.get('candidate_id',item.get('proposal',{}).get('id')),
                                               candidate_hash=item.get('candidate_hash'),status=item.get('status'),
                                               hypothesis=item.get('proposal',{}).get('hypothesis','')[:120])
                              for item in base.get('backlog',{}).get('proposals',[]) if item.get('status')=='backlog'}
    if definition.get('memory_protocol')=='bounded-v6':
        from .working_memory import history_view,pi_view,backlog_view
        prompt_base['history_summary']=history_view(history)
        prompt_base['pi_state']=pi_view(base.get('pi_state',{}))
        prompt_base['backlog']=backlog_view(base.get('backlog',{}))
        prompt_base['archive_reference']=dict(path=str(reference_folder/'DELIBERATION_INPUT.json'),sha256=sha(inputs_path),
            note='Full historical inputs retained; working view collapses operational failures and bounds narrative/backlog detail')
        if definition.get('recovered_role_slots'):
            prompt_base['recovered_proposal_notice']='Some proposal slots reuse verified historical replies, generated from their original saved evidence; they are not new model calls or new experimental results. Recovery archive retains original inputs and provenance.'
    # PI's first call is a query plan, never experiment selection.
    plan = role('delib_pi_diagnostics', dict(prompt_base, instruction='Plan bounded saved-evidence diagnostics before pitches.'))
    if plan is None:
        return finish('diagnostic_plan_unavailable')
    diagnostic_path = folder/'INITIAL_DIAGNOSTICS.json'
    diagnostic = read(diagnostic_path) if diagnostic_path.exists() else diagnostic_requests(plan.get('diagnostic_requests', []))
    write(folder/'INITIAL_DIAGNOSTICS.json', diagnostic, True)
    shared = dict(prompt_base, diagnostic_plan=plan, requested_diagnostics=diagnostic,
                  competing_explanations=base.get('pi_state', {}).get('open_diagnostic_questions', []))
    pitches, initial_ids, pool_hashes = {}, {}, set()

    def classify(reply, owner, allow_hash=None):
        if not isinstance(reply, dict) or 'prediction_spec' not in reply:
            issues[owner] = dict(status='invalid', reason='Structured prospective prediction_spec required')
            return None
        try:
            if 'validate_prediction' in callbacks:
                callbacks['validate_prediction'](reply['prediction_spec'])
            else:
                import jsonschema
                from .predictions import validate_specs
                try:
                    validate_specs(reply['prediction_spec'])
                except jsonschema.ValidationError as error:
                    raise ValueError(error.message) from error
        except (ValueError, TypeError) as error:
            issues[owner] = dict(status='invalid_prediction', reason=str(error))
            return None
        assessed = callbacks['classify_proposal'](reply)
        if assessed['status'] != 'eligible':
            issues[owner] = assessed
            return None
        candidate = assessed['proposal']
        signature = fingerprint(candidate['config'])
        if signature in seen or (signature in pool_hashes and signature != allow_hash):
            issues[owner] = dict(status='duplicate', candidate_hash=signature)
            return None
        return candidate

    for name in PROPOSER_ROLES[:pool_size]:
        reply = role(name, shared)  # Independent identical packet, no peer pitches.
        if reply is None:
            record('proposal_unavailable', name, status='rejected_output', assessment=issues.get(name))
            continue
        candidate = classify(reply, name)
        if candidate is not None and candidate['id'] not in initial_ids:
            pitches[name] = candidate
            initial_ids[candidate['id']] = name
            pool_hashes.add(fingerprint(candidate['config']))
            record('proposal', name, candidate, status='proposed')
        else:
            record('proposal_unavailable', name, reply if isinstance(reply,dict) and 'id' in reply else None,
                   status='unavailable', assessment=issues.get(name, dict(status='duplicate_id')))
    backlog_path = root/'DELIBERATION_BACKLOG.json'
    def save_backlog(pool):
        records = copy.deepcopy(base.get('backlog', {}).get('proposals', []))
        for name,candidate in pool.items():
            key = '%02d:%s' % (round_number,name)
            records = [item for item in records if item.get('key') != key]
            records.append(dict(key=key, round=round_number, role=name, proposal=candidate,
                                candidate_hash=fingerprint(candidate['config']), seen=False, status='backlog'))
        write(backlog_path, dict(protocol='bounded-pool-v1', proposals=records))
        return records
    backlog = save_backlog(pitches)
    if not pitches:
        # Ordinary proposal roadblocks become feedback, not a stop or more
        # paid critique of an empty pool. The next round receives this warning.
        record('deliberation_warning','pool',status='empty_pool',
               instruction='No eligible proposals. Adjust proposals using saved issues next round; do not retry attempted calls.')
        return finish('empty_pool_warning')
    # Pool phases focus on proposals and queried evidence. The initial source
    # packet remains available through its immutable input identity; avoid
    # repeating it alongside a full focused diagnostic batch.
    pool_shared = dict(shared)
    if isinstance(diagnostic,list) and diagnostic:
        pool_shared.pop('diagnostic_packet', None)
        pool_shared['initial_evidence_reference'] = dict(path=str(reference_folder/'DELIBERATION_INPUT.json'), sha256=sha(inputs_path),
                                                        omission='Initial source packet saved; focused requested diagnostics supplied here')
    pool_shared.pop('backlog', None)
    pool_shared.pop('pi_state', None)
    critique = role('delib_comparison_critic', dict(pool_shared, proposals=pitches, issues=copy.deepcopy(issues)))
    if critique is None:
        return finish('comparison_critic_unavailable')
    revision = role('delib_pool_revision', dict(pool_shared, proposals=pitches, comparison_critique=critique,
                                               issues=copy.deepcopy(issues), instruction='One bounded revision; retain original proposal ids.'))
    if revision is not None:
        revised = {}
        for reply in revision.get('proposals', [])[:4]:
            owner = initial_ids.get(reply.get('id')) if isinstance(reply,dict) else None
            if owner is None or owner in revised:
                continue
            candidate = classify(reply, owner, fingerprint(pitches[owner]['config']))
            if candidate is not None:
                revised[owner] = candidate
                record('proposal_revised', owner, candidate, status='revised', config_hash=fingerprint(candidate['config']))
        # Invalid revisions retain original validated prospective pitch.
        pitches.update(revised)
    # Deduplicate revised pool before selection, preserving deterministic role order.
    unique = {}; hashes = set()
    for name,candidate in pitches.items():
        signature = fingerprint(candidate['config'])
        if signature not in hashes and signature not in seen:
            unique[name] = candidate
            hashes.add(signature)
    pitches = unique
    backlog = save_backlog(pitches)
    if not pitches:
        return finish('selection_unavailable')
    selection_context = dict(pool_shared, proposals=pitches, comparison_critique=critique,
                             revision_reason=(revision or {}).get('reason'), issues=copy.deepcopy(issues), additional_diagnostic_allowed=True)
    selection = role('delib_pi_select', selection_context)
    if selection and selection.get('action') == 'diagnostic':
        additional_path = folder/'ADDITIONAL_DIAGNOSTICS.json'
        additional = read(additional_path) if additional_path.exists() else diagnostic_requests(selection.get('diagnostic_requests', []))
        write(folder/'ADDITIONAL_DIAGNOSTICS.json', additional, True)
        final_context = dict(selection_context, additional_diagnostic_allowed=False,
                             prior_query_decision=selection, additional_diagnostics=additional)
        if isinstance(additional,list) and additional:
            final_context.pop('requested_diagnostics', None)
        final_context['prior_diagnostics_reference'] = dict(path=str(reference_folder/'INITIAL_DIAGNOSTICS.json'),
                                                           sha256=sha(folder/'INITIAL_DIAGNOSTICS.json'), omission='Earlier batch saved; latest focused batch supplied here')
        selection = role('delib_pi_select_final', final_context)
    if not selection or selection.get('action') != 'select':
        return finish('pi_stop' if selection and selection.get('action')=='stop' else 'selection_unavailable', selection=selection)
    candidates = {c['id']: (name,c) for name,c in pitches.items()}
    if selection.get('selected') not in candidates:
        return finish('selection_unavailable', selection=selection)
    owner,candidate = candidates[selection['selected']]
    candidate = copy.deepcopy(candidate)
    candidate['id'] = 'round-%02d-%s' % (round_number, owner)
    signature = fingerprint(candidate['config'])
    if signature in seen:
        return finish('selection_unavailable', selection=selection)
    check()
    write(folder/'PROPOSAL.json', candidate, True)
    if 'register_candidate' in callbacks:
        callbacks['register_candidate'](candidate)
    registration_path = folder/'PREDICTION_REGISTRATION.json'
    canonical_registration = root/'predictions'/candidate['id']/'REGISTRATION.json'
    if registration_path.exists():
        registration = read(registration_path)
    elif canonical_registration.exists():
        # Crash after exclusive registry commit, before phase snapshot: never reregister.
        registration = read(canonical_registration)
        if registration.get('candidate_id') != candidate['id'] or registration.get('specs') != candidate['prediction_spec']:
            raise ValueError('Persisted prediction registration changed')
    elif 'register_predictions' in callbacks:
        registration = callbacks['register_predictions'](candidate['id'], candidate['prediction_spec'])
    else:
        from .predictions import register_predictions
        registration = register_predictions(root, candidate['id'], candidate['prediction_spec'])
    write(folder/'PREDICTION_REGISTRATION.json', registration, True)
    seen.add(signature)
    for item in backlog:
        if item['round'] == round_number and item['role'] == owner:
            item.update(status='selected', seen=True, candidate_id=candidate['id'])
    write(backlog_path, dict(protocol='bounded-pool-v1', proposals=backlog))
    numeric_path = folder/'NUMERIC_RESULT.json'
    check()
    result = read(numeric_path) if numeric_path.exists() else callbacks['evaluate_candidate'](candidate)
    write(folder/'NUMERIC_RESULT.json', result, True)
    if (folder/'PREDICTION_ASSESSMENT.json').exists():
        assessment = read(folder/'PREDICTION_ASSESSMENT.json')
    elif 'assess_predictions' in callbacks:
        assessment = callbacks['assess_predictions'](candidate['id'], candidate['prediction_spec'], registration)
    else:
        from .predictions import assess_predictions
        assessment = assess_predictions(root, candidate['id'], candidate['prediction_spec'], registration=registration)
    write(folder/'PREDICTION_ASSESSMENT.json', assessment, True)
    result = dict(result, prediction_assessment=assessment)
    write(folder/'RESULT.json', result, True)
    # Full exact rows remain in immutable artifacts; roles get per-seed summaries
    # once, rather than the same assessment nested in both result and context.
    review_result = {k:v for k,v in result.items() if k not in ('prediction_assessment','arms')}
    review_result['arms'] = {arm:{k:v for k,v in data.items() if k not in ('per_seed_task','descriptive_seed_intervals')}
                             for arm,data in result.get('arms',{}).items()}
    review_result['full_result'] = dict(path=str(folder/'RESULT.json'), sha256=sha(folder/'RESULT.json'),
                                      omitted='Per-task rows and descriptive intervals remain in saved result')
    review_assessment = {k:v for k,v in assessment.items() if k not in ('assessments','sources')}
    review_assessment['assessments'] = [{k:v for k,v in item.items() if k!='paired_rows'} for item in assessment.get('assessments',[])]
    review_assessment['full_assessment'] = dict(path=str(folder/'PREDICTION_ASSESSMENT.json'),sha256=sha(folder/'PREDICTION_ASSESSMENT.json'),
                                               omitted='Exact paired rows remain in saved assessment')
    review_context = dict(history_summary=prompt_base['history_summary'], proposal=candidate, selection=selection,
                          result=review_result, prediction_assessment=review_assessment)
    criticism = role('delib_result_critic', review_context)
    write(folder/'CRITIC_ASSESSMENT.json', criticism or dict(status='unavailable'), True)
    decision = role('delib_pi_decision', dict(review_context, criticism=criticism,
                                              issues=copy.deepcopy(issues)))
    if decision is None:
        decision = dict(decision='revise', reason='Metered PI output unavailable; result retained without promotion', open_questions=[])
    write(folder/'DECISION.json', decision, True)
    return finish('evaluated', selection, candidate, result, decision, assessment)
