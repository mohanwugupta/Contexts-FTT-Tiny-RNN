"""Focused role views over complete immutable context; no evidence is destroyed."""
import copy,json
from dataclasses import asdict
from pathlib import Path
from research_search.common import sha
from . import records
from .contract import digest

VERSION='focused-v1'
CORE='''Use the unchanged behavioral target and matched controls. Primary boundary change is abs(CE incoming block sequence2 - CE previous block sequence10). Mean absolute boundary change means mean(abs(each signed boundary)), not abs(mean(signed changes)); keep learning/transfer gains signed. Human-task runs retain10blocks x10sequences, both alternating orders and A_only/B_only/NoContext controls, modeled10second breaks and declared reset policy. CE is a performance analogue, not measured RT. Learning, coverage, geometry and transport acknowledgement do not establish separate representations or causal switching. Missing evidence stays unknown; retain failures, reversals, deterioration and competing explanations. Resource/deadline, privacy, source-integrity and execution rules remain enforced and are not editable. Return the supplied role's schema.'''
ANALYST='''Own the stated question and the decision it informs. Use complete computed summaries before raw pages for comparisons. Cite exact evidence IDs; inspect coverage, matched identities, adverse cases and missing controls. Distinguish unresolved access, execution failures and scientific uncertainty. Conclude supported/unsupported/unresolved with reasons and missing evidence; a partial conclusion is valid. Do not train, generate executable analysis code, change budgets, search the web, or access private data. PI schedules experiments and critic evaluates judgments. A retained reference is accessible evidence, not proof that you read or understood it.'''


def is_analyst(role):return role.startswith('open_review_owner_')


def identities(value):
    """Use explicit routing fields, never substring-search text or row values."""
    found=set()
    if isinstance(value,dict):
        for k,v in value.items():
            if k in ['job_id','parent','analysis_owner_id','question_id','owner_id'] and isinstance(v,str):found.add(v)
            elif k in ['query','scope','routing','source','source_identity'] and isinstance(v,(dict,list)):found.update(identities(v))
    elif isinstance(value,list):
        for v in value:found.update(identities(v))
    return found


def route(role,context,messages):
    if not is_analyst(role):return list(messages),[]
    owner=context.get('analysis_owner',{});wanted={v for v in [owner.get('id'),owner.get('parent')] if isinstance(v,str)}
    wanted.update(x for x in owner.get('related_job_ids',[]) if isinstance(x,str))
    wanted.update(x for e in owner.get('evidence',[]) for x in identities(e))
    selected=[];deferred=[]
    for message in messages:
        # Human/owner messages and non-structured guidance always remain visible.
        automatic=str(message.get('id','')).startswith('evtbl-')
        structured=message.get('structured_evidence')
        target=message.get('target')
        explicit=(target==role or target==owner.get('id') or message.get('question_id')==owner.get('id'))
        if not automatic or structured is None or explicit or identities(structured)&wanted:selected.append(message)
        else:deferred.append(message)
    return selected,deferred


def prepare(root,label,task,role,context,guidance):
    root=Path(root)
    from .scientific_skills import guidance as skill_guidance
    skill_view=skill_guidance(task,role,context)
    if skill_view is not None:context=dict(context,scientific_reasoning=skill_view)
    full=dict(version=VERSION,task=asdict(task),context=context,owner_messages=guidance)
    path=root/'research_records/prompt_transport_v1'/(label+'-organized-'+digest(full)+'.json')
    records.seal(path,full);ref=dict(source=str(path.relative_to(root)),sha256=sha(path))
    selected,deferred=route(role,context,guidance);local=copy.deepcopy(context)
    from .evidence_registry import enabled as deterministic_enabled
    if role=='open_pi' and deterministic_enabled(root):
        from .tool_registry import REGISTRY
        tool=REGISTRY['behavior-query']
        local['saved_analysis_interface']=dict(placement='analyze plan request_json.saved_behavior_query; job_id must equal parent',payload_schema=tool['payload_schema'],example=tool['example'],
            execution='Host computes the explicit saved request once before the existing analyst turn, using the same CPU ledger. No scientific verdict or extra role is added.',
            followups='Use followup_owner_id for an explicitly linked same-job question; analysis_owner_id plus exact question and reanalysis_reason resumes an owner. Durable analysis_state retains answers/cursors. Select exact offered report_handle for reviews; host binds identities.')

    if is_analyst(role):
        owner=local.get('analysis_owner',{})
        from .evidence_registry import enabled,register
        if enabled(root) and owner.get('id'):
            delivered=register(root,owner,selected)
            owner['delivered_citations']=[{k:e[k] for k in ['id','source_identity','retained_source','retained_sha256']} for e in delivered]
            owner.setdefault('evidence_index',[]).extend(owner['delivered_citations'])
        owner.pop('instructions',None)
        if 'initial_context' in owner:
            owner['initial_context']=dict(retained_reference=ref,json_path=['context','analysis_owner','initial_context'],notice='Complete initial evidence retained. Read needed fields or run complete saved-data tools; a reference is not inspected content.')
        # Keep all current findings, uncertainties, adverse notes, missing evidence and latest data.
        if 'evidence_index' in owner:
            owner['evidence_index']=[{k:v for k,v in e.items() if k!='request'} for e in owner['evidence_index']]
    memory=local.get('research_memory')
    if isinstance(memory,dict) and isinstance(memory.get('analysis_ownership'),dict):
        ownership=memory['analysis_ownership'];questions=[]
        for index,q in enumerate(ownership.get('questions',[])):
            # Preserve every substantive conclusion and adverse/unknown statement.
            summary={k:v for k,v in q.items() if k not in ['evidence_index','reports']}
            summary['full_question_reference']=dict(ref,json_path=['context','research_memory','analysis_ownership','questions',index])
            summary['retained_evidence_items']=len(q.get('evidence_index',[]))
            summary['retained_report_count']=len(q.get('reports',[]))
            questions.append(summary)
        memory['analysis_ownership']=dict(ownership,questions=questions,
            view='Decision record: all question findings, adverse conclusions, latest reports and unresolved items kept; full evidence/report indexes retained by reference.')
    local['prompt_documents']=dict(version=VERSION,full_context=ref,
        deferred_messages=[dict(id=m.get('id'),json_path=['owner_messages',i],reason='Automatic structured result outside explicit question scope or scope unknown') for i,m in enumerate(guidance) if m in deferred],
        full_task_json_path=['task'],full_context_json_path=['context'],
        instruction='Full history and deferred packets remain exact in the retained record. Deferred does not mean irrelevant or false. Follow role_tool_access; a reference is not proof of inspection.')
    audit=dict(version=VERSION,role=role,source=ref,selected_message_ids=[m.get('id') for m in selected],deferred_message_ids=[m.get('id') for m in deferred],
        full_input_characters=len(json.dumps(full)),view_context_characters=len(json.dumps(local)),no_values_deleted_from_archive=True)
    if skill_view is not None:
        audit['scientific_skills']=dict(version=skill_view['version'],skill_set_sha256=skill_view['skill_set_sha256'],presented=skill_view['presented'],guidance=skill_view,input_source=ref)
    records.seal(root/'research_records/prompt_transport_v1'/(label+'-ORGANIZATION.json'),audit)
    return local,selected


def render(task,role,context,guidance):
    from .tool_registry import brief
    analyst=is_analyst(role)
    if analyst:
        role_task=ANALYST+'\nAVAILABLE TOOLS\n'+brief()
        contract=CORE
        stage='ANALYSIS QUESTION -> COMPLETE COMPUTATION -> INTERPRETATION -> PI HANDOFF'
    else:
        role_task=dict(task.roles).get(role,'Assess competing explanations, adverse evidence and the smallest justified next decision.' if role=='open_pi' else 'Independently challenge predictions, controls, interpretation and unresolved issues.')
        if role.startswith('open_patch_'):role_task='Return anchored edits against the supplied exact source and patch_task; preserve unchanged code and base hash.'
        elif role.startswith('open_revision_'):role_task='Return a complete runnable program for the supplied coherent revision request.'
        elif role.startswith('open_review_'):role_task='Analyze only supplied saved evidence and the specific question; retain adverse results and report incomplete coverage.'
        interface=task.interface
        if role in ['open_pi','open_critic'] or role.startswith('open_review_'):
            interface=interface.replace('Operational contract (not a proposed scientific mechanism): return executable Python with run(request, output_dir) and predict(request, checkpoint_dir).', 'Candidate implementation requirements (review criteria, not this turn\'s output): candidate programs implement run(request, output_dir) and predict(request, checkpoint_dir).')
        contract=CORE+'\n'+interface+'\n'+task.guidance
        if role=='open_pi':role_task+=' For analyze plans, include competing_explanations and discriminating_evidence (or explicitly exploratory) in request_json. For cross-job analyze questions, set request_json.related_job_ids to the explicit additional saved jobs whose evidence should be routed to that question. For documentation use action=defer with request_json={"help_query":{"topic":"index"}}; this is a saved-data help response, not a model/numerical job.'
        stage='DECISION' if role=='open_pi' else 'INDEPENDENT CRITIQUE' if role=='open_critic' else 'IMPLEMENTATION / DESIGN'
    # Scaffolding treatment and bounded literature access are preserved, not summarized away.
    from .tool_registry import role_tool_access
    local=dict(context);local['role_tool_access']=role_tool_access(role);scaffold=json.loads(task.scaffolding_json);literature=json.loads(task.literature_json)
    if scaffold is not None:local.setdefault('research_scaffolding',scaffold)
    if literature is not None:local['literature_access']=literature
    objective_label='ORIGINAL RESEARCH OBJECTIVE\n' if role=='open_pi' and task.scientific_skills is not None else ''
    return objective_label+task.patterns+'\nSTABLE CONTRACT\n'+contract+'\nSTAGE '+stage+'\nROLE '+role+': '+role_task+'\nOWNER MESSAGES '+json.dumps(guidance)+'\nCONTEXT '+json.dumps(local,separators=(',',':'))
