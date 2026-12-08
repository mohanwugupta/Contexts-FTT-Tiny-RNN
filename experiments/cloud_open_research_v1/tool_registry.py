"""One registry for analyst schema, command descriptions, examples and callable help."""
import json
from dataclasses import asdict
from pathlib import Path

VERSION='analyst-tools-v1'

def entry(name,purpose,example,required=(),properties=None,details=''):
    return dict(name=name,purpose=purpose,example=example,payload_schema=dict(type='object',required=list(required),properties=properties or {},additionalProperties=True),details=details)

STRING=dict(type='string');ARRAY=dict(type='array');INT=dict(type='integer',minimum=0)
from experiments.lab_tools_v1.behavior_query import SCHEMA as BEHAVIOR_QUERY_SCHEMA
REGISTRY={x['name']:x for x in [
 entry('behavior-query','Compute an explicit saved trial/configuration selection with requested windows and metrics.',{'job_id':'saved-job','selection':{'configurations':[6]},'windows':{'early':[2,5],'late':[6,10]},'metrics':['identity','learning','boundaries','trajectories']},BEHAVIOR_QUERY_SCHEMA['required'],BEHAVIOR_QUERY_SCHEMA['properties'],'Complete selected trials and per-trial signed gains, starting losses, trajectories and matched-control contrasts. Expected coverage comes from explicit selection/saved design. No winner or scientific judgment is inferred.'),
 entry('help','Get exact tool inputs/examples or the pinned task contract.',{'topic':'saved-compare'},properties={'topic':STRING}),
 entry('saved-compare','Compare complete paired primary traces and optional safe checkpoint tensors.',{'left_job':'enabled-job','right_job':'disabled-job','checkpoints':True},['left_job','right_job'],{'left_job':STRING,'right_job':STRING,'keys':ARRAY,'checkpoints':dict(type='boolean')},'Default keys: explicit configuration, seed, condition. Missing/duplicate pairings and equally incomplete traces are not equality. Full retained output includes coverage, max discrepancy and first mismatch. Serialization hashes are not tensor equality.'),
 entry('behavior-summary','Compute complete host-scored trajectories, boundaries, gains and matched controls.',{'job_id':'saved-job'},['job_id'],{'job_id':STRING,'comparison':dict(type='object')},'Help topic comparisons provides templates. Optional comparison-v1 specifies metric, varies, held_fixed, match_keys, filters, windows, expected_cells; preserves the exact question. Seq2–10 block means; incoming boundary phases2–4/5–7/8–10. Mean absolute per-boundary change is separate from mean signed change. Retains starting losses, deterioration, reversals and coverage. CE is not RT.'),
 entry('assay-summary','Extract every nested update assay with branch comparisons and CE checks.',{'job_id':'saved-job'},['job_id'],{'job_id':STRING,'comparison':dict(type='object')},'Help topic comparisons provides templates. Optional comparison-v1 keeps fixed_probe advantages distinct from fixed_update contrasts and verifies identical starts. Compact coverage separates scanned files from answerable matched cells. Discovers published JSON: nested update_assay and cloned-update records, including separate cloned_update_assay.json. Unknown assay schemas are explicit coverage gaps. Keeps signed gains, missing branches, raw/equal-norm contrasts and norms. Saved probabilities permit independent CE arithmetic, not independent measurement of training.'),
 entry('evidence-locate','Locate measurement field paths across published saved JSON.',{'job_id':'saved-job','field':'update_assay'},['job_id','field'],{'job_id':STRING,'field':STRING},'Case-insensitive field-name substring search. Does not follow strings as file paths. A catalog/schema match is not measurement validity.'),
 entry('query','Compute a saved table, diagnostic or bounded-literature query.',{'table_query':{'job_id':'saved-job','table':'trials','columns':['trial_id','seed']}},details='Exactly one table_query, diagnostic_query or literature_query. Table filters, group_by, aggregates, offset and limit are available through the existing evidence service; null/all limit means all selected rows. Use diagnostic sections losses,learning_by_phase,learning_by_block,switching,controls,interventions. Literature is bounded saved notes, not live web.'),
 entry('page','Read the next row slice of an owned query result.',{'query_id':'q1','offset':10},['query_id','offset'],{'query_id':STRING,'offset':INT},'Use next_slice_row_offset from the prior query page. Complete requested slice is distinct from all source data.'),
 entry('artifact','Read a selected JSON section or artifact page from a published job.',{'job_id':'saved-job','artifact':'report.json','json_path':['trials'],'offset':0,'limit':10},['job_id','artifact'],{'job_id':STRING,'artifact':STRING,'json_path':ARRAY,'offset':INT,'limit':dict(type=['integer','null'],minimum=1)},'Prefer complete-computation tools for arithmetic. Follow returned next_command exactly. Every selected JSON value is retained with a hash.'),
 entry('retained','Select fields/pages from a hash-verified retained context or computed result.',{'source':'research_records/prompt_transport_v1/example.json','sha256':'actual-source-hash','json_path':['context'],'offset':0},['source','sha256'],{'source':STRING,'sha256':STRING,'json_path':ARRAY,'offset':INT},'Only approved retained prompt/artifact namespaces are readable. Use actual source/hash, not this example. Typed fragments preserve arrays and strings; incomplete pages are not full coverage.'),
 entry('source','Inspect the saved registered program implementation.',{'program':'program-id','source_symbol':'run'},properties={'program':STRING,'source_symbol':STRING,'source_offset':INT,'source_limit':dict(type='integer',minimum=1)},details='Returns saved source identity. Never executes the program or reads arbitrary files.'),
 entry('plot','Plot columns from a retained owned query result.',{'query_id':'q1','x':'block','y':'absolute','group_by':['condition']},['query_id','x','y'],{'query_id':STRING,'x':STRING,'y':STRING,'group_by':ARRAY,'title':STRING},'Descriptive saved-data plot; not an acceptance test or causal evidence.')
]}


def tools():return tuple(REGISTRY)


def command_schema():
    return dict(type='object',additionalProperties=False,required=['kind','payload_json'],properties=dict(kind=dict(type='string',enum=list(tools())),payload_json=dict(type='string')))


def brief():
    return '\n'.join(name+': '+REGISTRY[name]['purpose'] for name in tools())+'\nExact argument schemas are supplied in analysis_owner.tool_arguments when enabled; use them directly. Use kind=help, payload_json={"topic":"tool-name"} for exact arguments and examples. Commands are JSON objects with kind and payload_json (a JSON OBJECT STRING).'


def help_for(topic=None,root=None):
    if topic=='scientific-skills' or isinstance(topic,str) and topic.startswith('skill:'):
        from .scientific_skills import help_for as skill_help
        return skill_help(topic,root)
    if topic=='comparisons':
        from experiments.lab_tools_v1.comparisons import VERSION as comparison_version
        examples=[]
        for metric,varies,fixed,keys,tool in [
            ('absolute_boundary_controls','condition','seed_configuration_block',['seed','configuration','block'],'behavior-summary'),
            ('fixed_probe','update_context','probe_context',['record','requested_updates'],'assay-summary'),
            ('fixed_update','probe_context','update_context',['record','requested_updates'],'assay-summary')]:
            examples.append(dict(tool=tool,comparison=dict(version=comparison_version,metric=metric,varies=varies,held_fixed=fixed,match_keys=keys,filters={},windows={},expected_cells=0)))
        return dict(topic=topic,examples=examples,notice='Templates only: replace expected_cells=0 with the intended count from the question/design, specify filters/windows explicitly, and put comparison in analyze request_json. Zero is not an inferred count. The owned question passes this object to its summary tool; no scientific contrast is inferred from prose.')
    if topic in [None,'','index']:
        return dict(version=VERSION,tools=[dict(name=x,purpose=REGISTRY[x]['purpose']) for x in tools()],scientific_skills_help='topic=scientific-skills lists pinned guidance; topic=skill:<name> retrieves exact text',comparison_help='topic=comparisons supplies comparison-v1 templates for analyze request_json',task_help='topic=task retrieves the full pinned task and its scientific/execution contract')
    if topic=='task':
        if root is None:raise ValueError('Task help requires an existing run')
        from .tasks import Task
        root=Path(root);d=json.loads((root/'definition.json').read_text());task=Task.load(root,d['task_manifest'])
        return dict(version=VERSION,topic='task',task=asdict(task),source=d['task_manifest'],notice='Pinned task contract. Does not change task, budgets or evaluator.')
    if topic not in REGISTRY:raise ValueError('Unknown tool-help topic; use index')
    return dict(version=VERSION,**REGISTRY[topic])


def help_query(root,spec):
    from .contract import digest
    value=help_for(spec.get('topic'),root)
    return dict(identity=digest(value),table='tool_help',rows=[value],total_rows=1,offset=0,complete=True,source_identity=digest(value),query=spec,scope='Tool/task documentation only; no scientific judgment or execution')


def role_tool_access(role):
    """Describe only actions supported by the existing role response contract."""
    if role.startswith('open_review_owner_'):
        return 'Use kind=help for task/skill/tool documentation and kind=retained with actual source/hash plus json_path for retained evidence. Full exports remain available; a reference is not inspected evidence.'
    if role=='open_pi':
        return 'Use existing plans: action=defer with request_json.help_query for documentation, or action=analyze for a specific retained-evidence question. Host/analyst performs retrieval within that existing plan; do not claim a read before its result arrives.'
    if role=='open_critic':
        return 'This assessment turn has no direct tool calls. Judge supplied evidence only; put missing evidence in uncertainties and a retrieval/computation request for PI in next_test. Do not attempt analyst commands or claim retained references were inspected.'
    return 'This turn has no direct tool calls. Use supplied source/evidence and the existing response schema; identify missing material for PI rather than inventing a retrieval or a result.'
