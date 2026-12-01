"""Small immutable-base edits; generated Python is never executed on the host."""
import copy,hashlib,json
from .contract import validate_program

PATCH_SCHEMA=dict(type='object',additionalProperties=False,required=['id','hypothesis','alternative','base_source_sha256','edits','audit','deferred_work'],properties=dict(id=dict(type='string',minLength=1,maxLength=80),hypothesis=dict(type='string',minLength=1,maxLength=700),alternative=dict(type='string',minLength=1,maxLength=700),base_source_sha256=dict(type='string',pattern='^[a-f0-9]{64}$'),edits=dict(type='array',maxItems=4,items=dict(type='object',additionalProperties=False,required=['old','new'],properties=dict(old=dict(type='string',minLength=1,maxLength=4000),new=dict(type='string',maxLength=8000)))),audit=dict(type='string',minLength=1,maxLength=1200),deferred_work=dict(type='array',maxItems=6,items=dict(type='string',maxLength=300))))

def apply_revision(base,patch):
 import jsonschema
 try:jsonschema.validate(patch,PATCH_SCHEMA)
 except jsonschema.ValidationError as error:raise ValueError('Invalid bounded patch reply') from error
 if sum(len(e['old'])+len(e['new']) for e in patch['edits'])>24000:raise ValueError('Total patch text exceeds response headroom')
 source=base['source']
 if hashlib.sha256(source.encode()).hexdigest()!=patch['base_source_sha256']:raise ValueError('Patch base source hash differs')
 for edit in patch['edits']:
  if source.count(edit['old'])!=1:raise ValueError('Patch anchor must be unique in the exact current source')
  source=source.replace(edit['old'],edit['new'],1)
 if not patch['edits']:
  return copy.deepcopy(base)
 return validate_program(dict(id=patch['id'],hypothesis=patch['hypothesis'],alternative=patch['alternative'],source=source))


def patch_context(plan,base,history,training):
 original=copy.deepcopy(plan['request'])
 return dict(prior_program=base,base_source_sha256=hashlib.sha256(base['source'].encode()).hexdigest(),patch_task=original.get('patch_task') or ('Implement one coherent runnable step answering: '+plan['reason']+'. Include the specifically requested measurement/control when needed; preserve unrelated code and defer unrelated requests.'),requested_new_id=original.get('new_program_id',plan['program']),overall_question=plan['reason'],implementation_request=original,deferred_request_fields=[k for k in original if k not in ['source_program','new_program_id','patch_task']],history=history,A_B_training=training)
