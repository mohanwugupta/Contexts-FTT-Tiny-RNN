"""Small immutable-base edits; generated Python is never executed on the host."""
import ast,copy,hashlib,json
from pathlib import Path
from research_search.common import write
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


def static_interface(program):
 """Check two-argument binding without importing or executing generated code."""
 tree=ast.parse(program['source'])
 functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
 for name in ['run','predict']:
  node=functions.get(name)
  if node is None:raise ValueError(name+' interface missing')
  args=node.args;pos=args.posonlyargs+args.args;required=len(pos)-len(args.defaults)
  if required>2 or (len(pos)<2 and args.vararg is None) or any(v is None for v in args.kw_defaults):
   raise ValueError(name+' must accept two positional arguments without additional required arguments')


def develop(root,number,index,base,context,ask):
 """One bounded repair of a returned invalid patch; never retry a failed call."""
 role='open_patch_'+str(index);original=copy.deepcopy(context);current=original
 for attempt in range(2):
  reply=ask(role if attempt==0 else role+'_repair_1',current,number)
  path=Path(root)/'open_rounds'/str(number)/('REVISION_VALIDATION_%d_%d.json'%(index,attempt))
  try:
   revised=apply_revision(base,reply);static_interface(revised)
  except (ValueError,SyntaxError) as error:
   failure=dict(passed=False,kind=type(error).__name__,error=str(error),line=getattr(error,'lineno',None),column=getattr(error,'offset',None),text=getattr(error,'text',None),scope='static validation only; generated code not executed',attempt=attempt)
   write(path,failure,True)
   if attempt==1:raise
   current=dict(original,failed_patch=reply,validation_failure=failure,repair_instruction='Repair this returned patch against the SAME exact original base. Fix the reported validation error and retain the requested scientific change. One repair opportunity; do not change scope or claim runtime validation.')
  else:
   write(path,dict(passed=True,attempt=attempt,scope='AST syntax, anchors, base identity and static interface only; runtime unverified'),True)
   return revised,reply
