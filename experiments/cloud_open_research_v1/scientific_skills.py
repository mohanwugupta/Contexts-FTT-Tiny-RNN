"""Versioned scientific guidance over existing tasks, focused inputs and decisions.

No model dispatch, scientific scoring, run mutation or resource policy lives here.
"""
import hashlib
from pathlib import Path
from .contract import digest

VERSION='scientific-skills-v1'
PROJECT=Path(__file__).resolve().parents[2]
DIRECTORY='docs/cloud_open_research_v1/scientific_skills_v1'
NAMES=('frame-question','generate-explanations','design-informative-experiment',
       'evaluate-evidence','update-research-direction','reflect-on-research')


def text_hash(text):
 return hashlib.sha256(text.encode('utf-8')).hexdigest()


def snapshot():
 skills=[]
 for name in NAMES:
  source=f'{DIRECTORY}/{name}/SKILL.md';content=(PROJECT/source).read_text()
  description=next(line[len('description: '):] for line in content.splitlines() if line.startswith('description: '))
  skills.append(dict(name=name,description=description,source=source,sha256=text_hash(content),content=content))
 value=dict(version=VERSION,skills=skills)
 return dict(value,sha256=digest(value))


def validate(value):
 if value.get('version')!=VERSION or tuple(x['name'] for x in value.get('skills',[]))!=NAMES:
  raise ValueError('Unknown scientific skill set')
 for item in value['skills']:
  if item['source']!=f"{DIRECTORY}/{item['name']}/SKILL.md" or text_hash(item['content'])!=item['sha256']:
   raise ValueError('Pinned scientific skill content changed')
 if digest({k:v for k,v in value.items() if k!='sha256'})!=value.get('sha256'):
  raise ValueError('Pinned scientific skill set changed')
 return value


def identity(value):
 validate(value)
 return dict(version=value['version'],sha256=value['sha256'],content_hashes={x['name']:x['sha256'] for x in value['skills']})


def task_identity(task):
 return identity(task.scientific_skills) if task.scientific_skills is not None else None


def help_for(topic,root=None):
 from .tasks import Task
 from research_search.common import read
 if root is None:
  value=snapshot();scope='Source documentation, not evidence of guidance deployed in any run'
 else:
  definition=read(Path(root)/'definition.json')
  task=Task.load(root,definition['task_manifest']) if definition.get('task_manifest') else None
  value=task.scientific_skills if task else None;scope='Exact run-pinned guidance; retrieval is not scientific success'
 if value is None:return dict(enabled=False,version=None,skills=[],notice='Legacy run; no scientific skills were pinned or retroactively deployed')
 validate(value)
 if topic=='scientific-skills':
  return dict(enabled=True,**identity(value),skills=[{k:v for k,v in x.items() if k!='content'} for x in value['skills']],retrieval='help topic=skill:<name>',notice=scope)
 name=topic.removeprefix('skill:')
 if name not in NAMES:raise ValueError('Unknown scientific skill; use scientific-skills')
 return dict(enabled=True,version=value['version'],skill_set_sha256=value['sha256'],**next(x for x in value['skills'] if x['name']==name),notice=scope)


def role_names(role):
 if role=='open_pi':return ('frame-question','update-research-direction','reflect-on-research')
 if role=='open_critic' or role.startswith('open_review_'):return ('frame-question','evaluate-evidence')
 return ('generate-explanations','design-informative-experiment')


def excerpt(item):
 # Exact paragraphs, not separately maintained copies of the skill instructions.
 body=item['content'].split('---',2)[2]
 paragraphs=[p for p in body.strip().split('\n\n') if not p.startswith('#')]
 return paragraphs[0]


def guidance(task,role,context):
 value=task.scientific_skills
 if value is None:return None
 validate(value)
 names=role_names(role)
 presented=[dict(name=x['name'],source=x['source'],sha256=x['sha256'],text=excerpt(x),help_topic='skill:'+x['name']) for x in value['skills'] if x['name'] in names]
 result=dict(version=value['version'],skill_set_sha256=value['sha256'],presented=presented,
     retrieval='Use existing help topic scientific-skills or skill:<name>. Any role may consult another skill through the pinned task/reference; PI may request help with its existing defer help_query plan.',
     authority='Reasoning guidance only. No changed objectives, protocols, permissions, resources or required additional calls. No self-modification; propose generic lessons for future versions separately from task facts and code fixes.')
 if role=='open_pi':
  loop=context.get('decision_loop',{});triggers=['ordinary_planning_boundary']
  if any(p.get('handoff') for p in loop.get('pending',[])):triggers.append('stagnation_handoff')
  if loop.get('outstanding_actions'):triggers.append('outstanding_followups')
  history=loop.get('research_direction_history',[])
  if len(history)>=2 and all(any(p.get('action')=='analyze' for p in h.get('plans',[])) for h in history[-2:]):triggers.append('successive_analysis_followups')
  if context.get('critique',{}).get('experiment_assessments') or context.get('research_logging',{}).get('pending_assessments'):triggers.append('new_assessments')
  if any(p.get('action')=='develop' for h in history[-1:] for p in h.get('plans',[])):triggers.append('branch_planning')
  result['reflection']=dict(triggers=triggers,objective_sha256=digest(dict(objective=task.patterns,criteria=task.interface)),
      objective_location='ORIGINAL RESEARCH OBJECTIVE at prompt start; success criteria and methods in STABLE CONTRACT and pinned TASK',
      instruction='Within this existing PI turn, briefly reconsider the original objective, what changed (including negative findings), inherited assumptions and a reasonable alternative. Is the current investigation still the best route, or merely improving a proxy? In existing decision.reason record why you continue, redirect, broaden, consolidate or defer; use existing plans/dispositions for actions and retain outstanding questions. When follow-ups repeat without new evidence, name the specific obstacle and a concrete change in retrieval, computation or question scope that can answer it within the remaining resources; if none is available, retain the unresolved finding and defer. Repeating consolidation alone is not a new method. A productive sustained investigation is valid; no forced pivot or extra call. Changing the objective, protocol or budget requires owner authority.')
 return result
