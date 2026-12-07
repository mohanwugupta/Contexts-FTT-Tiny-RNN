"""Explicit immutable task inputs for the shared lifecycle, without global patching."""
import json
from dataclasses import dataclass,asdict
from pathlib import Path
from research_search.common import read,write,sha

@dataclass(frozen=True)
class Task:
 name: str
 patterns: str
 interface: str
 guidance: str
 roles: tuple
 scaffolding_json: str='null'
 literature_json: str='null'
 prompt_organization: str='legacy-v1'
 scientific_skills: dict | None=None

 def prompt(self,role,context,guidance):
  from experiments.srn_behavior_discovery_v2.protocol import safe_prompt
  if self.prompt_organization=='focused-v1':
   from .prompt_organization import render
   prompt=render(self,role,context,guidance);safe_prompt(prompt);return prompt
  if self.prompt_organization!='legacy-v1':raise ValueError('Unknown prompt organization version')
  local=dict(context);scaffold=json.loads(self.scaffolding_json);literature=json.loads(self.literature_json)
  if scaffold is not None:local.setdefault('research_scaffolding',scaffold)
  if literature is not None:local['literature_access']=literature
  task=dict(self.roles).get(role,'Assess actual available evidence and plan the cheapest informative next step.' if role=='open_pi' else 'Critically assess predictions, controls, supplied measurements and remaining uncertainty.')
  if role.startswith('open_patch_'):task='Return anchored edits for the supplied exact source and requested patch_task; do not return an entire replacement program.'
  elif role.startswith('open_revision_'):task='Return a complete runnable program for the supplied coherent revision request.'
  elif role.startswith('open_review_owner_'):
   from .analysis_owner import INSTRUCTIONS
   task=INSTRUCTIONS
  elif role.startswith('open_review_'):task='Analyze only the actually supplied saved evidence/source and answer its specific question; state incomplete coverage honestly.'
  prompt=self.patterns+'\n'+self.interface+'\n'+self.guidance+'\nROLE '+role+': '+task+'\nOWNER MESSAGES '+json.dumps(guidance)+'\nCONTEXT '+json.dumps(local,separators=(',',':'))
  safe_prompt(prompt);return prompt

 def save(self,root):
  if self.scientific_skills is not None:
   from .scientific_skills import validate
   validate(self.scientific_skills)
  path=Path(root)/'TASK.json';write(path,dict(version='explicit-task-v1',**asdict(self)),True)
  return dict(file='TASK.json',sha256=sha(path),version='explicit-task-v1')

 @classmethod
 def load(cls,root,manifest):
  root=Path(root).resolve();p=(root/manifest['file']).resolve()
  if not p.is_relative_to(root) or sha(p)!=manifest['sha256']:raise ValueError('Pinned task changed')
  value=read(p)
  if value.pop('version')!='explicit-task-v1':raise ValueError('Unknown task version')
  value['roles']=tuple(tuple(x) for x in value['roles'])
  if value.get('scientific_skills') is not None:
   from .scientific_skills import validate
   validate(value['scientific_skills'])
  return cls(**value)

def baseline_task():
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 return Task('behavior-only',b.PATTERNS,b.INTERFACE,b.GUIDANCE,tuple(b.TASKS.items()))

def human_task(*,scaffolding=False):
 from experiments.srn_behavior_discovery_v2 import baseline24 as b
 from experiments.srn_human_matched_v1 import protocol as h
 from .decision_support import GUIDANCE
 from .scientific_skills import snapshot
 roles=dict(b.TASKS,open_learning='Independently consider learning dynamics and competing context mechanisms under the fixed human schedule.')
 prefix='This is a fresh human-task-matched cohort under '+('a new owner-authorized two-hour pilot window.' if scaffolding else 'the inherited resource window.')
 return Task('human-matched',h.patterns(neutral=scaffolding),h.INTERFACE+'\n'+h.CONTRACT,prefix+b.METHODS_GUIDANCE+'\n'+GUIDANCE,tuple(roles.items()),prompt_organization='focused-v1',scientific_skills=snapshot())

def scaffolding_task(definition):
 from dataclasses import replace
 from experiments.srn_scaffolding_ab_v1.protocol import context
 from experiments.srn_scaffolding_ab_v1.launch import LITERATURE
 task=human_task(scaffolding=True)
 hours=definition.get('limits',{}).get('wall_seconds',7200)/3600
 if hours!=2:task=replace(task,guidance=task.guidance.replace('a new owner-authorized two-hour pilot window.',f'a new owner-authorized {hours:g}-hour study window.'))
 return replace(task,name='scaffolding-'+definition['research_scaffolding']['arm'],scaffolding_json=json.dumps(context(definition,[])),literature_json=json.dumps(LITERATURE))
