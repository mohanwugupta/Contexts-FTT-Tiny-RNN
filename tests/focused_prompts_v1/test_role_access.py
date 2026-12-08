import json
from experiments.cloud_open_research_v1.tasks import Task
from experiments.cloud_open_research_v1 import scientific_skills
from experiments.cloud_open_research_v1.prompt_transport import assemble


def task():
 return Task('synthetic','Original scientific objective','fixed interface','fixed guidance',(),prompt_organization='focused-v1',scientific_skills=scientific_skills.snapshot())


def test_critic_is_not_instructed_to_dispatch_analyst_tools(tmp_path):
 text=assemble(tmp_path,'critic',task(),'open_critic',{'missing_evidence':['negative control'],'history':[{'failed':True}]},[])
 assert 'Retrieve through kind=retained' not in text
 assert 'Full pinned methods/execution contract is available through help(topic=task)' not in text
 assert 'no direct tool' in text
 assert 'next_test' in text and 'uncertainties' in text
 assert 'negative control' in text and 'Original scientific objective' in text


def test_PI_has_existing_plan_access_and_analyst_has_command_access(tmp_path):
 for role in ['open_pi','open_review_owner_q_t1']:
  text=assemble(tmp_path,role,task(),role,{},[])
  if role=='open_pi':assert 'defer' in text and 'help_query' in text and 'no direct tool' not in text
  else:assert 'kind=retained' in text and 'kind=help' in text
