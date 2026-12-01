"""Open program interfaces; scientific methods are not a parameter allowlist."""
import ast,copy,hashlib,json,math,re
VERSION='open-research-v1'
ID=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}')
PROGRAM_SCHEMA=dict(type='object',additionalProperties=False,required=['id','hypothesis','alternative','source'],properties={k:dict(type='string',minLength=1,maxLength=100000 if k=='source' else 2000) for k in ['id','hypothesis','alternative','source']})
PLAN_SCHEMA=dict(type='object',additionalProperties=False,required=['action','program','parent','cpu_seconds','wall_seconds','request','reason','outcomes'],properties=dict(action=dict(type='string',enum=['pilot','full','extend','analyze','develop','defer','stop']),program=dict(type='string'),parent=dict(type=['string','null']),cpu_seconds=dict(type='integer',minimum=1,maximum=600),wall_seconds=dict(type='integer',minimum=2,maximum=900),request=dict(type='object',additionalProperties=True),research_log=dict(type='object'),reason=dict(type='string',minLength=1),outcomes=dict(type='string',minLength=1)))

def validate_program(value):
 import jsonschema
 try:jsonschema.validate(value,PROGRAM_SCHEMA)
 except jsonschema.ValidationError as e:raise ValueError("Invalid bounded program") from e
 if not ID.fullmatch(value['id']) or len(value['source'].encode())>100000:raise ValueError('Program identity/source bound')
 tree=ast.parse(value['source']);names={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
 if not {'run','predict'}<=names:raise ValueError('run and predict interfaces required')
 return copy.deepcopy(value)

def validate_plan(value):
 import jsonschema
 try:jsonschema.validate(value,PLAN_SCHEMA)
 except jsonschema.ValidationError as e:raise ValueError('Invalid bounded plan') from e
 if value['wall_seconds']<value['cpu_seconds'] or value['action']=='extend' and not value['parent']:raise ValueError('Invalid plan clock/parent')
 if len(json.dumps(value['request']).encode())>32768:raise ValueError('Request too large')
 return copy.deepcopy(value)

def score_predictions(probabilities,labels):
 if len(probabilities)!=len(labels) or not labels:raise ValueError('Prediction count differs')
 losses=[];correct=[]
 for row,label in zip(probabilities,labels):
  if len(row)!=4 or any(type(x) not in [int,float] or not math.isfinite(x) or not 0<=x<=1 for x in row) or abs(sum(row)-1)>1e-5:raise ValueError('Invalid probabilities')
  if type(label) is not int or label not in range(4):raise ValueError('Invalid label')
  losses.append(-math.log(max(row[label],1e-300)));correct.append(max(range(4),key=lambda i:row[i])==label)
 return dict(ce=sum(losses)/len(losses),accuracy=sum(correct)/len(correct),n=len(labels))

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
