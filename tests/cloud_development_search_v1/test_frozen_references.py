import hashlib,json
from pathlib import Path
from research_search.common import write
from experiments.cloud_development_search_v1 import deliberation as d

def test_completed_phase_reference_identity_survives_migration(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new'
    for root in [old,new]:
        folder=root/'rounds/26';folder.mkdir(parents=True)
        write(folder/'DELIBERATION_INPUT.json',{'frozen':'input'})
        write(folder/'INITIAL_DIAGNOSTICS.json',[])
    hashes={str(p.relative_to(old)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (old/'rounds/26').iterdir()}
    write(new/'MIGRATION.json',dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(old),resume_round=26,predecessor_hashes=hashes))
    assert d.frozen_reference_folder(new,26)==old/'rounds/26'
    assert d.frozen_reference_folder(new,27)==new/'rounds/27'
    write(new/'rounds/26/INITIAL_DIAGNOSTICS.json',[{'changed':True}])
    import pytest
    with pytest.raises(ValueError,match='reference'):d.frozen_reference_folder(new,26)

def test_real_saved_phase_contexts_survive_midround_handoff(tmp_path):
    import os,shutil,pytest
    from experiments.cloud_development_search_v1 import controller as c
    from experiments.cloud_development_search_v1.continuation import restore_saved_rounds
    from research_search.common import read,fingerprint
    source=os.environ.get('CLOUD48_MIDROUND_SOURCE')
    if not source:pytest.skip('Saved mid-round source not supplied')
    old=Path(source);new=tmp_path/'new';folder=new/'rounds/26';folder.mkdir(parents=True)
    for name in ('DELIBERATION_INPUT.json','INITIAL_DIAGNOSTICS.json','ADDITIONAL_DIAGNOSTICS.json'):
        if (old/'rounds/26'/name).exists():shutil.copyfile(old/'rounds/26'/name,folder/name)
    hashes={str(p.relative_to(old)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (old/'rounds/26').glob('*.json')}
    write(new/'MIGRATION.json',dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(old),resume_round=26,predecessor_hashes=hashes))
    seen=restore_saved_rounds(old,26,max_rounds=300)['seen']
    import copy
    rotation=copy.deepcopy(c.DEFAULT);rotation['prior']['cue_rotation']=True;seen.add(fingerprint(rotation))
    roles=[]
    def call(label,role,context):
        original=read(old/'calls'/(label+'-request.json'))
        assert original['context']==context,role
        roles.append(role)
        return read(old/'replies'/(label+'.json'))
    class ReachedNumericalContinuation(Exception):pass
    def evaluate(candidate):raise ReachedNumericalContinuation
    callbacks=dict(call_role=call,classify_proposal=c.classify_proposal,evaluate_candidate=evaluate,
                   register_predictions=lambda *x:{'fixture':True})
    with pytest.raises(ReachedNumericalContinuation):
        d.run_round(new,{'proposal_pool_size':4},None,None,None,26,[],seen,float('inf'),callbacks)
    assert len(roles)>=8

def test_repeated_midround_migrations_keep_original_reference(tmp_path):
    import pytest
    roots=[tmp_path/str(i) for i in range(3)]
    for root in roots:
        folder=root/'rounds/26';folder.mkdir(parents=True)
        for name in ('DELIBERATION_INPUT.json','INITIAL_DIAGNOSTICS.json'):write(folder/name,{'original':True})
    def marker(root,prior):
        hashes={str(p.relative_to(prior)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (prior/'rounds/26').glob('*.json')}
        write(root/'MIGRATION.json',dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(prior),resume_round=26,predecessor_hashes=hashes))
    marker(roots[1],roots[0]);marker(roots[2],roots[1])
    assert d.frozen_reference_folder(roots[2],26)==roots[0]/'rounds/26'
    marker(roots[0],roots[2])
    with pytest.raises(ValueError,match='reference'):d.frozen_reference_folder(roots[2],26)
