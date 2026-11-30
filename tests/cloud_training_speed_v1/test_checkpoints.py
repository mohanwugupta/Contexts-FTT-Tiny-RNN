import random
import numpy as np
import pytest
import torch
from experiments.cloud_training_speed_v1.checkpoints import atomic_legacy
from experiments.joint_phenotype_hypothesis_screen.common import digest, rng


def test_full_state_round_trip(tmp_path):
    torch.manual_seed(170012); np.random.seed(170012); random.seed(170012)
    model=torch.nn.Linear(3,2); optimizer=torch.optim.Adam(model.parameters())
    model(torch.ones(1,3)).sum().backward(); optimizer.step()
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng(),extra={'update':1})
    path=tmp_path/'progress.pt';atomic_legacy(path,state)
    assert digest(torch.load(path,weights_only=False))==digest(state)
    assert not path.with_suffix('.pt.pending').exists()


def test_serialization_failure_preserves_previous_commit(tmp_path,monkeypatch):
    path=tmp_path/'progress.pt';atomic_legacy(path,{'committed':True})
    before=path.read_bytes()
    def fail(value,path,**kwargs):
        path.write_bytes(b'partial');raise OSError('injected write failure')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(OSError):atomic_legacy(path,{'committed':False})
    assert path.read_bytes()==before
    assert torch.load(path,weights_only=False)=={'committed':True}


def test_legacy_restart_matches_uninterrupted_native_prior(tmp_path,monkeypatch):
    import gzip,json
    from pathlib import Path
    from research_search.runners import train
    from research_search.runners.candidate import DEFAULT,build_model
    from research_search.orchestration.store import Store
    from experiments.cloud_training_speed_v1.fast_store import FastStore
    from tests.cloud_training_speed_v1.test_fast_store import LIMITS
    tasks=json.load(gzip.open(Path(__file__).resolve().parents[2]/'experiments/cloud_native_trial_v1/assets/seed21000.json.gz','rt'))['background'][:1]
    class Boundary(Exception):pass
    class Interrupted(train.NativeRuntime):
        def check(self):
            if self.k==10:raise Boundary()
            super().check()
    results=[]
    for label in ['reference','legacy-restart']:
        torch.manual_seed(170012);np.random.seed(170012);random.seed(170012)
        folder=tmp_path/label
        store=Store(folder,LIMITS) if label=='reference' else FastStore(folder,LIMITS,install=True)
        store.control('running');model=build_model(DEFAULT,170012)
        if label=='legacy-restart':
            monkeypatch.setattr(train,'atomic',atomic_legacy)
            runtime=Interrupted(store,'prior',folder/'job',DEFAULT,170012,'restart-parity')
            with pytest.raises(Boundary):runtime.pretrain(model,DEFAULT,tasks)
            assert store.totals()['optimizer_steps']==10
        runtime=train.NativeRuntime(store,'prior',folder/'job',DEFAULT,170012,'restart-parity')
        runtime.pretrain(model,DEFAULT,tasks)
        assert store.totals()['optimizer_steps']==20
        results.append(digest(torch.load(runtime.path,weights_only=False)))
        if label=='legacy-restart':assert store.audit_counters()
        store.close()
    assert results[0]==results[1]
