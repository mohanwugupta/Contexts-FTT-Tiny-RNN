import os,stat
from pathlib import Path
from research_search.common import sha
from experiments.cloud_open_research_v1.owner_successor import restore_worker_source_permissions


def test_only_pinned_worker_source_becomes_readable_with_restrictive_umask(tmp_path):
    old=os.umask(0o077)
    try:
        root=tmp_path/'run';p=root/'source/experiments/probe/module.py';p.parent.mkdir(parents=True);p.write_text('value=1\n')
        private=root/'private/secret';private.parent.mkdir();private.write_text('private')
        identity=sha(p);restore_worker_source_permissions(root,{'source_hashes':{'experiments/probe/module.py':identity}})
        for directory in [p.parent,p.parent.parent,root/'source']:
            assert stat.S_IMODE(directory.stat().st_mode)==0o755
        assert stat.S_IMODE(p.stat().st_mode)==0o644 and sha(p)==identity
        assert stat.S_IMODE(private.stat().st_mode)==0o600 and stat.S_IMODE(root.stat().st_mode)==0o700
    finally:os.umask(old)


def test_changed_or_escaped_pins_do_not_get_permission_changes(tmp_path):
    import pytest
    root=tmp_path/'run';p=root/'source/probe.py';p.parent.mkdir(parents=True);p.write_text('value=1');p.chmod(0o600)
    with pytest.raises(ValueError,match='changed'):restore_worker_source_permissions(root,{'source_hashes':{'probe.py':'0'*64}})
    assert stat.S_IMODE(p.stat().st_mode)==0o600
    with pytest.raises(ValueError,match='[Ee]scaped'):restore_worker_source_permissions(root,{'source_hashes':{'../source/probe.py':sha(p)}})


def test_successor_copy_preserves_worker_access_without_opening_metadata(tmp_path):
    from test_policy import donor
    from research_search.common import read,write
    from experiments.cloud_open_research_v1.owner_successor import clone_history
    old=donor(tmp_path);p=old/'source/experiments/probe.py';p.parent.mkdir(parents=True);p.write_text('value=1')
    d=read(old/'definition.json');d['source_hashes']={'experiments/probe.py':sha(p)};write(old/'definition.json',d)
    mask=os.umask(0o077)
    try:clone_history(old,tmp_path/'new')
    finally:os.umask(mask)
    target=tmp_path/'new/source/experiments/probe.py'
    assert stat.S_IMODE(target.stat().st_mode)==0o644
    assert stat.S_IMODE(target.parent.stat().st_mode)==0o755
    assert stat.S_IMODE((tmp_path/'new').stat().st_mode)==0o700


def test_worker_access_validation_catches_bad_modes_before_launch(tmp_path):
    import pytest
    from experiments.cloud_open_research_v1.owner_successor import validate_worker_source_permissions
    root=tmp_path/'run';p=root/'source/experiments/probe.py';p.parent.mkdir(parents=True);p.write_text('value=1');p.chmod(0o600)
    d={'source_hashes':{'experiments/probe.py':sha(p)}}
    with pytest.raises(ValueError,match='not readable'):validate_worker_source_permissions(root,d)
    p.chmod(0o644);p.parent.chmod(0o700)
    with pytest.raises(ValueError,match='not traversable'):validate_worker_source_permissions(root,d)
    restore_worker_source_permissions(root,d);validate_worker_source_permissions(root,d)
