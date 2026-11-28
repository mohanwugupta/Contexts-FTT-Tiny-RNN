import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import pytest
from experiments.cloud_development_search_v1.native_auth import refresh_auth

def test_injected_or_linked_authentication_is_rejected():
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)
        (p/'auth.json').symlink_to('/home/agent/.codex/auth.json')
        with pytest.raises(ValueError):
            refresh_auth(p/'auth.json',p,9999999999)

def test_unexpired_official_login_needs_no_process():
    import base64,time
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)
        token='header.'+base64.urlsafe_b64encode(json.dumps({'exp':time.time()+3600}).encode()).decode().rstrip('=')+'.signature'
        data=json.dumps({'auth_mode':'chatgpt','tokens':{'access_token':token,'id_token':'id','refresh_token':'refresh','account_id':'account'}}).encode()
        (p/'auth.json').write_bytes(data)
        with patch('subprocess.Popen') as launch:
            assert refresh_auth(p/'auth.json',p,time.time()+100)==data
        launch.assert_not_called()
