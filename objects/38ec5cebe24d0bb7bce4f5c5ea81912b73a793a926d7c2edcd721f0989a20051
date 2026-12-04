"""Renew the owner's private device login through the installed official CLI."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from experiments.cloud_role_runner_v1.contract import auth_bytes


def _expires(data):
    try:
        payload=json.loads(base64.urlsafe_b64decode(
            json.loads(data)['tokens']['access_token'].split('.')[1]+'==='))
        expiry=payload.get('exp')
        return expiry if isinstance(expiry,(int,float)) else None
    except (ValueError,KeyError,IndexError):
        return None


def refresh_auth(auth_file,root,deadline,force=False):
    """Return current auth bytes, refreshing only the separate device-login home."""
    path=Path(auth_file).absolute()
    if path.is_symlink() or path.resolve()==Path('/home/agent/.codex/auth.json'):
        raise ValueError('Only the separate owner-authorized device-login home can refresh')
    if path.name!='auth.json' or not path.is_file():
        raise ValueError('Existing private file-based device login required')
    data=auth_bytes(path.read_bytes())
    expiry=_expires(data)
    if not force and expiry is not None and expiry>time.time()+900:
        return data
    if time.time()>=deadline:
        raise RuntimeError('Campaign deadline reached before credential renewal')
    directory=Path(root)/'credential_renewals'/('renewal-'+uuid.uuid4().hex)
    directory.mkdir(parents=True,mode=0o700)
    original=Path('/home/agent/.codex/auth.json')
    original_hash=hashlib.sha256(original.read_bytes()).digest()
    environment=os.environ.copy()
    environment['CODEX_HOME']=str(path.parent)
    environment['CODEX_SQLITE_HOME']=str(path.parent/'sqlite')
    Path(environment['CODEX_SQLITE_HOME']).mkdir(mode=0o700,exist_ok=True)
    command=['/opt/codex/bin/codex','-c','cli_auth_credentials_store="file"','app-server','--stdio']
    receipt=dict(command=command,method='account/read',refreshToken=True,passed=False,model_requests=0)
    (directory/'COMMAND.json').write_text(json.dumps(receipt,indent=2)+'\n')
    start=time.monotonic()
    limit=min(30,deadline-time.time())
    process=None
    def send(value):
        process.stdin.write((json.dumps(value)+'\n').encode())
        process.stdin.flush()
    try:
        with (directory/'stdout.private.log').open('xb',buffering=0) as stdout, (directory/'stderr.private.log').open('xb',buffering=0) as stderr:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                                     env=environment,start_new_session=True)
            send(dict(id=0,method='initialize',params=dict(
                clientInfo=dict(name='srn-private-login-renewal',version='1'),
                capabilities=dict(experimentalApi=False))))
            pending=b''
            with (directory/'stdout.private.log').open('rb') as reader:
                while time.monotonic()-start<limit and not receipt['passed']:
                    pending+=reader.read()
                    while b'\n' in pending:
                        line,pending=pending.split(b'\n',1)
                        try:value=json.loads(line)
                        except ValueError:continue
                        if 'id' not in value:continue
                        if 'error' in value:
                            receipt['rpc_error_code']=value['error'].get('code')
                            raise RuntimeError('Official credential renewal returned RPC error')
                        if value['id']==0:
                            send(dict(method='initialized',params={}))
                            send(dict(id=1,method='account/read',params=dict(refreshToken=True)))
                        elif value['id']==1:
                            account=value.get('result',{}).get('account') or {}
                            if account.get('type')!='chatgpt':
                                raise RuntimeError('Official renewal did not return ChatGPT account')
                            receipt['passed']=True
                            break
                    if process.poll() is not None and reader.tell()==(directory/'stdout.private.log').stat().st_size:
                        break
                    time.sleep(.05)
            if not receipt['passed']:
                raise RuntimeError('Official credential renewal failed or timed out')
    finally:
        if process is not None:
            if process.poll() is None:os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
            receipt['returncode']=process.returncode
            if process.stdin:process.stdin.close()
        receipt['wall_seconds']=time.monotonic()-start
        receipt['injected_auth_unchanged']=hashlib.sha256(original.read_bytes()).digest()==original_hash
        (directory/'RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
        if not receipt['injected_auth_unchanged']:
            raise RuntimeError('Injected authentication changed')
    refreshed=auth_bytes(path.read_bytes())
    before=json.loads(data).get('tokens',{}).get('account_id')
    after=json.loads(refreshed).get('tokens',{}).get('account_id')
    if before!=after:raise RuntimeError('Official credential renewal changed account identity')
    return refreshed
