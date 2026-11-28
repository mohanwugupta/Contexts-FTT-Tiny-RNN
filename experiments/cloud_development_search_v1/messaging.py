"""Private owner guidance and read-only interim reports; polling never calls a model."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
import uuid

TARGETS={'all','coordinator','initialization','learning','critics'}

def _read(path):return json.loads(Path(path).read_text())

def _root(directory):
    root=Path(directory).absolute()
    if root.resolve()!=root or not root.is_dir():raise ValueError('Canonical existing run required')
    d=_read(root/'definition.json')
    if d.get('version')!='cloud-development-search-v1' or d.get('new_run') is not True or d.get('output_root')!=str(root):
        raise ValueError('Registered run required')
    return root

def _atomic(path,value):
    path=Path(path)
    if path.is_symlink():raise ValueError('Symlink refused')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    if path.parent.resolve()!=path.parent:raise ValueError('Symlink refused')
    fd,tmp=tempfile.mkstemp(prefix='.message-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

@contextlib.contextmanager
def _lock(root):
    folder=root/'communication';folder.mkdir(exist_ok=True,mode=0o700)
    if folder.resolve()!=folder:raise ValueError('Symlink refused')
    fd=os.open(folder/'.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX);yield folder
    finally:os.close(fd)

def queue_message(directory,text,target='coordinator',request_report=True,client_id=None):
    root=_root(directory)
    if not isinstance(text,str) or not 1<=len(text.strip())<=3000:raise ValueError('Message must contain 1 to 3000 characters')
    if target not in TARGETS or type(request_report) is not bool:raise ValueError('Invalid message target or report flag')
    id=client_id or uuid.uuid4().hex
    if not isinstance(id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',id):raise ValueError('Invalid message identifier')
    with _lock(root) as folder:
        path=folder/'messages'/(id+'.json')
        if path.exists():
            saved=_read(path)
            if (saved['text'],saved['target'],saved['request_report'])!=(text.strip(),target,request_report):
                raise ValueError('Message identifier already has different content')
            return saved
        if len(list((folder/'messages').glob('*.json')))>=200:raise ValueError('Message capacity reached')
        record=dict(id=id,at=time.time(),text=text.strip(),target=target,request_report=request_report)
        _atomic(path,record)
        return record

def _matches(target,role):
    return target=='all' or target==role or target=='coordinator' and role.startswith('coordinator') or target=='critics' and 'critic' in role

def freeze_guidance(directory,label,role):
    root=_root(directory)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',label):raise ValueError('Invalid role label')
    with _lock(root) as folder:
        path=folder/'packets'/(label+'.json')
        if path.exists():return _read(path)['messages']
        records=[_read(p) for p in (folder/'messages').glob('*.json') if not p.is_symlink()]
        selected=[];size=0
        for record in sorted(records,key=lambda m:m['at'],reverse=True):
            if not _matches(record['target'],role):continue
            if len(selected)>=8 or size+len(record['text'])>6000:continue
            selected.append(record);size+=len(record['text'])
        selected.reverse()
        _atomic(path,dict(label=label,role=role,at=time.time(),status='staged',messages=selected,
                          message_ids=[m['id'] for m in selected]))
        return selected

def mark_included(directory,label,call_id):
    root=_root(directory)
    with _lock(root) as folder:
        packet=folder/'packets'/(label+'.json')
        if not packet.is_file():return
        path=folder/'receipts'/(label+'.json')
        if path.exists():
            if _read(path)['call_id']!=call_id:raise ValueError('Delivery call identity changed')
            return
        value=_read(packet)
        _atomic(path,dict(label=label,role=value['role'],at=time.time(),status='included',call_id=call_id,message_ids=value['message_ids'],packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest()))

def list_messages(directory):
    root=_root(directory)
    with _lock(root) as folder:
        rows=[]
        packets=[_read(p) for p in (folder/'packets').glob('*.json') if not p.is_symlink()]
        for p in (folder/'messages').glob('*.json'):
            if p.is_symlink():raise ValueError('Symlink refused')
            m=_read(p);deliveries=[]
            for packet in packets:
                if m['id'] not in packet['message_ids']:continue
                receipt=folder/'receipts'/(packet['label']+'.json')
                d=_read(receipt) if receipt.exists() else packet
                deliveries.append({k:d.get(k) for k in ['label','role','at','status','call_id']})
            rows.append(dict(m,deliveries=deliveries))
        return sorted(rows,key=lambda m:m['at'])

def list_reports(directory):
    root=_root(directory);events=root/'events.jsonl';rows=[]
    if not events.exists():return rows
    for line in events.read_text().splitlines():
        try:e=json.loads(line)
        except ValueError:continue
        if e.get('kind')!='role_completed':continue
        v=e['value'];label=v['label'];role=label.split('-',2)[-1]
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',label):continue
        reply=root/'replies'/(label+'.json')
        if not reply.is_file() or reply.is_symlink():continue
        packet=root/'communication/packets'/(label+'.json')
        ids=_read(packet)['message_ids'] if packet.is_file() else []
        rows.append(dict(at=e['at'],label=label,role=role,reply=_read(reply),usage=v.get('usage'),message_ids=ids))
    return rows

def progress_snapshot(directory):
    root=_root(directory);d=_read(root/'definition.json');state=_read(root/'state.json')
    heartbeat=_read(root/'HEARTBEAT.json') if (root/'HEARTBEAT.json').exists() else {}
    process=_read(root/'PROCESS.json') if (root/'PROCESS.json').exists() else {}
    alive=False
    try:
        cmd=Path('/proc')/str(process['pid'])/'cmdline'
        alive=str(root).encode() in cmd.read_bytes()
    except (OSError,KeyError):pass
    snapshot={k:state.get(k) for k in ['status','phase','round','active_job','started','deadline']}
    snapshot.update(updated_at=time.time(),heartbeat_at=heartbeat.get('at'),heartbeat_age_seconds=time.time()-heartbeat['at'] if heartbeat.get('at') else None,controller_alive=alive)
    db=sqlite3.connect('file:'+str(root/'data/campaign.sqlite')+'?mode=ro',uri=True,timeout=3)
    try:
        db.execute('PRAGMA query_only=ON')
        tokens,cached,reserved=db.execute("SELECT coalesce(sum(total),0),coalesce(sum(cached),0),coalesce(sum(CASE WHEN status!='reconciled' THEN reserved ELSE 0 END),0) FROM calls").fetchone()
        attempted,completed=db.execute("SELECT count(*),coalesce(sum(status='completed'),0) FROM steps").fetchone()
        cpu,pending_cpu=db.execute("SELECT coalesce(sum(actual),0),coalesce(sum(CASE WHEN status!='reconciled' THEN reserved ELSE 0 END),0) FROM cpu").fetchone()
        reserved_steps=db.execute('SELECT coalesce(sum(max(0,ceiling-(SELECT count(*) FROM steps s WHERE s.job=r.job))),0) FROM update_reservations r').fetchone()[0]
        snapshot['totals']=dict(tokens=tokens,cached_input_tokens=cached,reserved_tokens=reserved,optimizer_steps=attempted,completed_optimizer_steps=completed,reserved_optimizer_steps=reserved_steps,cpu_seconds=cpu,reserved_cpu_seconds=pending_cpu,proposals=db.execute('SELECT count(*) FROM nodes').fetchone()[0])
        snapshot['job_counts']=dict(db.execute('SELECT status,count(*) FROM jobs GROUP BY status'))
        row=db.execute('SELECT payload FROM jobs WHERE id=?',(state.get('active_job'),)).fetchone()
        if row:
            payload=json.loads(row[0]);ceiling=db.execute('SELECT ceiling FROM update_reservations WHERE job=?',(state['active_job'],)).fetchone()
            snapshot['active_job_progress']=dict(step=db.execute('SELECT coalesce(max(k),0) FROM steps WHERE job=?',(state['active_job'],)).fetchone()[0],ceiling=ceiling[0] if ceiling else None,kind=payload.get('kind'),seed=payload.get('seed'),activation=payload.get('config',{}).get('model',{}).get('activation'))
        quota=db.execute("SELECT value FROM meta WHERE key='weekly_allowance'").fetchone()
        snapshot['quota']=dict(json.loads(quota[0]) if quota else {},baseline=d.get('weekly_baseline'),owner_max_percentage_points=d.get('weekly_max_percentage_points'))
    finally:db.close()
    snapshot['policy']=dict(activation='linear',agent_model=d.get('new_role_model'),reasoning=d.get('new_role_thinking'))
    outcomes=sorted((root/'rounds').glob('*/RESULT.json'))
    if outcomes:
        result=_read(outcomes[-1]);snapshot['latest_result']={k:result.get(k) for k in ['candidate','classification']}
    snapshot['disk_free_bytes']=shutil.disk_usage(root).free
    return snapshot

def write_progress_report(directory):
    root=_root(directory);snapshot=progress_snapshot(root)
    _atomic(root/'INTERIM_REPORT.json',snapshot)
    reports=[r for r in list_reports(root) if 'coordinator' in r['role'] or 'critic' in r['role']]
    lines=['# Interim progress',f"Status: {snapshot['status']}; round {snapshot['round']}; phase {snapshot['phase']}.",f"Completed optimizer updates: {snapshot['totals']['completed_optimizer_steps']}; reported tokens: {snapshot['totals']['tokens']}.",'Linear activations only. Counts come from the saved ledger; polling sends no model request.']
    if reports:
        latest=reports[-1];lines+=['',f"Latest agent report: {latest['label']}",json.dumps(latest['reply'],indent=2)]
    text='\n\n'.join(lines)+'\n';path=root/'INTERIM_REPORT.md';fd,tmp=tempfile.mkstemp(prefix='.report-',dir=root)
    try:
        with os.fdopen(fd,'w') as f:f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
    return snapshot

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['send','messages','reports','status']);parser.add_argument('--out',required=True)
    parser.add_argument('--text');parser.add_argument('--target',default='coordinator',choices=sorted(TARGETS));parser.add_argument('--client-id')
    args=parser.parse_args()
    if args.action=='send':
        if not args.text:parser.error('send requires --text')
        value=queue_message(args.out,args.text,args.target,True,args.client_id)
    else:value={'messages':list_messages,'reports':list_reports,'status':progress_snapshot}[args.action](args.out)
    print(json.dumps(value,indent=2))
