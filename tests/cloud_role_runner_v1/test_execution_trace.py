import json
from experiments.cloud_role_runner_v1.execution_trace import ExecutionTrace

def test_trace_tracks_delivery_and_event_categories_without_text_or_credentials():
 t=ExecutionTrace(10,started=100);t.wrote(10);t.closed()
 t.received('stdout',b'{"type":"turn.started"}\n',101)
 t.received('stdout',b'{"type":"item.completed","item":{"type":"error","message":"synthetic-secret"}}\n',102)
 v=t.snapshot(105)
 assert v['stdin_complete'] and v['stdin_bytes_written']==10
 assert v['event_counts']['turn.started']==1 and v['item_counts']['error']==1
 assert 'synthetic-secret' not in json.dumps(v) and v['state']=='waiting_for_terminal_event'

def test_trace_distinguishes_terminal_reply_from_incomplete_input_and_broken_lines():
 t=ExecutionTrace(100,started=0);t.wrote(5)
 t.received('stdout',b'{"type":"turn.com',1);t.received('stdout',b'pleted","usage":{"input_tokens":12}}\n',2)
 t.received('stderr',b'never persist this text',3)
 assert t.snapshot(4)['state']=='prompt_delivery_incomplete'
 t.wrote(95);t.closed();v=t.snapshot(4)
 assert v['state']=='terminal_event_seen' and v['terminal_event']=='turn.completed'
 assert 'input_tokens' not in json.dumps(v) and 'never persist' not in json.dumps(v)

def test_retry_notice_is_metadata_only_and_does_not_record_error_detail():
 t=ExecutionTrace(0,0);t.closed()
 t.received('stdout',b'{"type":"error","message":"Reconnecting... 1/5 (synthetic-secret)"}\n',1)
 assert t.snapshot(2)['retry_announced'] is True
 assert 'synthetic-secret' not in json.dumps(t.snapshot(2))


def test_early_stdin_close_is_an_explicit_delivery_failure():
 import subprocess,sys,time
 from experiments.cloud_role_runner_v1.bootstrap import monitor_child
 code='import os,time;os.close(0);print(\'{"type":"turn.started"}\',flush=True);time.sleep(.15)'
 p=subprocess.Popen([sys.executable,'-I','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 result=monitor_child(p,b'x'*500000,None,'exec',b'{}',time.monotonic()+2)
 assert result['protocol_error']['stage']=='stdin_delivery'
 assert result['execution_io']['stdin_bytes_written']<500000
 assert result['execution_io']['stdin_complete'] is False


def test_real_pipe_delivers_large_input_and_terminal_without_guessing_usage():
 import subprocess,sys,time
 from experiments.cloud_role_runner_v1.bootstrap import monitor_child
 code='import sys,json;data=sys.stdin.buffer.read();print(json.dumps({"type":"turn.completed","usage":{"input_tokens":len(data),"output_tokens":1,"cached_input_tokens":0}}),flush=True)'
 p=subprocess.Popen([sys.executable,'-I','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 result=monitor_child(p,b'x'*150000,None,'exec',b'{}',time.monotonic()+2)
 assert not result['protocol_error'] and result['execution_io']['stdin_complete']
 assert result['execution_io']['stdin_bytes_written']==150000
 assert result['execution_io']['terminal_event']=='turn.completed'
 assert result['execution_io']['usage_inferred'] is False


def test_host_trace_whitelist_never_exposes_unknown_fields_or_event_names():
 from experiments.cloud_role_runner_v1.execution_trace import safe_snapshot
 v=ExecutionTrace(0,0);v.closed();raw=v.snapshot(1)
 raw['credential']='synthetic-secret';raw['event_counts']['synthetic-secret']=1
 safe=safe_snapshot(raw)
 assert 'synthetic-secret' not in json.dumps(safe) and 'credential' not in safe


def test_cli_retry_notice_stops_process_without_waiting_for_replay():
 import subprocess,sys,time
 from experiments.cloud_role_runner_v1.bootstrap import monitor_child
 code='import sys,time;sys.stdin.buffer.read();print(\'{"type":"error","message":"Reconnecting... 1/5"}\',flush=True);time.sleep(5)'
 p=subprocess.Popen([sys.executable,'-I','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 started=time.monotonic();result=monitor_child(p,b'x',None,'exec',b'{}',time.monotonic()+2)
 assert result['protocol_error']['stage']=='cli_retry'
 assert result['execution_io']['retry_announced'] and not result['timed_out']
 assert time.monotonic()-started<1


def test_failure_classification_preserves_timeout_and_delivery_cause():
 from experiments.cloud_role_runner_v1.execution_trace import failure_kind
 assert failure_kind({'timed_out':True,'role_start_requested':True})=='role_execution_timeout'
 assert failure_kind({'process':{'protocol_error':{'stage':'stdin_delivery'}}})=='prompt_delivery_failed'
 assert failure_kind({'process':{'protocol_error':{'stage':'cli_retry'}}})=='cli_reconnect_blocked'


def test_optional_trace_write_failure_does_not_break_role_execution():
 import subprocess,sys,time
 from experiments.cloud_role_runner_v1.bootstrap import monitor_child
 code='import sys;sys.stdin.buffer.read();print(\'{"type":"turn.completed"}\',flush=True)'
 p=subprocess.Popen([sys.executable,'-I','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 def publish(_):raise OSError('synthetic disk failure')
 result=monitor_child(p,b'x',None,'exec',b'{}',time.monotonic()+2,publish=publish)
 assert not result['protocol_error'] and result['execution_io']['terminal_event']=='turn.completed'


def test_io_trace_survives_missing_process_receipt_without_fabricating_CPU(tmp_path):
 from experiments.cloud_role_runner_v1.docker import harvest_output
 out=tmp_path/'output';out.mkdir();t=ExecutionTrace(0,0);t.closed()
 (out/'EXECUTION_IO.json').write_text(json.dumps(t.snapshot(1)))
 receipt={};harvest_output(tmp_path,receipt,b'{}')
 assert receipt['execution_io_status']=='available' and receipt['CPU_seconds'] is None
 assert receipt['receipt_status']=='missing_process'
