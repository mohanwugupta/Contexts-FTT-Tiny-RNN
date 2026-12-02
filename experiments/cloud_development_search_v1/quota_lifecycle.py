"""Retry only closed quota setup timeouts; never retry model execution."""
def retryable_setup(receipt,commands):
 return (receipt.get('mode')=='preflight' and receipt.get('failure_stage')=='setup'
  and receipt.get('resources_removed') is True and receipt.get('role_start_requested') is False
  and receipt.get('execution_wall_seconds')==0 and receipt.get('error_type') in ['TimeoutExpired','TimeoutError']
  and isinstance(commands,list) and bool(commands) and all(c.get('phase')!='execution' for c in commands))
