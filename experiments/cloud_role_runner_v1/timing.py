"""Separate infrastructure and CLI allowances under one inherited wall deadline."""
import math,time

SETUP_SECONDS=60

class OperationClock:
 def __init__(self,timeout,setup_timeout=SETUP_SECONDS,campaign_timeout=None,now=None):
  total=timeout if campaign_timeout is None else campaign_timeout
  if any(type(v) not in [int,float] or not math.isfinite(v) or v<=0 for v in [timeout,setup_timeout,total]):raise ValueError('Finite positive wall allowances required')
  self.now=now or time.monotonic;self.started=self.now();self.execution_started=None
  self.execution_seconds=timeout;self.total_deadline=self.started+total
  self.setup_deadline=min(self.started+setup_timeout,self.total_deadline)
 def _left(self,deadline,phase,cap=None):
  left=deadline-self.now()
  if left<=0:raise TimeoutError(phase+' deadline reached')
  return left if cap is None else min(cap,left)
 def setup_remaining(self,cap=None):return self._left(self.setup_deadline,'Setup/campaign',cap)
 def begin_execution(self):
  if self.execution_started is not None:raise ValueError('Execution clock already started; never reset')
  self.setup_remaining();self.execution_started=self.now()
  self.execution_deadline=min(self.execution_started+self.execution_seconds,self.total_deadline)
  return self.execution_remaining()
 def execution_remaining(self,cap=None):
  if self.execution_started is None:raise ValueError('Execution has not started')
  return self._left(self.execution_deadline,'Execution/campaign',cap)


def inner_deadline(start,wall_seconds,absolute_deadline=None,now=None):
 """Reserve finalization INSIDE the original execution/campaign allowance.

 Linux containers and launcher share CLOCK_MONOTONIC. A wrapper cannot reset
 the allowance by spending time before it starts supervising its child.
 """
 current=time.monotonic() if now is None else now
 end=min(start+wall_seconds,absolute_deadline) if absolute_deadline is not None else start+wall_seconds
 left=max(0,end-current)
 return end-min(5.0,left/4)
