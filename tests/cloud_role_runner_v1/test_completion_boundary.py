import json
from experiments.cloud_role_runner_v1.completion_boundary import BoundarySession


def test_observer_exposes_partial_progress_and_discards_payload():
 s=BoundarySession({},{});s.initial()
 s.feed(b'{"id":0,"result":{}}\n');s.feed(b'{"id":1,"result":{"thread":{"id":"synthetic"}}}\n');s.feed(b'{"id":2,"result":{}}\n')
 s.feed(b'{"method":"item/agentMessage/delta","params":{"delta":"private-scientific-payload"}}\n')
 assert s.summary()['notification_counts']['item/agentMessage/delta']==1 and not s.done
 assert 'private-scientific-payload' not in json.dumps(s.summary())
 s.feed(b'{"method":"turn/completed","params":{"turn":{"status":"completed"}}}\n')
 assert s.done and s.summary()['terminal_status']=='completed'
