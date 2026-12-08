import socket
from unittest.mock import patch
from experiments.cloud_role_runner_v1 import proxy


def test_long_authorized_stream_survives_old_310_second_boundary():
    class Clock:
        value=0
        def now(self):return self.value
    class Peer:
        def __init__(self,payload):self.payload=payload;self.sent=[]
        def recv(self,n):v=self.payload;self.payload=b'';return v
        def sendall(self,v):self.sent.append(v)
        def settimeout(self,v):pass
    clock=Clock();client=Peer(b'');upstream=Peer(b'delayed-response')
    count=0
    def ready(read,write,errors,timeout):
        nonlocal count
        count+=1;clock.value=350 if count==1 else 351
        return [upstream],[],[]
    with patch.object(proxy.select,'select',side_effect=ready):
        result=proxy.pump_tunnel(client,upstream,600,now=clock.now)
    assert client.sent==[b'delayed-response']
    assert result['outcome']=='upstream_eof' and result['downstream_bytes']==16


def test_short_campaign_deadline_is_not_extended():
    now=[0]
    def ready(*args):now[0]=10;return [],[],[]
    with patch.object(proxy.select,'select',side_effect=ready):
        result=proxy.pump_tunnel(object(),object(),10,now=lambda:now[0])
    assert result['outcome']=='deadline' and result['wall_seconds']==10


def test_real_local_sockets_deliver_delayed_bytes_and_keep_diagnostics_payload_free():
    import json,threading,time
    client,inside_client=socket.socketpair();inside_upstream,upstream=socket.socketpair()
    result=[]
    def run():
        with inside_client,inside_upstream:
            result.append(proxy.pump_tunnel(inside_client,inside_upstream,time.monotonic()+2))
    worker=threading.Thread(target=run);worker.start()
    try:
        client.sendall(b'synthetic-private-request')
        assert upstream.recv(100)==b'synthetic-private-request'
        upstream.sendall(b'synthetic-private-reply')
        assert client.recv(100)==b'synthetic-private-reply'
        upstream.shutdown(socket.SHUT_WR);worker.join(timeout=3)
        assert not worker.is_alive()
        assert result[0]['upstream_bytes']==25 and result[0]['downstream_bytes']==23
        assert 'synthetic-private' not in json.dumps(result)
    finally:
        client.close();upstream.close()


def test_relay_receipt_exposes_only_numeric_diagnostics_and_fixed_categories(tmp_path):
    import json
    from experiments.cloud_role_runner_v1.docker import harvest_relay
    path=tmp_path/'usage.json'
    path.write_text(json.dumps(dict(CPU_seconds=1.5,transport=dict(version='relay-transport-v1',connections=[dict(outcome='upstream_eof',complete=True,upstream_bytes=12,wall_seconds=350,private='do not persist',last_download_seconds='secret')]))))
    receipt={};harvest_relay(path,receipt)
    assert receipt['relay_CPU_seconds']==1.5
    assert receipt['relay_transport']['connections']==[dict(outcome='upstream_eof',complete=True,upstream_bytes=12,wall_seconds=350)]
    assert 'secret' not in json.dumps(receipt) and 'private' not in json.dumps(receipt)


def test_shutdown_diagnostics_preserve_silent_active_connection_age():
    with proxy.Server(('127.0.0.1',0),proxy.Handler) as server:
        with patch.object(proxy.time,'monotonic',return_value=100):server.begin()
        with patch.object(proxy.time,'monotonic',return_value=450):value=server.diagnostics()
    assert value==[dict(outcome='active',complete=False,connection_wall_seconds=350)]
