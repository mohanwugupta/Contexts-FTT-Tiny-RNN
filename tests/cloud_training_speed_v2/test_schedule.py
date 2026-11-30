import threading
import pytest
from experiments.cloud_training_speed_v2.benchmark import execute_case

@pytest.mark.parametrize('count',[2,4])
def test_bound_and_seed_identity(count):
    barrier=threading.Barrier(count);lock=threading.Lock();active=0;peak=0
    def worker(seed):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        barrier.wait(timeout=5)
        with lock:active-=1
        return seed
    assert execute_case((170020,170021,170022,170023),count,worker)==[170020,170021,170022,170023]
    assert peak==count and active==0

@pytest.mark.parametrize('seeds,count',[(tuple(range(4)),8),((1,1,2,3),4),((1,2),2)])
def test_unapproved_schedule_rejected(seeds,count):
    with pytest.raises(ValueError):execute_case(seeds,count,lambda s:s)
