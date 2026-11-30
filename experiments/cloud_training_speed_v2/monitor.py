"""Read-only process samples during the isolated numerical benchmark."""
import argparse
import json
import os
from pathlib import Path
import time
from .benchmark import live_workers


def benchmarks():
    result=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            argv=(folder/'cmdline').read_bytes().split(b'\0')
            if b'/workspace/experiments/cloud_training_speed_v1/worker.py' not in argv:continue
            stat=(folder/'stat').read_text().split()
            result.append(dict(pid=int(folder.name),CPU_ticks=int(stat[13])+int(stat[14]),nice=int(stat[18]),RSS_pages=int(stat[23])))
        except (OSError,ValueError,IndexError):continue
    return result


def run(root):
    root=Path(root)
    with (root/'RESOURCE_SAMPLES.jsonl').open('x') as output:
        deadline=time.monotonic()+900
        while True:
            row=dict(monotonic=time.monotonic(),time=time.time(),clock_ticks_per_second=os.sysconf('SC_CLK_TCK'),page_bytes=os.sysconf('SC_PAGE_SIZE'),live=live_workers(),benchmarks=benchmarks())
            output.write(json.dumps(row)+'\n');output.flush()
            if (root/'RESULTS.json').exists() or time.monotonic()>=deadline:break
            time.sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    run(parser.parse_args().out)
