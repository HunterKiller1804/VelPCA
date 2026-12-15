"""External /proc sampler: process-tree PSS avoids double-counting forked RAM."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

def process_tree(root):
    parents={};states={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            status=entry.joinpath('status').read_text()
            fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in status.splitlines() if ':' in line}
            parents[int(entry.name)]=int(fields['PPid']);states[int(entry.name)]=fields['State']
        except (OSError,KeyError,ValueError):continue
    if root not in parents or states[root].startswith('Z'):return []
    found={root}
    while True:
        more={pid for pid,parent in parents.items() if parent in found}
        if more<=found:break
        found|=more
    found.discard(os.getpid())
    return sorted(found)

def sample(root):
    rss=pss=0;pss_available=True;pids=process_tree(root)
    for pid in pids:
        try:
            fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines() if ':' in line}
            rss+=int(fields['Rss'].split()[0])*1024;pss+=int(fields['Pss'].split()[0])*1024
        except (OSError,KeyError,ValueError):
            try:
                fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line}
                rss+=int(fields.get('VmRSS','0').split()[0])*1024
            except (OSError,ValueError):pass
            pss_available=False
    available=None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):available=int(line.split()[1])*1024
    return dict(pids=pids,rss_bytes=rss,pss_bytes=pss,pss_complete=pss_available,available_bytes=available)

def run(root,output,interval=.5):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    began=time.perf_counter();peak_pss=peak_rss=0;minimum=None;samples=0;complete=True
    while True:
        data=sample(root)
        if not data['pids']:break
        peak_pss=max(peak_pss,data['pss_bytes']);peak_rss=max(peak_rss,data['rss_bytes'])
        complete &= data['pss_complete'];samples+=1
        if data['available_bytes'] is not None:minimum=data['available_bytes'] if minimum is None else min(minimum,data['available_bytes'])
        time.sleep(interval)
    result=dict(elapsed_seconds=time.perf_counter()-began,peak_process_tree_pss_bytes=peak_pss,
                peak_process_tree_rss_bytes=peak_rss,peak_ram_bytes=peak_pss if complete else peak_rss,
                peak_ram_method='sampled process-tree PSS' if complete else 'sampled process-tree RSS fallback',
                sample_interval_seconds=interval,samples=samples,minimum_wsl_available_bytes=minimum)
    temporary=output.with_suffix('.json.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');os.replace(temporary,output)

def start_monitor(pid,path):
    return subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--pid',str(pid),'--output',str(path)],
                            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def finish_monitor(process,path,elapsed=None):
    process.wait(timeout=15)
    path=Path(path)
    result=json.loads(path.read_text())
    if elapsed is not None:result['elapsed_seconds']=elapsed;path.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.pid,args.output)
