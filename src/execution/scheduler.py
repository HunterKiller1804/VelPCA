"""Memory-aware halo scheduling and CPU telemetry for CSV-start runs."""
from pathlib import Path
import contextlib
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from .adapters import available_bytes


def save(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)


def cpu_count():
    return len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1


def cpu_ticks():
    try:
        fields=Path('/proc/stat').read_text().splitlines()[0].split()[1:9]
        values=list(map(int,fields));return sum(values),values[3]+values[4]
    except (OSError,ValueError):return None


def shell_rows(root,h):
    # Source counts are used only for RAM admission, not scientific membership.
    p=root/'config/execution.json'
    return json.loads(p.read_text())['shell_rows'][h]


def run(args,halos):
    import pipeline
    root=pipeline.ROOT;out=args.output_root.expanduser().resolve()
    if out.parent!=(root/'results').resolve():raise ValueError('Output must be a named child of project/results/')
    budget=min(args.workers,cpu_count());jobs=min(args.halo_jobs,budget,len(halos))
    free=available_bytes()
    memory_budget=max(512*1024**2,(free or 6*1024**3)-1536*1024**2)
    reserve={h:max(1536*1024**2,int(shell_rows(root,h)*5000)+512*1024**2) for h in halos}
    print(f'[CPU] Budget: {budget}/{cpu_count()} logical CPUs; up to {jobs} halos; live RAM limits enabled.',flush=True)
    print('[CPU] Independent original batches run in parallel; BLAS and nested queries use one thread per batch.',flush=True)
    marker=out/'scheduler.json'
    settings=dict(workers=budget,halo_jobs=jobs,movies=args.movies,minimum=args.min_component_particles,detection_only=args.detection_only,binary_frames=os.environ.get('VELPCA_BINARY_FRAMES')=='1',decision_recording=os.environ.get('VELPCA_RECORD_DECISIONS','1')=='1',trace_debug=os.environ.get('VELPCA_TRACE_DEBUG','0')=='1')
    if out.exists() and any(out.iterdir()):
        previous=json.loads(marker.read_text())['settings'] if marker.is_file() else {}
        comparable=lambda value:dict({k:v for k,v in value.items() if k not in ['halo_jobs','trace_debug']},trace_debug=value.get('trace_debug',False))
        if not args.resume or not marker.is_file() or comparable(previous)!=comparable(settings):
            raise RuntimeError('Occupied output or changed execution settings: use a new run directory, or --resume with identical options')
    out.mkdir(parents=True,exist_ok=True)
    # Reuse the existing cross-platform kernel lock; never infer liveness from a PID file.
    from pipeline_io import run_lock
    with run_lock(out/'scheduler_lock'):
        save(marker,dict(settings=settings,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        logdir=root/'logs'/('cpu_'+stamp);logdir.mkdir()
        state=logdir/'active.json';samples=logdir/'cpu_samples.jsonl'
        active={};queue=[];failed=[];previous=cpu_ticks();last_sample=time.monotonic()
        from .resume import verified_completed
        for h in halos:
            if args.resume and verified_completed(out/f'Halo_{h}'):
                print('[CPU] Verified complete, skipped Halo '+h,flush=True)
                if os.environ.get('VELPCA_PUBLISH_ROOT'):
                    from .publish import compact_and_publish_halo
                    compact_and_publish_halo(out/f'Halo_{h}',Path(os.environ['VELPCA_PUBLISH_ROOT'])/f'Halo_{h}')
            else:queue.append(h)
        def publish():save(state,dict(active=list(active),workers=budget))
        def launch(h):
            logpath=logdir/f'Halo_{h}.log';log=logpath.open('w',encoding='utf-8')
            command=[sys.executable,'-u',str(root/'run.py'),'--serial','--halo',h,'--workers',str(budget),
                     '--output-root',str(out),'--min-component-particles',str(args.min_component_particles)]
            if args.resume:command.append('--resume')
            if args.movies:command.append('--movies')
            if args.detection_only:command.append('--detection-only')
            env=dict(os.environ,VELPCA_CPU_PROFILE='1',VELPCA_CPU_BUDGET=str(budget),
                     VELPCA_CPU_STATE=str(state),VELPCA_PHASE_FILE=str(logdir/f'phase_{h}.json'),VELPCA_HALO=h)
            options=dict(stdout=log,stderr=subprocess.STDOUT,env=env)
            if os.name=='posix':options['start_new_session']=True
            else:options['creationflags']=subprocess.CREATE_NEW_PROCESS_GROUP
            started=time.perf_counter();process=subprocess.Popen(command,**options)
            from .resource_monitor import start_monitor
            profile=logdir/f'Halo_{h}_profile.json';monitor=start_monitor(process.pid,profile)
            active[h]=dict(process=process,log=log,path=logpath,offset=0,monitor=monitor,profile=profile,started=started);publish()
            print(f'[CPU] Started Halo {h}; log {logpath}',flush=True)
        publish()
        try:
            with samples.open('w',encoding='utf-8') as telemetry:
                while queue or active:
                    while queue and not failed and len(active)<jobs:
                        h=queue[0]
                        # Reserve the conservative peak before admitting a second halo.
                        # Always allow one halo to run; its batch workers are RAM limited.
                        if active and sum(reserve[x] for x in active)+reserve[h]>memory_budget:break
                        queue.pop(0);launch(h)
                    for h,item in list(active.items()):
                        with item['path'].open(encoding='utf-8',errors='replace') as stream:
                            stream.seek(item['offset']);text=stream.read();item['offset']=stream.tell()
                        for line in text.splitlines():print(f'[Halo {h}] {line}',flush=True)
                        status=item['process'].poll()
                        if status is not None:
                            item['log'].close()
                            from .resource_monitor import finish_monitor
                            profile=finish_monitor(item['monitor'],item['profile'],time.perf_counter()-item['started'])
                            profiles=out/'runtime_profiles';profiles.mkdir(exist_ok=True)
                            save(profiles/f'Halo_{h}.json',profile)
                            if status==0 and os.environ.get('VELPCA_PUBLISH_ROOT'):
                                from .publish import compact_and_publish_halo
                                published=time.perf_counter()
                                destination=Path(os.environ['VELPCA_PUBLISH_ROOT'])
                                compact_and_publish_halo(out/f'Halo_{h}',destination/f'Halo_{h}')
                                profile['publication_seconds']=time.perf_counter()-published
                                save(profiles/f'Halo_{h}.json',profile)
                                portable_profiles=destination/'runtime_profiles';portable_profiles.mkdir(parents=True,exist_ok=True)
                                save(portable_profiles/f'Halo_{h}.json',profile)
                            if status:failed.append(dict(halo=h,exit_code=status,log=str(item['path'])))
                            del active[h];publish()
                            print(f'[CPU] Halo {h} finished, exit={status}',flush=True)
                    now=time.monotonic()
                    if now-last_sample>=1:
                        ticks=cpu_ticks();percent=None
                        if ticks and previous and ticks[0]>previous[0]:
                            percent=100*(1-(ticks[1]-previous[1])/(ticks[0]-previous[0]))
                        telemetry.write(json.dumps(dict(monotonic=now,cpu_percent=percent,active=list(active),available_bytes=available_bytes()))+'\n');telemetry.flush()
                        previous=ticks;last_sample=now
                    if failed and not active:break
                    time.sleep(.25)
        except BaseException:
            for item in active.values():
                if item['process'].poll() is None:
                    if os.name=='posix':os.killpg(item['process'].pid,signal.SIGINT)
                    else:item['process'].terminate()
            for item in active.values():
                try:item['process'].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if os.name=='posix':os.killpg(item['process'].pid,signal.SIGTERM)
                    else:item['process'].kill()
                    item['process'].wait()
                item['log'].close()
            raise
        finally:save(state,dict(active=[],workers=budget))
        rows=[pipeline.read(p)['statistics'] for p in sorted(out.glob('Halo_*/completion.json'))]
        if rows:
            import csv
            with (out/'ALL_HALOS_SUMMARY.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*(r.keys() for r in rows))));writer.writeheader();writer.writerows(rows)
            pipeline.write_index(out,rows)
        save(logdir/'finished.json',dict(failed=failed,pending=queue,completed=[r['halo'] for r in rows],cpu_samples=str(samples)))
        if failed:raise RuntimeError('CPU run failed; inspect '+str(logdir/'finished.json'))
        print('[CPU] All requested halos complete. '+str(out/'RESULTS_INDEX.html'),flush=True)
