"""Ordered, atomic, verified and resumable publication of completed results."""
from pathlib import Path
import hashlib
import json
import os
import shutil

from . import frame_cache

PRIVATE={'.frames','.chunks','.checkpoints','locks','scheduler_lock'}
RECEIPT='.publication.json'
EXPORT_VERSION=2


def atomic_json(path,value):
    path=Path(path);temporary=path.with_name('.publishing_'+path.name)
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    with temporary.open('wb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    if frame_cache.sha(temporary)!=hashlib.sha256(data).hexdigest():raise OSError('JSON verification failed: '+str(path))
    os.replace(temporary,path)


def rewrite_hashes(value,hashes):
    if isinstance(value,dict):return {k:rewrite_hashes(v,hashes) for k,v in value.items()}
    if isinstance(value,list):return [rewrite_hashes(v,hashes) for v in value]
    if isinstance(value,str):return hashes.get(value,value)
    return value


def priority(path):
    parts=path.parts
    if 'decision_flags' in parts:return 90
    for rank,name in enumerate(['catalogues','stages','chemistry','diagnostics']):
        if name in parts:return rank
    return 10


def owned_files(source,skip_halos=False):
    return sorted((p for p in source.rglob('*') if p.is_file()
                   and not PRIVATE.intersection(p.relative_to(source).parts)
                   and not any(x.startswith(('.publishing_','.portable_','.retired_')) for x in p.relative_to(source).parts)
                   and p.name!=RECEIPT and not p.name.endswith(('.tmp','.publishing'))
                   and not (skip_halos and p.relative_to(source).parts[0].startswith('Halo_'))),
                  key=lambda p:(priority(p.relative_to(source)),p.relative_to(source).as_posix()))


def copy_verified(source,target):
    """A target name never exposes a partial ordinary file."""
    temporary=target.with_name('.publishing_'+target.name)
    digest=hashlib.sha256();size=0
    with source.open('rb') as inp,temporary.open('wb') as out:
        for block in iter(lambda:inp.read(4*1024*1024),b''):
            digest.update(block);size+=len(block);out.write(block)
        out.flush();os.fsync(out.fileno())
    if temporary.stat().st_size!=size or frame_cache.sha(temporary)!=digest.hexdigest():
        raise OSError('Publication verification failed: '+str(target))
    os.replace(temporary,target)
    return digest.hexdigest()


def publish_run(source,destination,skip_halos=False):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination:raise ValueError('Native working and published paths must differ')
    destination.mkdir(parents=True,exist_ok=True)
    receipt_path=destination/RECEIPT
    receipt=json.loads(receipt_path.read_text()) if receipt_path.is_file() else dict(version=EXPORT_VERSION,files={})
    receipt['version']=EXPORT_VERSION;receipt['source']=str(source);receipt['complete']=False
    files=owned_files(source,skip_halos);hashes={};copied=skipped=0
    completions=[p for p in files if p.name=='completion.json']

    def transfer(p,content=None):
        nonlocal copied,skipped
        rel=p.relative_to(source).as_posix();target=destination/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        source_sha=frame_cache.sha(p)
        fingerprint=hashlib.sha256((str(EXPORT_VERSION)+source_sha+(json.dumps(content,sort_keys=True) if content is not None else '')).encode()).hexdigest()
        previous=receipt['files'].get(rel,{})
        if (previous.get('fingerprint')==fingerprint and target.is_file()
                and target.stat().st_size==previous.get('bytes') and frame_cache.sha(target)==previous.get('sha256')):
            skipped+=1;hashes[source_sha]=previous['sha256'];return
        # Also adopt a verified ordinary file from a pre-receipt publication,
        # or after native proxies were compacted to identical standard bytes.
        if content is None and frame_cache.proxy(p) is None and target.is_file() and target.stat().st_size==p.stat().st_size and frame_cache.sha(target)==source_sha:
            receipt['files'][rel]=dict(fingerprint=fingerprint,source_sha256=source_sha,sha256=source_sha,bytes=target.stat().st_size)
            atomic_json(receipt_path,receipt);hashes[source_sha]=source_sha;skipped+=1;return
        temporary=target.with_name('.publishing_'+target.name)
        if content is not None:
            atomic_json(temporary,content);digest=frame_cache.sha(temporary);os.replace(temporary,target)
        elif frame_cache.proxy(p) is not None:
            # Serialize on native storage, then verify the HDD copy against
            # those exact standard bytes, just like every ordinary file.
            rendered=p.with_name('.publishing_standard_'+p.name)
            try:
                frame_cache.publish_frame(p,rendered)
                digest=copy_verified(rendered,target)
            finally:
                if rendered.exists():rendered.unlink()
        else:digest=copy_verified(p,target)
        receipt['files'][rel]=dict(fingerprint=fingerprint,source_sha256=source_sha,sha256=digest,bytes=target.stat().st_size)
        atomic_json(receipt_path,receipt);hashes[source_sha]=digest;copied+=1
        print('[publish] verified '+rel,flush=True)

    def completion(p,complete):
        value=rewrite_hashes(json.loads(p.read_text()),hashes)
        prefix=p.parent.relative_to(source)
        value['outputs']={str(Path(rel).relative_to(prefix)).replace('\\','/'):v['sha256']
                          for rel,v in receipt['files'].items() if Path(rel).is_relative_to(prefix)
                          and Path(rel).name!='completion.json'}
        value['storage']=dict(native_working_copy=str(p.parent),published_standard_files=True,native_caches_omitted=sorted(PRIVATE))
        value['publication']=dict(complete=complete,critical_outputs_verified=True,decision_flags_pending=not complete)
        transfer(p,value)

    for flags in [False,True]:
        group=[p for p in files if p.name!='completion.json' and ('decision_flags' in p.relative_to(source).parts)==flags]
        for p in [p for p in group if p.suffix!='.json']:transfer(p)
        for p in [p for p in group if p.suffix=='.json']:
            transfer(p,rewrite_hashes(json.loads(p.read_text()),hashes))
        for p in completions:completion(p,flags)
    receipt['complete']=True;atomic_json(receipt_path,receipt)
    return dict(files=len(files),copied=copied,skipped=skipped,published=str(destination),native_working_copy=str(source),standard_csv_formats=True,verified=True)


def compact_and_publish_halo(source,destination):
    """Publish directly; convert owned native proxies only after verified export."""
    source=Path(source).resolve();destination=Path(destination).resolve()
    native_base=(Path.home()/'.cache/velpca').resolve()
    if not source.is_relative_to(native_base):raise ValueError('Cache compaction is restricted to the native working cache')
    result=publish_run(source,destination)
    hashes={}
    for p in owned_files(source):
        if frame_cache.proxy(p) is None:continue
        old=frame_cache.sha(p);target=destination/p.relative_to(source)
        copy_verified(target,p);hashes[old]=frame_cache.sha(p)
    for p in owned_files(source):
        if p.suffix=='.json' and p.name!='completion.json':
            value=json.loads(p.read_text());revised=rewrite_hashes(value,hashes)
            if revised!=value:atomic_json(p,revised)
    done=source/'completion.json'
    if done.is_file():
        value=rewrite_hashes(json.loads(done.read_text()),hashes)
        value['outputs']={p.relative_to(source).as_posix():frame_cache.sha(p) for p in owned_files(source) if p.name!='completion.json'}
        atomic_json(done,value)
    for folder in [source/'stages/.frames',source/'.checkpoints',source/'stages/.checkpoints',source/'decision_flags/.chunks']:
        if folder.exists() and folder.resolve().is_relative_to(source):shutil.rmtree(folder)
    legacy=source.with_name('.portable_'+source.name)
    if legacy.exists() and legacy.parent==source.parent and legacy.is_relative_to(native_base):shutil.rmtree(legacy)
    return result
