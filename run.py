#!/usr/bin/env python3
"""Single entry point; console output is also retained in logs/."""
from pathlib import Path
import datetime
import sys
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'src'))
class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()
if __name__=='__main__':
    logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    with (logdir/(stamp+'.log')).open('w',encoding='utf-8') as log:
        stdout,stderr=sys.stdout,sys.stderr
        sys.stdout,sys.stderr=Tee(stdout,log),Tee(stderr,log)
        try:
            from pipeline import main
            main()
        finally: sys.stdout,sys.stderr=stdout,stderr
