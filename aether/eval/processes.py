"""Bounded cleanup of an owned Linux process tree, including separate sessions."""
import os
from pathlib import Path
import signal
import time


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[19] if fields[0]!='Z' else None
    except (OSError,IndexError):return None


def terminate_tree(pid,grace=3.0):
    parents={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
            parents[int(entry.name)]=int(fields[1])
        except (OSError,ValueError,IndexError):continue
    owned=[pid]
    while True:
        more=[child for child,parent in parents.items() if parent in owned and child not in owned]
        if not more:break
        owned.extend(more)
    tokens={p:identity(p) for p in owned}
    for p in reversed(owned):
        if tokens[p] is not None and identity(p)==tokens[p]:
            try:os.kill(p,signal.SIGTERM)
            except ProcessLookupError:pass
    end=time.monotonic()+grace
    while time.monotonic()<end and any(tokens[p] is not None and identity(p)==tokens[p] for p in owned):
        time.sleep(.05)
    for p in reversed(owned):
        if tokens[p] is not None and identity(p)==tokens[p]:
            try:os.kill(p,signal.SIGKILL)
            except ProcessLookupError:pass
