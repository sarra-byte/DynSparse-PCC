"""Archive only the two selected experiment directories, never erase data."""
from pathlib import Path
from datetime import datetime
import shutil
import uuid

def archive_run(root, output):
    cwd=Path.cwd().resolve()
    paths=[Path(root).resolve(),Path(output).resolve()]
    for path,base in zip(paths,('results','output')):
        parent=cwd/base
        if parent not in path.parents or path==parent or len(path.relative_to(parent).parts)<2:
            raise ValueError('Unsafe overwrite path: '+str(path))
        if path.exists() and not path.is_dir(): raise ValueError('Not a directory: '+str(path))
    if paths[0]==paths[1] or any(p in q.parents for p,q in (paths,paths[::-1])): raise ValueError('Overlapping directories')
    backup=cwd/'archives_experiences'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    moved=[]
    try:
        for path in paths:
            if path.exists():
                dest=backup/path.relative_to(cwd); dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(str(path),str(dest)); moved.append((path,dest))
    except Exception:
        for path,dest in reversed(moved): shutil.move(str(dest),str(path))
        raise
    if moved: print('Previous experiment archived at '+str(backup),flush=True)
