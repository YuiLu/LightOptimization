"""Shared Unity workspace for Point, AutoLight and X. No per-trial scene or Library copies."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import shutil

from blackbox_e38_o_lock import ROOT, P, UNITY, pre, lock, sha, write_frozen

MASTER=ROOT.parent/'LightOptimization/Light'
CLASSROOM=ROOT.parent/'LightOptimize/Assets/ClassroomScale'


def shared():
    marker=P/'.e37-preflight.json'
    if (P/'Temp/UnityLockfile').exists() or not marker.is_file() or json.loads(marker.read_bytes())['candidate']!=pre.CANDIDATE:
        raise RuntimeError('Run the shared preflight first, then close the editor before each serial job')
    return P


def prepare(source):
    """Keep the versioned Candidate sources. Only copy common assets into the shared host once."""
    candidate=pre.stage_candidate(pre.WORK)
    source=source.resolve()
    if not P.exists():
        # A failed setup cannot be mistaken for a verified editor.
        for name in ('Materials','Scenes','Settings','UniversalRenderPipelineGlobalSettings.asset'):
            for suffix in ('','.meta'):
                path=source/'Assets'/(name+suffix)
                if not path.exists():
                    continue
                target=P/'Assets'/path.name
                target.parent.mkdir(parents=True,exist_ok=True)
                (shutil.copytree if path.is_dir() else shutil.copy2)(path,target)
        for name in ('Assets/LightingMvp','Packages','ProjectSettings'):
            shutil.copytree(candidate/'Light'/name,P/name)
        cache=source/'Library/PackageCache'
        if cache.is_dir():
            shutil.copytree(cache,P/'Library/PackageCache')
        write_frozen(P/'.e37-preflight.json',dict(candidate=pre.CANDIDATE,asset_project=str(source)))
    shared()
    for orig in (P/'Assets/Scenes').glob('*.unity'):
        if orig.read_bytes()!=(source/'Assets/Scenes'/orig.name).read_bytes():
            raise ValueError('Changed shared Unity scene: '+orig.name)
    # Compatibility with an E37 sentinel created using the earlier staging path.
    saved=json.loads((P/'.e37-preflight.json').read_bytes())
    return Path(saved['asset_project'])


def assets():
    root=shared()
    dest=root/'Assets/ClassroomScale'
    if not dest.is_dir():
        shutil.copytree(CLASSROOM,dest)
    return {str(p.relative_to(root)):sha(p.read_bytes()) for p in (root/'Assets').rglob('*')
            if p.is_file() and p.suffix in ('.bytes','.unity','.mat','.jpg','.png')}


@contextmanager
def auto_editor():
    """Expose just the AutoLight entry point for this process, then restore the shared editor."""
    editor=ROOT/'mvp/E38AutoLight.cs'
    path=shared()/'Assets/LightingMvp/Editor'/editor.name
    meta=path.with_suffix('.cs.meta')
    payload=editor.read_bytes()
    if path.exists() or meta.exists():
        raise RuntimeError('Existing AutoLight source or metadata in shared host. Check concurrent jobs.')
    with path.open('xb') as f:
        f.write(payload)
    try:
        yield
    finally:
        if path.read_bytes()!=payload or (P/'Temp/UnityLockfile').exists():
            raise RuntimeError('AutoLight source changed or workspace still busy')
        path.unlink()
        if meta.is_file() and meta.resolve().is_relative_to(P.resolve()):
            meta.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--asset-project',type=Path,default=MASTER)
    p.add_argument('--unity',type=Path,default=UNITY)
    p.set_defaults(work=pre.WORK)
    args=p.parse_args()
    lock(args)
    args.asset_project=prepare(args.asset_project)
    pre.preflight(args)
