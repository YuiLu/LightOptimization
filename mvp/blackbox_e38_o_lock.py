"""E38-O v2. Freeze the roster, blind draw streams, gates and historical inputs before measurement."""
from pathlib import Path
import argparse
import json
import shutil
import sys

import numpy as np
import blackbox_e37_o_preflight as pre
from blackbox_e37_o_point_parity import inputs
from blackbox_e37_o_support import CASES
from blackbox_e37_o_preflight import ROOT, git, sha, write_frozen

BASE = 'cc28df90b885a4787b6ec3cc1fba26fc44e1c1fa'
HANDOFF = 'dbdfaac84b09d28e7c80ea97eebce02e3fbdf0f5'
W = ROOT/'tmp/e38-o'
DOC = ROOT/'docs/blackbox-e38-o'
P = pre.WORK/'preflight-project'
UNITY = ROOT.parent/'LightOptimization/.local/Unity/2022.3.62f3c1/Editor/Unity.exe'
SID = {'room': 1, 'complex': 2}
X = [f'{s}-x{i}' for s in SID for i in range(1, 4)]
AL = ['complex-0','complex-1','complex-2','complex-5','room-0','room-1','classroom-0','cornell-0']
K = [9,9,12,14,11,19,9,12]
H = 'docs/blackbox-e37-c-integration/'


def rng(*seed):
    return np.random.Generator(np.random.PCG64([38, *seed]))


def propose_blind():
    # Evaluator-only proposal streams. Select the first 7 free, separated points in Unity.
    metadata = pre.load_candidate_inputs(pre.WORK)[0]
    for name in X:
        scene, sub = name.split('-x')
        g = rng(SID[scene], 3800 + int(sub))
        bounds = metadata[scene]['held_scene']
        low, high = (np.array([bounds[k][c] for c in 'xyz']) for k in ('min','max'))
        p = g.uniform(low, high, size=(256,3))
        intensity = np.exp(g.uniform(np.log(.65), np.log(6), len(p)))
        write_frozen(W/'evaluator/sealed'/f'{name}.json', [
            dict(p=dict(zip('xyz', a)), intensity=b) for a,b in zip(p, intensity)])


def lock(args):
    spec = sha(args.spec.read_bytes())
    if spec != '8f02316cff7d38befb8c8b11b2fb394d973e057aefbfe2f3329949865b3ba9a6':
        raise ValueError('Unexpected E38-O v2 specification')
    propose_blind()
    for n in ['native-receipts.zip','optimizer-blind-handoff.zip','independent-evaluator.zip',
              'optimizer-handoff-manifest.json']:
        pre.read_bytes(W/n, git('show', f'{HANDOFF}:{H}{n}'))
    tasks, history = inputs(pre.WORK/'point-parity-blind', None)
    write_frozen(pre.WORK/'point-parity-blind/protocol.json', dict(tasks=tasks,history=history))
    al = dict(views=dict(zip(AL, K)), substitute_if_missing={'classroom-0':'room-2','cornell-0':'complex-6'},
              rng='PCG64([38, 12511, zero based view index])', samples=10000, directions=256,
              assumptions='Unity built-in URP assets, project forward display, no private LUT; no fabricated generated targets',
              targets=['gt','generated'], xi=[.01,.02,.03,.04], phi=[.02,.04,.08,None],
              cycles=4, models=['AL-U1','AL-H1','AL-H3','AL7-1','AL7-3','O7-1','O7-3'],
              materials=['B/B','C/C','B/A','C/A'], regions='all opaque URP Lit surfaces with even sorted renderer index, path order',
              B='base color multiplied by [0.58,0.8,1.0]', C='smoothness 0.88, metallic 0.35, original albedo')
    cfg = dict(spec_sha256=spec, version='E38-O v2', base=BASE, candidate=pre.CANDIDATE, handoff=HANDOFF,
               runtime=[pre.L0,pre.U0], roster=CASES, default='E31', development=True,
               scenes=SID, stages=['P0-AL','R','A','B','C','X','P1-S','P1-M','P2'],
               blind_ids=X, blind_draws={k:sha((W/'evaluator/sealed'/f'{k}.json').read_bytes()) for k in X},
               blind_selection='first seven free positions in stream with >=0.65m separation, no image selection',
               controls=[r['id'] for r in tasks], train=[0], added=[5,6], held=[3,4], isolated=[3433],
               geometry='Room published V5/V6. Complex V1/V2 copied into T1/T2 slots after collision check',
               directions='unit-normal PCG64([38, scene, seed]) 64 in order; first legal N1 and N5 after mapping',
               radii_cm=[1,5,10,20,40,60], ladder='any scene N1 != N2 count or mixed N1 or all N1 fail and N5 retained',
               B='PCG64([38,scene,700]) common first +/-10cm legal vector, 64 draws then keep first, skip illegal',
               hard_lamps={'room':3,'complex':6}, checkpoints_s=[60,120,300],
               model_cap_cameras=20000, stall_limit=[60,1000], repeat=pre.REPEAT, atol=1e-10,rtol=1e-6,
               physical_cm_rel=[5,.05], strict_cm_rel=[.5,.01], severe_raw=[.25,.005],
               gate=dict(physical_net=2, both_scenes=True, no_losses=True, paired_min=4, required_gt=6, median=.15),
               AL=al, lock_script=sha(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
               scripts={f.name:sha(f.read_bytes().replace(b'\r\n',b'\n')) for f in sorted((ROOT/'mvp').glob('blackbox_e37_o*.py'))})
    write_frozen(DOC/'protocol.json',cfg)


def run_preflight(args):
    lock(args)
    src = args.asset_project.resolve()
    mini = W/'native-assets'
    for item in (src/'Assets').iterdir():
        if item.name.split('.')[0] in ('E34InsideStage','E35Scenes','LightingMvp'):
            continue
        dst = mini/'Assets'/item.name
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            (shutil.copytree if item.is_dir() else shutil.copy2)(item,dst)
    cache = src/'Library/PackageCache'
    if cache.exists() and not (mini/'Library/PackageCache').exists():
        shutil.copytree(cache,mini/'Library/PackageCache')
    args.asset_project = mini
    pre.preflight(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--asset-project',type=Path,default=ROOT.parent/'LightOptimization/Light')
    parser.add_argument('--unity',type=Path,default=UNITY)
    parser.add_argument('--preflight',action='store_true')
    parser.set_defaults(work=pre.WORK)
    args = parser.parse_args()
    (run_preflight if args.preflight else lock)(args)
