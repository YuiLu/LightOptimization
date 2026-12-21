"""Blind-to-selection native retakes of the completed E37 Point parity endpoints."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from blackbox_e37_o_preflight import CANDIDATE, CHANNELS, UNITY, VIEWS, WORK, git, sha, write_frozen, frames
from blackbox_e37_o_support import published_arc
from blackbox_e37_o_report import RUNS, load, output_csv


def main(args):
    work = args.work.resolve()
    args.project = work/'preflight-project'
    if not work.is_relative_to(WORK.resolve()) or not (args.project/'.e37-preflight.json').is_file():
        raise ValueError('Use an isolated E37 project')
    if (args.project/'Temp/UnityLockfile').exists():
        raise ValueError('E37 project is busy')
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(work/'candidate-inputs/mvp'))
    import blackbox_e32c as c
    from blackbox_e36c_trials import relative_metrics, display
    from blackbox_e36c_native import scale
    parity = work/('p0r-aligned-point' if args.aligned_point else 'point-parity-blind')
    target_archive, _ = published_arc('independent-evaluator.zip')
    base = 'docs/blackbox-e32-c'
    e32_file = git('show', f'{CANDIDATE}:{base}/frozen-inputs.zip')
    if sha(e32_file) != json.loads(git('show', f'{CANDIDATE}:{base}/manifest.json'))['archives']['frozen-inputs.zip']['sha256']:
        raise ValueError('E32 frozen evaluator archive mismatch')
    source = work/('p0r-aligned-endpoints' if args.aligned_point else 'endpoint-evaluator')
    hdr, tasks, design, index = {}, [], [], {}
    with target_archive, zipfile.ZipFile(io.BytesIO(e32_file)) as e32:
        for a in load(parity/'protocol.json')['tasks']:
            case = a['case_id']
            if case.startswith('e33-'):
                hold = target_archive
                prefix = f'held/{case}'
            else:
                hold = e32
                prefix = f'evaluator/core-held/{case}'
            target = (parity/'targets'/f'{case}.rgb').read_bytes()
            held = hold.read(f'{prefix}/pixels.rgb')
            if sha(target) != a['target_hash'] or sha(held) != json.loads(hold.read(f'{prefix}/render.json'))['target_hash']:
                raise ValueError(f'Target differs from archive: {case}')
            held_ids = [p['id'] for p in json.loads(hold.read(f'{prefix}/scene.json'))['camera_ids']]
            if held_ids != list(VIEWS[1:]) or len(held) != len(held_ids)*CHANNELS*4:
                raise ValueError(f'Held-out view mismatch: {case}, {held_ids}')
            pack = [target, *(held[j:j+CHANNELS*4] for j in range(0,len(held),CHANNELS*4))]
            hdr[case] = np.array([frames(x) for x in pack])
            index[case] = [sha(x) for x in pack]
            backends = ('O0','O1','O0-repeat') if args.aligned_point else RUNS
            for b in backends:
                run = b if args.aligned_point else f'point-parity-{b}'
                raw = load(parity/run/a['id']/'result.json')
                for label in ('initial','final'):
                    task = dict(id=f"{a['id']}-{b}-{label}", case_id=case, scene=a['scene'], scene_hash=a['scene_hash'],
                                k=a['k'], views=list(VIEWS), rig=raw[label])
                    tasks.append(task)
                    design.append((a['id'], b, label, task))
    write_frozen(source/'protocol.json', dict(tasks=tasks, target_by_view=index, views=list(VIEWS),
                 purpose='offline only; the returned state is already frozen by the original training F'))
    out = c.call(args, source, 'point-endpoints', 'e36-frame', tasks)
    table, images = [], {}
    for ident, backend, label, task in design:
        folder = out/task['id']
        blob = (folder/'pixels.rgb').read_bytes()
        capture = load(folder/'capture.json')
        if capture['frame_hash'] != sha(blob) or len(blob) != len(VIEWS)*CHANNELS*4:
            raise ValueError(f'Native endpoint receipt mismatch: {task["id"]}')
        estimate = np.array([frames(blob[j:j+CHANNELS*4]) for j in range(0,len(blob),CHANNELS*4)])
        ref = hdr[task['case_id']]
        scales = [scale(x) for x in ref]
        metrics = relative_metrics(ref, estimate, scales)
        for i, view in enumerate(VIEWS):
            table.append(dict(case=ident, backend=backend, state=label, view=view, evaluation_role='train' if i==0 else 'held',
                              raw=metrics['raw'][i], log=metrics['log'][i], display=metrics['display'][i], scale=scales[i],
                              receipt_images=capture['images'], receipt_acquisition_s=capture['acquisition_s'],
                              reference_sha256=index[task['case_id']][i], replayed_sha256=sha(blob[i*CHANNELS*4:(i+1)*CHANNELS*4])))
        if ident=='room256-3319-A0' and backend=='O0':
            images[label] = estimate
            images['archived GT'] = ref
    output_csv(source/'endpoint-images.csv',table)
    w,h=252,144
    montage=Image.new('RGB',(3*w+40,3*(h+26)+53),'#151921')
    draw=ImageDraw.Draw(montage)
    draw.text((14,10),'Room 3319 / O0 / archival GT and native retakes',fill='#FFFFFF')
    for r, label in enumerate(('archived GT','initial','final')):
        for col, view in enumerate(VIEWS):
            x,y=14+col*(w+5),32+r*(h+26)
            pixels=(255*np.clip(display(images[label][col]),0,1)).astype(np.uint8).reshape(256,448,3)
            montage.paste(Image.fromarray(np.flipud(pixels)).resize((w,h),Image.Resampling.LANCZOS),(x,y+19))
            draw.text((x,y),f'{label} | V{view} '+('train' if col==0 else 'holdout'),fill='#FFFFFF')
    montage.save(source/'room-3319-gt-initial-final.png')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--unity',type=Path,default=UNITY)
    p.add_argument('--aligned-point',action='store_true',help='retake aligned Point parity endpoints without fitting held-out views')
    main(p.parse_args())
