"""Opt-in P0-R V0 Point light-slot alignment, not a default Unity change.

Only the disposable Candidate host is instrumented. The rig/order exposed to
LM, the archived target, shader, atlas algorithm and settings are unmodified.
One Off calibration image is billed; fail closed if later culling changes the
order of the active slots. This does not certify E27/E31 or multiview/Spot.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

from blackbox_e37_o_first_model import OBS, analyze, csv_out, launch, patch_adapter, patch_observer
from blackbox_e37_o_point_parity import (ADAPTER, EXTRA, POINT_FAIL, SOLVER, RTOL, ATOL,
                                         compare_results, insert_once, instrumentation)
from blackbox_e37_o_preflight import CANDIDATE, L0, U0, UNITY, WORK, git, read_bytes, sha, write_frozen
from blackbox_e37_o_support import rows


def align_adapter(pinned, first_model):
    code = (patch_adapter(pinned) if first_model else instrumentation(pinned)).decode('utf-8')
    code = insert_once(code, 'internal Lamp[] Best;', '''internal Lamp[] Best;
                private ShadowAtlasObserver e37Order;
                private string e37Expected;
                internal void AlignNativeSlots(Lamp[] rig, string dir)
                {
                    if (!Task.views.SequenceEqual(new[] { 0 }) || lmViews[0] != 0 || rig.Length != Scene.Lights.Length)
                        throw new InvalidDataException("Slot alignment requires a full fixed-Point rig and single V0.");
                    if (Scene.Lights.Any(l => l.type != LightType.Point))
                        throw new InvalidDataException("Slot alignment is not certified for typed/non-Point rigs.");
                    Check();
                    using var observer = new ShadowAtlasObserver(Scene.Lights) { E37OrderOnly = true };
                    var signature = new string[1];
                    double start = Watch.Elapsed.TotalSeconds;
                    var calibration = Scene.Capture(rig, LightShadows.None, atlas: observer, signatures: signature, indices: lmViews);
                    double end = Watch.Elapsed.TotalSeconds;
                    ++Off;
                    Guard = Math.Max(.25, Math.Max((end - start) * 1.5, Guard * .99));
                    draws.WriteLine(Fields("e37_visible_order_calibration", LightShadows.None, end, Hard + Off, 1, end - start));
                    var expected = Enumerable.Range(1, rig.Length).ToArray();
                    var order = signature[0].Split(';').Select(int.Parse).ToArray();
                    if (!order.OrderBy(v => v).SequenceEqual(expected))
                        throw new InvalidDataException("Incomplete or non-unique visible slots at E37 calibration: " + signature[0]);
                    var original = (Light[])Scene.Lights.Clone();
                    for (int i = 0; i < order.Length; ++i) Scene.Lights[i] = original[order[i] - 1];
                    e37Expected = string.Join(";", expected);
                    e37Order = new ShadowAtlasObserver(Scene.Lights) { E37OrderOnly = true };
                    File.WriteAllLines(Path.Combine(dir, "slot-calibration.txt"), new[] { signature[0], e37Expected, Sha(Pack(calibration)) });
                }

                private void VerifyNativeSlots(string signature)
                {
                    if (signature.Split('|')[0] != e37Expected)
                        throw new InvalidDataException("E37 native visible order/coverage changed: " + signature);
                }''')
    code = insert_once(code, '                var initialRgb = arm.CandidateInitialRgb', '''                arm.AlignNativeSlots(initial, dir);
                var initialRgb = arm.CandidateInitialRgb''')
    code = insert_once(code, 'draws.Dispose(); scores.Dispose();', 'draws.Dispose(); scores.Dispose(); e37Order?.Dispose();')
    if first_model:
        code = insert_once(code, '''var flags = E37Collect && e37Atlas != null ? new string[n] : null;
                    rgb = Scene.Capture(rig, shadows, rgb, atlas: flags != null ? e37Atlas : null, signatures: flags, indices: views);''', '''var observer = rig.Length == 0 ? (E37Collect ? e37Atlas : null) :
                        (E37Collect && e37Atlas != null ? e37Atlas : e37Order);
                    var flags = observer == null ? null : new string[n];
                    rgb = Scene.Capture(rig, shadows, rgb, atlas: observer, signatures: flags, indices: views);
                    if (e37Order != null && rig.Length != 0) VerifyNativeSlots(flags[0]);''')
        # The ordered trace includes the full atlas when requested; raw-only
        # captures are still order-guarded but don't serialize atlas metadata.
        code = insert_once(code, 'flags == null ? "" : string.Join("/", flags)',
                           'e37Atlas == null || flags == null ? "" : string.Join("/", flags)')
    else:
        code = insert_once(code, 'rgb = Scene.Capture(rig, shadows, rgb, indices: views);', '''var order = e37Order == null ? null : new string[n];
                    rgb = Scene.Capture(rig, shadows, rgb, atlas: e37Order, signatures: order, indices: views);
                    if (order != null) VerifyNativeSlots(order[0]);''')
    return code.encode('utf-8')


def align_observer(pinned):
    code = patch_observer(pinned).decode('utf-8')
    code = insert_once(code, 'private string signature;', 'private string signature;\n            internal bool E37OrderOnly;')
    line = 'var order = Enumerable.Range(0, visible.Length).Select(i => Array.IndexOf(lamps, visible[i].light) + 1);'
    code = insert_once(code, '                '+line+'\n', '')
    return insert_once(code, '                var shadow = data.shadowData;', '''                '''+line+'''
                if (E37OrderOnly) { signature = string.Join(";", order); return; }
                var shadow = data.shadowData;''').encode('utf-8')


@contextlib.contextmanager
def staged(project, sources):
    """Only mutate pinned files of the unlocked disposable project, restore on exit."""
    if not (project/'.e37-preflight.json').is_file() or (project/'Temp/UnityLockfile').exists():
        raise ValueError('Requires the unlocked disposable E37 Candidate project')
    files = {name:project/name.removeprefix('Light/') for name in (*sources, EXTRA)}
    if files[EXTRA].exists() or files[EXTRA].with_suffix('.cs.meta').exists():
        raise ValueError('Unexpected E36 active-set source/meta in Candidate')
    originals = {}
    for name in sources:
        original = originals[name] = files[name].read_bytes()
        normalize = lambda b: b.replace(b'\r\n', b'\n')
        if normalize(original) != normalize(git('show', f'{CANDIDATE}:{name}')):
            raise ValueError(f'Staged Candidate file changed: {files[name]}')
    try:
        for name, code in sources.items():
            files[name].write_bytes(code)
        yield files
    finally:
        for name, original in originals.items():
            files[name].write_bytes(original)
        for file in (files[EXTRA], files[EXTRA].with_suffix('.cs.meta')):
            if file.is_file():
                if not file.resolve().is_relative_to(project.resolve()):
                    raise ValueError(f'Invalid staged source filepath: {file}')
                file.unlink()


def verified_prefix(ledger):
    modes = {'cross-raw', 'cross-atlas', 'same-raw-p1', 'same-raw-p2', 'same-atlas-p1', 'same-atlas-p2', 'observer-p1'}
    return (len(ledger) == len(POINT_FAIL)*len(modes) and
            {(r['case'], r['comparison']) for r in ledger} == {(case, mode) for case in POINT_FAIL for mode in modes} and
            all(r['workers'] == '4' and int(r['count']) >= 10 and
                r['count'] == r['exact_frames'] == r['repeat_gate_pass'] and int(r['cols']) == 28 and
                r['cols'] == r['exact_columns'] and int(r['changed_order']) == int(r['changed_layout']) == 0 and
                float(r['gram_max_abs']) == float(r['gradient_max_abs']) == 0 for r in ledger))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first-model', action='store_true')
    p.add_argument('--unity', type=Path, default=UNITY)
    a = p.parse_args()
    folder = WORK/('p0r-aligned-first-model' if a.first_model else 'p0r-aligned-point')
    project = WORK/'preflight-project'
    if not a.first_model:
        v = WORK/'p0r-aligned-first-model/summary-w4.csv'
        if not v.is_file() or not verified_prefix(rows(v.read_bytes())):
            raise ValueError('Aligned fixed first-model repeat has not passed; run --first-model first')
    parent = WORK/'point-parity-blind'
    freeze = json.loads((parent/'protocol.json').read_bytes())
    tasks = [t for t in freeze['tasks'] if not a.first_model or t['id'] in POINT_FAIL]
    for t in tasks:
        if t['views'] != [0]:
            raise ValueError('This alignment is restricted to the frozen single-V0 tests')
        file = Path(t['case_id'] + '.rgb')
        blob = (parent/'targets'/file).read_bytes()
        if sha(blob) != t['target_hash']:
            raise ValueError('Changed frozen target')
        read_bytes(folder/'targets'/file, blob)
    plan = ([dict(t, id=f"{t['id']}-{mode}{rep}", method='e37-atlas-audit' if mode=='atlas' else 'lm-only')
             for t in tasks for mode in ('raw','atlas') for rep in (1,2)] if a.first_model else tasks)
    sources = {ADAPTER: align_adapter(git('show', f'{CANDIDATE}:{ADAPTER}'), a.first_model),
               OBS:align_observer(git('show', f'{CANDIDATE}:{OBS}')),
               SOLVER:git('show', f'{L0}:{SOLVER}')}
    u0 = git('show', f'{U0}:{SOLVER}')
    u0_active = git('show', f'{U0}:{EXTRA}')
    write_frozen(folder/'protocol.json', dict(stage='P0-R visible-slot alignment, single V0 Point only',
                calibration='One accounted Off image, bind physical slot i to native visible slot i; reject changes',
                parent_sha256=sha((parent/'protocol.json').read_bytes()),
                worker_count=4, first_model_only=a.first_model, tasks=plan, budget_s=300, atol=ATOL, rtol=RTOL,
                source_sha256={name:sha(value) for name,value in sources.items()}, O1_sha256=sha(u0), O1_active_src=sha(u0_active)))
    with staged(project, sources) as files:
        if a.first_model:
            for rep in (1,2):
                launch(a.unity, project, folder, f'audit-w4-{rep}', plan, 4)
        else:
            for tag in ('O0','O0-repeat','O1'):
                if tag == 'O1':
                    files[SOLVER].write_bytes(u0)
                    files[EXTRA].write_bytes(u0_active)
                launch(a.unity, project, folder, tag, plan, 4)
    if a.first_model:
        analyze(folder, 4, tasks)
        return
    table = []
    for tag in ('O0-repeat','O1'):
        table.extend(dict(pair=f'O0/{tag}', **row) for row in
                     compare_results(folder/'O0', folder/tag, tasks, freeze['history']))
    csv_out(folder/'aligned-parity.csv', table)
    for row in table:
        print(row['pair'], row['case'], row['status'], row['stop_O0'], row['stop_O1'], flush=True)
    if any(row['status'] != 'completed_pass' for row in table):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
