import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackbox_e26 import read
from blackbox_e36_o import E35, HOME, SPOT_STALL, design, historical_arm, pinned_file
from blackbox_e36_o_diagnostics import margin, terminal_state
from blackbox_e36_o_report import f64, text_sha, verify_pairing


class E36ProtocolTests(unittest.TestCase):
    def test_registered_crossed_matrix(self):
        d=design()
        self.assertEqual(16,len(d['U']))
        self.assertEqual({35017,35023},{a['seed'] for a in d['U']})
        self.assertEqual({a['id'] for a in d['U']},
                         {f'U-{s}-{x}-U{u}' for s in (35017,35023) for x in 'AB' for u in (0,1,4,5)})
        self.assertEqual(d['schedules']['5'],['P','PD','PDI','PDIC'])
        self.assertEqual(d['caps']['5'],[2,2,2])

    def test_margin_is_repeat_conservative(self):
        gain,gate,noise=margin([.9,.91,.89],[.7,.8,.78],[1.,1.001,1.])
        self.assertAlmostEqual(gain,.09)
        self.assertAlmostEqual(gate,.30)
        self.assertAlmostEqual(noise,.10)
        self.assertLess(gain,gate)
        gain,gate,_=margin([.8]*3,[.79]*3,[1.]*3)
        self.assertGreater(gain,gate)

    def test_hash_check_rejects_modified_historical_ledger(self):
        p,*_=historical_arm(SPOT_STALL)
        with tempfile.TemporaryDirectory(dir=HOME) as folder:
            bad=Path(folder)/'receipt.json'
            shutil.copyfile(p/'result.json',bad)
            with bad.open('ab') as f: f.write(b' ')
            with self.assertRaises(ValueError):
                pinned_file(E35,f'arms/{SPOT_STALL}/result.json',bad)

    def test_archived_last_rejected_lm_is_not_the_final_incumbent(self):
        p,r,*_=historical_arm(SPOT_STALL)
        center,probe,selection=terminal_state(p,r)
        self.assertTrue(all(probe['mask']))
        self.assertEqual(len(probe['gram']),len(probe['mask'])**2)
        self.assertEqual(f64(center),selection['center_float64_sha256'])
        self.assertNotEqual(f64(center),f64(probe['endpoint']))
        self.assertLess(selection['actual'],0)
        self.assertGreater(probe['lambda'],0)

    def test_evidence_text_verifies_on_windows_and_linux(self):
        with tempfile.TemporaryDirectory(dir=HOME) as folder:
            p=Path(folder)/'sample.csv'
            p.write_bytes(b'arm,F\r\nA,1\r\n')
            expected=hashlib.sha256(b'arm,F\nA,1\n').hexdigest()
            self.assertEqual(expected,text_sha(p))
            p.write_bytes(b'arm,F\nA,1\n')
            self.assertEqual(expected,text_sha(p))

    def test_binary64_pairing_is_not_just_within_a_tolerance(self):
        a=[.5]*57
        b=a.copy(); b[3]=.6
        main=[]; poses={}
        for d,x in [('A',a),('B',b)]:
            poses[f'35017-{d}']=dict(initial=x.copy(),truth=a)
            main.extend(dict(seed=35017,distribution=d,variant=f'U{u}',target_sha256='same',
                             native_initial_sha256=f64(x),native_truth_sha256=f64(a),source_sha256='same',dim=48)
                        for u in (0,1,4,5))
        verify_pairing(main,poses)
        poses['35017-B']['initial'][42]=float(np.nextafter(.5,1.))
        with self.assertRaises(ValueError): verify_pairing(main,poses)


if __name__=='__main__': unittest.main()
