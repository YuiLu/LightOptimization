"""E29 structural and ledger tests (no Unity process required)."""
import unittest
from collections import Counter
from pathlib import Path

from blackbox_e29 import A, CONE, G, MIX, PROJECT, ROOT, SEEDS, build_inputs, matrix, project_manifest, sha, subset
from blackbox_e29_analysis import gram_parts
from blackbox_e29_report import encode_target, decode_target, native_ledger, status


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=ROOT/'tmp/e28-main'
        if not (old/'targets/fixtures/complex-mix-p1/fixture.json').exists() or not PROJECT.exists():
            raise unittest.SkipTest('The isolated assets and local E28 exact HDR store are integration fixtures.')
        source=project_manifest(PROJECT)
        source['Assets/Scenes/UrpNativeRoom.unity']=sha(PROJECT/'Assets/Scenes/UrpNativeRoom.unity')
        cls.cases=build_inputs(source,old)
        cls.arms=matrix(cls.cases)

    def test_required_matrix(self):
        counts=Counter(a['stage'] for a in self.arms)
        self.assertEqual(len(self.arms),len({a['id'] for a in self.arms}))
        self.assertEqual(counts['C-Gram'],48)
        self.assertEqual(counts['E-cdf'],2)
        by_id={a['id']:a for a in self.arms}
        for a in self.arms:
            if a['stage']!='C-Gram': continue
            c=self.cases[a['case']]
            if ref:=c.get('snapshot_of'):
                self.assertEqual(by_id[ref]['stage'],'C-ladder')
                self.assertEqual(self.cases[by_id[ref]['case']]['e28Target'],c['e28Target'])
        self.assertEqual({s:counts[s] for s in ('A','A-snapshot','C-ladder','C-oracle','C-off','C-cone','D','E','F','G-runtime','G-checkpoint','G-parity')},
                         {'A':64,'A-snapshot':9,'C-ladder':32,'C-oracle':16,'C-off':5,'C-cone':20,'D':30,'E':45,'F':21,'G-runtime':30,'G-checkpoint':10,'G-parity':17})
        for case in A:
            for kind in ('A2','A3'):
                arms=[x for x in self.arms if x['stage']=='A' and x['label']==kind and x['case']==case]
                self.assertEqual(sorted(a['seed'] for a in arms),list(SEEDS))
                self.assertTrue(all(a['cap']==4725 and a['e29CmaCap']==1890 and a['e29Prefix']==(1410 if kind=='A3' else 0) for a in arms))
        earlier=set()
        for a in self.arms:
            if a.get('reuse'): self.assertIn(a['reuse'],earlier)
            earlier.add(a['id'])

    def test_native_subset_layout_preserves_exact_gt_and_initials(self):
        for case in MIX:
            c=self.cases[case]; generated=[a for a in self.arms if a['stage']=='C-ladder' and a['label']=='C3-A' and (a['case']==case or a['case'].startswith(case+'-'))]
            expected=[10,14,20,34] if 'mix-p' in case else [14,20,28,48]
            self.assertEqual([sum(map(len,self.cases[a['case']]['e28Axes'])) for a in generated],expected)
            for a in generated:
                chosen=self.cases[a['case']]
                self.assertEqual(chosen['truth'],c['truth'])
                self.assertEqual(chosen['e28Target'],c['e28Target'])
                for lamp in range(7):
                    self.assertEqual(chosen['initial'][4*lamp:4*lamp+4],(c['initial'] if lamp in chosen['active'] else c['truth'])[4*lamp:4*lamp+4])
        for cone in CONE:
            for label, dim in [('C0',6),('C1',7),('C2',7),('C3',8),('inner-only',1)]:
                c=self.cases[f'{cone}-{label}']; self.assertEqual(sum(map(len,c['e28Axes'])),dim)
                self.assertLessEqual(98*c['initial'][-1]+2,20+80*c['initial'][-2]+1e-10)

    def test_same_transformed_target_id_for_calibration_pairs(self):
        for a in self.arms:
            if a['stage']!='F' or a['label'] not in ('F2','F4','F6'): continue
            c=self.cases[a['case']]; ref=self.cases[a['case'][:-1]+str(int(a['label'][1])-1)]
            self.assertEqual(c['e28Target'],ref['e28Target'])
            self.assertEqual(c['initial'],ref['initial'])
            self.assertNotEqual(c.get('e29RenderMap'),ref.get('e29RenderMap'))
            self.assertFalse(a['gpu'])


class MeasurementTests(unittest.TestCase):
    def test_target_archive_encoding_is_byte_exact(self):
        import random
        data=random.Random(17).randbytes(12*745)
        self.assertEqual(decode_target(encode_target(data)),data)
        self.assertEqual(decode_target(encode_target(bytes(12*5))),bytes(12*5))

    def test_block_projection_removes_compensating_dimension(self):
        row={'arm':'x','state':'final','dimension':'3','f':'0.1','trust_scale':'2;3;1','normalized_gram':'1;1;0;1;1;0;0;0;4'}
        layout=[dict(coordinate='X',lamp='1'), dict(coordinate='SpotTangentU',lamp='1'), dict(coordinate='LogIntensity',lamp='2')]
        spectrum,blocks=gram_parts(row,layout)
        direction=next(r for r in blocks if r['part']=='direction' and r['compared_with']=='position')
        self.assertEqual(spectrum['trust_rank'],2)
        self.assertAlmostEqual(direction['canonical'],1)
        self.assertLess(direction['remaining'],1e-10)

    def test_camera_ledger_separates_scored_and_offline_images(self):
        query=[dict(cameras='3',diagnostic_cameras='9',views='0;1;2',shadows='Hard'),
               dict(cameras='3',diagnostic_cameras='12',views='0;1;2',shadows='None'),
               dict(cameras='4',diagnostic_cameras='12',views='0',shadows='None')]
        profile=[dict(cameras='4',hard='3',off='1',diagnostic='12',acceptance='16')]
        result=dict(cameras=4,cap=4,auditCameras=12,acceptanceCameras=16,firstIncumbentCamera=-1)
        self.assertEqual(native_ledger('x',4,result,query,profile),[])
        query[2]['cameras']='5'
        self.assertTrue(native_ledger('x',4,result,query,profile))

    def test_unmeasured_gate_and_numerical_fail_are_distinct(self):
        a=dict(gate='mechanism',case='spot',stage='B',policy='e29-spot-audit')
        self.assertEqual(status(a,None,dict(ready=False,selected=[])),'not_run')
        self.assertEqual(status(a,None,dict(ready=True,selected=[])),'not_triggered')
        self.assertEqual(status(a,dict(status='completed'),dict()),'completed_audit')


if __name__=='__main__': unittest.main(verbosity=2)
