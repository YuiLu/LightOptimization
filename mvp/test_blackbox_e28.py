"""Fast, render-free checks for the E28 manifest and verifier."""
import tempfile
import unittest
from pathlib import Path

from blackbox_e28 import GOOD, HARD, SEEDS, SNAPSHOTS, choose, matrix
from blackbox_e28_report import ledgers, paired


class E28Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.arms = matrix()

    def test_poll_arms_cover_every_declared_snapshot(self):
        for key in SNAPSHOTS:
            rows = [a for a in self.arms if a['stage']=='A1' and a['case']==key]
            self.assertEqual({a['label'] for a in rows}, {f'A{i}' for i in range(6)})
            for label in ('A3','A4'):
                self.assertEqual({a['seed'] for a in rows if a['label']==label}, set(SEEDS))
            self.assertTrue(all(a['cap']==4725 for a in rows))

    def test_native_policy_freeze_is_not_available_from_empty_data(self):
        with tempfile.TemporaryDirectory() as p:
            gates, proof = choose(Path(p), {'arms': self.arms, 'cases':list(self.cases.values())})
        self.assertIsNone(proof['policy'])
        for row in self.arms:
            if row['stage']=='E1' and row['label']=='adaptive':
                self.assertIsNone(gates[row['id']]['launch'])

    def test_independent_point_fixtures_and_exposure_pairs(self):
        points = [a for a in self.arms if a['stage']=='E1' and a['label']=='C3' and a['mandatory']]
        self.assertEqual(len(points), 9)
        for scene in ('complex','classroom','room'):
            c = [self.cases[a['case']] for a in points if a['case'].startswith(scene+'-')]
            self.assertEqual({x['e28Distance'] for x in c},{.2,.3,.6})
            self.assertEqual({len(x['axes'])*len(x['active']) for x in c},{28,35,42})
        self.assertEqual(len({self.cases[a['case']]['e28GtSeed'] for a in points}),3)
        for name,c in self.cases.items():
            if c.get('e28Transform'):
                orig=self.cases[name.rsplit('-',1)[0]] if not name.endswith('ev-0.5') else self.cases[name.removesuffix('-ev-0.5')]
                same=('e28GtSeed','e28InputSeed','e28Axes','e28Distance','e28ColorStep','e28IntensityStep')
                self.assertEqual([c[k] for k in same],[orig[k] for k in same])

    def test_counts_unique_and_stratified(self):
        self.assertEqual(len({a['id'] for a in self.arms}),len(self.arms))
        self.assertEqual({a['case'] for a in self.arms if a['stage']=='B' and a['label']=='B3'},set(GOOD+HARD))
        ph=[a for a in self.arms if a['stage']=='C' and a['policy']=='e28-cma' and a['mandatory']]
        self.assertEqual({(a['seed'],a['e28Fraction']) for a in ph},{(s,f) for s in SEEDS for f in (40,70,90,100)})

    def test_ledger_detects_unpaid_capture(self):
        arm={'id':'t','cap':3}; result={'cap':3,'cameras':3,'auditCameras':0,'acceptanceCameras':0,'firstPassCamera':-1,'firstIncumbentCamera':-1,
                                        'sourceSha256':'code','targetSha256':'hash','initial':[.5],'truth':[.5]}
        q=[{'cameras':'3','views':'0;1;2','arm':'t','shadows':'Hard'}]
        prof=[{'cameras':'3','hard':'3','off':'0','diagnostic':'0','acceptance':'0'}]
        frozen={'target_sha256':'hash','code_version':'code'}
        inp={'targetSha256':'hash','initial':[.5],'truth':[.5]}
        self.assertEqual(ledgers(arm,result,q,prof,inp,frozen),[])
        self.assertTrue(ledgers(arm,result,q+q,prof,inp,frozen))
        self.assertTrue(ledgers(arm,dict(result,cameras=4),q,prof,inp,frozen))


if __name__ == '__main__':
    unittest.main()
