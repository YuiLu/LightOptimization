"""Fast synthetic checks. No Unity, image or solver cache required."""
import unittest
import numpy as np
from e39_metrics import mat
from e40_base import KEYS,T,H,tag
from e40_metrics import edit,bottleneck,comparisons,decide,gain

def rig():
    return [dict(p=dict(x=float(j),y=1.,z=0.),intensity=1.) for j in range(7)]

def measure(g,p):
    maps={v:mat(g,p) for v in T+H}
    return edit(maps,{},rig(),rig(),1.e-12)[0]

class Editing(unittest.TestCase):
    def test_shape_oracle(self):
        g=np.eye(7)
        p=g[[1,0,2,3,4,5,6]]*3
        r=measure(g,p)
        self.assertEqual(r['physical'],7)
        self.assertEqual(r['strong'],1)
        self.assertEqual(r['train'],'2;1;3;4;5;6;7')
        self.assertLess(r['E_best'],r['E_geo'])
        self.assertAlmostEqual(r['E_best'],2.)
        self.assertAlmostEqual(r['E_scale'],0.)

    def test_negative_alignment(self):
        r=measure(np.eye(7),-np.eye(7))
        self.assertAlmostEqual(r['E_scale'],1.)

    def test_low_signal_and_rest(self):
        g=np.diag([9.,0,0,0,0,0,0])
        r=measure(g,g)
        self.assertEqual(r['strong_share'],1.)
        self.assertIsNone(r['E_rest'])
        self.assertIsNone(measure(g*0,g*0)['E_geo'])

    def test_dominant_lamp(self):
        g=np.diag([100.,1,1,1,1,1,1])
        p=np.diag([100.,0,0,0,0,0,0])
        r=measure(g,p)
        self.assertLess(r['E_geo'],.03)
        self.assertEqual(r['E_rest'],1.)

    def test_fixed_pair_on_transfer(self):
        g=np.eye(7)
        m=mat(g,g[[1,0,2,3,4,5,6]])
        v,_,_=edit({3:m,4:m},{},rig(),rig(),1.e-12,perm=np.arange(7))
        self.assertGreater(v['E_train'],v['E_best'])
        self.assertEqual(v['E_train'],v['E_geo'])

    def test_candidate_without_replacement(self):
        p=np.array([[j,1.,0.] for j in range(7)])
        self.assertEqual(bottleneck(p,rig()),0.)
        p[0,0]=.5
        p[1,0]=7.
        self.assertEqual(bottleneck(p,rig()),1.)

def trial_rows(phase):
    result=[]
    for k in KEYS:
        for m in ('C','A') if phase=='p0' else ('A',):
            for a in ('C3','H1','AL7') if phase=='p0' and m=='A' else ('C3','H1'):
                f=.5 if a=='H1' or phase=='p1' else 1.
                result.append(dict(id=tag(phase,k,m,a),valid=True,E_geo=f,E_rest=1.,raw=1.,
                                 insert=1.,BC=1.,S0_d_max=.5 if phase=='p1' else 1.))
    return result

class Gates(unittest.TestCase):
    def setUp(self):
        self.base=trial_rows('p0')
        self.init=[dict(phase='p0',material='A',S0_d_max=3.,pool_d_max=1.) for _ in KEYS]
    def results(self,extra=None):
        extra=extra or []
        _,stats=comparisons(self.base,extra,1.e-12)
        return decide(stats,self.init,self.base,extra)
    def test_expansion_precludes_followup(self):
        self.assertTrue(self.results()['expand_pass'])
        self.assertFalse(self.results()['trigger'])
    def test_severe_and_conditional(self):
        self.base[1]['raw']=1.25
        self.assertTrue(self.results()['high_pass'])
        self.base[1]['raw']=1.26
        self.assertTrue(self.results()['trigger'])
        self.assertTrue(self.results(trial_rows('p1'))['p1_pass'])
    def test_missing_is_not_a_win(self):
        self.base[0]['valid']=False
        r=self.results()
        self.assertFalse(r['high_pass'] or r['trigger'])
    def test_threshold_and_low_baseline(self):
        self.assertIsNone(gain(1.e-12,0.,1.e-12))
        self.base[0]['E_geo']=0.
        for t in self.init[:5]: t['S0_d_max']=2.
        self.assertFalse(self.results()['trigger'])
        self.assertFalse(self.results()['high']['gain'])

class Controller(unittest.TestCase):
    """Strengthen the single-runner checks without starting Unity or a real recovery."""
    def simulate(self,states,affected=None,in_progress=False):
        import os,tempfile
        from pathlib import Path
        import unittest.mock as mock
        import e40_driver as driver
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ):
            base=Path(folder)
            (base/'queue').mkdir()
            (base/'queue/al.json').touch()
            if in_progress:
                (base/'repair').mkdir()
                (base/'repair/plan.json').touch()
            statuses=[dict(stage=s,status='failed') for s in states]
            def run(name):
                self.log.append(name)
                return int(name=='queue' and len(statuses)>0)
            self.log=[]
            def state(_): return statuses.pop(0)
            with mock.patch('builtins.print'), mock.patch.multiple(driver,W=base,O=base/'online',D=base/'docs',read=state,call=run,
                      mismatches=lambda:affected,reference_gaps=lambda:affected), \
                 mock.patch.object(driver.subprocess,'run') as install:
                driver.advance()
                if 'recheck' in self.log:
                    install.assert_called_once()
                    self.assertEqual(install.call_args.args[0][-1],'-InstallOnly')
                else: install.assert_not_called()

    def test_happy_path(self):
        self.simulate([])
        self.assertEqual(self.log,['queue'])

    def test_known_recovery_order(self):
        self.simulate(['seal','score'],{('alchemist','C')})
        self.assertEqual(self.log,['queue','recheck','queue','reference','three','repair'])

    def test_unexpected_stratum_stops(self):
        for stage in ['seal','score','p1','finish']:
            with self.assertRaises(RuntimeError):
                self.simulate([stage],{('inside','A')})
            self.assertEqual(self.log,['queue'])

    def test_resume_repair(self):
        self.simulate([],in_progress=True)
        self.assertEqual(self.log,['repair'])

if __name__=='__main__': unittest.main()
