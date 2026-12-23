"""Synthetic regression cases. No Unity scene or target needed."""
import unittest
import numpy as np

from e39_analysis import gain,median,winner,summarize,decisions
from e39_metrics import mat,score,metric,similarity,error_gram,best,I,code,measures


class InterventionTests(unittest.TestCase):
    def test_swap_dominates_appearance(self):
        p=np.eye(7)
        g=p.copy()
        g[[1,3]]=g[[3,1]]
        m=mat(g,p)
        self.assertGreater(score(m,I),.5)
        self.assertAlmostEqual(score(m,best(m)),0.)
        w=error_gram(m,I)
        self.assertEqual(w.sum(),0)
        self.assertLess(w[1,3],0)

    def test_shared_permutation_not_viewwise(self):
        p=np.eye(7)
        a=mat(p,p)
        b=mat(p,p[::-1])
        self.assertEqual(score(a,best(a))+score(b,best(b)),0)
        self.assertGreater(score(a+b,best(a+b)),0)

    def test_train_map_is_frozen(self):
        rng=np.random.default_rng(9)
        g=rng.normal(size=(7,21))
        order=np.array([4,5,3,2,1,6,0])
        h=mat(g,g[order])
        a=mat(g,g)
        m={0:h,3:a,4:a}
        info=dict(estimate_slots=I,match_count=7)
        r,train=measures(m,info,[0],{})
        self.assertEqual(code(train),code(np.argsort(order)))
        self.assertAlmostEqual(r['E_best'],0)
        self.assertGreater(r['E_train'],0.)
        frozen,_=measures({3:a,4:a},info,[0],{},train)
        self.assertEqual(frozen['train'],r['train'])

    def test_elementwise_error(self):
        rng=np.random.default_rng(1)
        x,y=rng.normal(size=(2,7,79))
        p=[2,4,1,3,5,6,0]
        m=mat(x,y)
        self.assertTrue(np.allclose(metric(m),((x[:,None]-y[None,:])**2).sum(2)))
        delta=x-y[p]
        self.assertTrue(np.allclose(error_gram(m,p),delta@delta.T))
        self.assertAlmostEqual(score(m,p),np.linalg.norm(delta)/np.linalg.norm(x))

    def test_zero_denominator_and_abstention(self):
        z=np.zeros((7,7))
        self.assertIsNone(score(mat(z,z),I))
        s,i,j,norm=similarity(z)
        self.assertLessEqual(min(norm),1.e-12)
        self.assertIsNone(gain(1.e-13,0.))
        self.assertEqual(winner(None,.1,1.e-12),'missing')

    def test_pair_signal(self):
        sample=np.eye(7)
        sample[5]=2*sample[1]
        s,i,j,_=similarity(sample@sample.T)
        self.assertEqual((i,j),(1,5))
        self.assertAlmostEqual(s,1.)

    def test_actual_gates(self):
        table=[]
        for n in [1,3]:
            for rule in ('S','O7','AL7','MSE','share'):
                for i in range(12):
                    hit=i%4<3 if rule=='S' else i<7
                    table.append(dict(n=n,rule=rule,scene=str(i//4),status='win' if hit else 'loss',
                        severe=False,mapping_major=False,E_geo=1,E_geo_gain=.15,E_train=.9,E_train_gain=0,
                        E_best=.8,E_best_gain=0,A=.005,A_gain=0,BC=.1,BC_gain=0,insert=.01,insert_gain=0))
        self.assertTrue(decisions(table,summarize(table))['warning_pass'])
        table[0]['severe']=True
        self.assertFalse(decisions(table,summarize(table))['warning_pass'])
        table[0]['severe']=False
        table[0]['status']='abstain'
        self.assertFalse(decisions(table,summarize(table))['warning_pass'])
        for row in table:
            row['mapping_major']=True
        self.assertTrue(decisions(table,summarize(table))['mapping_main'])

    def test_pairwise_median(self):
        self.assertAlmostEqual(median([gain(1,2),gain(10,9),gain(10,7)]),.1)
        self.assertEqual(winner(.4,.4+1e-14,1.e-12),'tie')


if __name__=='__main__':
    unittest.main()
