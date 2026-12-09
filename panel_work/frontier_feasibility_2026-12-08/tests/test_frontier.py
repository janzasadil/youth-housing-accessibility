import sys,unittest,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frontier import *

class FrontierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Kernel('test_toy',QuantileMixture([(Q(1,4),9,11),(Q(1,2),19,21),(Q(3,4),29,31)],[[]],[(1,1)]),True).build()
    def test_equal_and_reversed_costs(self):
        self.assertEqual(self.k.gain(15,15),(0,0))
        lo,hi=self.k.gain(15,25);self.assertEqual(self.k.gain(25,15),(-hi,-lo))
    def test_zero_shared_cost_uses_positive_support(self):
        self.assertEqual(self.k.gain(0,40),(Q(3,4),1))
    def test_linked_inverse_matches_independent_full_breakpoint_search(self):
        for AL,AU,tau in [(15,25,1),(10,10,1),(21,31,1),(Q(15,2),Q(21,2),Q(1,2)),(19,21,1),(9,11,1)]:
            low=self.k.inverse_steps(AL,AU,tau,0);high=self.k.inverse_steps(AL,AU,tau,1)
            steps=direct_steps(low,high,F(AL))
            previous=(Q(0),Q(0))
            for r in steps:
                found=(r['lower'],r['upper'])
                self.assertEqual(found,linked_direct_independent(self.k,AL,AU,tau,r['at']),(AL,AU,tau,r))
                self.assertTrue(all(a<=b for a,b in zip(previous,found)))
                self.assertTrue(0<=found[0]<=found[1]<=1);previous=found
    def test_possible_zero_infimum_is_unattained(self):
        self.assertEqual(self.k.inverse(15,15,1,Q(1,10),1),(Q(0),False))
        self.assertEqual(self.k.gain(15,15),(0,0))
        self.assertGreaterEqual(self.k.gain(Q(14999,1000),15)[1],Q(1,10))
    def test_unattainable_target_not_replaced_by_domain_max(self):
        self.assertEqual(self.k.inverse(5,5,1,Q(1,10),0),(None,False))
        self.assertEqual(self.k.inverse(40,40,1,Q(9,10),0),(None,False))
    def test_exact_gain_target_is_at_least_not_strict(self):
        d,att=self.k.inverse(25,25,1,Q(1,4),0)
        self.assertTrue(att);self.assertEqual(self.k.gain(25-d,25)[0],Q(1,4))
        self.assertLess(self.k.gain(25-d+Q(1,100),25)[0],Q(1,4))
    def test_linked_cost_corners_do_not_replace_common_baseline(self):
        r=linked_direct_independent(self.k,15,25,1,0)
        self.assertEqual(r,(0,0));self.assertNotEqual(self.k.gain(15,25),r)

    def test_domain_does_not_remove_cost_configurations(self):
        with self.assertRaises(ValueError):linked_direct_independent(self.k,15,25,1,16)

class EmpiricalTests(unittest.TestCase):
    def test_reproduction_gate(self):
        r=json.loads((BASE/'audit/reproduction.json').read_text(encoding='utf-8'))
        self.assertTrue(r['all_matched']);self.assertEqual(r['annual_rows'],468);self.assertFalse(r['strict_gate_open'])
    def test_full_area_intervals_reproduce_standardized_costs(self):
        sys.path.insert(0,str(BASE/'scripts'))
        from reproduce import anchors,cost_bounds
        for c in anchors():
            A,S60=cost_bounds(c,Q(30),'shape_fixed_anchors');_,S75=cost_bounds(c,Q(75,2),'shape_fixed_anchors')
            self.assertEqual(S60[1],c['a3']*c['r3']/2)
            self.assertEqual(S75[0],c['a3']*c['r3']/2)
            self.assertEqual(A,(30*c['r1'],c['a1']*c['r1']))
    def test_guaranteed_area_target_boundary(self):
        sys.path.insert(0,str(BASE/'scripts'))
        from reproduce import load_models,anchors,cost_bounds
        from build import area_frontier
        k=load_models()['annual_combined'];c=next(c for c in anchors() if c['city'].startswith('Hradec'))
        x,att,status=area_frontier(k,c,Q(3,10),Q(1,10),'shape_fixed_anchors',0)
        self.assertTrue(att);self.assertGreater(x,35)
        A,S=cost_bounds(c,x,'shape_fixed_anchors')
        self.assertGreaterEqual(k.gain(S[1]/Q(3,10),A[0]/Q(3,10))[0],Q(1,10))
        _,S=cost_bounds(c,x+Q(1,100000),'shape_fixed_anchors')
        self.assertLess(k.gain(S[1]/Q(3,10),A[0]/Q(3,10))[0],Q(1,10))
    def test_no_population_or_market_validation_upgrade(self):
        import pandas as pd
        for path in ['data/direct_frontier_steps.parquet','data/complete_inverse_frontier.parquet','data/joint_area_targets.parquet','data/complete_joint_area_frontier.parquet']:
            f=pd.read_parquet(BASE/path);self.assertFalse(f.scientific_source_gate_open.any())
        c=pd.read_csv(BASE/'tables/joint_combinations.csv');self.assertFalse(c.market_size_domain_verified.any())
    def test_saved_complete_frontiers_monotone(self):
        import pandas as pd
        f=pd.read_parquet(BASE/'data/direct_frontier_steps.parquet')
        for key,z in f.groupby(['model','city','tau_exact','scope'],sort=False):
            low=[Q(v) for v in z.lower_exact];high=[Q(v) for v in z.upper_exact]
            self.assertEqual(low,sorted(low));self.assertEqual(high,sorted(high))
            self.assertTrue(all(0<=a<=b<=1 for a,b in zip(low,high)))
            self.assertEqual((low[0],high[0]),(0,0))
    def test_baseline_uncertainty_nests_fixed_inverse(self):
        import pandas as pd
        f=pd.read_csv(BASE/'tables/inverse_target_savings.csv')
        for key,z in f.groupby(['model','city','tau_exact','target_pp'],sort=False):
            fixed=z[z.scope=='fixed_reference'].iloc[0];robust=z[z.scope=='linked_baseline_interval'].iloc[0]
            if robust.guaranteed_attainable:
                self.assertTrue(fixed.guaranteed_attainable)
                self.assertGreaterEqual(Q(robust.guaranteed_saving_exact),Q(fixed.guaranteed_saving_exact))
            if fixed.possible_attainable:
                self.assertTrue(robust.possible_attainable)
                self.assertLessEqual(Q(robust.possible_saving_exact),Q(fixed.possible_saving_exact))
    def test_combined_information_nests_for_all_threshold_regions(self):
        sys.path.insert(0,str(BASE/'scripts'))
        from reproduce import load_models
        models=load_models();joint=models['annual_combined']
        for (j,i),(lo,hi) in joint.bounds.items():
            s=joint.cells[j].representative();a=joint.cells[i].representative()
            if i==j:
                c=joint.cells[i];s=c.lo+(c.hi-c.lo)/3 if c.hi is not None else c.lo+1;a=c.lo+2*(c.hi-c.lo)/3 if c.hi is not None else c.lo+2
            for name in ['annual_aggregate','annual_subgroup']:
                l,u=models[name].gain(s,a);self.assertGreaterEqual(lo,l);self.assertLessEqual(hi,u)

if __name__=='__main__':unittest.main()
