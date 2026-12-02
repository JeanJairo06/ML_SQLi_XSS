import unittest
import numpy as np
from src.statistics import extended_metrics, cluster_intervals

class TestStatistics(unittest.TestCase):
    def test_metrics(self):
        m = np.array([[8,1,0,1,0],[1,7,1,0,1],[0,1,7,1,1]])
        r = extended_metrics(m)
        self.assertEqual(r['total'],30)
        self.assertAlmostEqual(r['accuracy'],22/30)
        self.assertAlmostEqual(r['far'],1/10)
        self.assertAlmostEqual(r['omission_strict'],1/20)
        self.assertAlmostEqual(r['omission_effective'],4/20)
        self.assertAlmostEqual(r['coverage'],26/30)
        self.assertAlmostEqual(r['per_class']['sqli']['fnr'],3/10)
        self.assertAlmostEqual(r['per_class']['sqli']['fpr'],2/20)
    def test_na(self):
        m = np.array([[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
        r = extended_metrics(m)
        self.assertIsNone(r['macro_f1']); self.assertIsNone(r['macro_precision'])
        self.assertIsNone(r['omission_strict']); self.assertEqual(r['weighted_f1'],1)
    def test_bootstrap_repeatable(self):
        m = np.pad(np.eye(3,dtype=int),((0,0),(0,2)))
        a = cluster_intervals({'a':m,'b':m*2},repetitions=30)
        b = cluster_intervals({'b':m*2,'a':m},repetitions=30)
        self.assertEqual(a,b); self.assertEqual(a['metrics']['macro_f1']['interval_95'],[1,1])
    def test_single_group_no_ci(self):
        m = np.pad(np.eye(3,dtype=int),((0,0),(0,2)))
        self.assertIsNone(cluster_intervals({'a':m},repetitions=5)['metrics']['macro_f1']['interval_95'])
    def test_missing_class_replica_no_ci(self):
        m = np.zeros((3,5),dtype=int); m[0,0]=1
        n = np.zeros((3,5),dtype=int); n[1,1]=n[2,2]=1
        r = cluster_intervals({'a':m,'b':n},repetitions=100)
        self.assertIsNone(r['metrics']['macro_f1']['interval_95'])
        self.assertLess(r['metrics']['macro_f1']['valid_replicates'],100)
    def test_bad_reps(self):
        with self.assertRaises(ValueError): cluster_intervals({},repetitions=0)
