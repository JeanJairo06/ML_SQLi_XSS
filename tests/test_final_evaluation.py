import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.contracts import CLASS_ORDER, CaptureState, FieldObservation, HttpRequest
from src.dataset import DatasetRecord
from src.training import FinalTrainingConfig, run_final_training
from src.artifacts import ModelBundle, FINAL_BUNDLE_VERSION
from src.final_evaluation import load_validation_groups, validate_partition, evaluate_frozen, score_curves
from run_final_evaluation import main, claim_once

def sid(s): return hashlib.sha256(s.encode()).hexdigest()

class TestFinalEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = []; cls.records = []; cls.groups = {}; train_groups = {}
        for label,path in zip(CLASS_ORDER,('/alpha','/bravo','/charlie')):
            request=HttpRequest(FieldObservation(CaptureState.PRESENT,'GET'),FieldObservation(CaptureState.PRESENT,path),FieldObservation(CaptureState.EMPTY,''),FieldObservation(CaptureState.ABSENT,None))
            for i in range(6):
                a,b=sid(f'train:{label}:{i}'),sid(f'validation:{label}:{i}')
                cls.train.append(DatasetRecord(a,request,label)); train_groups[a]=a
                cls.records.append(DatasetRecord(b,request,label)); cls.groups[b]=f'group-{i}'
        cls.expected={c.value:6 for c in CLASS_ORDER}
        t=run_final_training(cls.train,train_groups,config=FinalTrainingConfig())
        cls.bundle=ModelBundle(config=FinalTrainingConfig(),vectorizer=t.vectorizer,estimator=t.estimator,bundle_version=FINAL_BUNDLE_VERSION)

    def run_eval(self):
        return evaluate_frozen(self.bundle,self.records,self.groups,{r.sample_id:('synthetic',) for r in self.records},expected_support=self.expected,repetitions=20)
    def test_no_fit_and_reconcile(self):
        with patch.object(type(self.bundle.vectorizer),'fit_transform',side_effect=AssertionError('fit')), patch.object(type(self.bundle.estimator),'fit',side_effect=AssertionError('fit')):
            r=self.run_eval()
        self.assertEqual(r['status'],'PASS'); self.assertEqual(r['metrics']['total'],18)
        self.assertEqual(r['intervals']['groups'],6)
        self.assertEqual(np.asarray(r['matrix']).sum(),18)
        for dim in ('source_set','query_capture','body_capture','joint_capture'):
            np.testing.assert_array_equal(sum(np.asarray(x['confusion_matrix']) for x in r['segments'] if x['dimension']==dim),r['matrix'])
        self.assertEqual(r['curves']['score_kind'],'margin')
        import json
        content=json.dumps(r,allow_nan=False)
        for record in self.records:
            self.assertNotIn(record.sample_id,content)
            self.assertNotIn(record.request.path.raw,content)
    def test_failure_counts_all_rows(self):
        with patch.object(type(self.bundle.vectorizer),'transform',side_effect=RuntimeError('fixture')):
            r=self.run_eval()
        self.assertEqual(r['status'],'FAIL'); self.assertEqual(r['metrics']['errors'],18); self.assertEqual(r['metrics']['coverage'],0); self.assertIsNone(r['curves'])
    def test_partition_rejects_missing(self):
        with self.assertRaises(ValueError):validate_partition(self.records,self.groups|{sid('extra'):'z'},expected_support=self.expected)
    def test_partition_rejects_duplicate(self):
        with self.assertRaises(ValueError):validate_partition(self.records+self.records[:1],self.groups,expected_support=self.expected)
    def test_partition_support(self):
        with self.assertRaises(ValueError):validate_partition(self.records,self.groups,expected_support={'benign':18})
    def test_source_preflight(self):
        with patch.object(type(self.bundle.vectorizer),'transform',side_effect=AssertionError('unexpected transform')) as transform:
            with self.assertRaises(ValueError):
                evaluate_frozen(self.bundle,self.records,self.groups,{},expected_support=self.expected,repetitions=2)
            transform.assert_not_called()
    def test_score_curves_no_thresholds(self):
        r=score_curves(list(CLASS_ORDER),np.eye(3)); self.assertEqual(r['classes']['benign']['roc_auc'],1); self.assertNotIn('thresholds',str(r))
    def test_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'map.csv'
            content=f'sample_id,strong_component_id,role\n{sid("a")},A,train\n{sid("b")},B,validation\n{sid("c")},C,test\n'.encode()
            p.write_bytes(content)
            self.assertEqual(load_validation_groups(p,expected_sha256=hashlib.sha256(content).hexdigest(),expected_counts={'train':1,'validation':1,'test':1},expected_components=3),{sid('b'):'B'})
            with self.assertRaises(ValueError):load_validation_groups(p,expected_sha256='0'*64)
            content=content.replace(b',B,validation',b',A,validation'); p.write_bytes(content)
            with self.assertRaises(ValueError):load_validation_groups(p,expected_sha256=hashlib.sha256(content).hexdigest(),expected_counts={'train':1,'validation':1,'test':1},expected_components=3)
    def test_lock_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'lock.json'; claim_once(p,'first')
            with self.assertRaises(FileExistsError):claim_once(p,'second')
            self.assertIn('first',p.read_text())
    def test_authorization_no_io(self):
        with patch('run_final_evaluation.git',side_effect=AssertionError('unexpected IO')):
            with self.assertRaises(SystemExit):main(['--dataset-manifest','nonexistent'])
