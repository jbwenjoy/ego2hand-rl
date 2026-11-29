import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jax"),"requires the FlashSAC JAX environment")
class ProducerGuardTest(unittest.TestCase):
    def setUp(self):
        from supermimic_research.runtime.flash_transition_guard import ProducerTransitionGuard,RejectedTransition
        self.reject=RejectedTransition
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        refs=[dict(sequence=f"source{i}",parquet=f"source{i}.parquet",worlds=2) for i in range(2)]
        self.guard=ProducerTransitionGuard(self.out,4,"test-source",refs)
        def zeros():
            return np.zeros((4,3),dtype=np.float32)
        self.learner=SimpleNamespace(observation=zeros(),critic_context=zeros(),environment_steps=100)
        self.transition=SimpleNamespace(action=zeros(),objective_terms=zeros(),terminated=np.array([1,0,0,0],bool),
            truncated=np.array([0,1,0,0],bool),next_observation=zeros(),next_critic_context=zeros(),
            post_reset_observation=zeros(),post_reset_critic_context=zeros())
        self.weights=np.ones(3,dtype=np.float32)

    def check(self):
        self.guard.check(self.learner,self.transition,self.weights,np.float32(1))

    def test_finite_terminal_and_timeout_pass_without_files(self):
        self.check()
        self.assertEqual(list(self.out.iterdir()),[])

    def test_multiple_sources_and_first_witness_preserved(self):
        self.transition.post_reset_critic_context[1,2]=np.nan
        self.transition.action[3,0]=np.inf
        with self.assertRaises(self.reject):
            self.check()
        directory=self.out/"first_bad_transition"
        def contents():
            return {p.name:p.read_bytes() for p in directory.iterdir()}
        initial=contents()
        result=json.loads(initial["report.json"])
        self.assertEqual(result["bad_worlds"],[1,3])
        self.assertEqual([(s["sequence"],s["local_worlds"]) for s in result["affected_references"]],
                         [("source0",[1]),("source1",[1])])
        self.transition.action[0,0]=-np.inf
        with self.assertRaises(self.reject):
            self.check()
        self.assertEqual(initial,contents())

    def test_finite_terms_can_overflow_native_reward(self):
        self.transition.objective_terms[2,0]=np.finfo(np.float32).max
        self.weights[0]=2.
        with self.assertRaises(self.reject):
            self.check()
        result=json.loads((self.out/"first_bad_transition/report.json").read_bytes())
        self.assertEqual(result["bad_worlds"],[2])
        self.assertEqual(set(result["bad_fields"]),{"one_step_reward"})

    def test_failed_extra_capture_retains_exact_raw_batch(self):
        self.transition.next_observation[0,1]=np.nan
        def broken(directory,bad):
            self.assertEqual(list(bad),[0])
            self.assertTrue((directory/"transition.npz").is_file())
            raise OSError("sensor unavailable")
        self.guard.on_failure=broken
        with self.assertRaises(self.reject):
            self.check()
        d=self.out/"first_bad_transition"
        self.assertIn("sensor unavailable",json.loads((d/"report.json").read_bytes())["capture_error"])
        with np.load(d/"transition.npz",allow_pickle=False) as record:
            np.testing.assert_array_equal(record["next_observation"],self.transition.next_observation)
            self.assertTrue(np.isfinite(record["post_reset_observation"]).all())


if __name__=="__main__":
    unittest.main()
