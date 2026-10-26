"""Observable recurrence timeout and exact saved-world selfplay continuation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
from tests.test_pikachu_cuda_court_selfplay import manifest_for,fake_result
from experiments.pikachu.cuda_court_selfplay import train,all_won,evaluate_pair,make_agents


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_ten_game_minutes_cap_is_per_rally_and_not_a_win(self):
        sim=DuckLLCudaSimulator(2,'cuda',limit=25*60*10,jitter=False,autoreset=False)
        sim.reset_matches([1,2],[0,0],[0,0])
        sim.match_stats[0,7]=14999;sim.match_stats[1,7]=14998
        sim.step_matches([0,0])
        self.assertEqual(int(sim.match_stats[0,7]),15000)
        self.assertTrue(bool(sim.match_stats[0,4]));self.assertTrue(bool(sim.match_stats[0,5]))
        self.assertEqual(int(sim.match_stats[0,6]),-1)
        self.assertFalse(bool(sim.match_stats[1,4]))
        self.assertEqual(sim.match_stats[:,:2].sum().item(),0)

    def test_four_repeated_sequences_timeout_without_fabricating_score(self):
        sim=DuckLLCudaSimulator(3,'cuda',limit=0,jitter=False,autoreset=False)
        sim.reset_matches([1,2,3],[0,0,0],[0,0,0]);base=sim.raw.clone()
        for sample in range(1,65):
            sim.match_stats[:,2]=sample*4;sim.match_stats[:,7]=sample*4
            sim.raw.copy_(base);sim.raw[0,26]+=sample%8;sim.raw[1,26]+=sample;sim.raw[2,26]+=sample%8
            sim.detect_repetition([0,0,sample%17])
        self.assertTrue(bool(sim.match_stats[0,4]));self.assertTrue(bool(sim.match_stats[0,5]))
        self.assertEqual(int(sim.cycle_periods[0]),32)
        self.assertFalse(bool(sim.match_stats[1,4]));self.assertFalse(bool(sim.match_stats[2,4]))
        self.assertEqual(sim.match_stats[:,:2].sum().item(),0);self.assertTrue((sim.match_stats[:,6]==-1).all())
        # Score/round reset makes old recurrence history ineligible.
        sim.match_stats[0,4:6]=0;sim.match_stats[0,0]=1;sim.match_stats[0,7]=0;sim.cycle_periods[0]=0
        for sample in range(1,32):
            sim.match_stats[0,7]=sample*4;sim.raw[0]=base[0];sim.detect_repetition([0,0,0])
        self.assertFalse(bool(sim.match_stats[0,4]))

    def test_timeout_never_passes_screening_or_final_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            m=manifest_for(Path(folder));agents=make_agents(m)
            def evaluator(model,config,**kwargs):
                value=fake_result(config,**kwargs);row=value['episodes'][0]
                row.update(win=False,loss=False,timeout=True,completed=False,points_for=0)
                value.update(wins=value['wins']-1,timeouts=1)
                return value
            for count in (1,10):
                value=evaluate_pair(agents,m,matches_per_profile=count,seed=1,evaluator=evaluator)
                self.assertFalse(all_won(value,count))

    def test_resume_restores_physics_and_policy_rng_to_exact_uninterrupted_update(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def setup(name):
                d=root/name;d.mkdir();m=manifest_for(d);(d/'group').mkdir();return m
            def evaluator(model,config,**kwargs):return fake_result(config,lose=True,**kwargs)
            baseline=setup('baseline');split=setup('split');resumed=setup('resumed')
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Test-only'):train(baseline,evaluator=evaluator,max_updates_for_test=20)
                with self.assertRaisesRegex(RuntimeError,'Test-only'):train(split,evaluator=evaluator,max_updates_for_test=10)
                resumed['resume_from']={side:str(Path(split['jobs'][0]['output'])/('latest_'+side+'.pt')) for side in ('left','right')}
                import time
                resumed['original_started_wall_time']=time.time()
                resumed['resume_pending_evaluation']=True
                from runtime.model_hash import model_hash
                expected={side:torch.load(path,weights_only=False)['model_sha256'] for side,path in resumed['resume_from'].items()}
                observed={}
                def resumed_evaluator(model,config,**kwargs):
                    side=config.learner_side
                    if side not in observed:
                        observed[side]=model_hash(model)
                        self.assertEqual(observed[side],expected[side])
                    return evaluator(model,config,**kwargs)
                with self.assertRaisesRegex(RuntimeError,'Test-only'):train(resumed,evaluator=resumed_evaluator,max_updates_for_test=20)
                self.assertEqual(observed,expected)
            for side in ('left','right'):
                a=torch.load(Path(baseline['jobs'][0]['output'])/('latest_'+side+'.pt'),weights_only=False)
                b=torch.load(Path(resumed['jobs'][0]['output'])/('latest_'+side+'.pt'),weights_only=False)
                self.assertEqual(a['model_sha256'],b['model_sha256'])
                torch.testing.assert_close(a['physical_state'],b['physical_state'],rtol=0,atol=0)
                self.assertEqual(a['global_step'],b['global_step'])


if __name__=='__main__':unittest.main()
