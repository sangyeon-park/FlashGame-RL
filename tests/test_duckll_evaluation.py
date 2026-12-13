"""Pin the exact presets and verify full-match scoring, RNG and model selection."""
from runtime.paths import node_executable
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from games.pikachu_volleyball.fetch import ASSETS,verify_duckll_assets
from games.pikachu_volleyball.runtime import NodeSimulator


class NodeSimulator(NodeSimulator):
    """Replies with observations as nested lists, so assertEqual can compare whole replies."""
    def call(self, **message):
        result = super().call(**message)
        if isinstance(result, dict) and 'observations' in result:
            result['observations'] = result['observations'].tolist()
        return result


class Noop(torch.nn.Module):
    def forward(self,x):return torch.zeros((len(x),18),device=x.device)


class DuckLLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if not node_executable():raise unittest.SkipTest('Node not installed')
        try:verify_duckll_assets()
        except FileNotFoundError as error:raise unittest.SkipTest(str(error))

    def runtime(self,profile='L10+serve',score=15,cap=1800):
        return NodeSimulator(2,cap,module='duckll_matches.mjs',
                             options=dict(profile=profile,winning_score=score))

    def test_presets_match_pinned_ui_and_two_requested_serve_variants(self):
        source=(ASSETS/'duckll_upstream/ui.original.js').read_text(encoding='utf-8')
        body=re.search(r'const level = (\[.*?\n\]);',source,re.S).group(1)
        body=re.sub(r'//[^\n]*','',body);body=re.sub(r',\s*]',']',body)
        original=json.loads(body)
        suite=json.loads((ASSETS/'duckll_levels.json').read_text())
        profiles=suite['profiles']
        self.assertEqual(len(profiles),13)
        keys=('serve','fancy','block','diving','anti_block','early_ball','jump')
        for i,values in enumerate(original):
            self.assertEqual(profiles[i]['id'],f'L{i}')
            self.assertEqual([profiles[i]['capability'][k] for k in keys]+[
                profiles[i]['delay'],profiles[i]['defense']],values)
        for index,base in [(11,10),(12,8)]:
            expected=dict(profiles[base]['capability'],serve=True)
            self.assertEqual(profiles[index]['capability'],expected)
            self.assertEqual(profiles[index]['id'],f'L{base}+serve')
            self.assertEqual(profiles[index]['defense'],profiles[base]['defense'])
        self.assertEqual(suite['serve_skills_left'],[True]*10)
        self.assertEqual(suite['serve_skills_right'],[True]*8)

    def test_duckll_world_physics_matches_original_for_non_bot_action_traces(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([node_executable() or 'node',str(root/'tests/reference/duckll_eval_parity.mjs')],
                               capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),dict(parity=True,frames=640,rallies=16))

    def test_ai_and_serve_rng_are_reproducible(self):
        a,b=self.runtime(),self.runtime()
        try:
            reset=dict(op='reset',seeds=[13,27],sides=[0,1],serves=[1,0])
            self.assertEqual(a.call(**reset),b.call(**reset))
            for i in range(120):
                action=[i%18,(i*7)%18]
                self.assertEqual(a.call(op='step',actions=action),b.call(op='step',actions=action))
        finally:a.close();b.close()

    def test_mixed_profiles_preserve_each_world_state_and_rng(self):
        profiles=[p['id'] for p in json.loads((ASSETS/'duckll_levels.json').read_text())['profiles']]
        independent=[]
        combined=NodeSimulator(2*len(profiles),1800,module='duckll_matches.mjs',
            options=dict(profiles=[p for p in profiles for _ in range(2)],winning_score=15))
        try:
            for profile in profiles:independent.append(self.runtime(profile=profile))
            combined_result=combined.call(op='reset',seeds=[13,27]*len(profiles),
                sides=[0,1]*len(profiles),serves=[1,0]*len(profiles))
            separate=[r.call(op='reset',seeds=[13,27],sides=[0,1],serves=[1,0]) for r in independent]
            for frame in range(160):
                for j,result in enumerate(separate):
                    for key in ('observations','matches'):
                        self.assertEqual(combined_result[key][2*j:2*j+2],result[key])
                actions=[frame%18,(frame*7)%18]
                combined_result=combined.call(op='step',actions=actions*len(profiles))
                separate=[r.call(op='step',actions=actions) for r in independent]
        finally:
            combined.close()
            for r in independent:r.close()

    def test_batched_full_match_results_equal_serial_results(self):
        from dataclasses import replace
        from envs.pikachu_volleyball.evaluate import evaluate
        config=PikachuConfig(eval_episodes=2,eval_winning_score=15)
        serial=evaluate(Noop(),config,seed=99)
        batched=evaluate(Noop(),replace(config,eval_batch_profiles=True),seed=99)
        self.assertEqual(serial['episodes'],batched['episodes'])
        self.assertEqual(serial['by_opponent'],batched['by_opponent'])
        self.assertEqual(serial['by_side_serve'],batched['by_side_serve'])
        self.assertEqual(serial['selection_score'],batched['selection_score'])

    def test_real_fifteen_point_matches_and_finished_world_freezing(self):
        runtime=self.runtime()
        try:
            result=runtime.call(op='reset',seeds=[13,27],sides=[0,1],serves=[1,0])
            frozen={}
            for _ in range(29*1800):
                for i,match in enumerate(result['matches']):
                    if match['done']:
                        if i in frozen:self.assertEqual(match,frozen[i])
                        else:frozen[i]=match.copy()
                if all(r['done'] for r in result['matches']):break
                result=runtime.call(op='step',actions=[0,0])
            for match in result['matches']:
                self.assertTrue(match['done']);self.assertFalse(match['timeout'])
                self.assertEqual(max(match['scores']),15)
                self.assertLessEqual(match['rallies'],29)
                self.assertEqual(sum(match['scores']),match['rallies'])
        finally:runtime.close()

    def test_timeout_never_awards_a_fictitious_point_or_match(self):
        runtime=self.runtime(cap=1)
        try:
            runtime.call(op='reset',seeds=[13,27],sides=[0,1],serves=[1,0])
            result=runtime.call(op='step',actions=[0,0])
            for match in result['matches']:
                self.assertTrue(match['timeout']);self.assertEqual(match['winner'],-1)
                self.assertEqual(match['scores'],[0,0])
        finally:runtime.close()

    def test_all_thirteen_profiles_both_courts_and_conservative_timeout_score(self):
        from envs.pikachu_volleyball.evaluate import evaluate
        config=PikachuConfig(eval_episodes=4,eval_winning_score=1,eval_max_steps=120)
        state=torch.random.get_rng_state().clone()
        result=evaluate(Noop(),config,seed=11)
        torch.testing.assert_close(state,torch.random.get_rng_state())
        self.assertEqual(len(result['by_opponent']),13)
        self.assertEqual(result['matches'],52)
        self.assertEqual(result['by_side']['left']['matches'],26)
        self.assertEqual(result['by_side']['right']['matches'],26)
        for cell in result['by_side_serve'].values():self.assertEqual(cell['matches'],13)
        for value in result['by_opponent'].values():
            self.assertEqual(value['matches'],4)
            self.assertEqual(value['wins']+value['losses']+value['timeouts'],4)
        self.assertEqual(result['selection_score'],result['macro_match_win_rate'])
        for row in result['episodes']:
            if row['timeout']:self.assertFalse(row['win']);self.assertFalse(row['loss'])
            else:self.assertEqual(max(row['points_for'],row['points_against']),1)

    def test_evaluation_mirrors_policy_inputs_and_converts_actions_back_to_world(self):
        from envs.pikachu_volleyball.evaluate import evaluate
        from envs.pikachu_volleyball.state import LOW,HIGH
        seen=[];sent=[]
        class TowardNet(torch.nn.Module):
            def forward(self,x):
                seen.append(x.clone())
                logits=torch.zeros((len(x),18));logits[:,3]=1.
                return logits
        class OneFrameRuntime:
            def __init__(self,*args,**kwargs):pass
            def call(self,*,op,**kwargs):
                if op=='reset':
                    self.raw=np.zeros((2,35),dtype=np.float32)
                    self.raw[:,0]=[36,396];self.raw[:,13]=[396,36]
                    self.raw[:,26]=[56,376]
                    done=False;frames=0
                else:
                    sent.append(kwargs['actions'])
                    done=True;frames=1
                return dict(observations=self.raw.tolist(),matches=[dict(done=done,winner=-1,
                    timeout=done,scores=[0,0],frames=frames,rallies=0) for _ in range(2)])
            def close(self):pass
        with mock.patch('games.pikachu_volleyball.runtime.NodeSimulator',OneFrameRuntime):
            result=evaluate(TowardNet(),PikachuConfig(eval_episodes=2,eval_max_steps=1))
        self.assertEqual(len(sent),13)
        self.assertTrue(all(actions==[3,4] for actions in sent))
        self.assertEqual(result['matches'],26)
        for obs in seen:
            np.testing.assert_array_equal(obs[:,-1],[-1,1])
            decoded=(obs[:,:35].numpy()+1)*(HIGH-LOW)/2+LOW
            np.testing.assert_allclose(decoded[:,0],36,atol=1e-5)
            np.testing.assert_allclose(decoded[:,13],396,atol=1e-5)
            np.testing.assert_allclose(decoded[:,26],56,atol=1e-5)

    def test_best_checkpoint_uses_duckll_selection_score_instead_of_return(self):
        from training.extensions import train
        config=PPOConfig(observation_dim=36,action_dim=18,hidden_size=8,num_envs=2,
                         num_steps=4,num_minibatches=2,update_epochs=1,eval_interval=1)
        # Conflicting return values exercise the externally visible selection rule.
        evaluations=[dict(ep_return=-1.,selection_score=.8),dict(ep_return=1.,selection_score=.7),
                     dict(ep_return=0.,selection_score=.75)]
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            'envs.pikachu_volleyball.evaluate.evaluate',side_effect=evaluations):
            output=Path(folder)/'run'
            result=train(config,PikachuConfig(),16,output)
            best=torch.load(output/'best.pt',weights_only=False)
            self.assertEqual(best['global_step'],8)
            self.assertEqual(best['eval']['selection_score'],.8)
            self.assertEqual(result['final_eval']['selection_score'],.75)


if __name__=='__main__':unittest.main()
