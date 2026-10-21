"""Side routing, isolated head gradients and real PPO checkpoint integration."""
import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest

import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from models.registry import build_model


class SideHeadsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def config(self):
        return PPOConfig(model='pikachu_side_heads',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,eval_interval=1)

    def observations(self):
        x=torch.randn(8,36);x[:,35]=torch.tensor([-1.,1.]*4)
        return x

    def test_same_features_share_trunk_but_select_different_policy_and_value_heads(self):
        m=build_model(self.config().to_dict())
        x=self.observations();x[1,:35]=x[0,:35]
        torch.testing.assert_close(m.forward_features(x)[0],m.forward_features(x)[1],rtol=0,atol=0)
        self.assertEqual(m.linear[1].in_features,35)
        with torch.no_grad():
            m.final.weight.zero_();m.final.bias.zero_()
            m.final.bias[3]=9;m.final.bias[18+7]=9
            m.value_head.weight.zero_();m.value_head.bias.copy_(torch.tensor([-2.,5.]))
        self.assertEqual(m(x).argmax(-1).tolist(),[3,7]*4)
        torch.testing.assert_close(m.get_value(x).flatten(),torch.tensor([-2.,5.]*4))
        self.assertEqual(m(x).shape,(8,18))

    def test_policy_and_value_gradients_reach_selected_head_and_shared_trunk(self):
        m=build_model(self.config().to_dict());x=self.observations();x[:,35]=-1
        action=torch.zeros(8,dtype=torch.long)
        _,logprob,_,value=m.get_action_and_value(x,action)
        (-logprob.mean()+value.square().mean()).backward()
        self.assertGreater(m.final.weight.grad[:18].abs().sum().item(),0)
        self.assertEqual(m.final.weight.grad[18:].abs().sum().item(),0)
        self.assertGreater(m.value_head.weight.grad[0].abs().sum().item(),0)
        self.assertEqual(m.value_head.weight.grad[1].abs().sum().item(),0)
        self.assertGreater(m.linear[1].weight.grad.abs().sum().item(),0)

    def test_ppo_distribution_is_eighteen_actions_and_sigreg_path_agrees(self):
        m=build_model(self.config().to_dict());x=self.observations()
        action,logprob,entropy,value=m.get_action_and_value(x)
        self.assertTrue(((action>=0)&(action<18)).all())
        self.assertTrue((entropy<=math.log(18)+1e-5).all())
        lp,en,val,features=m.get_action_value_and_representations(x,action)
        for a,b in [(lp,logprob),(en,entropy),(val,value)]:torch.testing.assert_close(a,b)
        self.assertEqual(features[0].shape,(8,16))
        with self.assertRaisesRegex(ValueError,'routing tag'):m(torch.zeros(1,36))
        with self.assertRaisesRegex(ValueError,'35 normalized'):m(torch.zeros(1,35))

    def test_real_ppo_update_save_reload_and_duckll_evaluation(self):
        from training.extensions import train
        config=self.config()
        env=PikachuConfig(opponent='duckll13',duckll_match_training=True,
            duckll_sampling='curriculum_rehearsal',max_rally_frames=12,
            eval_batch_profiles=True,eval_max_steps=12,eval_episodes=2)
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            output=Path(directory)/'run';result=train(config,env,64,output)
            c=torch.load(output/'final.pt',weights_only=False)
            restored=build_model(c['config']);restored.load_state_dict(c['model_state_dict'],strict=True)
            self.assertEqual(c['config']['model'],'pikachu_side_heads')
            self.assertEqual(restored.linear[1].in_features,35)
            self.assertEqual(result['global_step'],64)
            self.assertEqual(result['final_eval']['matches'],26)
            self.assertTrue(all(torch.isfinite(p).all() for p in restored.parameters()))


if __name__=='__main__':unittest.main()
