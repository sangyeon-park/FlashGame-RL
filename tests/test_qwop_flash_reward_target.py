"""Changing the reward target cannot change original Flash dynamics."""
from runtime.paths import node_executable
from dataclasses import replace
from pathlib import Path
import json,subprocess,unittest
import numpy as np
import torch
from envs.qwop.flash.config import FlashConfig

FLASH_ASSETS=Path(__file__).resolve().parents[1]/'games/qwop/flash/assets'

class RewardTargetTests(unittest.TestCase):
    def test_configuration_and_checkpoint_roundtrip(self):
        from training.checkpoints import checkpoint_env_config
        cfg=FlashConfig(backend='direct',target_speed=2.5)
        cfg.validate()
        restored=checkpoint_env_config({'env_config':cfg.to_dict()})
        self.assertEqual(restored.target_speed,2.5)
        for value in (0,-1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):replace(cfg,target_speed=value).validate()
        with self.assertRaises(ValueError):replace(cfg,backend='ruffle').validate()

    @unittest.skipUnless((FLASH_ASSETS/'koffi').exists(),
                         'needs the locally prepared QWOP Flash native math binding')
    def test_reward_formula_clamp_and_no_state_mutation(self):
        # Give all character parts the same velocity: the exact COM speed is known.
        program="""const {FlashScene}=require('./games/qwop/flash/fast_scene.cjs');
const s=new FlashScene(),names=['cbody','chead','cluarm','clcalf','clfoot','clfarm','clthigh','cruarm','crcalf','crfoot','crfarm','crthigh'];
let rows=[];for(const speed of [-1,0,1.5,2.5,2.75,3,4]){
for(const name of names)s.byName[name].m_linearVelocity.x=speed/.12;
const before=JSON.stringify(s.observation());const a=s.reward(),b=s.reward(2.5),full=s.reward(.01);
if(before!==JSON.stringify(s.observation()))throw Error('Reward changed physics');
rows.push({speed,a,b,full});}console.log(JSON.stringify(rows));"""
        rows=json.loads(subprocess.check_output([node_executable() or 'node','-e',program],text=True))
        for row in rows:
            for name,target in [('a',3),('b',2.5)]:
                expected=row['full']*min(max(row['speed']/target,0),1)**2
                self.assertAlmostEqual(row[name],expected,places=12)

    @unittest.skipUnless((FLASH_ASSETS/'plain_physics.cjs').exists(),'Requires extracted Flash assets')
    def test_batched_autoreset_inactive_and_reward_target_propagation(self):
        from envs.qwop.flash.env import FlashBatch
        torch.set_num_threads(1)
        cfg=FlashConfig(backend='direct',workers=2,max_episode_steps=64)
        old=FlashBatch(cfg,3,'cpu');new=FlashBatch(replace(cfg,target_speed=2.5),3,'cpu')
        try:
            torch.testing.assert_close(old.reset(),new.reset(),rtol=0,atol=0)
            differences=0
            for t in range(192):
                args=([4,t%16,0],[True,t%3!=0,False])
                a=old.step(args[0],active_mask=args[1]);b=new.step(args[0],active_mask=args[1])
                for name in ('obs','final_obs','terminated','truncated','episode_frames','episode_distance','episode_score','episode_success','transition_frames'):
                    torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=0,atol=0)
                # These short O/random-action episodes remain below both targets.
                torch.testing.assert_close(b.rewards,a.rewards*1.44,rtol=3e-6,atol=1e-12)
                torch.testing.assert_close(b.episode_returns,a.episode_returns*1.44,rtol=3e-6,atol=1e-12)
                differences+=int(torch.count_nonzero(a.rewards-b.rewards))
                self.assertEqual(float(b.rewards[2]),0.)
            self.assertGreater(differences,0)
            torch.testing.assert_close(old.reset(),new.reset(),rtol=0,atol=0)
        finally:old.close();new.close()

if __name__=='__main__':unittest.main()
