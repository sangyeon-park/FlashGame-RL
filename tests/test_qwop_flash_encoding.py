"""Protect raw physics ABI, HTML5 motor units, and historical policy inputs."""
import unittest
from dataclasses import replace
from pathlib import Path
import torch
from envs.qwop.html.state import NATIVE_FEATURES, FEATURES, encode as project
from envs.qwop.flash.config import FlashConfig
from envs.qwop.flash.state import encode, RAW_ENCODING, HTML5_MOTOR_ENCODING

FLASH_ASSETS=Path(__file__).resolve().parents[1]/'games/qwop/flash/assets'


class FlashEncodingTests(unittest.TestCase):
    def test_motor_cleanup_keeps_active_targets_other_features_and_input(self):
        raw=torch.arange(3*288,dtype=torch.float32).reshape(3,288)/100
        for joint in ('neck','leftElbow','rightElbow','leftAnkle','rightAnkle','leftHip'):
            speed=NATIVE_FEATURES.index(joint+'.motor_speed/10')
            enabled=NATIVE_FEATURES.index(joint+'.motor_enabled')
            raw[:,enabled]=torch.tensor([0.,0.,1.])
            raw[:,speed]=torch.tensor([-100000.,1.,.25])
        before=raw.clone();out=encode(raw,NATIVE_FEATURES,HTML5_MOTOR_ENCODING)
        changed=[]
        for joint in ('neck','leftElbow','rightElbow','leftAnkle','rightAnkle','leftHip'):
            i=NATIVE_FEATURES.index(joint+'.motor_speed/10');changed.append(i)
            self.assertEqual(out[0,i],0);self.assertEqual(out[2,i],.25)
            self.assertEqual(out[1,i],1 if 'Elbow' in joint else 0)
        other=[i for i in range(288) if i not in changed]
        torch.testing.assert_close(out[:,other],before[:,other],rtol=0,atol=0)
        torch.testing.assert_close(raw,before,rtol=0,atol=0)
        selected=('leftElbow.motor_speed/10','neck.motor_speed/10')
        torch.testing.assert_close(encode(raw,selected,HTML5_MOTOR_ENCODING),out[:,[NATIVE_FEATURES.index(f) for f in selected]],rtol=0,atol=0)

    def test_unversioned_checkpoint_preserves_raw_input(self):
        from training.checkpoints import checkpoint_env_config
        cfg=FlashConfig().to_dict();cfg.pop('policy_encoding')
        restored=checkpoint_env_config({'env_config':cfg})
        self.assertEqual(restored.policy_encoding,RAW_ENCODING)
        new=FlashConfig()
        self.assertEqual(new.policy_encoding,HTML5_MOTOR_ENCODING)
        self.assertEqual(checkpoint_env_config({'env_config':new.to_dict()}).policy_encoding,HTML5_MOTOR_ENCODING)
        raw=torch.randn(4,288)
        torch.testing.assert_close(encode(raw,FEATURES,restored.policy_encoding),project(raw,FEATURES),rtol=0,atol=0)

    @unittest.skipUnless((FLASH_ASSETS/'plain_physics.cjs').exists(),'Requires extracted Flash assets')
    def test_direct_world_transitions_rewards_and_final_observations_unchanged(self):
        from envs.qwop.flash.env import FlashBatch
        cfg=FlashConfig(backend='direct',workers=1,max_episode_steps=9)
        def expected(x):
            # Native feature layout lets us encode old outputs directly.
            return encode(x,NATIVE_FEATURES,HTML5_MOTOR_ENCODING)
        cfg=replace(cfg,qwop_observation_features=NATIVE_FEATURES)
        old=FlashBatch(replace(cfg,policy_encoding=RAW_ENCODING),2,'cpu')
        new=FlashBatch(cfg,2,'cpu')
        try:
            torch.testing.assert_close(new.reset(),expected(old.reset()),rtol=0,atol=0)
            for t in range(30):
                a=old.step([t%16,(t*7)%16],active_mask=[True,t%3!=0])
                b=new.step([t%16,(t*7)%16],active_mask=[True,t%3!=0])
                torch.testing.assert_close(b.obs,expected(a.obs),rtol=0,atol=0)
                torch.testing.assert_close(b.final_obs,expected(a.final_obs),rtol=0,atol=0)
                for name in ('rewards','terminated','truncated','episode_frames','episode_returns','episode_distance','episode_score','episode_success','velocity','transition_frames'):
                    torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=0,atol=0)
        finally:old.close();new.close()


if __name__=='__main__':unittest.main()
