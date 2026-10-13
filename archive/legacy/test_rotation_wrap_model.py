"""Small arithmetic regressions only; no gameplay or long-distance campaign."""
import unittest
import numpy as np
from survival_model import StorkState
from search_survival_path import normalize_rotation, swf_order_step


class RotationWrapTests(unittest.TestCase):
    def test_boundaries(self):
        for raw, expected in [(180,180),(-180,-180),(540,180),(-540,-180),
                              (721,1),(-721,-1),(65,65)]:
            self.assertEqual(normalize_rotation(raw),expected)

    def test_verified_engine_counterfactual(self):
        s=StorkState(87368,-93.117684168711,-147.019019093301,175.738000000111-.002,True)
        for action, expected in [(-1,-110.422421863627),(0,65.3155781364838),(1,-118.946421863405)]:
            actual=swf_order_step(s,action,True)
            self.assertAlmostEqual(actual.body_rotation,expected,places=9)
            plain=swf_order_step(s,action,False)
            self.assertEqual(actual.angular_velocity,plain.angular_velocity)
            # Original game checks death before integration, on the next update.
            self.assertEqual(swf_order_step(actual,0,True).alive,action==0)

    def test_vector_and_scalar_wrap_match(self):
        raw=np.array([-9999.3,-540.,-180.,0.,180.,540.,9999.3])
        v=np.fmod(raw,360.)
        v=np.where(v < -180,v+360,np.where(v > 180,v-360,v))
        self.assertEqual(v.tolist(),[normalize_rotation(x) for x in raw])


if __name__=='__main__':unittest.main()
