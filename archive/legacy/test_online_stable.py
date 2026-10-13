import unittest
from online_stable_controller import StableController,slopes
from search_survival_path import normalize_rotation


class StablePolicyTests(unittest.TestCase):
    def test_one_step_matches_enumeration(self):
        for b,v,q in [(0,1,1.002),(-35,-4083502,358.676),(20,40,90)]:
            candidates=[]
            for a in (-1,0,1):
                nv=v+a*q;nv+=(b/3)*q/100
                nb=normalize_rotation(b+nv)
                if -109.99<=nb<=79.99:
                    residual=normalize_rotation(normalize_rotation(nv)+slopes(q,1)[0]*nb)
                    candidates.append((residual**2+1e-10*nb**2,a))
            if candidates:
                self.assertEqual(StableController(1,3).act(b,v,b/3,q),min(candidates)[1])

    def test_retain_longer_valid_suffix(self):
        p=StableController(1,3,retain_plan=True);p.pending=[0,0]
        self.assertEqual(p.act(0,0,0,1.002),0)
        self.assertEqual(p.pending,[0])

    def test_discard_invalid_suffix(self):
        p=StableController(1,3,retain_plan=True);p.pending=[1,1]
        p.act(79,100,79/3,1.002)
        self.assertEqual(p.pending,[])


if __name__=='__main__':unittest.main()
