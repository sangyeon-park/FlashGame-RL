import unittest

from certified_collapse_one_step_outer import build,cell_can_survive,verify
from certified_outer_reachability import Grid


class CollapseOneStepOuterTests(unittest.TestCase):
    def test_q360_safe_and_dead_cells(self):
        grid=Grid(1)
        self.assertFalse(cell_can_survive(grid,(189,189),360))
        self.assertTrue(cell_can_survive(grid,(110,110),360))

    def test_verifier_rejects_omitted_possible_cell(self):
        certificate=build(360,10)
        self.assertTrue(verify(certificate)['ok'])
        certificate['retained_cells'].pop()
        self.assertFalse(verify(certificate)['ok'])


if __name__=='__main__':unittest.main()
