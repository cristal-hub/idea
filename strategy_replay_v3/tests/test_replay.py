import unittest
import numpy as np
from core.indicators import supertrend, macd
from core.incremental import SupertrendInc, MacdInc
from core.state_machine import EntryStateMachine, WAIT_MST, WAIT_MACD, ARMED
from core.execution import buy_exec_price, sell_exec_price

class ReplayTests(unittest.TestCase):
    def test_batch_stream(self):
        rng = np.random.default_rng(42)
        c = 100 + np.cumsum(rng.normal(0, .3, 500))
        h, l = c + .2, c - .2
        for length, factor in [(23,10), (10,3)]:
            line, dirs = supertrend(h,l,c,length,factor)
            s = SupertrendInc(length,factor)
            for i in range(len(c)):
                before = s.prev_dir
                tentative = s.tentative(c[i],h[i],l[i],c[i])
                self.assertEqual(before,s.prev_dir)
                actual = s.update(c[i],h[i],l[i],c[i])
                self.assertEqual(tentative,actual)
                if i >= length-1:
                    self.assertEqual(dirs[i],actual[1])
                    self.assertAlmostEqual(line[i],actual[0],places=9)
        ml, ms = macd(c,7,10,9)
        m = MacdInc(7,10,9)
        for i in range(len(c)):
            x,y = m.update(c[i],h[i],l[i],c[i])
            if not np.isnan(ml[i]): self.assertAlmostEqual(x,ml[i],places=9)
            if not np.isnan(ms[i]): self.assertAlmostEqual(y,ms[i],places=9)

    def test_sequence(self):
        s = EntryStateMachine()
        s.on_macd_cross("up")
        self.assertEqual(s.state,WAIT_MST)
        s.on_mst_flip("up")
        self.assertEqual(s.state,WAIT_MACD)
        s.on_macd_cross("up")
        self.assertEqual(s.state,ARMED)
        self.assertEqual(s.evaluate_bst_flip_up(False,True)[0],"enter")
        s.on_macd_cross("down")
        self.assertEqual(s.state,WAIT_MACD)
        self.assertEqual(s.evaluate_bst_flip_up(False,True)[0],"reject")
        s.on_macd_cross("up")
        self.assertEqual(s.state,ARMED)
        s.on_mst_flip("down")
        self.assertEqual(s.state,WAIT_MST)

    def test_cost_rounding(self):
        self.assertEqual(buy_exec_price(112,.0002,.05),112.05)
        self.assertEqual(sell_exec_price(112,.0002,.05),111.95)

if __name__ == "__main__":
    unittest.main()
