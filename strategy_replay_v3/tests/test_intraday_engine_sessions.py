"""Synthetic integration checks for the intraday engine (no market data needed)."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from core.engine_bst_intraday import OpenSignalEngine
from core.journal import RunJournal

class IntradayEngineSessions(unittest.TestCase):
    def run_case(self, next_day):
        times = pd.to_datetime(["2026-11-17 10:00", "2026-11-17 10:01",
                                "2026-11-17 10:02",
                                "2026-11-18 10:00" if next_day else "2026-11-17 10:03"])
        df = pd.DataFrame({"begin": times, "open": 100., "high": 100.1,
                           "low": 99.9, "close": 100.})
        ind = {"st_slow_dir": np.array(["down","up","up","up"], dtype=object),
               "st_slow_line": np.array([95.,95.,95.,95.]),
               "st_fast_dir": np.array(["down"]*4, dtype=object),
               "macd_line": np.array([-1.,-1.,1.,1.]),
               "macd_signal": np.zeros(4)}
        cfg = dict(capital=100000, fee_side=.0005, slippage_side=.0002,
                   minstep=.05, decimals=2, lot=1, st_fast_atr_length=10,
                   st_fast_factor=3, be_activation_pct=.003, be_stop_level_pct=.0014,
                   trail_activation_pct=.004, trail_step_pct=.005, trail_offset_pct=.004)
        journal = RunJournal("test", "BST_OPEN_INTRADAY")
        opening = np.array(["down","down","down","up"], dtype=object)
        with patch("diagnose_bst_open.opening_states", return_value=(None, opening)):
            OpenSignalEngine(cfg).run(df, ind, journal)
        return journal

    def test_no_overnight_arming(self):
        journal = self.run_case(True)
        self.assertEqual(len(journal.trades), 0)
        self.assertIsNone(journal.open_position)

    def test_same_session_sequence(self):
        journal = self.run_case(False)
        self.assertEqual(len(journal.trades), 1)
        self.assertEqual(journal.trades[0]["exit_reason"], "session_close")

if __name__ == "__main__":
    unittest.main()
