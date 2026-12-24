"""Regression: no carry of entry readiness across sessions; reset on MST down."""
import unittest
from core.state_machine import EntryStateMachine, WAIT_MST, WAIT_MACD, ARMED

class SignalRegression(unittest.TestCase):
    def test_mst_down_cancels_armed(self):
        sm = EntryStateMachine()
        sm.on_mst_flip("up")
        sm.on_macd_cross("up")
        self.assertEqual(sm.state, ARMED)
        sm.on_mst_flip("down")
        self.assertEqual(sm.state, WAIT_MST)
        self.assertEqual(sm.evaluate_bst_flip_up(False, True)[0], "reject")

    def test_macd_down_cancels_armed(self):
        sm = EntryStateMachine()
        sm.on_mst_flip("up")
        sm.on_macd_cross("up")
        sm.on_macd_cross("down")
        self.assertEqual(sm.state, WAIT_MACD)
        self.assertEqual(sm.evaluate_bst_flip_up(False, True)[0], "reject")

    def test_new_session_starts_unarmed(self):
        old = EntryStateMachine()
        old.on_mst_flip("up")
        old.on_macd_cross("up")
        self.assertEqual(old.state, ARMED)
        fresh = EntryStateMachine()
        self.assertEqual(fresh.evaluate_bst_flip_up(False, True)[0], "reject")
        fresh.on_mst_flip("up")
        fresh.on_macd_cross("up")
        self.assertEqual(fresh.evaluate_bst_flip_up(False, True)[0], "enter")

if __name__ == "__main__":
    unittest.main()
