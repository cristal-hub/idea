from core.state_machine import EntryStateMachine, WAIT_MST, WAIT_MACD, ARMED

def test_macd_before_mst():
    s = EntryStateMachine()
    s.on_macd_cross("up")
    assert s.state == WAIT_MST
    s.on_mst_flip("up")
    assert s.state == ARMED
    assert s.evaluate_bst_flip_up(False, True)[0] == "enter"

def test_mst_before_macd():
    s = EntryStateMachine()
    s.on_mst_flip("up")
    assert s.state == WAIT_MACD
    s.on_macd_cross("up")
    assert s.state == ARMED
    assert s.evaluate_bst_flip_up(False, True)[0] == "enter"

def test_bst_early_does_not_enter():
    s = EntryStateMachine()
    assert s.evaluate_bst_flip_up(False, True)[0] == "reject"
    s.on_mst_flip("up")
    s.on_macd_cross("up")
    assert s.state == ARMED
    # The engine must wait for a NEW BST flip, not evaluate a steady up state.

def test_down_cancels():
    s = EntryStateMachine()
    s.on_macd_cross("up")
    s.on_mst_flip("up")
    s.on_mst_flip("down")
    assert s.evaluate_bst_flip_up(False, True)[0] == "reject"
    s.on_mst_flip("up")
    s.on_macd_cross("down")
    assert s.evaluate_bst_flip_up(False, True)[0] == "reject"
