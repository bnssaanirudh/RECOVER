import numpy as np
import pytest
pytest.importorskip('tep_studio')
from recover_mts.sim.tep_branch import TEPBranch

def test_closed_loop_snapshot_replay():
    p=TEPBranch(99999)
    pre=p.run(10,1)
    assert len(pre)==10 and all(r[4] for r in pre)
    s=p.snapshot()
    a=p.run(15,1)
    p.restore(s)
    b=p.run(15,1)
    assert len(a)==len(b)==15
    for x,y in zip(a,b):
        assert np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1]) and x[2:]==y[2:]
    p.restore(s)
    c=p.run(15,0)
    assert any(not np.array_equal(x[0],y[0]) for x,y in zip(a,c))

def test_controller_does_not_mutate_anchor():
    p=TEPBranch(99999)
    p.run(20,2)
    s=p.snapshot()
    p.restore(s,'restart'); p.run(20,0,'restart')
    p.restore(s);a=p.run(20,2)
    p.restore(s);b=p.run(20,2)
    for x,y in zip(a,b):
        assert np.array_equal(x[0],y[0])
