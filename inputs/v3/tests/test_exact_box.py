from recover_mts.certification.exact_box import verify,find

def test_exact_obstruction_and_false_candidate():
    # x1 = x0 + 1, x0=0, x1<=1/2 -> contradiction.
    A=[[1,0],[-1,0],[-1,1],[1,-1],[0,1]]
    b=[0,0,1,-1,'1/2'];l=[-2,-2];u=[2,2]
    assert find(A,b,l,u)['certified']
    assert not verify(A,b,l,u,[0]*5)['certified']
    assert not verify(A,b,l,u,[-1,0,0,0,0])['certified']
    b[-1]=1
    assert not find(A,b,l,u)['certified']

def test_nonstationary_certificate_uses_box():
    # x <= -2, but x >= -1 in declared box.
    assert verify([[1]],[-2],[-1],[1],[1])['exact_gap']=='1'
    assert not verify([[1]],[-1],[-1],[1],[1])['certified']
