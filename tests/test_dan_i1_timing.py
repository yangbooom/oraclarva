import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from dan_i1_timing import ARMS,schedule


def test_matched_stimulus_windows_and_gaps():
    slots=None
    for arm,lag in ARMS.items():
        rows=list(schedule(arm))
        assert rows[0][0]==0 and rows[-1][1]==720
        assert all(a[1]==b[0] for a,b in zip(rows,rows[1:]))
        assert sum(b-a for a,b,_,o,d in rows if o)==30
        assert sum(b-a for a,b,_,o,d in rows if d)==(0 if arm=='no_dan' else 30)
        assert min(a for a,b,_,o,d in rows if o)==240+lag
        assert all(flag for a,b,flag,o,d in rows if o)
        assert sum(b-a for a,b,_,o,d in rows if o and d)==(20 if arm in ('forward','off') else 0)
        keys=[(a,b,flag) for a,b,flag,o,d in rows]
        if slots is not None:
            assert slots==keys
        slots=keys


def test_reversal_requires_joint_signs():
    from check_dan_i1 import reversal
    assert reversal([1]*6,[-1]*6)['supported']
    assert not reversal([0]+[1]*5,[-1]*5+[0])['supported']
    assert not reversal([-10]+[1]*5,[-1]*6)['supported']


def test_specific_loss_and_omission_reference():
    import numpy as np
    from check_dan_i1 import specific_loss,contrasts
    w=np.array([[[4.,10.,-4.]],[[2.,0.,-2.]]])
    np.testing.assert_array_equal(specific_loss(w,[0,2]),[0.,.5])
    signals={(s,a):{'A':1.,'B':2.} for s in range(6) for a in ARMS}
    signals[0,'no_dan']['A']=4.
    signals[0,'off']['B']=7.
    d=contrasts(signals)
    assert d['forward-no_dan']['B_minus_A'][0]==3.
    assert d['forward-off']['B_minus_A'][0]==-5.


def test_reversal_ceiling_and_cumulative_loss():
    from dan_i1_progress import ceiling,summarize
    import numpy as np
    import pytest
    assert ceiling([1,0,0,0,0,0],[0,0,1,1,1,1])['max_possible']==1
    w=np.array([[[4.,2.]],[[3.,2.]],[[3.,2.]],[[0.,1.]]])
    result=summarize(w,[0])
    assert result['loss']==[.25,.25,1.] and result['extinguished']==1
    with pytest.raises(ValueError):
        summarize(w[::-1],[0])


def test_epoch_boundary_and_gap():
    from dan_i1_epochs import epochs
    import pytest
    rows=[dict(cycle=i,start=a,end=b,loss=float(a==270))
          for i in range(3) for a,b,*_ in schedule('backward')]
    assert epochs(rows).tolist()==[[0,0,1,0,0,0]]*3
    with pytest.raises(ValueError):
        epochs(rows[1:])


def test_restore_only_specified_columns():
    from dan_i1_recall import restore
    import numpy as np
    w=np.arange(24).reshape(3,2,4)
    out=restore(w,[0,3])
    assert out.tolist()==[[0,17,18,3],[4,21,22,7]]
    assert w[-1,0,0]==16


def test_exchange_diagonal_and_background():
    from dan_i1_exchange import hybrid
    import numpy as np
    f=np.arange(8).reshape(2,4)
    r=f+10
    np.testing.assert_array_equal(hybrid(f,f,[1,3]),f)
    np.testing.assert_array_equal(hybrid(f,r,[1,3]),[[0,11,2,13],[4,15,6,17]])
    assert f[0,1]==1 and r[0,1]==11


def test_mirror_sign_and_duplicates():
    from dan_i1_movement import assess,ARMS
    import pytest
    rows=[dict(seed=s,arm=a,sign=k,metrics=dict(center=100+k*v))
          for s in range(6) for a,v in zip(ARMS,[3,1,2]) for k in (-1,1)]
    assert assess(rows)['reversal']
    assert assess(rows)['increased']==[True,False]
    with pytest.raises(ValueError):
        assess(rows[:-1]+rows[:1])


def test_sensor_only_changes_offset(tmp_path):
    from dan_i1_movement import narrow
    import pytest
    p=tmp_path/'body.params'
    original=['OLBODY01']+['2']*20+['0.0845','7']
    p.write_text(' '.join(original))
    narrow(p)
    assert p.read_text().split()==original[:21]+['0.05','7']
    with pytest.raises(ValueError):
        narrow(p)


def test_direction_accounting():
    from dan_i1_direction import split
    a=dict(length=4.,direction=.5,back=1.,side=-1.,total=2.,
           trunk_axial=0.,trunk_side=0.,shape=2.,tail=0.,head=4.,mean_y=1.)
    b=dict(a,length=2.,direction=-.5,total=-1.)
    r=split(a,b)
    assert r['orientation']==3. and r['distance']==0. and r['total']==3.
