import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from mbe_accept import outcome
from mbe_ramp import stimulus
from mbe_recast import pair,trial


def test_competing_events():
    pos=np.zeros((2000,2))
    pos[:,0]=np.arange(2000)
    axis=np.tile([1.,0.],(2000,1))
    bend=np.zeros(2000)
    assert outcome(bend,pos,pos,axis)[0]=='absent'
    bend[100:200]=25
    assert outcome(bend,pos,pos,axis)==('run',100,100,1200)
    assert outcome(bend,pos,np.minimum(pos,600),axis)[0]=='unresolved'
    bend[800:850]=-25
    assert outcome(bend,pos,pos,axis)==('resweep',100,100,800)
    assert outcome(bend[:700],pos[:700],pos[:700],axis[:700])[0]=='unresolved'


def test_recast_censoring_and_prefix():
    x=np.zeros((20000,9),int)
    c=np.full((20000,2),.5)
    assert trial(x,c)=='silent'
    x[100,5]=1
    c[101:]=.6
    y=x.copy()
    y[2100,6]=1
    assert pair([(x,c),(y,1-c)])==3000
    y[10,0]=1
    assert pair([(x,c),(y,1-c)])=='prefix'
    y[250,6]=1
    assert trial(y,c)=='early'


def test_post_trigger_only():
    c=stimulus(150)
    assert len(c)==5151 and not c[:151].any()
    assert c[151]>0 and (c[1150:]==.1).all()


def test_alignment_separates_censoring_and_failure():
    from mbe_alignment import stage
    pos=np.zeros((1300,2))
    pos[:,0]=np.arange(1300)
    axis=np.tile([1.,0.],(1300,1))
    bend=np.zeros(1300)
    bend[:100]=25
    assert stage(bend,pos,pos,axis)=='run'
    assert stage(bend,pos*0,pos,axis)=='center_only'
    assert stage(bend[:1100],pos[:1100],pos[:1100],axis[:1100])=='short_end'
    bend[1100:]=25
    assert stage(bend,pos,pos,axis)=='short_resweep'
    bend[100:]=25
    assert stage(bend,pos,pos,axis)=='unfinished'


def test_wrapped_turn_decomposition():
    from mbe_axes import decompose
    r=decompose(np.array([179.,-179.,-178.]),np.array([150.,175.,-150.]),0,2)
    assert r==dict(front=3.,rear=60.,dominant='rear',direction='opposite')


def test_phase_requires_bracketing_events():
    from mbe_phase import phase
    events=np.array([100,200,400])
    assert phase(99,events) is None and phase(400,events) is None
    assert phase(200,events)==0 and phase(300,events)==.5
