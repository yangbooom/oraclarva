import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from hold_regions import REGIONS,remove
from score_hold_regions import fraction,rear


def test_partition_only_copy_outputs():
    edges=[f'synapse {i} {i-16} 2e-08 excitatory 100\n' for i in range(29,45)]
    keep='synapse 17 35 2e-10 excitatory 0\n'
    text=keep+''.join(edges)
    removed=[]
    for region,n in zip(REGIONS,(4,2,10)):
        result=remove(text,region)
        assert keep in result
        diff=[e for e in edges if e not in result]
        assert len(diff)==n
        removed.extend(diff)
    assert sorted(removed)==edges
    with pytest.raises(ValueError):
        remove(text+edges[0],'boundary')


def test_reference_reduction_and_rear():
    assert fraction(20,2,11)==.5
    with pytest.raises(ValueError):
        fraction(20,20,1)
    x=np.zeros((10001,46))
    x[:,0]=1
    x[5:,1]=1
    x[:,27]=1
    x[-1,28]=-1
    assert rear(x,0)==pytest.approx(-45)
    with pytest.raises(ValueError):
        rear(x,1)


def test_origin_diagnostic_changes_only_source_assignment():
    from hold_origin import disable,COPY
    text='const auto src = id - 29;\n'+COPY+'\n'
    assert disable(text)=='const auto src = id - 29;\n(void)src;\n'
    for bad in ('',text+text):
        with pytest.raises(ValueError):
            disable(bad)


def test_abdominal_partition():
    from hold_regions import ABDOMEN
    edges=[f'synapse {i} {i-16} 2e-08 excitatory 100\n' for i in range(29,45)]
    text=''.join(edges)
    assert list(ABDOMEN['a2'])==[35,36]
    assert set(ABDOMEN['a2']).isdisjoint(ABDOMEN['a3_a6'])
    assert set(remove(text,'a2').splitlines()) & set(remove(text,'a3_a6').splitlines()) == set(remove(text,'abdomen').splitlines())
