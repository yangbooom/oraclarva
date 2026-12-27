"""Audit exact A channel bytes and compare canonical receptor order to earlier panels."""
from matched_a import ix,np,json,Path,tempfile,DEST


def canonical(raw):
    if raw[:8]!=b'OLORN001':
        raise ValueError('unexpected channel file')
    buf=bytearray(raw)
    pos=44
    for _ in range(2):
        n=int.from_bytes(buf[pos:pos+4],'little')
        if n!=3:
            raise ValueError('expected three ORNs per side')
        group=np.frombuffer(buf,'<u4',n,pos+4)
        if len(set(group))!=3:
            raise ValueError('repeated ORN')
        group.sort()
        pos+=4+4*n
    return bytes(buf)


def audit():
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    ids=ix.learned.cond._S['odor_a']
    sides=[ids[labels[ids]%4==side] for side in (1,2)]
    for side,arr in zip(('a_left','a_right'),sides):
        np.testing.assert_array_equal(arr,ix.learned._C[side])
    ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),sides)),groups=ctx.groups)
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'brain.orn'
        for s in range(6):
            ix.base.export_channels(path,ch,ix.base.d.crawl.nav.steering_groups(ctx),ref['parameters'],s)
            original=ix.base.digest(path)
            path.write_bytes(canonical(path.read_bytes()))
            expected={t['channels'] for root in (ix.FIRST,ix.SECOND)
                      for t in json.loads((root/f'intact/paired/{s}.json').read_text())['trials']
                      if t['odor']=='A'}
            assert expected=={ix.base.digest(path)}
            for f in DEST.glob(f'{s}-*.npz'):
                with np.load(f) as z:
                    assert z['channels'].item()==original
            result[s]=dict(original=original,canonical=ix.base.digest(path))
    return result


if __name__=='__main__':
    print(audit())
