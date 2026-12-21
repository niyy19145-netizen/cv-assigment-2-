"""Sanity checks for IoU matching, AP, the split, and the retained outputs."""
from evaluate import matches,ap,np,Path,pd,OUT,json,CUT
import hashlib
g=np.array([[0,0,10,10,1,0],[10,10,30,30,1,2]],float)
p=np.vstack([g[0],g[0],g[1]])
assert list(matches(g,p,.5))==[0,-1,1]
assert list(matches(g[:0],p,.5))==[-1,-1,-1]
assert list(matches(g,g[::-1],.5))==[1,0]
assert list(matches(g[:1],np.array([[0,0,10,10,.9,2]]),.5))==[-1]
assert ap([(g,g)],0,.5)==1 and ap([(g,g[:0])],2,.5)==0
assert ap([(g,np.vstack([g[1],[0,0,10,10,.5,2]]))],2,.5)==1
print('Matching and AP tests passed.')
files=Path('split.txt').read_text().splitlines()
assert len(files)==len(set(Path(f).stem for f in files))==204
if Path('raw').exists():
    assert len({hashlib.sha256((Path('raw')/f).read_bytes()).digest() for f in files})==204
if (OUT/'comparison.csv').exists():
    names={Path(f).name for f in files if 'test-dev/' in f}
    assert len(names)==36
    for row in pd.read_csv(OUT/'comparison.csv').itertuples():
        d=pd.read_csv(OUT/(row.model+'.csv'))
        preds=json.loads((OUT/(row.model+'.json')).read_text())
        assert set(preds)==set(d.image)==names
        assert all((OUT/k/f).exists() for f in names for k in ['truth',row.model])
        assert (d.tp+d.fn==d['gt']).all() and (d.small_tp<=d.small).all()
        assert sum(sum(b[4]>=CUT for b in boxes) for boxes in preds.values())==d.tp.sum()+d.fp.sum()
        assert np.isclose(row.recall,d.tp.sum()/d['gt'].sum())
        assert np.isclose(row.precision,d.tp.sum()/(d.tp.sum()+d.fp.sum()))
        assert np.isclose(row.FPS*row.ms,1000)
    print('Test outputs, file membership, counts and metrics verified.')
