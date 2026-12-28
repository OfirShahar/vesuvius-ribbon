"""Build the offline illustrated guide from Ribbon's compact benchmark scores."""
from pathlib import Path
import json, sys

src=Path(__file__).parent
repo=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
data=json.loads((repo/'benchmark/bridge/metrics.json').read_text())
counts={}
for k,v in data.items():
    scores=v['scores']
    pairs=zip(scores['half'],scores['bridge'],strict=True)
    counts[k]=[[round(108*x) for x in (a[0],b[0],a[1],b[1])] for a,b in pairs]
assert [len(x) for x in counts.values()]==[305,61]
assert [sum(a[i] for v in counts.values() for a in v) for i in [2,3]]==[1749,502]
wide=(repo/'docs/WIDE.md').read_text()
for line in ['130.97 | 14.17','156.87 | 6.12','188.33 | 144.80 | 0.39']:
    assert line in wide
html=(src/'guide.html').read_text()
(out/'index.html').write_text(html.replace('DATA_HERE',json.dumps(counts,separators=(',',':'))))
