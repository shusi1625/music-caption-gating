"""Run all post-review analyses against the regenerated CLAP cache."""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Assertions must be enabled')
expected=json.loads((base/'reference.json').read_text())
evidence={}
rank_mode='exact'
for tag in 'abc':
    folder=base/'outputs'/('analysis_'+tag)
    for script in ['analyze'+('' if tag=='a' else '_'+tag), 'verify_analysis_'+tag]:
        subprocess.run([sys.executable,'-X','utf8',str(base/(script+'.py'))],check=True,stdout=subprocess.DEVNULL)
    with np.load(folder/('bootstrap_arrays.npz' if tag=='a' else 'raw_arrays.npz')) as z:
        for name in z.files:
            if tag+name in expected:
                digest=hashlib.sha256(np.ascontiguousarray(z[name]).tobytes()).hexdigest()
                if tag+name=='branks' and digest!=expected['branks']:
                    if digest!=expected['cpu_branks']:
                        raise ValueError('Unrecognized rank differences. Inspect analysis_b/raw_arrays.npz')
                    rank_mode='documented_cpu_two_rank_differences'
                else:
                    assert digest==expected[tag+name],name
                evidence[tag+name]=digest
        if tag=='b': ids=list(z['catalog_ids'])
        if tag=='c':
            with (base/'listening_audit/clean_gate_comparison.csv').open(encoding='utf8') as f:
                checks=list(csv.reader(f))[1:]
            assert len(checks)==6
            for sample,tid,*decisions in checks:
                assert decisions==['accept' if v else 'reject' for v in z['gates'][0,0,:,ids.index(tid)]]
            norms=z['evaluation_norm'].astype(float)
            u=z['evaluation_scores'][3]
            assert np.array_equal(u>=norms*z['thresholds'][4],z['gates'][0,0,4])
    if tag=='a':
        joint=json.loads((folder/'results.json').read_text())['a2_resampled_evaluation']['delta']
        assert all(abs(joint[k]-val)<1e-12 for k,val in expected['joint'].items())
        evidence['joint']=joint
    print('Verified',tag,flush=True)
assert set(evidence)==set(expected)-{'cpu_branks'}
with (base/'listening_audit/annotations_final.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==69 and [sum(r['judgment']==v for r in rows) for v in ['audible','not_audible','uncertain']]==[64,2,3]
(base/'outputs/check.json').write_text(json.dumps(dict(status=rank_mode,observed=evidence),indent=2))
print('HW3 rank comparison:',rank_mode)
