"""Check saved bootstrap outputs without importing the analysis implementation."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'outputs/analysis_a'
with np.load(OUT/'bootstrap_arrays.npz',allow_pickle=False) as z:
    data={k:z[k] for k in z.files}
result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
groups={}
for split,seed in [('development',20261212),('evaluation',20261213)]:
    labels=data[split+'_artist_labels']; artists=data[split+'_artist_ids']
    draws=data[split+'_draws']
    assert np.array_equal(draws,np.random.default_rng(seed).integers(0,len(labels),size=draws.shape))
    groups[split]=[np.flatnonzero(artists==label) for label in labels]
    for j,label in enumerate(labels):
        expected=(draws==j).sum(axis=1)
        for column in groups[split][j]:
            assert np.array_equal(data[split+'_track_counts'][:,column],expected)

# Explicit artist-block concatenation and manual sorted linear percentile.
# This does not reuse the production repeat/count/quantile calculation.
for b in range(10000):
    di=np.concatenate([groups['development'][j] for j in data['development_draws'][b]])
    ei=np.concatenate([groups['evaluation'][j] for j in data['evaluation_draws'][b]])
    for m in range(2):
        ordered=np.sort(data['development_scores'][m,di]).astype(np.float64)
        position=(len(ordered)-1)*.1
        left=int(np.floor(position)); right=int(np.ceil(position))
        threshold=ordered[left]+(ordered[right]-ordered[left])*(position-left)
        assert abs(threshold-data['thresholds'][b,m])<1e-12
        rejected=data['evaluation_scores'][m]<float(threshold)
        assert abs(rejected.mean()-data['a1_rates'][b,m])<1e-14
        assert abs(rejected[ei].mean()-data['a2_rates'][b,m])<1e-14

for key,arr in [('a1_fixed_evaluation','a1_rates'),('a2_resampled_evaluation','a2_rates')]:
    delta=data[arr][:,1]-data[arr][:,0]
    expected=np.quantile(delta,[.025,.5,.975],method='linear')
    reported=result[key]['delta']
    assert np.allclose(expected,[reported['lower_95'],reported['median'],reported['upper_95']],atol=1e-14,rtol=0)
    assert result[key]['positive_fraction']==float((delta>0).mean())
record=json.loads((HERE/'protocol_record.json').read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(HERE/'analysis_protocol.md')==record['protocol_sha256']
from analyze import verify_record
verify_record()

report={'status':'passed','bootstrap_iterations_verified':10000,'threshold_values_verified':20000,
        'rate_values_verified':40000,'method':'explicit artist-block expansion and manual linear percentile',
        'hw2_scientific_inputs_verified':True,
        'limits':'Shared saved score inputs; not an independent model inference or scientific replication',
        'sha256':{name:sha(OUT/name) for name in ['bootstrap_arrays.npz','results.json','run_spec.json']}}
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
