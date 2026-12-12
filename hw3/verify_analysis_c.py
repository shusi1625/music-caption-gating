"""Numerically independent score checks and direct rank-count verification."""
from pathlib import Path
import json
import hashlib
import numpy as np

HERE=Path(__file__).resolve().parent; OUT=HERE/'outputs/analysis_c'; ROOT=HERE.parent
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def arrays(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
c=arrays(OUT/'raw_arrays.npz'); b=arrays(HERE/'outputs/analysis_b/raw_arrays.npz')
a=arrays(HERE/'outputs/analysis_a/bootstrap_arrays.npz'); result=read(OUT/'results.json')
names=list(c['names']); tau=c['thresholds']; max_error=0.
def independent_scores(audio,text):
    audio=audio.astype(np.float64); text=text.astype(np.float64)
    windows=np.einsum('nkd,nd->nk',audio,text)
    mean=audio.mean(axis=1); norm=np.sqrt(np.sum(mean**2,axis=1))
    return np.stack([windows[:,0],windows[:,6],windows[:,11],windows.mean(axis=1),
                     np.einsum('nd,nd->n',mean,text)/norm])
for split in ['development','evaluation']:
    expected=independent_scores(c[split+'_audio'],c[split+'_text'])
    error=float(np.max(np.abs(expected-c[split+'_scores']))); max_error=max(max_error,error)
    assert error<1e-6
    for i,name in enumerate(names):
        distribution=np.quantile(c[split+'_scores'][i],[.05,.1,.5,.9,.95],method='linear')
        saved=result['score_distributions'][split][name]
        assert np.allclose(distribution,[saved[k] for k in ['p05','p10','p50','p90','p95']],atol=1e-14,rtol=0)
# Manual linear percentile of saved float32 scores reproduces calibration.
for i in range(5):
    ordered=np.sort(c['development_scores'][i]).astype(np.float64)
    assert abs(ordered[9]+.8*(ordered[10]-ordered[9])-tau[i])<(1e-5 if i in (0,4) else 1e-14)
cal=read(OUT/'development_calibration.json')
assert cal['retained_counts']==(c['development_scores']>=tau[:,None]).sum(axis=1).tolist()
ids=b['catalog_ids'].astype(int)
src=np.array([list(b['catalog_ids']).index(t) for t in b['query_source_ids']])
rank_count=0
for ri in range(2):
 for seed in range(20):
    donor=b['donor_indices'][ri,seed]
    ss=independent_scores(c['evaluation_audio'],c['evaluation_text'][donor])
    stored=c['assigned_scores'][ri,seed]
    assert np.max(np.abs(ss-stored))<1e-6
    gs=stored.astype(np.float64)>=tau[:,None]
    assert np.array_equal(gs,c['gates'][ri,seed])
    # No near-threshold discrepancy may be hidden by numerical tolerance.
    assert np.array_equal(ss>=tau[:,None],gs)
    for ci,g in enumerate(gs):
        A=b['audio_scores']; T=b['clean_text_scores'][:,donor]
        S=A+(np.float32(b['selected_lambda'])*g.astype(np.float32))[None,:]*(T-A)
        target=S[np.arange(len(src)),src][:,None]
        rank=1+((S>target)|((S==target)&(ids[None,:]<ids[src,None]))).sum(axis=1)
        assert np.array_equal(rank,c['ranks'][ri,seed,ci]); rank_count+=len(rank)
assert np.array_equal(c['query_weights'],b['query_weights'])
assert np.array_equal(c['catalog_weights'],a['evaluation_track_counts']/a['evaluation_track_counts'].sum(axis=1,keepdims=True))
clean=c['evaluation_scores']>=tau[:,None]
for row in result['contrasts']:
    l=names.index(row['left']); r=names.index(row['right'])
    if row['metric']=='rejection_rate':
        delta=(~clean[l]).astype(float)-(~clean[r]).astype(float); counts=a['evaluation_track_counts']
    else:
        ri=[0,.25].index(row['rate']); delta=(1./c['ranks'][ri,:,l]-1./c['ranks'][ri,:,r]).mean(axis=0); counts=b['query_counts']
    samples=(counts*delta[None,:]).sum(axis=1)/counts.sum(axis=1)
    lo,hi=np.quantile(samples,[.025,.975],method='linear')
    assert np.allclose([delta.mean(),lo,hi],[row['estimate'],row['lower'],row['upper']],atol=1e-14,rtol=0)
for row in result['decisions']:
    g=c[row['split']+'_scores']>=tau[:,None]; l=names.index(row['left']); r=names.index(row['right'])
    assert row['reference_accept_to_comparison_reject']==int((g[r]&~g[l]).sum())
    assert row['reference_reject_to_comparison_accept']==int((~g[r]&g[l]).sum())
    assert row['disagreement_rate']==float((g[r]!=g[l]).mean())
for i,row in enumerate(result['metrics']):
    assert row['clean_rejected']==int((~clean[i]).sum())
    for ri,key in [(0,'MRR_0'),(1,'MRR_25')]:assert abs(row[key]-(1./c['ranks'][ri,:,i]).mean())<1e-14
record=read(HERE/'protocol_record.json'); assert sha(HERE/'analysis_protocol.md')==record['protocol_sha256']
from analyze import verify_record
verify_record()

verification={'status':'passed','ranks_verified':rank_count,'contrasts_verified':9,
    'score_checks':'float64 einsum versus float32 production; no gate disagreement',
    'max_clean_score_error':max_error,'hw2_scientific_inputs_verified':True,
    'limits':'Shared cached embeddings and prior retrieval scores; not new encoder inference',
    'sha256':{name:sha(OUT/name) for name in ['raw_arrays.npz','results.json','development_calibration.json','run_spec.json']}}
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
print(json.dumps(verification,indent=2))
