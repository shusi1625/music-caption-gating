"""Reconstruct B assignments, gates, ranks and bootstrap without HW2 helpers."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent; OUT=HERE/'outputs/analysis_b'; ROOT=HERE.parent
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(OUT/'raw_arrays.npz',allow_pickle=False) as f: d={k:f[k] for k in f.files}
result=read(OUT/'results.json'); assignments=read(OUT/'assignments.json')
names=list(d['conditions']); n=len(d['catalog_ids']); ids=d['catalog_ids'].astype(int)
source_cols=np.array([list(d['catalog_ids']).index(t) for t in d['query_source_ids']])
artists=d['catalog_artist_ids']; verified=0
for ri,p in enumerate([0,.25,.5,.75]):
 for seed in range(20):
  m=math.floor(p*n+.5); donor=d['donor_indices'][ri,seed]; mask=d['selected_mask'][ri,seed]
  assert np.array_equal(np.sort(donor),np.arange(n)) and mask.sum()==m
  assert np.array_equal(donor[~mask],np.arange(n)[~mask])
  assert np.array_equal(np.sort(donor[mask]),np.flatnonzero(mask))
  assert np.all(artists[mask]!=artists[donor[mask]])
  rng=np.random.default_rng(seed); expected=np.arange(n); attempts=0
  if m:
   chosen=np.sort(rng.choice(n,m,replace=False))
   assert np.array_equal(chosen,np.flatnonzero(mask))
   for attempts in range(1,10001):
    proposed=rng.permutation(chosen)
    if np.all(artists[proposed]!=artists[chosen]):
     expected[chosen]=proposed; break
   else: raise AssertionError('assignment failed')
  assert np.array_equal(expected,donor)
  assert assignments[ri*20+seed]['permutation_attempts']==attempts
  vs=np.sum(d['verifier_views']*d['indexed_text'][donor][None,:,:],axis=-1)
  assert np.array_equal(vs,d['verification_scores'][ri,seed])
  gates=d['gates'][ri,seed]
  assert np.array_equal(gates[:2],vs.astype(np.float64)>=d['thresholds'][:,None])
  ordering=np.random.default_rng(10000+seed).permutation(n)
  for k in range(2):
   expected_gate=np.ones(n,dtype=bool); expected_gate[ordering[:(~gates[k]).sum()]]=False
   assert np.array_equal(expected_gate,gates[k+2])
  A=d['audio_scores']; T=d['clean_text_scores'][:,donor]; lam=np.float32(d['selected_lambda'])
  score=[A,T,A+lam*(T-A)]
  score += [A+(lam*g.astype(np.float32))[None,:]*(T-A) for g in gates]
  score += [d['lexical_scores'][:,donor]]
  for ci,S in enumerate(score):
   # Count competitors outranking source; do not reuse sorting-based rank function.
   target=S[np.arange(len(source_cols)),source_cols][:,None]
   outrank=(S>target)|((S==target)&(ids[None,:]<ids[source_cols,None]))
   ranks=1+outrank.sum(axis=1)
   assert np.array_equal(ranks,d['ranks'][ri,seed,ci]), (ri,seed,ci)
   verified+=len(ranks)
labels=np.unique(d['query_artist_ids']); draws=d['query_draws']
assert np.array_equal(draws,np.random.default_rng(20261214).integers(0,len(labels),size=(10000,len(labels))))
counts=np.zeros_like(d['query_counts'])
for j,label in enumerate(labels):
 counts[:,d['query_artist_ids']==label]=(draws==j).sum(axis=1)[:,None]
assert np.array_equal(counts,d['query_counts'])
assert np.array_equal(counts/counts.sum(axis=1,keepdims=True),d['query_weights'])
rr=1./d['ranks']
for row in result['metrics']:
 ri=[0,.25,.5,.75].index(row['rate']); ci=names.index(row['condition'])
 assert abs(rr[ri,:,ci].mean()-row['MRR'])<1e-14
 assert abs((d['ranks'][ri,:,ci]==1).mean()-row['Recall_at_1'])<1e-14
for row in result['contrasts']:
 ri=[0,.25,.5,.75].index(row['rate'])
 delta=(rr[ri,:,names.index(row['left'])]-rr[ri,:,names.index(row['right'])]).mean(axis=0)
 # Sum by artist before applying multiplicities, a different computation path.
 artist_sums=np.array([delta[d['query_artist_ids']==label].sum() for label in labels])
 numerator=artist_sums[draws].sum(axis=1)
 distribution=numerator/counts.sum(axis=1)
 lo,hi=np.quantile(distribution,[.025,.975],method='linear')
 assert np.allclose([delta.mean(),lo,hi],[row['estimate'],row['lower'],row['upper']],rtol=0,atol=1e-14)
 assert row['upper_below_posthoc_0_01']==(hi<.01)
record=read(HERE/'protocol_record.json')
assert sha(HERE/'analysis_protocol.md')==record['protocol_sha256']
from analyze import verify_record
verify_record()

report={'status':'passed','ranks_verified':verified,'assignments_verified':80,'contrasts_verified':16,
 'bootstrap_draws_verified':10000,'hw2_scientific_inputs_verified':True,
 'limits':'Reuses saved audio/text/lexical scores; no new encoder inference or independent lexical fit',
 'sha256':{name:sha(OUT/name) for name in ['raw_arrays.npz','results.json','assignments.json','run_spec.json']}}
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
