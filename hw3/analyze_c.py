"""Exploratory position and aggregation controls with fixed retrieval."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
from analyze import HERE, INPUT, read, save, sha, verify_record, normalize
from analyze_b import hw2, FEATURES

OUT=HERE/'outputs/analysis_c'
NAMES=['first','middle','last','average_cosine','normalized_mean']
PAIRS=[('middle','first'),('last','first'),('normalized_mean','average_cosine')]

def load(split):
    rows=sorted([r for r in FEATURES['rows'] if r['split']==split],key=lambda r:int(r['track_id']))
    audio=[]; text=[]
    for row in rows:
        p=FEATURES['cache_dir']/f"{row['track_id']}.npz"
        assert sha(p)==row['npz_sha256']
        with np.load(p,allow_pickle=False) as f:
            assert str(f['track_id'])==row['track_id']
            assert list(f['caption_ids'])==[c['caption_id'] for c in row['captions']]
            audio.append(f['audio']); text.append(f['text'][0])
    return rows,normalize(np.stack(audio)),normalize(np.stack(text))

def scores(audio,text):
    # Explicit mean of the twelve per-window cosine scores.
    avg=np.sum(audio*text[:,None,:],axis=-1).mean(axis=1)
    mean=audio.mean(axis=1); norm=np.linalg.norm(mean,axis=1)
    assert np.isfinite(norm).all() and (norm>1e-12).all()
    normalized=np.sum(normalize(mean)*text,axis=-1)
    error=float(np.max(np.abs(normalized-avg/norm)))
    assert error<1e-6
    return np.stack([np.sum(audio[:,j]*text,axis=-1) for j in [0,6,11]]+[avg,normalized]),norm,error

def summary(x):
    return dict(zip(['p05','p10','p50','p90','p95'],map(float,np.quantile(x,[.05,.1,.5,.9,.95],method='linear'))))

def run():
    record=verify_record(); OUT.mkdir(parents=True,exist_ok=True)
    dependencies={}
    for folder,filename in [('analysis_a','bootstrap_arrays.npz'),('analysis_b','raw_arrays.npz')]:
        p=HERE/'outputs'/folder/filename
        verified=read(p.parent/'verification.json')
        assert verified['status']=='passed' and sha(p)==verified['sha256'][filename]
        dependencies[folder+'/'+filename]=sha(p)
    save(OUT/'run_spec.json',{'protocol_sha256':record['protocol_sha256'],'code_sha256':sha(Path(__file__)),
        'dependencies':dependencies,'started_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
        'names':NAMES,'pairs':PAIRS,'rates':[0,.25],'bootstrap_repetitions':10000,'exploratory':True})
    dev,da,dt=load('development'); ds,dnorm,derr=scores(da,dt)
    tau=np.quantile(ds,.1,axis=1,method='linear')
    frozen=read(INPUT/'frozen_development_settings.json')
    baseline=np.array([frozen['thresholds'][k] for k in hw2.VIEW_NAMES])
    assert np.allclose(tau[[0,4]],baseline,rtol=0,atol=1e-5)
    tau[[0,4]]=baseline
    # Persist development-only decisions before computing evaluation scores.
    save(OUT/'development_calibration.json',{'names':NAMES,'thresholds':tau.tolist(),
        'retained_counts':(ds>=tau[:,None]).sum(axis=1).tolist(),'selected_lambda':frozen['selected_lambda'],
        'source':'clean development index captions only','development_track_ids':[r['track_id'] for r in dev]})
    ev,ea,et=load('evaluation'); es,enorm,eerr=scores(ea,et)
    with np.load(HERE/'outputs/analysis_b/raw_arrays.npz',allow_pickle=False) as f: b={k:f[k] for k in f.files}
    with np.load(HERE/'outputs/analysis_a/bootstrap_arrays.npz',allow_pickle=False) as f: a={k:f[k] for k in f.files}
    assert [r['track_id'] for r in ev]==list(b['catalog_ids'])==list(a['evaluation_track_ids'])
    catalog_counts=a['evaluation_track_counts']; cw=catalog_counts/catalog_counts.sum(axis=1,keepdims=True)
    qw=b['query_weights']; A=b['audio_scores']; T0=b['clean_text_scores']
    clean=es>=tau[:,None]; ranks=np.empty((2,20,5,69),dtype=np.int32)
    gates=np.empty((2,20,5,309),dtype=bool); assigned_scores=np.empty((2,20,5,309),dtype=np.float32)
    algebra_error=max(derr,eerr)
    for ri in range(2):
        for seed in range(20):
            donor=b['donor_indices'][ri,seed]; ss,_,err=scores(ea,et[donor]); algebra_error=max(algebra_error,err)
            accepted=ss>=tau[:,None]; gates[ri,seed]=accepted; assigned_scores[ri,seed]=ss
            for ci in range(5):
                S=hw2.fusion_scores(A,T0[:,donor],frozen['selected_lambda'],accepted[ci])
                ranks[ri,seed,ci]=hw2.rank_metrics(S,b['catalog_ids'],b['query_source_ids'])['ranks']
    for ci,old in [(0,3),(4,4)]:
        assert np.array_equal(ranks[:,:,ci],b['ranks'][:2,:,old])
        assert np.array_equal(gates[:,:,ci],b['gates'][:2,:,0 if ci==0 else 1])
    metrics=[]; contrasts=[]; decisions=[]
    for ci,name in enumerate(NAMES):
        metrics.append({'name':name,'threshold':float(tau[ci]),'clean_rejected':int((~clean[ci]).sum()),
                        'clean_rejection_rate':float((~clean[ci]).mean()),
                        'MRR_0':float((1./ranks[0,:,ci]).mean()),'MRR_25':float((1./ranks[1,:,ci]).mean())})
    for left,right in PAIRS:
        l=NAMES.index(left); r=NAMES.index(right)
        diff=(~clean[l]).astype(float)-(~clean[r]).astype(float)
        contrasts.append({'metric':'rejection_rate','rate':0,'left':left,'right':right,**hw2.interval(diff,cw,.95)})
        for ri,rate in enumerate([0,.25]):
            diff=(1./ranks[ri,:,l]-1./ranks[ri,:,r]).mean(axis=0)
            contrasts.append({'metric':'MRR','rate':rate,'left':left,'right':right,**hw2.interval(diff,qw,.95)})
        for split,ss in [('development',ds),('evaluation',es)]:
            g=ss>=tau[:,None]
            decisions.append({'split':split,'left':left,'right':right,
                'reference_accept_to_comparison_reject':int((g[r]&~g[l]).sum()),
                'reference_reject_to_comparison_accept':int((~g[r]&g[l]).sum()),
                'disagreement_rate':float((g[r]!=g[l]).mean())})
    distributions={split:{name:summary(ss[i]) for i,name in enumerate(NAMES)} for split,ss in [('development',ds),('evaluation',es)]}
    result={'status':'passed','exploratory':True,'metrics':metrics,'contrasts':contrasts,'decisions':decisions,
        'score_distributions':distributions,'mean_embedding_norm':{'development':summary(dnorm),'evaluation':summary(enorm)},
        'max_algebra_identity_error':algebra_error,'first_and_mean_ranks_and_gates_exactly_reproduced':True,
        'limitations':['Separate thresholds: calibrated procedures, not isolated causal normalization effects',
            'Equal-duration positions do not identify pure duration effects',
            'Conditional on frozen calibration; exploratory unadjusted 95% intervals']}
    np.savez_compressed(OUT/'raw_arrays.npz',names=np.array(NAMES),thresholds=tau,
        development_audio=da,development_text=dt,evaluation_audio=ea,evaluation_text=et,
        development_scores=ds,evaluation_scores=es,development_norm=dnorm,evaluation_norm=enorm,
        ranks=ranks,gates=gates,assigned_scores=assigned_scores,query_weights=qw,catalog_weights=cw)
    verify_record(); save(OUT/'results.json',result)
    print(__import__('json').dumps({'metrics':metrics,'contrasts':contrasts,'max_algebra_identity_error':algebra_error},indent=2))

if __name__=='__main__':run()
