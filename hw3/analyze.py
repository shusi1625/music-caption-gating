"""HW3 analysis A: paired development and evaluation artist bootstrap."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT = ROOT / 'artifacts/input'
import os, sys
sys.path.insert(0,str(ROOT/'scripts'))
from feature_source import feature_source
if not __debug__:
    raise RuntimeError('Run without -O')
feature_dir=os.environ.get('HW3_FEATURES',ROOT/'outputs/source/features')
FEATURES=feature_source(INPUT,None if feature_dir=='original' else Path(feature_dir))
NAMES = ['first_window', 'normalized_12_window_mean']
B = 10000

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(x).all() and (norm > 1e-12).all()
    return x / norm

def load_split(split):
    rows = sorted([r for r in FEATURES['rows'] if r['split']==split], key=lambda r:int(r['track_id']))
    audio, text = [], []
    for row in rows:
        path = FEATURES['cache_dir']/f"{row['track_id']}.npz"
        assert sha(path)==row['npz_sha256']
        with np.load(path, allow_pickle=False) as f:
            assert str(f['track_id'])==row['track_id']
            assert list(f['caption_ids'])==[c['caption_id'] for c in row['captions']]
            assert f['audio'].shape==(12,512)
            audio.append(f['audio']); text.append(f['text'][0])
    audio = normalize(np.stack(audio))
    text = normalize(np.stack(text))
    views = np.stack([audio[:,0], normalize(audio.mean(axis=1))])
    scores = np.sum(views * text[None,:,:], axis=-1)
    return rows, scores

def draws_and_counts(artists, seed, repetitions=B):
    labels, inverse = np.unique(np.asarray(artists, dtype=str), return_inverse=True)
    draws = np.random.default_rng(seed).integers(0,len(labels),size=(repetitions,len(labels)))
    counts = np.stack([np.bincount(d,minlength=len(labels)) for d in draws])
    return labels, draws, counts[:,inverse]

def describe(values):
    lo, median, hi = np.quantile(values,[.025,.5,.975],method='linear')
    return {'median':float(median),'lower_95':float(lo),'upper_95':float(hi)}

def verify_record():
    record = read(HERE/'protocol_record.json')
    assert sha(HERE/'analysis_protocol.md')==record['protocol_sha256']
    for relative, digest in record['hw2_protected_files_sha256'].items():
        key=relative.replace(chr(92),'/')
        if key=='research_package/hw2_paper/main.tex':
            continue  # manuscript hash is provenance only
        assert key.startswith('public_repos/music-caption-gating/artifacts/input/')
        assert sha(INPUT/key.split('artifacts/input/')[1])==digest, relative
    return record

def run():
    start = time.perf_counter()
    record = verify_record()
    out = HERE/'outputs/analysis_a'
    out.mkdir(parents=True,exist_ok=True)
    spec = {'protocol_sha256':record['protocol_sha256'],'code_sha256':sha(Path(__file__)),
            'bootstrap_repetitions':B,'development_seed':20261212,'evaluation_seed':20261213,
            'started_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
            'numpy':np.__version__,'exploratory':True}
    save(out/'run_spec.json',spec)
    dev, ds = load_split('development'); ev, es = load_split('evaluation')
    assert len(dev)==99 and len(ev)==309
    assert not {r['artist_id'] for r in dev}&{r['artist_id'] for r in ev}
    frozen = read(INPUT/'frozen_development_settings.json')
    tau = np.array([frozen['thresholds'][n] for n in NAMES])
    recalculated = np.quantile(ds,.1,axis=1,method='linear')
    assert np.allclose(tau,recalculated,atol=1e-5,rtol=0), (tau,recalculated)
    # Scalar comparison preserves the historical float32 gate semantics.
    original_rejected = np.stack([es[m]<float(tau[m]) for m in range(2)])
    assert original_rejected.sum(axis=1).tolist()==[36,65]
    assert [int((ds[m]<float(tau[m])).sum()) for m in range(2)]==[10,10]
    dl, dd, dc = draws_and_counts([r['artist_id'] for r in dev],20261212)
    el, ed, ec = draws_and_counts([r['artist_id'] for r in ev],20261213)
    assert len(dl)==39 and len(el)==108
    taus = np.empty((B,2)); a1 = np.empty((B,2)); a2 = np.empty((B,2))
    for b in range(B):
        ids = np.repeat(np.arange(len(dev)),dc[b])
        taus[b] = np.quantile(ds[:,ids],.1,axis=1,method='linear')
        for m in range(2):
            rejected = es[m]<float(taus[b,m])
            a1[b,m] = rejected.mean()
            a2[b,m] = np.dot(rejected.astype(np.float64),ec[b])/ec[b].sum()
    original_rates = original_rejected.mean(axis=1)
    delta1 = a1[:,1]-a1[:,0]; delta2 = a2[:,1]-a2[:,0]
    result = {'status':'passed','analysis':'A','exploratory':True,
              'sign':'Mean minus First; positive means more source captions rejected',
              'original':{'thresholds':tau.tolist(),'recalculated_thresholds':recalculated.tolist(),
                          'rejection_counts':[36,65],'rejection_rates':original_rates.tolist(),
                          'delta_mean_minus_first':float(original_rates[1]-original_rates[0])},
              'thresholds':{n:describe(taus[:,m]) for m,n in enumerate(NAMES)},
              'a1_fixed_evaluation':{'delta':describe(delta1),'positive_fraction':float((delta1>0).mean()),
                  'rejection_rates':{n:describe(a1[:,m]) for m,n in enumerate(NAMES)}},
              'a2_resampled_evaluation':{'delta':describe(delta2),'positive_fraction':float((delta2>0).mean()),
                  'rejection_rates':{n:describe(a2[:,m]) for m,n in enumerate(NAMES)}},
              'limitations':['A1 is development sensitivity, not joint uncertainty',
                  'A2 is a percentile bootstrap approximation, not causal identification',
                  'Positive fractions are neither p-values nor posterior probabilities',
                  'No retrieval or lambda uncertainty analysis'],
              'elapsed_seconds':time.perf_counter()-start}
    np.savez_compressed(out/'bootstrap_arrays.npz',development_scores=ds,evaluation_scores=es,
        development_artist_ids=np.array([r['artist_id'] for r in dev]),
        evaluation_artist_ids=np.array([r['artist_id'] for r in ev]),
        development_track_ids=np.array([r['track_id'] for r in dev]),
        evaluation_track_ids=np.array([r['track_id'] for r in ev]),
        development_artist_labels=dl,evaluation_artist_labels=el,
        development_draws=dd,evaluation_draws=ed,development_track_counts=dc,evaluation_track_counts=ec,
        thresholds=taus,a1_rates=a1,a2_rates=a2)
    verify_record()
    save(out/'results.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    run()
