"""Exploratory fixed-calibration retrieval stress test; no HW2 mutations."""
from pathlib import Path
import sys
import time
from datetime import datetime, timezone, timedelta
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from analyze import HERE, ROOT, INPUT, read, save, sha, verify_record, draws_and_counts

SCRIPTS=ROOT/'scripts'
sys.path.insert(0,str(SCRIPTS))
import evaluate as hw2
from analyze import FEATURES
hw2.FEATURES=FEATURES

OUT=HERE/'outputs/analysis_b'
RATES=[0,.25,.5,.75]
SEEDS=list(range(20))
CONTRASTS=[('gate_first','ungated_fusion'),('gate_mean12','ungated_fusion'),
           ('gate_first','random_gate_matched_first'),('gate_mean12','random_gate_matched_mean12')]

def run():
    start=time.perf_counter(); record=verify_record()
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'run_spec.json',{'protocol_sha256':record['protocol_sha256'],'code_sha256':sha(Path(__file__)),
        'hw2_helper_sha256':{p.name:sha(p) for p in [SCRIPTS/'evaluate.py',SCRIPTS/'pipeline.py']},
        'started_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
        'rates':RATES,'assignment_seeds':SEEDS,'query_bootstrap_seed':20261214,
        'bootstrap_repetitions':10000,'exploratory':True,'numpy':np.__version__})
    conf,frozen,items,audio,indexed,queried,sources,query_texts,hashes=hw2.load_evaluation()
    conditions=conf['conditions']; ids=[r['track_id'] for r in items]
    artists=[r['artist_id'] for r in items]; columns=[ids.index(t) for t in sources]
    query_artists=[artists[j] for j in columns]
    audio=hw2.normalize(audio); pooled=hw2.normalize(audio.mean(axis=1))
    indexed=hw2.normalize(indexed); queried=hw2.normalize(queried)
    views=np.stack([audio[:,0],pooled]); A=queried@pooled.T; T0=queried@indexed.T
    vec=TfidfVectorizer(); lex_index=vec.fit_transform([r['captions'][0]['caption'] for r in items])
    lex=(vec.transform(query_texts)@lex_index.T).toarray()
    tau=np.array([frozen['thresholds'][k] for k in hw2.VIEW_NAMES]); weight=frozen['selected_lambda']
    ranks=np.empty((4,20,8,len(sources)),dtype=np.int32)
    donors=np.empty((4,20,len(ids)),dtype=np.int32); selected_masks=np.zeros_like(donors,dtype=bool)
    gates=np.empty((4,20,4,len(ids)),dtype=bool)
    verification=np.empty((4,20,2,len(ids)),dtype=np.float32); assignments=[]
    for ri,p in enumerate(RATES):
        for si,seed in enumerate(SEEDS):
            donor,selected,attempts=hw2.make_assignment(artists,p,seed)
            donors[ri,si]=donor; selected_masks[ri,si,selected]=True
            scores=np.sum(views*indexed[donor][None,:,:],axis=-1)
            accepted=scores>=tau[:,None]
            random=hw2.random_gates({'first':int((~accepted[0]).sum()),'mean12':int((~accepted[1]).sum())},len(ids),seed)
            gs=np.stack([*accepted,random['first'],random['mean12']]); gates[ri,si]=gs
            verification[ri,si]=scores; T=T0[:,donor]
            all_scores={'audio_only':A,'caption_only':T,'ungated_fusion':hw2.fusion_scores(A,T,weight),'tfidf':lex[:,donor]}
            for name,g in zip(['gate_first','gate_mean12','random_gate_matched_first','random_gate_matched_mean12'],gs):
                all_scores[name]=hw2.fusion_scores(A,T,weight,g)
            for ci,name in enumerate(conditions):
                ranks[ri,si,ci]=hw2.rank_metrics(all_scores[name],ids,sources)['ranks']
            assignments.append({'rate':p,'seed':seed,'selected_count':len(selected),'permutation_attempts':attempts})
        print(f'Completed rate={p}',flush=True)
    # Exact original deterministic outputs, before reporting new stress outcomes.
    expected=INPUT/'expected/evaluation/raw_arrays.npz'
    with np.load(expected,allow_pickle=False) as old:
        for key,new in [('ranks',ranks),('donor_indices',donors),('selected_mask',selected_masks),('gates',gates),('verification_scores',verification)]:
            if key=='verification_scores':
                assert np.allclose(new[:2],old[key],rtol=0,atol=1e-5)
            else:
                assert np.array_equal(new[:2],old[key]),key
    labels,draws,counts=draws_and_counts(query_artists,20261214)
    weights=counts/counts.sum(axis=1,keepdims=True)
    rr=1./ranks; metrics=[]; contrasts=[]
    for ri,p in enumerate(RATES):
        for ci,name in enumerate(conditions):
            metrics.append({'rate':p,'condition':name,'MRR':float(rr[ri,:,ci].mean()),'Recall_at_1':float((ranks[ri,:,ci]==1).mean())})
        for left,right in CONTRASTS:
            # Same seed-average-per-query estimand as HW2.
            delta=(rr[ri,:,conditions.index(left)]-rr[ri,:,conditions.index(right)]).mean(axis=0)
            estimate=hw2.interval(delta,weights,.95)
            contrasts.append({'rate':p,'left':left,'right':right,**estimate,
                              'upper_below_posthoc_0_01':estimate['upper']<.01})
    np.savez_compressed(OUT/'raw_arrays.npz',ranks=ranks,donor_indices=donors,selected_mask=selected_masks,
        gates=gates,verification_scores=verification,catalog_ids=np.array(ids),query_source_ids=np.array(sources),
        catalog_artist_ids=np.array(artists),query_artist_ids=np.array(query_artists),
        audio_scores=A,clean_text_scores=T0,lexical_scores=lex,conditions=np.array(conditions),
        verifier_views=views,indexed_text=indexed,thresholds=tau,selected_lambda=weight,
        query_artist_labels=labels,query_draws=draws,query_counts=counts,query_weights=weights)
    save(OUT/'assignments.json',assignments)
    result={'status':'passed','exploratory':True,'original_22080_ranks_exactly_reproduced':True,
        'metrics':metrics,'contrasts':contrasts,'elapsed_seconds':time.perf_counter()-start,
        'limitations':['Fixed development calibration and catalog; no lambda/threshold tuning uncertainty',
          'Unadjusted exploratory 95% intervals; not simultaneous guarantees',
          '0.01 MRR is a post-hoc interpretation reference, not preregistered',
          'Synthetic reassignment does not represent all real caption errors']}
    verify_record(); save(OUT/'results.json',result)
    lines=['# 분석 B: 고정 보정 설정에서 게이팅의 검색 효용','',
           '탐색적 분석. 차이는 gate−비교 기준이며 양수이면 gate가 유리하다. 기존 HW2 결과는 보존했다.','',
           '## 모든 조건의 점추정치','', '|교환율|조건|MRR|Recall@1|','|---|---|---:|---:|']
    for r in metrics: lines.append(f"|{r['rate']:.0%}|{r['condition']}|{r['MRR']:.3g}|{r['Recall_at_1']:.3g}|")
    lines+=['','## 짝지은 비교: MRR','', '|교환율|비교|차이|95% 구간|상한 < +0.01|','|---|---|---:|---|---|']
    for r in contrasts: lines.append(f"|{r['rate']:.0%}|{r['left']} − {r['right']}|{r['estimate']:.3g}|[{r['lower']:.3g}, {r['upper']:.3g}]|{r['upper_below_posthoc_0_01']}|")
    lines+=['','## 해석 범위','',
        '질의별 20개 할당 결과를 평균한 뒤 38개 질의 아티스트를 10,000회 재표집했다. 구간은 고정된 catalog·개발 보정값·20개 할당에 조건부이며 다중비교 보정이 없다. 0 포함은 동등성의 증거가 아니다. +0.01은 HW2 결과 관찰 후 정한 참고 기준이다.',
        '', '설명 교환 수는 0, 77, 155, 232곡이다. 서로 다른 아티스트 사이에서 선택된 캡션을 순열 교환하며, 전체 캡션 집합은 보존된다. 높은 교환율별로 최적화한 gate를 시험한 것이 아니다.',
        '', '원본 0%·25%의 22,080개 순위, 할당, gate, 검증 점수는 저장된 HW2 결과와 대조했다. 별도 검증 결과는 verification.json을 확인한다.',
        '', '## 실행', '', '```powershell',
        r'.\work\hw2-clean-venv\Scripts\python.exe -X utf8 .\research_package\hw3\analyze_b.py',
        r'.\work\hw2-clean-venv\Scripts\python.exe -X utf8 .\research_package\hw3\verify_analysis_b.py', '```']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(contrasts,flush=True)

if __name__=='__main__': run()
