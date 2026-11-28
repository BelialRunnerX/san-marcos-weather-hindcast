"""Reproducible NOAA station hindcast; no network needed for fitting given the station file."""
import argparse
import calendar
import hashlib
import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

STATION = 'USC00417983'
CUTOFF = '2025-12-31'
FIRST = '2005-01-01'
YEARS = (2020, 2021, 2022)
FINAL = (2023, 2025)
SEEDS = (11, 37, 83)
SPACE = ((1., 4., 16., 64.), ('scale', .025, .1, .4), (.05, .2, .5, 1.))
ALGORITHMS = ('random', 'mcts', 'guided')
FEATURES = ['tmax_t', 'tmax_t1', 'tmax_t2', 'tmin_t', 'tmin_t1', 'range_t', 'sin', 'cos']


def parse(path, first=FIRST, last=CUTOFF):
    records = {}
    flags = Counter()
    with open(path, encoding='ascii') as stream:
        for line in stream:
            line = line.rstrip('\r\n')
            if line[:11] != STATION or line[17:21] not in ('TMAX', 'TMIN'):
                continue
            if len(line) != 269:
                raise ValueError('Malformed fixed-width observation')
            year, month, element = int(line[11:15]), int(line[15:17]), line[17:21]
            for i in range(calendar.monthrange(year, month)[1]):
                date = pd.Timestamp(year, month, i + 1)
                if not pd.Timestamp(first) <= date <= pd.Timestamp(last):
                    continue
                field = line[21+i*8:29+i*8]
                temperature, mflag, qflag, sflag = int(field[:5]), *field[5:]
                flags[f'{element}:Q:{qflag.strip() or "(blank)"}'] += 1
                flags[f'{element}:M:{mflag.strip() or "(blank)"}'] += 1
                flags[f'{element}:S:{sflag.strip() or "(blank)"}'] += 1
                key = (date, element)
                if key in records:
                    raise ValueError('Duplicate station/day/element')
                records[key] = temperature / 10 if temperature != -9999 and qflag == ' ' else np.nan
    idx = pd.date_range(first, last, freq='D')
    data = pd.DataFrame(
        {e: [records.get((d, e), np.nan) for d in idx] for e in ('TMAX','TMIN')},
        index=idx,
    )
    return data, dict(flags)


def features(data):
    # Issue day t indexes the feature row, never the date being predicted.
    idx = data.index
    if not idx.equals(pd.date_range(idx.min(), idx.max(), freq='D')):
        raise ValueError('Consecutive daily calendar required')
    target = idx + pd.Timedelta(days=1)
    x = pd.DataFrame(index=idx)
    x['target_date'] = target
    x['tmax_t'] = data.TMAX
    x['tmax_t1'] = data.TMAX.shift(1)
    x['tmax_t2'] = data.TMAX.shift(2)
    x['tmin_t'] = data.TMIN
    x['tmin_t1'] = data.TMIN.shift(1)
    x['range_t'] = data.TMAX-data.TMIN
    phase = (target.dayofyear - 1) / np.where(target.is_leap_year, 366, 365)
    x['sin'] = np.sin(2*np.pi*phase)
    x['cos'] = np.cos(2*np.pi*phase)
    x['y'] = data.TMAX.shift(-1)
    return x


def get_rows(rows, begin, end):
    return rows.loc[rows.target_date.between(begin, end)]


def history(rows, year):
    return get_rows(rows, f'{year-6}-01-01', f'{year-1}-12-31')


def profile(train):
    return train.groupby(train.target_date.dt.month).y.median().to_dict()


def params(candidate):
    return [SPACE[j][v] for j,v in enumerate(candidate)]


def model(candidate):
    c,g,e = params(candidate)
    return make_pipeline(StandardScaler(), SVR(C=c, gamma=g, epsilon=e, cache_size=150))


def fit_one(candidate, train):
    return model(candidate).fit(train[FEATURES],train.y)


def meanerr(a,b):
    return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))


def search(mode, seed, budget, score):
    rng = random.Random(seed)
    options = list(itertools.product(range(4), repeat=3))
    initial = rng.sample(options, 3)
    trials, seen = [], set()
    nodes = defaultdict(list)
    for step in range(budget):
        remaining = [c for c in options if c not in seen]
        if step < 3:
            c = initial[step]
        elif mode == 'random':
            c = rng.choice(remaining)
        else:
            prefix = ()
            estimate = None
            if mode == 'guided':
                # One-hot ridge learns mean trial loss from observations this run has
                # already paid for. Refit inside budget; no other method/final labels.
                encode = lambda p: np.ravel(np.eye(4)[list(p)])
                guide = Ridge(alpha=4.).fit([encode(t[0]) for t in trials],[t[1] for t in trials])
                estimate = dict(zip(remaining, guide.predict([encode(p) for p in remaining])))
            while len(prefix)<3:
                children = {p[len(prefix)] for p in remaining if p[:len(prefix)]==prefix}
                keys = []
                for a in sorted(children):
                    child = prefix+(a,)
                    values = nodes[child]
                    if not values and estimate is None:
                        priority = float('inf')
                    else:
                        fallback = np.mean([t[1] for t in trials])
                        predicted = min(estimate[p] for p in remaining if p[:len(child)]==child) if estimate else fallback
                        observed = np.mean(values) if values else fallback
                        center = .58*observed+.42*predicted if estimate else observed
                        priority = -center+.14*math.sqrt(math.log(len(nodes[prefix])+2)/(len(values)+.35))
                    keys.append((priority,rng.random(),child))
                prefix=max(keys)[2]
                if prefix not in nodes and estimate is None:
                    break
            matches=[p for p in remaining if p[:len(prefix)]==prefix]
            c=min(matches,key=lambda p:(estimate[p],rng.random())) if estimate else rng.choice(matches)
        value = score(c)
        seen.add(c)
        trials.append((c,value))
        for i in range(4):
            nodes[c[:i]].append(value)
    return trials


def ci_delta(loss, base, segment, seed=923):
    rng = np.random.default_rng(seed)
    x = np.asarray(loss)-np.asarray(base)
    dates = pd.Series(pd.to_datetime(list(segment)))
    # Sample contiguous blocks within consecutive-date runs; do not bridge gaps.
    starts = np.where((dates.shift(-13)-dates).dt.days.to_numpy()==13)[0]
    n = len(x)
    if n < 28 or len(starts) < 20:
        return None
    idx = rng.choice(starts, (2000,math.ceil(n/14)))[:,:,None] + np.arange(14)
    return np.quantile(x[idx.reshape(2000,-1)[:,:n]].mean(axis=1),[.025,.975]).tolist()


def run(args):
    out = Path(args.output); out.mkdir(parents=True,exist_ok=True)
    raw, flags = parse(args.station)
    allrows = features(raw)
    eligible = allrows.dropna(subset=FEATURES+['y']).copy()
    folds = [(history(eligible,y),get_rows(eligible,f'{y}-01-01',f'{y}-12-31')) for y in YEARS]
    assert all(len(a) and len(b) and a.target_date.max()<b.target_date.min() for a,b in folds)
    def score(candidate):
        errors = [np.abs(b.y-fit_one(candidate,a).predict(b[FEATURES])).to_numpy() for a,b in folds]
        return float(np.mean(np.concatenate(errors)))
    trials = []
    flags_log = []
    champions = {}
    for mode in ALGORITHMS:
        for seed in SEEDS:
            start=time.perf_counter()
            choices=search(mode,seed,args.budget,score)
            elapsed=time.perf_counter()-start
            winner=min(choices,key=lambda x:x[1])
            flags_log.append(dict(mode=mode,seed=seed,seconds=elapsed,trials=len(choices),fold_fits=3*len(choices),valid_mae=winner[1],params=params(winner[0])))
            for i,(p,v) in enumerate(choices,1):
                trials.append(dict(mode=mode,seed=seed,trial=i,C=params(p)[0],gamma=params(p)[1],epsilon=params(p)[2],validation_mae=v))
            champions.setdefault(mode,[]).append(winner)
    pd.DataFrame(trials).to_csv(out/'trials.csv',index=False)
    # Fixed representative seed, selected before seeing test labels.
    training=history(eligible,FINAL[0])
    testing=get_rows(eligible,f'{FINAL[0]}-01-01',f'{FINAL[1]}-12-31')
    prediction=testing[['target_date','tmax_t','y']].copy()
    prediction['persistence']=testing.tmax_t
    prediction['seasonal']=testing.target_date.dt.month.map(profile(training))
    timings = {}
    for mode in ALGORITHMS:
        candidate=champions[mode][0][0]
        start=time.perf_counter()
        estimator=fit_one(candidate,training)
        elapsed=time.perf_counter()-start
        start=time.perf_counter()
        prediction[mode]=estimator.predict(testing[FEATURES])
        timings[mode]={'fit_seconds':elapsed,'batch_predict_seconds':time.perf_counter()-start,'support_vectors':len(estimator[-1].support_)}
        dump(dict(estimator=estimator,station=STATION,features=FEATURES,first=FIRST,
                  cutoff=CUTOFF,mode=mode,params=params(candidate),package_versions={'numpy':np.__version__},last_training_target=training.target_date.max().isoformat()),out/f'{mode}.joblib',compress=3)
    prediction.to_csv(out/'predictions.csv',index_label='issue_date')
    series={'all':np.ones(len(prediction),dtype=bool),'hot (>=35 C)':prediction.y>=35,
            'cold snap (delta <= -5 C)':prediction.y-prediction.tmax_t<=-5,
            'stable (absolute delta <2 C)':(prediction.y-prediction.tmax_t).abs()<2}
    metrics={}
    abs_p=(prediction.y-prediction.persistence).abs()
    for mode in ('persistence','seasonal',*ALGORITHMS):
        err=prediction[mode]-prediction.y
        ab=err.abs()
        metrics[mode]={'MAE_C':float(ab.mean()),'RMSE_C':float(np.sqrt((err**2).mean())),'bias_C':float(err.mean()),'P90_absolute_C':float(ab.quantile(.9)),
          'mae_delta_vs_persistence_95_block_bootstrap_C':ci_delta(ab,abs_p,prediction.target_date) if mode!='persistence' else [0,0],
          'regimes':{name:{'n':int(np.sum(mask)),'MAE_C':float(ab[mask].mean()) if sum(mask) else None} for name,mask in series.items()}}
    target_years=eligible.target_date.dt.year.value_counts()
    audit=dict(source_url=f'https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{STATION}.dly',source_sha256=hashlib.sha256(Path(args.station).read_bytes()).hexdigest(),
        cutoff=CUTOFF,first=FIRST,calendar_days=len(raw),valid_tmax=int(raw.TMAX.count()),valid_tmin=int(raw.TMIN.count()),flag_counts=flags,
        folds=[dict(year=y,n_train=len(a),n_valid=len(b)) for y,(a,b) in zip(YEARS,folds)],train_n=len(training),test_n=len(testing),
        test_first=str(testing.target_date.min().date()),test_last=str(testing.target_date.max().date()),test_eligible_by_year={y:int(target_years.get(y,0)) for y in range(FINAL[0],FINAL[1]+1)},
        test_expected=int((pd.Timestamp(f'{FINAL[1]}-12-31')-pd.Timestamp(f'{FINAL[0]}-01-01')).days+1),
        seeds=SEEDS,representative_seed=SEEDS[0],budget=args.budget,search_runs=flags_log,final_fit_timings=timings,models=metrics)
    (out/'metrics.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def single(args):
    # Only load artifacts you produced/trust; pickle/joblib is executable.
    artifact=load(args.model)
    ts=pd.Timestamp(args.issue_date)
    if ts + pd.Timedelta(days=1) > pd.Timestamp(artifact['cutoff']):
        raise ValueError('Prediction target is beyond the archived hindcast cutoff')
    if not artifact['last_training_target'] < (ts+pd.Timedelta(days=1)).isoformat():
        raise ValueError('Prediction target may not overlap model training')
    x=features(parse(args.station,str((ts-pd.Timedelta(days=2)).date()),str(ts.date()))[0]).loc[[ts]]
    if x[FEATURES].isna().any().any():
        raise ValueError('Missing/quality-flagged required inputs; no fabricated forecast')
    c=float(artifact['estimator'].predict(x[artifact['features']])[0])
    print(json.dumps({'kind':'archived_hindcast','station':artifact['station'],'issue_date':str(ts.date()),
                      'target_date':str((ts+pd.Timedelta(days=1)).date()),'tmax_c':round(c,3),'tmax_f':round(c*1.8+32,3)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    train=sub.add_parser('train');train.add_argument('--budget',type=int,default=8,choices=range(3,65))
    train.add_argument('--output',default='results')
    pred=sub.add_parser('predict');pred.add_argument('--model',default='results/random.joblib');pred.add_argument('--issue-date',required=True)
    for operation in (train,pred): operation.add_argument('--station',default=f'data/{STATION}.dly')
    args=parser.parse_args()
    if args.action=='train':
        result=run(args)
        print(json.dumps({i:m['MAE_C'] for i,m in result['models'].items()}))
    else:
        single(args)

if __name__=='__main__':
    main()
