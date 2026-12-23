"""Independent held-out identity checks and supplemental target-macro estimates."""
import json
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import auc,precision_recall_curve

from scripts.report15d import ROOT,BASE,REPORT,SEEDS,FAMILIES,weights,measures,cross
from src.graph_construction.graph_loader import GraphLoader


def station_reference():
    root = ROOT/'data/graphs/rstgcn_v1'
    loader = GraphLoader(root,ROOT)
    hours = pl.read_parquet(root/'supervision/station_forecast_index.parquet').filter(pl.col('split')=='test')
    ref = []
    for view,name in [('actual','station_prediction_targets'),('scheduled','station_targets_scheduled_sensitivity')]:
        station = loader._feature(name).filter((pl.col('split')=='test')&pl.col('target_available')).collect()
        full = hours.join(station,on=['split','target_hour']).join(loader.stations,on='station_code')
        ref.append(full.select(pl.lit(view).alias('view'),pl.col('station_index').cast(pl.Int64).alias('station'),
            pl.col('target_hour').cast(pl.Int64).alias('hour'),pl.col('horizon_hours').cast(pl.Int64).alias('horizon'),
            pl.col('target_mean_minutes').cast(pl.Float32).alias('y'),pl.col('eligible_observation_count').alias('size')))
    return pl.concat(ref).sort('view','station','hour','horizon')


def macro(b):
    # One unit per unique station and target hour within the requested view.
    ids = b.groupby(['station','hour']).ngroup().values
    v = b.assign(visit=ids)
    out = measures(v,True)
    if (b.status=='complete').all():
        w = weights(ids)
        for key in ['mean_difference','variance_difference','log_variance_difference']:
            out[key] = np.average(b[key],weights=w)
            out['abs_'+key] = np.average(abs(b[key]),weights=w)
        out.update(denominator=w.sum(),mean_loss=np.average(b.mean_loss,weights=w),
                   log_variance_loss=np.average(b.variance_loss,weights=w))
        out['combined_loss'] = out['mean_loss']+.1*out['log_variance_loss']
    return out


def main():
    path = REPORT/'task15d_evaluation.json'
    d = json.loads(path.read_text())
    folder = BASE/'test'
    ref = station_reference()
    rows = {}
    for seed in SEEDS:
        row = rows[seed] = d['results'][str(seed)]
        station = pl.read_parquet(folder/f'station{seed}.parquet').sort('view','station','hour','horizon')
        for key in ref.columns:
            np.testing.assert_array_equal(station[key].to_numpy(),ref[key].to_numpy())
        s = station.to_pandas()
        for view,b in s.groupby('view'):
            row[f'station/{view}/target_macro'] = macro(b)
            complete = b[b.status=='complete']
            row[f'hierarchy/{view}/complete_target_macro'] = macro(complete)
            assert np.array_equal(b.mean_difference.notna(),b.status=='complete')
        train = pd.read_parquet(folder/f'train{seed}.parquet')
        for family in FAMILIES:
            b = train[train.family==family]
            assert b.departure.all()
            for unit in ['visit','issue']:
                assert row[f'arrival/{family}/{unit}']==row[f'departure/{family}/{unit}']
                w = weights(b.visit.values) if unit=='visit' else np.ones(len(b))
                for source in ['prob','derived']:
                    p,r,_ = precision_recall_curve(b.y>=60,b[source],sample_weight=w)
                    row[f'severe/{family}/{unit}/{source}']['pr_auc_trapezoid'] = auc(r,p)
            expected = b.error.abs().groupby(b.visit).mean().mean()
            assert abs(expected-row[f'arrival/{family}/visit']['mean_mae'])<1e-10
        for task in [train,s]:
            assert ((task.lower<=task.y)&(task.y<=task.upper)).equals(task.covered)
        print(seed,len(s),len(train))
    df = cross(rows)
    df.to_csv(REPORT/'task15d_metrics.csv',index=False)
    d['cross_seed'] = json.loads(df.to_json(orient='records',double_precision=15))
    d['audit'] = dict(station_rows=len(ref),exact_station_join=True,train_sidecar_join=True,
                      departure_equals_arrival=True,independent_visit_aggregation=True,paired_masks=True,
                      test_outcome_tuning=False,decision_cutoff=.5,label_minutes=60)
    path.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item()))


if __name__=='__main__':
    main()
