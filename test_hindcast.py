"""Tests for quality flags, missing date gaps, causality and search accounting."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from hindcast import STATION,FEATURES,features,parse,search,history,get_rows,ci_delta

class HindcastTest(unittest.TestCase):
    def test_fixed_width_and_qflags(self):
        content = STATION+'202401TMAX'+''.join(['  273  H','  181 XH','-9999   ']+['-9999   ']*28)+'\n'
        with tempfile.TemporaryDirectory() as t:
            fn=Path(t)/'s.dly';fn.write_text(content)
            raw, flags=parse(fn,'2024-01-01','2024-01-04')
        self.assertAlmostEqual(raw.TMAX.iloc[0],27.3)
        self.assertTrue(raw.TMAX.iloc[1:].isna().all())
        self.assertEqual(flags['TMAX:Q:X'],1)
        self.assertEqual(len(raw),4)
    def test_gaps_cannot_skip_calendar_day(self):
        idx=pd.date_range('2024-01-01',periods=5)
        df=pd.DataFrame({'TMAX':[1.,2.,3.,None,5.],'TMIN':[0.,0.,1.,2.,3.]},index=idx)
        f=features(df)
        self.assertTrue(pd.isna(f.loc[idx[2],'y']))
        self.assertEqual(f.loc[idx[3],'y'],5.)
        self.assertEqual(f.loc[idx[2],'target_date'],idx[3])
        with self.assertRaises(ValueError): features(df.drop(idx[3]))
    def test_no_future_feature_dependency(self):
        idx=pd.date_range('2024-01-01',periods=5)
        df=pd.DataFrame({'TMAX':[1.,2.,3.,4.,5.],'TMIN':[0.,0.,1.,2.,3.]},index=idx)
        f=features(df)
        df.loc[idx[3]:]*=100
        g=features(df)
        pd.testing.assert_frame_equal(f.loc[:idx[2],FEATURES],g.loc[:idx[2],FEATURES])
        self.assertNotEqual(f.loc[idx[2],'y'],g.loc[idx[2],'y'])
    def test_budget_unique_and_seeded_warmups(self):
        builds=[search(s,11,8,lambda c:float(sum(c))) for s in ('random','mcts','guided')]
        for b in builds:
            self.assertEqual(len(b),8);self.assertEqual(len({c for c,_ in b}),8)
            self.assertEqual(b[:3],builds[0][:3])
        self.assertEqual(builds[2],search('guided',11,8,lambda c:float(sum(c))))
    def test_training_only_before_validation(self):
        dates=pd.date_range('2012-01-01','2021-12-31')
        frame=pd.DataFrame({'target_date':dates})
        self.assertLess(history(frame,2020).target_date.max(),get_rows(frame,'2020-01-01','2020-12-31').target_date.min())
    def test_equal_errors_interval(self):
        t=pd.date_range('2024-01-01',periods=50)
        self.assertEqual(ci_delta(list(range(50)),list(range(50)),t),[0.,0.])

if __name__=='__main__':
    unittest.main()
