import numpy as np
import pandas as pd
from src.detector import score_windows, merge_regions

class Dummy:
    def score(self,x): return -100*len(x) if np.max(x)>5 else -len(x)

def test_windows_cover_final_samples():
    scores=score_windows(Dummy(),np.zeros((105,3)),window=20,stride=10)
    assert scores.iloc[0].start==0
    assert scores.iloc[-1].end==105

def test_overlapping_regions_merge():
    df=pd.DataFrame([{"start":0,"end":10,"score":-5,"is_anomaly":True},
                     {"start":5,"end":15,"score":-6,"is_anomaly":True},
                     {"start":20,"end":30,"score":-1,"is_anomaly":False}])
    regions=merge_regions(df)
    assert len(regions)==1 and regions.iloc[0].end==15
