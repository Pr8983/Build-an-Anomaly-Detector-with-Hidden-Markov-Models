import argparse
import joblib
import numpy as np
import pandas as pd
from src.data import load_sensor_csv

def score_windows(model, values, window=80, stride=10):
    if len(values) < window: raise ValueError("Stream shorter than one full window.")
    rows=[]
    for end in range(window, len(values)+1, stride):
        start=end-window
        rows.append({"start":start,"end":end,"score":float(model.score(values[start:end])/window)})
    if rows[-1]["end"] != len(values):
        start=len(values)-window
        if rows[-1]["start"] != start:
            rows.append({"start":start,"end":len(values),
                         "score":float(model.score(values[start:])/window)})
    return pd.DataFrame(rows)

def calibrate_threshold(model, normal_values, window=80, stride=10, percentile=1.0):
    scores=score_windows(model,normal_values,window,stride)["score"].to_numpy()
    return float(np.percentile(scores,percentile)), scores

def detect(model, values, threshold, window=80, stride=10):
    scores=score_windows(model,values,window,stride)
    scores["is_anomaly"]=scores["score"] < threshold
    return scores

def merge_regions(scores):
    flagged=scores[scores.is_anomaly]
    if flagged.empty: return pd.DataFrame(columns=["start","end"])
    regions=[]; start=int(flagged.iloc[0].start); end=int(flagged.iloc[0].end)
    for r in flagged.iloc[1:].itertuples():
        if int(r.start) <= end: end=max(end,int(r.end))
        else:
            regions.append({"start":start,"end":end})
            start,end=int(r.start),int(r.end)
    regions.append({"start":start,"end":end})
    return pd.DataFrame(regions)

def stream(model_path,input_path,window=80,stride=10):
    bundle=joblib.load(model_path)
    _, values=load_sensor_csv(input_path)
    scores=detect(bundle["model"],values,bundle["threshold"],window,stride)
    for r in scores.itertuples():
        if r.is_anomaly: print(f"ANOMALY [{r.start}:{r.end}) mean log-likelihood={r.score:.4f}")
    if not scores.is_anomaly.any(): print("No anomalous windows detected.")
    return scores

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="models/gaussian_hmm.joblib")
    parser.add_argument("--input",default="data/test_stream.csv")
    parser.add_argument("--window-size",type=int,default=80)
    parser.add_argument("--stride",type=int,default=10)
    a=parser.parse_args()
    stream(a.model,a.input,a.window_size,a.stride)

if __name__=="__main__": main()
