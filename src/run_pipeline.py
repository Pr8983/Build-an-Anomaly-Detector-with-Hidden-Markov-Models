from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from src.data import generate_datasets, load_sensor_csv
from src.model import select_by_bic
from src.detector import calibrate_threshold, detect, merge_regions
from src.visualize import plot_results

WINDOW, STRIDE, PERCENTILE = 80, 10, 1.0

def main():
    data=Path("data")
    if not (data/"normal_train.csv").exists(): generate_datasets(data)
    _, train=load_sensor_csv(data/"normal_train.csv")
    test_frame, test=load_sensor_csv(data/"test_stream.csv")
    labels=pd.read_csv(data/"test_labels.csv").is_anomaly.to_numpy()
    print("Selecting hidden-state count by BIC...")
    model, candidates=select_by_bic(train,(2,3,4,5))
    threshold, train_scores=calibrate_threshold(model,train,WINDOW,STRIDE,PERCENTILE)
    scores=detect(model,test,threshold,WINDOW,STRIDE)
    regions=merge_regions(scores)
    y_true=np.array([int(np.mean(labels[r.start:r.end])>=.5) for r in scores.itertuples()])
    y_pred=scores.is_anomaly.astype(int).to_numpy()
    metrics={
      "model":"GaussianHMM","emissions":"Gaussian, diagonal covariance",
      "selected_hidden_states":int(model.n_components),
      "selection_method":"minimum BIC across candidate state counts",
      "candidate_state_results":candidates,
      "window_size":WINDOW,"stride":STRIDE,"threshold_percentile":PERCENTILE,
      "normal_training_threshold":threshold,
      "window_precision":float(precision_score(y_true,y_pred,zero_division=0)),
      "window_recall":float(recall_score(y_true,y_pred,zero_division=0)),
      "window_f1":float(f1_score(y_true,y_pred,zero_division=0)),
      "confusion_matrix":confusion_matrix(y_true,y_pred).tolist(),
      "detected_regions":regions.to_dict(orient="records"),
      "note":"Synthetic labels are evaluation-only. Model fitting and threshold calibration use normal training data only."
    }
    Path("models").mkdir(exist_ok=True); Path("outputs").mkdir(exist_ok=True)
    joblib.dump({"model":model,"threshold":threshold,"window_size":WINDOW,
                 "stride":STRIDE,"selected_hidden_states":int(model.n_components)},
                "models/gaussian_hmm.joblib")
    scores.to_csv("outputs/test_window_scores.csv",index=False)
    regions.to_csv("outputs/anomaly_regions.csv",index=False)
    plot_results(test_frame,regions)
    with open("outputs/metrics.json","w") as f: json.dump(metrics,f,indent=2)
    print(json.dumps(metrics,indent=2))
    print("Saved model to models/gaussian_hmm.joblib")
    print("Saved plot to outputs/anomaly_detection.png")

if __name__=="__main__": main()
