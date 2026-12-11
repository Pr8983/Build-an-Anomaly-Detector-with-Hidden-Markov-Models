import numpy as np
from hmmlearn.hmm import GaussianHMM

def parameter_count(states, features):
    # Initial distribution + transition matrix + Gaussian means and diagonal variances.
    return (states-1) + states*(states-1) + 2*states*features

def fit_candidate(X, states, seed=42):
    model = GaussianHMM(n_components=states, covariance_type="diag", n_iter=250,
                        tol=1e-3, random_state=seed, min_covar=1e-4,
                        implementation="log")
    model.fit(X)
    return model

def select_by_bic(X, candidates=(2,3,4,5)):
    n, p = X.shape
    reports, best, best_bic = [], None, np.inf
    for k in candidates:
        model = fit_candidate(X, k)
        ll = float(model.score(X))
        bic = float(-2*ll + parameter_count(k,p)*np.log(n))
        reports.append({"hidden_states":int(k),"log_likelihood":ll,
                        "parameter_count":parameter_count(k,p),"bic":bic,
                        "converged":bool(model.monitor_.converged)})
        if bic < best_bic: best, best_bic = model, bic
    return best, reports
