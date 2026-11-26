"""Score geometric-mean blends of cached members on checked OOF (prior-weighted MAP@3),
plus 'unw+EM': unweighted MAP@3 after EM adapts from the training prior to the
(balanced) checked set, a stand-in for test-prior adaptation."""
import itertools, numpy as np
from src.v2_noise import setup
from src.cv import map3_proba, prior_weights
from src.prior_em import adjust, em_prior
from src.data import FEAT

train, test, classes, X, Xt, y, chk = setup()
yl = np.asarray(train.label); pw = prior_weights(train)
n = np.bincount(y, minlength=len(classes)); pin = n / n.sum()

def load(names):
    Z = [np.load(FEAT / f"v3_{k}.npz") for k in names]
    m = Z[0]["mask"]
    return m, np.stack([z["oof"][m] for z in Z]), np.stack([z["test"] for z in Z])

def geo(A, w=None):
    w = np.ones(len(A)) / len(A) if w is None else np.asarray(w) / np.sum(w)
    p = np.exp(np.tensordot(w, np.log(A + 1e-6), 1)); return p / p.sum(-1, keepdims=True)

def score(names, w=None):
    m, O, _ = load(names)
    p = geo(O, w)
    q = adjust(p, pin, em_prior(p, pin))
    return map3_proba(yl[m], p, classes, pw[m]), map3_proba(yl[m], q, classes)

if __name__ == "__main__":
    V4A = ["lgbm_xha", "xgb_xha", "svm_xh", "logreg_xh", "win3_lgbm_x", "win3_xgb_x"]
    C = {
        "V4a": V4A,
        "upgrade6": ["lgbm_xha2", "xgb_xha2", "svm_xha", "logreg_xha", "win3_xgb_xha", "win3_xgb_xha3"],
        "upgrade5_nolr": ["lgbm_xha2", "xgb_xha2", "svm_xha", "win3_xgb_xha", "win3_xgb_xha3"],
        "trees4": ["lgbm_xha2", "xgb_xha2", "win3_xgb_xha", "win3_xgb_xha3"],
        "upgrade7": ["lgbm_xha2", "xgb_xha2", "svm_xha", "logreg_xha", "win3_xgb_xha", "win3_xgb_xha3", "win3_lgbm_x"],
    }
    for k, v in C.items():
        print(f"{k:14s} wMAP {score(v)[0]:.4f}  unw+EM {score(v)[1]:.4f}  ({len(v)} members)")
