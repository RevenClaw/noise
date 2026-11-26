"""Write a submission from cached members: equal-weight geometric mean + EM test prior.
    python -m experiments.write_blend <tag> [--beta 0.5] member1 member2 ..."""
import sys, numpy as np
from experiments.blend_search import load, geo, pin, classes, test
from src.prior_em import adjust, em_prior
from src.cv import write_submission
from src.data import FEAT, ROOT

args = sys.argv[1:]
beta = 1.0
if "--beta" in args:
    i = args.index("--beta"); beta = float(args[i + 1]); del args[i:i + 2]
tag, names = args[0], args[1:]
_, _, T = load(names)
p = geo(T); p = adjust(p, pin, em_prior(p, pin), beta)
np.save(FEAT / f"{tag}_test_proba.npy", p)
write_submission(test["id"], p, classes, ROOT / "submissions" / f"{tag}.csv")
ref = np.load(FEAT / "v4a_harm_aug_geo6_em_test_proba.npy")
prev = FEAT / "v5_upgrade6_em_test_proba.npy"
msg = f"wrote submissions/{tag}.csv (beta={beta}); top-1 changed vs V4a on {(p.argmax(1) != ref.argmax(1)).mean():.1%}"
if prev.exists() and tag != "v5_upgrade6_em":
    msg += f", vs v5 (beta=1) on {(p.argmax(1) != np.load(prev).argmax(1)).mean():.1%}"
print(msg + " of test")
