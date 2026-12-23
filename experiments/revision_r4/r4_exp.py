# Round-4 revision experiments (second review of R3, Dec 2026). Built on r2/r2_exp.py: same outer folds
# (StratifiedKFold(5, shuffle, seed)), same per-fold RNG (seed + fold), same inner 5-fold CV, same fitness,
# same budget P(T+1) unless stated. One run = one configuration on the 5 outer folds of one seed.
# Results are written after every fold to r4/out/<tag>.json; a rerun resumes.
#
# Environment (in addition to r2_exp.py's R2_DS, R2_SEED, R2_ENGINE, R2_INIT_P, R2_TAG; R2_CANON is always on):
#   R2_VARIANT  full | n17 | mixed
#       full  : the WAFO vector, N + 4 genes (features | learner gene | 3 shared hyperparameter genes)
#       n17   : learner-specific vector, N + 17 genes (features | learner gene | 16 genes: LR 1, SVM 2, KNN 2,
#               DT 2, RF 3, ET 3, HGB 3). Same learners and hyperparameter ranges; only the active learner's
#               genes are decoded. Searched by the same real-coded GA / continuous PSO.
#       mixed : a conventional mixed-variable GA on the same space: binary feature bits, a categorical learner,
#               and conditional (learner-specific) real hyperparameters; operators described in mixed_ga().
#   R4_DSEL     comma-separated densities (e.g. "0.05,0.1,0.2,0.5"): budget-matched density selection. For each
#               density the engine runs with R4_DSEL_POP x (R4_DSEL_T + 1) calls (default 15 x 10 = 150), sharing
#               one evaluator; the density whose run reaches the best inner fitness is kept. Total calls 4 x 150 = 600,
#               i.e. no more than the 620 of one fixed-density run.
import os as _o, sys as _s; _s.path[:] = [x for x in _s.path if _o.path.abspath(x or ".") != _o.path.dirname(_o.path.abspath(__file__))]   # this folder holds queue.py, which must not shadow the standard-library module
import os, sys, json, time, resource
ROOT = os.environ.get("WAFO_ROOT", "/home/claude/wafo")
ds, seed = os.environ["R2_DS"], int(os.environ.get("R2_SEED", "42"))
engine, variant = os.environ.get("R2_ENGINE", "ga"), os.environ.get("R2_VARIANT", "full")
init_p = float(os.environ.get("R2_INIT_P", "0.1" if ds == "parkinson" else "0.5"))
dsel = [float(v) for v in os.environ.get("R4_DSEL", "").split(",") if v]
dsel_pop, dsel_T = int(os.environ.get("R4_DSEL_POP", "15")), int(os.environ.get("R4_DSEL_T", "9"))
tag = os.environ["R2_TAG"]
OUT = os.path.join(ROOT, "r4", "out"); os.makedirs(OUT, exist_ok=True)
os.environ.update(WAFO_DATASET=ds, WAFO_SEED=str(seed), WAFO_INIT_P=str(init_p), WAFO_OUT=f"/tmp/r4_{tag}")
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
import wafo_framework as W
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score)

NL = len(W.CASH_SPACE)
NAMES = [n for n, _, _ in W.CASH_SPACE]
ACTIVE = dict(LR=["C"], SVM=["C", "gamma"], KNN=["n_neighbors", "weights"], DT=["max_depth", "min_samples_leaf"],
              RF=["n_estimators", "max_depth", "min_samples_leaf"], ET=["n_estimators", "max_depth", "min_samples_leaf"],
              HGB=["learning_rate", "max_depth", "max_iter"])
NHP = {n: len(ACTIVE[n]) for n in NAMES}                     # 1,2,2,2,3,3,3 -> 16
OFF = {n: int(sum(NHP[m] for m in NAMES[:i])) for i, n in enumerate(NAMES)}
N = W.N_FEAT
D = N + 1 + sum(NHP.values()) if variant in ("n17", "mixed") else W.DIM_ADV
alpha = W.CFG["alpha"]


def decode(x):
    """Returns (mask, learner name, model builder for a given seed, shown config, decoded genes)."""
    x = np.clip(np.asarray(x, float), 0, 1)
    mask = (x[:N] > 0.5).astype(int)
    if mask.sum() == 0: mask[int(np.argmax(x[:N]))] = 1
    m = min(int(x[N] * NL), NL - 1); name, build, show = W.CASH_SPACE[m]
    if variant in ("n17", "mixed"):
        g = x[N + 1 + OFF[name]: N + 1 + OFF[name] + NHP[name]]
        h = np.round(np.concatenate([g, np.zeros(3 - len(g))]), 2)
    else:
        h = np.round(x[N + 1:], 2)
    return mask, name, (lambda s: build(h, s)), show(h), h


class Eval:
    """Inner 5-fold CV fitness, cached on the decoded pipeline (feature subset, learner, active hyperparameters)."""
    def __init__(self, X, y):
        self.X, self.y = X, y
        self.cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        self.cache, self.n_eval, self.calls, self.hits = {}, 0, 0, {}
    def __call__(self, x):
        self.calls += 1
        mask, name, mk, cfg, h = decode(x)
        model = mk(seed); p = model.get_params()
        k = (tuple(mask), name, tuple(p[a] for a in ACTIVE[name]))
        self.hits[name] = self.hits.get(name, 0) + 1
        if k not in self.cache:
            self.n_eval += 1
            if isinstance(model, SVC): model = clone(model).set_params(probability=False)
            q = cross_val_score(W.make_pipe(model), self.X[:, np.flatnonzero(mask)], self.y, cv=self.cv, scoring="accuracy").mean()
            self.cache[k] = (alpha * q + (1 - alpha) * (1 - mask.sum() / N), q)
        return self.cache[k]


def sparse(rng, shape, p):
    u = rng.random(shape); on = rng.random(shape) < p
    return np.where(on, 0.5 + 0.5 * u, 0.5 * u)


def random_search(ev, pop, T, rng, p):
    """Same initialisation as the engines (uniform genes; sparse feature genes when p != 0.5), same number of calls."""
    n = pop * (T + 1)
    X = rng.random((n, D))
    if p != 0.5: X[:, :N] = sparse(rng, (n, N), p)
    best, bf, curve = None, -1, []
    for i, x in enumerate(X):
        f = ev(x)[0]
        if f > bf: best, bf = x.copy(), f
        if (i + 1) % pop == 0: curve.append(bf)
    return best, bf, curve


def mixed_ga(ev, prm, rng, p):
    """Conventional mixed-variable GA on the N + 17 space (operators: my choice, stated in the paper).
    Genome: bits b in {0,1}^N, learner index m in {0..6}, real hyperparameter genes g in [0,1]^16 (one block per learner).
    Initialisation: bits ~ Bernoulli(p) (at least one on), m uniform, g uniform -- the same distribution as the engines.
    Selection: tournament (size 3), elitism 2. Crossover (prob 0.8): uniform on bits; the child takes the learner from
    one parent at random together with that parent's hyperparameter block for it (conditional inheritance); the other
    blocks are crossed uniformly. Mutation: each bit flips with prob 1/N; the learner is resampled with prob 0.2 (its block
    is then kept from the genome); each active hyperparameter gene gets N(0, 0.15) noise with prob 0.2, clipped to [0, 1]."""
    P, T = prm["pop_size"], prm["n_gen"]
    def enc(b, m, g):
        x = np.empty(D); x[:N] = b; x[N] = (m + 0.5) / NL; x[N + 1:] = g; return x
    def new():
        b = (rng.random(N) < p).astype(float)
        if b.sum() == 0: b[rng.integers(N)] = 1
        return b, int(rng.integers(NL)), rng.random(D - N - 1)
    pop = [new() for _ in range(P)]
    fit = np.array([ev(enc(*ind))[0] for ind in pop]); curve = [fit.max()]
    for _ in range(T):
        order = np.argsort(-fit); nxt = [pop[i] for i in order[:prm["elite"]]]
        while len(nxt) < P:
            a, c = pop[W._tournament(fit, prm["tournament"], rng)], pop[W._tournament(fit, prm["tournament"], rng)]
            if rng.random() < prm["p_cross"]:
                mb = rng.random(N) < 0.5; mg = rng.random(D - N - 1) < 0.5
                kids = []
                for pa, pb in ((a, c), (c, a)):
                    b = np.where(mb, pa[0], pb[0]); g = np.where(mg, pa[2], pb[2])
                    src = pa if rng.random() < 0.5 else pb; m = src[1]; nm = NAMES[m]
                    g = g.copy(); g[OFF[nm]:OFF[nm] + NHP[nm]] = src[2][OFF[nm]:OFF[nm] + NHP[nm]]
                    kids.append((b, m, g)); mb, mg = ~mb, ~mg
            else:
                kids = [(a[0].copy(), a[1], a[2].copy()), (c[0].copy(), c[1], c[2].copy())]
            for b, m, g in kids:
                b = b.copy(); g = g.copy()
                fl = rng.random(N) < 1.0 / N; b[fl] = 1 - b[fl]
                if b.sum() == 0: b[rng.integers(N)] = 1
                if rng.random() < prm["p_mut_gene"]: m = int((m + rng.integers(1, NL)) % NL)
                nm = NAMES[m]; sl = slice(OFF[nm], OFF[nm] + NHP[nm])
                mu = rng.random(NHP[nm]) < prm["p_mut_gene"]
                g[sl] = np.clip(g[sl] + np.where(mu, rng.normal(0, prm["sigma"], NHP[nm]), 0), 0, 1)
                nxt.append((b, m, g))
        pop = nxt[:P]
        fit = np.array([ev(enc(*ind))[0] for ind in pop]); curve.append(max(curve[-1], fit.max()))
    b = int(np.argmax(fit)); return enc(*pop[b]), fit[b], curve


def run_engine(ev, rng, p, pop=None, T=None):
    W.INIT_P = p
    if engine == "pso":
        prm = dict(W.CFG["adv_pso"]);  prm.update({} if pop is None else dict(n_particles=pop, n_iter=T))
        return W.continuous_pso(ev, D, prm, rng)
    prm = dict(W.CFG["adv_ga"]); prm.update({} if pop is None else dict(pop_size=pop, n_gen=T))
    if engine == "ga": return (mixed_ga(ev, prm, rng, p) if variant == "mixed" else W.real_ga(ev, D, prm, rng))
    return random_search(ev, prm["pop_size"], prm["n_gen"], rng, p)


path = f"{OUT}/{tag}.json"
res = json.load(open(path)) if os.path.exists(path) else dict(tag=tag, dataset=ds, seed=seed, engine=engine, variant=variant,
      init_p=init_p, dsel=dsel, dsel_pop=dsel_pop, dsel_T=dsel_T, alpha=alpha, n_feat=N, dim=D, folds={})
skf = StratifiedKFold(5, shuffle=True, random_state=seed)
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    if f >= int(os.environ.get("R2_NFOLDS", "5")): break
    if str(f) in res["folds"]: continue
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    ev = Eval(Xtr, ytr); rng = np.random.default_rng(seed + f)
    t0 = time.perf_counter(); extra = {}
    if dsel:
        runs = {}
        for p in dsel:
            c0 = ev.calls; runs[p] = run_engine(ev, rng, p, dsel_pop, dsel_T) + (ev.calls - c0,)
        pbest = max(dsel, key=lambda p: runs[p][1])
        x, fit, curve, _ = runs[pbest]
        extra = dict(dsel_chosen=pbest, dsel_fitness={str(p): float(runs[p][1]) for p in dsel},
                     dsel_calls={str(p): int(runs[p][3]) for p in dsel})
    else:
        x, fit, curve = run_engine(ev, rng, init_p)
    t = time.perf_counter() - t0
    mask, name, mk, cfg, h = decode(x); cols = np.flatnonzero(mask)
    calls = ev.calls
    pipe = W.make_pipe(mk(seed)).fit(Xtr[:, cols], ytr)
    yp = pipe.predict(Xte[:, cols]); pr = pipe.predict_proba(Xte[:, cols])[:, 1]
    res["folds"][str(f)] = dict(
        acc=accuracy_score(yte, yp), bacc=balanced_accuracy_score(yte, yp), sens=recall_score(yte, yp),
        spec=recall_score(yte, yp, pos_label=0), prec=precision_score(yte, yp, zero_division=0), f1=f1_score(yte, yp),
        mcc=matthews_corrcoef(yte, yp), auroc=roc_auc_score(yte, pr), auprc=average_precision_score(yte, pr),
        k=int(mask.sum()), learner=name, config={a: (v if isinstance(v, (int, float, str, bool)) else str(v)) for a, v in cfg.items()},
        fitness=float(fit), inner_q=float(ev(x)[1]), t_search=t, calls=calls, n_eval=ev.n_eval, fits=5 * ev.n_eval,
        learner_hits=ev.hits, curve=[float(c) for c in curve], mask=cols.tolist(), test_idx=te.tolist(),
        y_pred=yp.tolist(), proba=[float(v) for v in pr], peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **extra)
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    q = res["folds"][str(f)]
    print(f"{tag} fold {f}: acc={q['acc']:.3f} k={q['k']} {name} t={t:.0f}s calls={calls} eval={q['n_eval']} {extra.get('dsel_chosen', '')}", flush=True)
res["done"] = True; json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
print("done", tag, flush=True)
