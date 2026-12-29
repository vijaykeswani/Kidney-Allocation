"""Plain-words wording of a factor: the "any at all" sentence only fits a factor whose lowest level is none (bug found by a tester)."""
import os, sys, re
os.environ.setdefault("FLASK_SECRET_KEY", "t")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy
from feature_list import twostage_model as tm
problems = []
def check(ok, msg):
    if not ok: problems.append(msg)

base = tm._default_model()
def sentence(key, cutoff):
    m = copy.deepcopy(base); st = m["features"][key]
    st.update(mode="anyvsnone", cutoff=cutoff, matters=2.0, dir="favor")
    return tm.feature_sentence(m, key)

for c in (10, 15, 20, 25):
    s = sentence("life_years_gained", c)
    check(f"Reaching {c} or more life years" in s and "less makes no difference" in s, f"life years, cutoff {c}: should be a real threshold, got {s!r}")
check("any" not in sentence("life_years_gained", 10).lower(), "life years cutoff 10 must not say 'any'")
for key in ("dependents", "violent_crimes"):
    s = sentence(key, 1)
    check(s.startswith("Having any "), f"{key}, cutoff 1: 'any' is right when the lowest level is none, got {s!r}")
    check(sentence(key, 2).startswith("Reaching 2 or more"), f"{key}, cutoff 2: should be a real threshold")
for key in ("years_waiting", "rejection_risk"):
    check("Having any" not in sentence(key, tm._levels(key)[1]), f"{key}: lowest level isn't none, so never 'any at all'")

# the same rule in the browser pages
for p in ("feature_list/templates/twostage.html", "feature_list/templates/twostage_v2.html", "feature_list/templates/twostage_v3.html"):
    t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), p)).read()
    check("[0] : r.min) <= 0 &&" in t, f"{p}: the 'any at all' rule must require a lowest level of none")
if problems:
    print("SENTENCE TEST FAILED:"); [print("  -", x) for x in problems]; sys.exit(1)
print("Sentences OK: 'any at all' only where the lowest level is none; life years at 10 reads as a threshold.")
