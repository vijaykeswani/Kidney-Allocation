"""
Preference Elicitation Portal — Flask edition
SURA 2026 · IIT Delhi

Run:  gunicorn app:app --bind 0.0.0.0:5001 --workers 1 --timeout 120

Structure
---------
This file owns the *shared* base pipeline:
  /              → consent page (Image 2)
  /intro         → landing page with model picker (Image 1)
  /start         → create session, generate scenarios
  /questionnaire → A/B scenario loop (Parts 1 and 2)

Everything specific to a model section lives in its own folder:
  decision_tree/   Fast-and-Frugal Tree (Decision Tree)
  feature_list/    Two-stage feature list (Feature List)

After the model picker, routes dispatch to the appropriate section's handlers.
"""

import csv as _csv
import functools
import io
import os
import random
import secrets
import sqlite3 as _sqlite3
import zipfile
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from flask import Flask, Response, jsonify, redirect, render_template, request, send_file, session, url_for

import db
import features
import survey_spec
import feature_order
import decision_tree
import feature_list
import decision_tree.handlers as dt_handlers
import feature_list.handlers as fl_handlers

APP_DIR       = os.path.dirname(os.path.abspath(__file__))
RESPONSES_DIR = os.environ.get("RESPONSES_DIR") or os.path.join(APP_DIR, "responses")

FEATURES = features.FEATURE_KEYS
PARAM_DESCRIPTIONS = features.descriptions()
FEATURE_LABELS = {k: v["label"] for k, v in features.FEATURE_BY_KEY.items()}

PART1_N = 20
PART2_N = 10
# Control sees no model mid-study, but should still spend about the same
# time as the treatment arms (20 + 10 scenarios) — so its "extra" batch is
# the same size as Part 2, not an additional chunk on top.
CONTROL_EXTRA_N = PART2_N

MODEL_TYPES = ("fft", "twostage", "twostage_v2", "twostage_v3", "control")
DISPLAYABLE_MODEL_TYPES = ("fft", "twostage", "twostage_v2", "twostage_v3")  # real models control can be shown

# Conditions assigned automatically in rotation order (twostage excluded by design).
ROTATION_SEQUENCE = ["fft", "twostage_v3", "control"]
CONDITION_LABELS = {
    "fft":         "Decision tree",
    "twostage_v2": "Feature list v2",
    "twostage_v3": "Feature list v3",
    "twostage":    "Feature list",
    "control":     "Control",
}

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin")

# Testing aid. When ON, the intro page shows a version picker and the choice overrides the rotation (without advancing
# the rotation counter). Leave it OFF for the real study, so nobody can choose their own condition.
ALLOW_MODEL_CHOICE = 1
# os.environ.get("ALLOW_MODEL_CHOICE", "").strip().lower() in ("1", "true", "yes", "on")
import study_text
MODEL_CHOICES = [("fft", "Decision tree"), ("twostage_v2", "Two-stage v2"), ("twostage_v3", "Two-stage v3 (with first check)"), ("control", "Control")]


def _admin_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        auth = request.authorization
        if not auth or auth.password != ADMIN_PASSWORD:
            return Response(
                "Admin access required.",
                401,
                {"WWW-Authenticate": 'Basic realm="Admin"'},
            )
        return f(*args, **kwargs)
    return decorated


db.init_db(FEATURES)

app = Flask(__name__)
app.jinja_env.globals["framing"] = study_text.FRAMING     # wording that differs between study iterations (see study_text.py)
app.secret_key = os.environ["FLASK_SECRET_KEY"]
app.register_blueprint(decision_tree.bp)
app.register_blueprint(feature_list.bp)


# ── Scenario generation (fully synthetic — no CSV dependency) ────────────────

FEATURE_RANGES = features.ranges()
FEATURE_VALUES = features.values_map()


def generate_scenarios(n, seed=None):
    """n random A/B patient pairs, sampled uniformly within FEATURE_RANGES."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = {}, {}
        for p in FEATURES:
            if p in FEATURE_VALUES:
                a[p] = float(rng.choice(FEATURE_VALUES[p]))
                b[p] = float(rng.choice(FEATURE_VALUES[p]))
            else:
                lo, hi = FEATURE_RANGES[p]
                a[p] = float(rng.randint(lo, hi))
                b[p] = float(rng.randint(lo, hi))
        out.append({"A": a, "B": b})
    return out


def _pair_key(sc):
    return (
        tuple(round(float(sc["A"][p]), 3) for p in FEATURES)
        + tuple(round(float(sc["B"][p]), 3) for p in FEATURES)
    )


def _pair_distance(sc, other):
    return sum(
        abs(float(sc[side][p]) - float(other[side][p]))
        for side in ("A", "B") for p in FEATURES
    )


def generate_distinct_scenario(seen_keys, recent=(), tries=60, min_distance=8.0):
    """
    Produce a scenario the participant has not been shown before.
    Exact repeats rejected via seen_keys; near-repeats of recent pairs
    rejected via minimum total distance. Always returns something.
    """
    best, best_score = None, -1.0
    for _ in range(max(1, tries)):
        sc = generate_scenarios(1)[0]
        if _pair_key(sc) in seen_keys:
            continue
        if not recent:
            return sc
        score = min(_pair_distance(sc, r) for r in recent)
        if score >= min_distance:
            return sc
        if score > best_score:
            best, best_score = sc, score
    return best or generate_scenarios(1)[0]


def shuffle_scenarios(scenarios):
    """Randomise presentation order with a fresh entropy-seeded RNG."""
    order = list(scenarios)
    random.SystemRandom().shuffle(order)
    return order


# ── User helpers ──────────────────────────────────────────────────────────────

def get_user_record():
    username = session.get("username")
    if not username:
        return None, None
    users = db.load_all_users()
    return users, users.setdefault(username, {})


def record_decision(field, choice, idx, scenarios, csv_suffix):
    username = session["username"]
    os.makedirs(RESPONSES_DIR, exist_ok=True)
    sc = scenarios[idx]
    row = {
        "username": username,
        "scenario": idx + 1,
        "choice": choice,
        "timestamp": datetime.now().isoformat(),
    }
    for p in FEATURES:
        row[f"A_{p}"] = sc["A"][p]
        row[f"B_{p}"] = sc["B"][p]

    user_file = os.path.join(RESPONSES_DIR, f"{username}_{csv_suffix}.csv")
    new_df = pd.DataFrame([row])
    if os.path.exists(user_file):
        combined = pd.concat([pd.read_csv(user_file), new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(user_file, index=False)

    users, rec = get_user_record()
    rec.setdefault(field, []).append(row)
    rec[f"{field}_index"] = idx + 1
    db.save_user_record(username, rec)
    return rec


# ── Shared route helpers ──────────────────────────────────────────────────────

def _model_type():
    """Current user's model type — session first, DB fallback after restart."""
    if "model_type" in session:
        return session["model_type"]
    if "username" in session:
        mt = db.get_model_type(session["username"])
        session["model_type"] = mt
        return mt
    return "fft"


def _lock_model():
    """
    Freeze the participant's model (idempotent). Treatment arms freeze whatever
    they ended up with (their edits, if any); control freezes the unedited
    Part-1 model of its assigned display type. After this the model is never
    retrained or edited: Part 2 is a genuine hold-out test of THIS model.
    """
    username = session["username"]
    if db.get_frozen_model(username):
        return db.get_frozen_model(username)
    kind = _display_model_type()
    is_control = _model_type() == "control"
    handler = fl_handlers if kind in ("twostage", "twostage_v2", "twostage_v3") else dt_handlers
    frozen = handler.freeze_model(username, use_override=not is_control)
    if frozen is None:          # not enough Part-1 answers to build a model
        return None
    frozen["kind"] = kind
    frozen["arm"] = "control" if is_control else "treatment"
    frozen["edit_count"] = db.count_events(username, "model_edit_applied")
    db.set_frozen_model(username, frozen)
    db.log_event(username, "model_locked", {k: frozen[k] for k in
                 ("kind", "arm", "edited", "edit_count", "matches_before_edit", "matches_at_lock", "n_part1")})
    return frozen


def _model_locked():
    return bool(db.get_frozen_model(session["username"]))


def _feature_order():
    """This participant's factor order (same on every scenario and page); assigned if they somehow don't have one yet."""
    if "feature_order" not in session:
        session["feature_order"] = feature_order.for_user(session["username"])
    return session["feature_order"]


def _require_user():
    if "username" not in session:
        return redirect(url_for("intro"))
    return None


def _display_model_type():
    """Which model type to actually render at /final — the participant's own
    model_type for treatment arms, or control's randomly-assigned one."""
    mt = _model_type()
    if mt != "control":
        return mt
    if "display_model_type" in session:
        return session["display_model_type"]
    dmt = db.get_display_model_type(session["username"])
    session["display_model_type"] = dmt
    return dmt


# ── Shared base-pipeline routes ───────────────────────────────────────────────

def _requested_model():
    model_type = request.args.get("model")
    return model_type if model_type in MODEL_TYPES else None


@app.route("/")
def start():
    return render_template("consent.html", preselected_model=_requested_model())


@app.route("/consent", methods=["POST"])
def give_consent():
    # Consent is given by pressing "Next" on the consent page (see templates/consent.html).
    session.clear()
    return redirect(url_for("intro", model=_requested_model()))


# A made-up pair, shown on the intro page so participants see exactly what a comparison looks like. Values are
# deliberately a real trade-off (a test checks they are all values the study can actually show).
EXAMPLE_PAIR = {
    "A": {"dependents": 2, "years_waiting": 9, "rejection_risk": 10, "life_years_gained": 10, "violent_crimes": 0},
    "B": {"dependents": 0, "years_waiting": 3, "rejection_risk": 2, "life_years_gained": 25, "violent_crimes": 1},
}
_ID_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"        # no 0/O/1/I, which are easy to misread


def _new_participant_id():
    """A random, human-readable ID (e.g. P-7K3Q9X) that nobody has used yet."""
    pid = None
    for _ in range(25):
        pid = "P-" + "".join(secrets.choice(_ID_ALPHABET) for _ in range(6))
        if not db.user_exists(pid):
            break
    return pid


def _intro_context(default_name=None, preselected_model=None, error=None):
    return dict(
        features=FEATURES, descriptions=PARAM_DESCRIPTIONS, feature_labels=FEATURE_LABELS,
        value_suffix=features.value_suffixes(), example=EXAMPLE_PAIR, n_pairs=PART1_N, n_part2=PART2_N,
        default_name=default_name if default_name is not None else _new_participant_id(),
        preselected_model=preselected_model, error=error,
        allow_model_choice=ALLOW_MODEL_CHOICE, model_choices=MODEL_CHOICES,
        selected_model=preselected_model if preselected_model in dict(MODEL_CHOICES) else "",
    )


@app.route("/intro")
def intro():
    return render_template("start.html", **_intro_context(preselected_model=_requested_model()))


@app.route("/start", methods=["POST"])
def do_start():
    name = (request.form.get("username") or "").strip()
    chosen = (request.form.get("model_type") or "").strip()
    if len(name) < 2:
        return render_template("start.html", **_intro_context(
            default_name=name, preselected_model=chosen, error="Enter at least 2 characters to continue."))
    if ALLOW_MODEL_CHOICE and chosen in MODEL_TYPES:
        model_type = chosen                       # picked on the intro page (testing): bypasses the rotation
    else:
        model_type = db.assign_next_condition(ROTATION_SEQUENCE)
    session["username"] = name
    session["model_type"] = model_type
    db.set_model_type(name, model_type)
    # One counterbalanced factor order for this participant, used everywhere they see the factors.
    session["feature_order"] = feature_order.for_user(name)

    if model_type == "control":
        # Control never interacts with a model mid-study, but under the
        # symmetric end-of-study design it still sees one, read-only, at the
        # very end — assigned at random now so it's fixed for the session.
        display_type = random.choice(DISPLAYABLE_MODEL_TYPES)
        db.set_display_model_type(name, display_type)
        session["display_model_type"] = display_type

    users, rec = get_user_record()
    if "part1_scenarios" not in rec:
        rec["part1_scenarios"] = shuffle_scenarios(generate_scenarios(PART1_N))
        rec["part1"] = []
        rec["part1_index"] = 0
    if "part2_scenarios" not in rec:
        # Control arm never sees a model, so instead of the short "does the
        # model still match you" check-in, it gets extra scenarios here.
        n2 = CONTROL_EXTRA_N if model_type == "control" else PART2_N
        rec["part2_scenarios"] = shuffle_scenarios(generate_scenarios(n2))
        rec["part2"] = []
        rec["part2_index"] = 0
    db.save_user_record(name, rec)

    return redirect(url_for("questionnaire", part=1))


@app.route("/questionnaire/<int:part>")
def questionnaire(part):
    guard = _require_user()
    if guard:
        return guard
    users, rec = get_user_record()
    scenarios = rec.get(f"part{part}_scenarios", [])
    idx = rec.get(f"part{part}_index", 0)
    n_total = len(scenarios)

    is_control = _model_type() == "control"
    if part == 2:
        _lock_model()           # Part 2 tests a model that is already fixed

    if idx >= n_total:
        if part == 1:
            return redirect(url_for("control_transition") if is_control else url_for("results"))
        # Both arms reach /final now — control just hasn't edited anything,
        # so it always shows the freshly-trained, unedited model (see
        # DISPLAYABLE_MODEL_TYPES / _display_model_type()).
        return redirect(url_for("final"))

    heading = "Which patient should receive the kidney?"
    if part == 1:
        subheading = None
    elif is_control:
        subheading = "Here are some more pairs in the same format — just keep choosing as you have been."
    else:
        subheading = (
            "Your model is now locked in. These last pairs test how well it predicts "
            "your choices on cases it has never seen — just choose as you naturally would."
        )
    return render_template(
        "questionnaire.html",
        part=part, idx=idx, n_total=n_total,
        sc=scenarios[idx], features=_feature_order(),
        feature_labels=FEATURE_LABELS, descriptions=PARAM_DESCRIPTIONS, value_suffix=features.value_suffixes(),
        heading=heading, subheading=subheading,
    )


@app.route("/questionnaire/<int:part>/answer", methods=["POST"])
def answer(part):
    guard = _require_user()
    if guard:
        return guard
    users, rec = get_user_record()
    idx = rec.get(f"part{part}_index", 0)
    scenarios = rec.get(f"part{part}_scenarios", [])
    choice = request.form.get("choice")
    if choice in ("A", "B") and idx < len(scenarios):
        record_decision(f"part{part}", choice, idx, scenarios,
                        csv_suffix="responses" if part == 1 else "survey_responses")
    return redirect(url_for("questionnaire", part=part))


@app.route("/part2")
def part2_intro():
    guard = _require_user()
    if guard:
        return guard
    _lock_model()
    return redirect(url_for("questionnaire", part=2))


@app.route("/control/transition")
def control_transition():
    """
    Control's stand-in for the treatment arms' /results — no model is shown,
    just an acknowledgement, so the two experiences feel structurally similar
    even though nothing is displayed here.
    """
    guard = _require_user()
    if guard:
        return guard
    _lock_model()
    return render_template("control_transition.html")



@app.route("/survey", methods=["GET", "POST"])
def survey():
    """End-of-study questionnaire — same questions for every arm, except the
    'which experiences impacted you' block, which only lists what that arm
    actually had the chance to do."""
    guard = _require_user()
    if guard:
        return guard
    arm = "control" if _model_type() == "control" else "treatment"
    spec = survey_spec.build_survey(arm)
    if request.method == "POST":
        answers = survey_spec.collect_answers(spec, request.form)
        answers["_arm"] = arm
        answers["_model_type"] = _model_type()
        answers["_display_model_type"] = _display_model_type()
        frozen = db.get_frozen_model(session["username"]) or {}
        answers["_model_edited"] = frozen.get("edited")
        db.set_survey_answers(session["username"], answers)
        db.log_event(session["username"], "survey_submitted", {"arm": arm})
        return redirect(url_for("done"))
    return render_template("survey.html", spec=spec, existing=db.get_survey_answers(session["username"]) or {})

@app.route("/done")
def done():
    """Terminal page for the control arm — no model to show, just a thank-you."""
    guard = _require_user()
    if guard:
        return guard
    return render_template("done.html")


# ── Model-section dispatch routes ─────────────────────────────────────────────
# Each route inspects the session model type and delegates to the appropriate
# section handler. No section-specific logic lives in this file.

@app.route("/results")
def results():
    guard = _require_user()
    if guard:
        return guard
    mt = _model_type()
    if mt == "control":
        return redirect(url_for("control_transition"))
    if _model_locked():
        return redirect(url_for("questionnaire", part=2))
    if mt == "twostage_v3":
        return fl_handlers.results_view_v3()
    if mt == "twostage_v2":
        return fl_handlers.results_view_v2()
    if mt == "twostage":
        return fl_handlers.results_view()
    return dt_handlers.results_view()


@app.route("/final")
def final():
    guard = _require_user()
    if guard:
        return guard
    # Everyone ends on the same kind of page: the model they were locked into
    # (edited for treatment arms, unedited for control) and how it did on the
    # Part-2 hold-out. Nothing is retrained here.
    _lock_model()
    dmt = _display_model_type()
    if dmt == "twostage_v3":
        return fl_handlers.final_view_v3()
    if dmt == "twostage_v2":
        return fl_handlers.final_view_v2()
    if dmt == "twostage":
        return fl_handlers.final_view()
    return dt_handlers.final_view()


@app.route("/results/rate", methods=["POST"])
def rate():
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401
    payload = request.get_json(force=True, silent=True) or {}
    score = payload.get("score")
    if not isinstance(score, int) or not (1 <= score <= 7):
        return jsonify({"error": "invalid score"}), 400
    users, rec = get_user_record()
    rec["alignment_score"] = score
    db.save_user_record(session["username"], rec)
    return jsonify({"ok": True})


@app.route("/edit/apply", methods=["POST"])
def apply_edit():
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401
    if _model_locked():
        return jsonify({"error": "Your model is locked in and can't be changed."}), 409
    payload = request.get_json(force=True, silent=True) or {}
    username = session["username"]
    if _model_type() in ("twostage", "twostage_v2", "twostage_v3"):
        data, code = fl_handlers.apply_edit_handler(username, payload)
    else:
        data, code = dt_handlers.apply_edit_handler(username, payload)
    return jsonify(data), code


@app.route("/edit/reset", methods=["POST"])
def reset_edit():
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401
    if _model_locked():
        return jsonify({"error": "Your model is locked in and can't be changed."}), 409
    username = session["username"]
    db.delete_fft_override(username)
    dt_handlers.clear_cache()
    version = db.bump_model_version(username)
    db.log_event(username, "model_reset", {"model_version": version})
    return jsonify({"ok": True, "redirect": url_for("results")})


@app.route("/scenario/new", methods=["POST"])
def new_scenario():
    """Generate a fresh scenario and open a trial row for it."""
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401

    username = session["username"]
    users, rec = get_user_record()

    seen = db.seen_pairs(username)
    for part in (1, 2):
        for sc in rec.get(f"part{part}_scenarios", []):
            seen.add(_pair_key(sc))

    previous = db.list_trials(username, answered_only=False)
    recent = [{"A": t["A"], "B": t["B"]} for t in previous[-3:]]

    scenario = generate_distinct_scenario(seen, recent=recent)
    version = db.get_model_version(username)
    trial_id = db.create_trial(username, version, scenario, datetime.now().isoformat())
    db.log_event(username, "scenario_generated",
                 {"trial_id": trial_id, "model_version": version})

    return jsonify({
        "ok": True,
        "trial_id": trial_id,
        "scenario": scenario,
        "model_version": version,
        "index": len(db.list_trials(username, model_version=version)) + 1,
    })


@app.route("/scenario/answer", methods=["POST"])
def answer_scenario():
    """Record the participant's pick, run the model, compare, return result."""
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401

    payload = request.get_json(force=True, silent=True) or {}
    username = session["username"]
    users, rec = get_user_record()

    data, code = dt_handlers.answer_scenario_handler(payload, username, rec)
    return jsonify(data), code


@app.route("/scenario/feedback", methods=["POST"])
def scenario_feedback():
    """Store participant's reasoning when they disagreed with the model."""
    guard = _require_user()
    if guard:
        return jsonify({"error": "not logged in"}), 401

    payload = request.get_json(force=True, silent=True) or {}
    trial_id = payload.get("trial_id")
    reasoning = (payload.get("reasoning") or "").strip()
    if trial_id is None:
        return jsonify({"error": "missing scenario"}), 400

    username = session["username"]
    if not db.get_trial(trial_id, username):
        return jsonify({"error": "unknown scenario"}), 404

    db.record_trial_reasoning(trial_id, username, reasoning[:4000])
    db.log_event(username, "reasoning_recorded",
                 {"trial_id": trial_id, "length": len(reasoning)})
    return jsonify({"ok": True})


@app.route("/review")
def review():
    guard = _require_user()
    if guard:
        return guard
    return dt_handlers.review_view()


@app.route("/log", methods=["POST"])
def log_event():
    if "username" not in session:
        return jsonify({"ok": False}), 401
    payload = request.get_json(force=True, silent=True) or {}
    name = payload.get("event")
    if name:
        db.log_event(session["username"], name, payload.get("detail"))
    return jsonify({"ok": True})


@app.route("/tutorial/seen", methods=["POST"])
def tutorial_seen():
    if "username" not in session:
        return jsonify({"ok": False}), 401
    payload = request.get_json(force=True, silent=True) or {}
    db.log_event(session["username"], "tutorial_dismissed",
                 {"mode": payload.get("mode"), "via": payload.get("via"),
                  "duration_ms": payload.get("duration_ms")})
    return jsonify({"ok": True})


# ── Admin panel ───────────────────────────────────────────────────────────────

@app.route("/admin")
@_admin_required
def admin_panel():
    idx = db.get_rotation_index()
    override = db.get_rotation_override()
    next_condition = override if override else ROTATION_SEQUENCE[idx % len(ROTATION_SEQUENCE)]
    participants = db.list_all_participants()
    return render_template(
        "admin.html",
        rotation_index=idx,
        override=override,
        next_condition=next_condition,
        participants=participants,
        rotation_sequence=ROTATION_SEQUENCE,
        condition_labels=CONDITION_LABELS,
    )


@app.route("/admin/set-override", methods=["POST"])
@_admin_required
def admin_set_override():
    condition = request.form.get("condition")
    if condition in ROTATION_SEQUENCE:
        db.set_rotation_override(condition)
    return redirect(url_for("admin_panel"))


@app.route("/admin/clear-override", methods=["POST"])
@_admin_required
def admin_clear_override():
    db.clear_rotation_override()
    return redirect(url_for("admin_panel"))


@app.route("/admin/set-counter", methods=["POST"])
@_admin_required
def admin_set_counter():
    try:
        n = int(request.form.get("counter", 0))
        if n >= 0:
            db.set_rotation_index(n)
    except (ValueError, TypeError):
        pass
    return redirect(url_for("admin_panel"))


@app.route("/admin/participants")
@_admin_required
def admin_participants():
    return jsonify(db.list_all_participants())


@app.route("/admin/analytics-data")
@_admin_required
def admin_analytics_data():
    return jsonify({
        "accuracy_by_condition": db.analytics_accuracy_by_condition(),
        "participants":          db.analytics_participants(),
        "funnel":                db.analytics_funnel(),
        "edit_types":            db.analytics_edit_types(),
        "part2_accuracy":        db.analytics_part2_accuracy(),
    })


def _build_participant_summary_csv(conn, stamp):
    """Return a CSV string with one row per participant (adapted from scripts/export_data.py)."""
    import json as _json
    events = {}
    for r in conn.execute("SELECT username, timestamp, event FROM ui_events ORDER BY id"):
        events.setdefault(r["username"], []).append((r["timestamp"], r["event"]))

    def _secs(a, b):
        try:
            return round((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds(), 1)
        except Exception:
            return None

    rows, survey_cols = [], []
    for u in conn.execute("SELECT * FROM users ORDER BY username"):
        keys = u.keys()
        get = lambda k, _u=u: _u[k] if k in keys else None
        frozen = _json.loads(get("frozen_model_json")) if get("frozen_model_json") else {}
        survey = _json.loads(get("survey_json")) if get("survey_json") else {}
        ev = events.get(u["username"], [])
        count = lambda e, _ev=ev: sum(1 for _, x in _ev if x == e)
        first = lambda e, _ev=ev: next((t for t, x in _ev if x == e), None)
        hold = frozen.get("holdout", {})
        fo = get("feature_order")
        row = {
            "username": u["username"],
            "model_type": get("model_type"),
            "display_model_type": get("display_model_type"),
            "feature_order": " > ".join(_json.loads(fo)) if fo else None,
            "arm": frozen.get("arm"),
            "alignment_score": get("alignment_score"),
            "model_edited": frozen.get("edited"),
            "edits_applied": frozen.get("edit_count"),
            "n_part1": frozen.get("n_part1"),
            "part1_matches_before_edit": frozen.get("matches_before_edit"),
            "part1_matches_at_lock": frozen.get("matches_at_lock"),
            "holdout_n": hold.get("n"),
            "holdout_matches": hold.get("matches"),
            "holdout_matches_if_unedited": hold.get("matches_if_unedited"),
            "model_edit_events": count("model_edit"),
            "test_model_opened": count("test_model_opened"),
            "cases_viewed": count("case_viewed"),
            "custom_scenarios_tried": count("custom_scenario_tried"),
            "results_viewed_at": first("results_viewed"),
            "model_locked_at": first("model_locked"),
            "final_viewed_at": first("final_viewed"),
            "survey_submitted_at": first("survey_submitted"),
        }
        row["secs_on_model_screen"] = _secs(row["results_viewed_at"], row["model_locked_at"]) if row["results_viewed_at"] else None
        row["secs_locked_to_final"] = _secs(row["model_locked_at"], row["final_viewed_at"])
        for k, v in survey.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    row[f"survey_{k}__{kk}"] = vv
                    survey_cols.append(f"survey_{k}__{kk}")
            else:
                row[f"survey_{k}"] = v
                survey_cols.append(f"survey_{k}")
        rows.append(row)

    if not rows:
        return ""
    base_cols = [k for k in rows[0] if not k.startswith("survey_")]
    cols = base_cols + sorted(set(survey_cols))
    sbuf = io.StringIO()
    w = _csv.DictWriter(sbuf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return sbuf.getvalue()


@app.route("/admin/export-csv")
@_admin_required
def admin_export_csv():
    """Download all tables as a timestamped zip of CSV files."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conn = _sqlite3.connect(f"file:{db.DB_PATH}?mode=ro", uri=True)
    conn.row_factory = _sqlite3.Row
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for table in tables:
            table_rows = conn.execute(f"SELECT * FROM [{table}]").fetchall()
            sbuf = io.StringIO()
            w = _csv.writer(sbuf)
            if table_rows:
                w.writerow(table_rows[0].keys())
                w.writerows(table_rows)
            zf.writestr(f"{table}_{stamp}.csv", sbuf.getvalue())
        summary = _build_participant_summary_csv(conn, stamp)
        if summary:
            zf.writestr(f"participant_summary_{stamp}.csv", summary)
    conn.close()
    buf.seek(0)
    return Response(
        buf,
        mimetype="application/zip",
        headers={"Content-Disposition": f"attachment; filename=study_data_{stamp}.zip"},
    )


@app.route("/admin/download-db")
@_admin_required
def admin_download_db():
    """Download the raw SQLite database file."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(
        db.DB_PATH,
        as_attachment=True,
        download_name=f"portal_{stamp}.db",
        mimetype="application/x-sqlite3",
    )


if __name__ == "__main__":
    app.run(debug=True)