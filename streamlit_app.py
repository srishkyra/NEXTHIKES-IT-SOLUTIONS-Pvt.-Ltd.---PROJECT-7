"""Disaster Tweet Classifier: the public Streamlit app (Section 12.9).

The page is a front end over the Flask service verified in 12.3 to 12.7: every answer comes from the same routes
(/predict, /predict_batch, /health, /about), called inside this process, and the service refuses to start unless the
model file has the pinned hash. Each answer is also written as one JSON line in a hidden block, which the browser
smoke test reads (scripts/streamlit_smoke.py). Pictures are served from ./static (enableStaticServing).
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
PINNED_ARTIFACT_SHA256 = "c2ae32936e16176e7d44838c5702bc99548938e45bf5f4646cf9d2a25071c62f"
REPO_URL = "https://github.com/srishkyra/NEXTHIKES-IT-SOLUTIONS-Pvt.-Ltd.---PROJECT-7"
IMG = "app/static/"
for key, value in {
    "TWEETCLF_MODEL_DIR": str(ROOT / "models" / "serving"),
    "TWEETCLF_RESULTS_PATH": str(ROOT / "reports" / "results.json"),
    "TWEETCLF_EXPECTED_SHA256": PINNED_ARTIFACT_SHA256,
    # every visitor reaches the service through this one process; Community Cloud limits the app's resources itself
    "TWEETCLF_RATE_LIMIT": "off",
    "TWEETCLF_BATCH_RATE_LIMIT": "off",
}.items():
    os.environ.setdefault(key, value)

# the project palette (notebook 1, Section 2): aspen gold marks the disaster class, alpine blue the non-disaster class
PALETTE = {
    "deep_pine": "#192216",
    "forest": "#394529",
    "moss": "#61622D",
    "olive_gold": "#908937",
    "aspen_gold": "#C8B143",
    "cloud_cream": "#D6CDC0",
    "stone_taupe": "#A69F88",
    "slate_teal": "#687978",
    "deep_lake": "#385E79",
    "alpine_blue": "#407BA0",
    "sky_blue": "#6D99B6",
    "mist_grey": "#A7B3BB",
}
DISASTER, SAFE = PALETTE["aspen_gold"], PALETTE["alpine_blue"]
GOLD_RGB, BLUE_RGB = (200, 177, 67), (64, 123, 160)
# (card title, tweet, picture, which part of the picture to show)
GALLERY = {
    "🚨 Clear disasters": [
        ("Flash flood", "Flash flood warning: the river has burst its banks, residents on Main St told to evacuate now", "flood.jpg", "center"),
        ("Forest fire", "Forest fire near La Ronge Sask. Canada", "wildfire.jpg", "center"),
        ("Earthquake", "7.1 magnitude earthquake hits off the coast, tsunami alert issued for nearby islands", "earthquake.jpg", "center"),
        ("Cyclone", "Cyclone makes landfall tonight, power lines down and roofs torn off across the coast", "storm.jpg", "center"),
    ],
    "🎭 Figurative": [
        ("'Album is fire'", "This new album is straight fire, been on repeat all day", "fig_album.jpg", "center"),
        ("'Bombed my exam'", "I totally bombed my maths exam, my GPA is officially a disaster zone", "fig_exam.jpg", "center"),
        ("'Stadium ablaze'", "The crowd went wild tonight, the whole stadium was ablaze!", "figurative.jpg", "center"),
        ("'Train wreck inbox'", "My inbox after the holidays is a complete train wreck", "fig_inbox.jpg", "center"),
    ],
    "🤔 Tricky": [
        ("Storm on the porch", "Watching the storm roll in from the porch, the sky looks wild", "tricky.jpg", "center"),
        ("Thoughts with victims", "Our thoughts are with everyone affected by the hurricane", "tricky_candles.jpg", "center"),
        ("'Send help'", "Survived the Monday meeting, barely. Send help", "tricky_office.jpg", "center"),
        ("Smoke, no details", "Breaking: smoke seen near the old factory, no word yet on what is burning", "tricky_smoke.jpg", "center"),
    ],
}

st.set_page_config(page_title="Disaster Tweet Classifier · NextHikes", page_icon="🌲", layout="wide")

CSS = Template("""
<style>
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"] {display: none !important;}
.block-container {padding-top: 3.4rem; padding-bottom: 1rem; max-width: 1240px;}
.hero {position: relative; overflow: hidden; color: #fff; border-radius: 18px; min-height: 240px; padding: 28px 32px;
       margin-bottom: 12px; box-shadow: 0 6px 22px rgba(25,34,22,.22);
       background: linear-gradient(90deg, rgba(25,34,22,.93) 0%, rgba(25,34,22,.80) 40%, rgba(25,34,22,.25) 75%, rgba(25,34,22,.05) 100%),
                   url("app/static/hero.jpg") center / cover no-repeat;}
.hero .kicker {text-transform: uppercase; letter-spacing: .14em; font-size: .76rem; color: $cloud_cream;}
.hero .title {font-size: 2.3rem; font-weight: 800; margin: 4px 0 6px 0; color: #fff; line-height: 1.15;}
.hero .lead {font-size: 1rem; color: #EEF2F4; max-width: 560px;}
.hero .chips span {display: inline-block; margin: 12px 8px 0 0; padding: 4px 12px; border-radius: 999px;
                   background: rgba(255,255,255,.18); backdrop-filter: blur(2px); font-size: .8rem;}
.section-title {font-size: 1.08rem; font-weight: 720; color: $deep_pine; margin: 8px 0 6px 0;}
.muted {color: $slate_teal; font-size: .88rem;}
.card {background: #fff; border-radius: 14px; overflow: hidden; box-shadow: 0 3px 12px rgba(25,34,22,.10); margin-bottom: 6px;}
.card img {width: 100%; height: 130px; object-fit: cover; display: block; transform: scale(1.04);}
.card .cap {padding: 9px 12px 10px 12px;}
.card .cap b {display: block; font-size: .93rem; color: $deep_pine; margin-bottom: 2px;}
.card .cap span {display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
                 font-size: .8rem; color: $slate_teal; min-height: 2.5em;}
.banner {display: flex; align-items: stretch; flex-wrap: wrap; border-radius: 16px; overflow: hidden; margin: 10px 0 4px 0;
         box-shadow: 0 6px 18px rgba(25,34,22,.16);}
.banner .b-img {flex: 0 0 200px; min-height: 130px; background-size: cover; background-position: center;}
.banner .b-body {flex: 1 1 320px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px; padding: 18px 24px;}
.banner .b-label {font-size: 2rem; font-weight: 820; line-height: 1.1;}
.banner .b-sub {font-size: .9rem; margin-top: 6px; max-width: 620px; opacity: .95;}
.banner .b-prob {font-size: 2.7rem; font-weight: 820; text-align: right; line-height: 1;}
.banner .b-cap {font-size: .78rem; text-align: right; opacity: .9;}
.banner.compact .b-img {flex-basis: 120px; min-height: 100px;}
.banner.compact .b-label {font-size: 1.3rem;}
.banner.compact .b-prob {font-size: 1.9rem;}
.badge {display: inline-block; margin-left: 10px; padding: 3px 10px; border-radius: 999px; background: rgba(255,255,255,.35);
        font-size: .8rem; font-weight: 700; vertical-align: middle;}
.gauge {position: relative; height: 14px; border-radius: 999px; background: $cloud_cream; overflow: hidden; margin: 10px 0 3px 0;}
.gauge .fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: linear-gradient(90deg, $alpine_blue, $aspen_gold);}
.gauge .band {position: absolute; top: 0; bottom: 0; background: repeating-linear-gradient(45deg, rgba(25,34,22,.18) 0 6px, transparent 6px 12px);}
.gauge .thr {position: absolute; top: 0; bottom: 0; width: 3px; background: $deep_pine;}
.gauge-scale {display: flex; justify-content: space-between; font-size: .74rem; color: $slate_teal; margin-bottom: 6px;}
.tweet {background: #fff; border-radius: 12px; padding: 12px 16px; line-height: 2.05; font-size: 1.02rem; box-shadow: 0 2px 10px rgba(25,34,22,.07);
        overflow-wrap: anywhere;}
.tok {padding: 2px 4px; border-radius: 5px;}
.legend {font-size: .78rem; color: $slate_teal; margin-top: 6px;}
.legend .sw {display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin: 0 4px 0 10px;}
.pipe {display: flex; align-items: stretch; gap: 6px; flex-wrap: wrap; margin: 6px 0 12px 0;}
.pipe .step {flex: 1 1 140px; background: #fff; border-radius: 12px; padding: 10px 12px; border-top: 4px solid $deep_lake;
             box-shadow: 0 2px 10px rgba(25,34,22,.07);}
.pipe .s-i {font-size: 1.3rem;}
.pipe .s-t {font-weight: 720; font-size: .9rem; color: $deep_pine;}
.pipe .s-d {font-size: .78rem; color: $slate_teal;}
.pipe .arrow {align-self: center; color: $stone_taupe; font-size: 1.3rem;}
.footer {margin-top: 26px; padding: 14px 4px; border-top: 1px solid $cloud_cream; color: $slate_teal; font-size: .84rem; text-align: center;}
.footer a {color: $deep_lake;}
section[data-testid="stSidebar"] {background: #EFEBE4;}
.stTabs [data-baseweb="tab"] {font-weight: 650; font-size: .98rem;}
.stButton button {border-radius: 999px;}
div[data-testid="stMetric"] {background: #fff; border-radius: 14px; padding: 10px 14px; box-shadow: 0 2px 10px rgba(25,34,22,.07);}
[class*="st-key-machine"] {display: none !important;}
@media (max-width: 760px) {
  .hero {padding: 20px; min-height: 200px;}
  .hero .title {font-size: 1.7rem;}
  .banner .b-img {flex-basis: 100%; min-height: 120px;}
  .banner .b-prob, .banner .b-cap {text-align: left;}
}
</style>
""").substitute(PALETTE)
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def service_app() -> Any:
    from tweetclf.app.wsgi import app  # loads the model once and verifies its hash

    return app


def short_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def machine(kind: str, **payload: Any) -> None:
    """One JSON line per answer, hidden from view, read by the browser smoke test."""
    with st.container(key=f"machine_{kind}"):
        st.code(json.dumps({"kind": kind, **payload}, sort_keys=True, default=str), language="json")


def is_disaster(label: Any) -> bool:
    return str(label).strip().lower() in ("1", "true", "disaster")


def find_band(decision: Any) -> tuple[float, float] | None:
    """The uncertainty band from the /about decision block, whatever its exact layout."""
    if not isinstance(decision, dict):
        return None
    for name in ("band", "uncertainty_band", "uncertain_band", "abstain_band"):
        value = decision.get(name)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(value[0]), float(value[1])
        if isinstance(value, dict):
            lo = next((value[k] for k in ("low", "lower", "lo", "min", "from") if k in value), None)
            hi = next((value[k] for k in ("high", "upper", "hi", "max", "to") if k in value), None)
            if lo is not None and hi is not None:
                return float(lo), float(hi)
    lo = next((decision[k] for k in ("band_low", "band_lower", "lower") if k in decision), None)
    hi = next((decision[k] for k in ("band_high", "band_upper", "upper") if k in decision), None)
    return (float(lo), float(hi)) if lo is not None and hi is not None else None


def score(client: Any, text: str) -> tuple[int, dict[str, Any], bool]:
    response = client.post("/predict", json={"text": text})
    answer = response.get_json(silent=True) or {}
    return response.status_code, answer, response.status_code == 200 and isinstance(answer.get("probability"), (int, float))


def judge(answer: dict[str, Any]) -> tuple[float, bool, bool]:
    p = float(answer["probability"])
    flag = next((answer[k] for k in ("uncertain", "in_band", "in_uncertainty_band", "abstain") if isinstance(answer.get(k), bool)), None)
    unsure = flag if flag is not None else (band is not None and band[0] <= p <= band[1])
    return p, is_disaster(answer.get("label")), bool(unsure)


def banner(p: float, disaster: bool, unsure: bool, compact: bool = False) -> str:
    if disaster:
        background, colour, label, picture = (
            f"linear-gradient(110deg, {DISASTER}, {PALETTE['olive_gold']})",
            PALETTE["deep_pine"],
            "🚨 Real disaster",
            "hero.jpg",
        )
    else:
        background, colour, label, picture = f"linear-gradient(110deg, {SAFE}, {PALETTE['deep_lake']})", "#FFFFFF", "✅ Not a disaster", "safe.jpg"
    badge = '<span class="badge">⚠️ Unsure</span>' if unsure else ""
    if unsure and band:
        note = f"Inside the uncertainty band ({band[0]:.0%} to {band[1]:.0%}): the model could go either way, so a person should check this tweet."
    elif band:
        note = f"Outside the uncertainty band ({band[0]:.0%} to {band[1]:.0%}): a clear call."
    else:
        note = f"Above the decision threshold of {threshold:.2f} a tweet is classed as a real disaster."
    return (
        f'<div class="banner{" compact" if compact else ""}" style="background:{background}; color:{colour};">'
        f'<div class="b-img" style="background-image:url(\'{IMG}{picture}\')"></div>'
        f'<div class="b-body"><div><div class="b-label">{label}{badge}</div><div class="b-sub">{note}</div></div>'
        f'<div><div class="b-prob">{p:.0%}</div><div class="b-cap">probability of a real disaster</div></div></div></div>'
    )


def gauge(p: float) -> str:
    band_html = f'<div class="band" style="left:{band[0] * 100:.1f}%; width:{(band[1] - band[0]) * 100:.1f}%"></div>' if band else ""
    return (
        f'<div class="gauge"><div class="fill" style="width:{p * 100:.1f}%"></div>{band_html}'
        f'<div class="thr" style="left:{threshold * 100:.1f}%"></div></div>'
        f'<div class="gauge-scale"><span>0%</span><span>threshold {threshold:.2f}' + (" · hatched: unsure" if band else "") + "</span><span>100%</span></div>"
    )


def word_key(token: str) -> str:
    return token.lower().strip(".,!?;:\"'()[]")


def word_effects(client: Any, text: str, p_full: float) -> dict[str, tuple[str, float]]:
    """Remove each word in turn and score the tweet again with the same model: the change, in percentage points."""
    tokens = text.split()
    effects: dict[str, tuple[str, float]] = {}
    if len(tokens) < 2 or len(tokens) > 60:
        return effects
    for i, token in enumerate(tokens):
        key = word_key(token)
        if not key or key in effects:
            continue
        status, answer, ok = score(client, " ".join(tokens[:i] + tokens[i + 1 :]))
        if ok:
            effects[key] = (token, (p_full - float(answer["probability"])) * 100)
    return effects


def highlight(text: str, effects: dict[str, tuple[str, float]]) -> str:
    strongest = max((abs(v[1]) for v in effects.values()), default=0.0)
    parts = []
    for token in text.split():
        points = effects.get(word_key(token), ("", 0.0))[1]
        alpha = min(abs(points) / strongest, 1.0) * 0.85 if strongest > 0 else 0.0
        r, g, b = GOLD_RGB if points > 0 else BLUE_RGB
        parts.append(f'<span class="tok" style="background:rgba({r},{g},{b},{alpha:.2f})" title="{points:+.1f} points">{html.escape(token)}</span>')
    return " ".join(parts)


def use_example(tweet: str) -> None:
    st.session_state["tweet"] = tweet
    st.session_state["run_example"] = True


def clear_history() -> None:
    st.session_state["history"] = []


try:
    app = service_app()
except Exception as error:  # a wrong or damaged model file must stop the page, visibly
    st.error(f"The model could not be loaded safely: {error}")
    st.stop()

health_response = app.test_client().get("/health")
health = health_response.get_json(silent=True) or {}
about = app.test_client().get("/about", headers={"Accept": "application/json"}).get_json(silent=True) or {}
decision = about.get("decision") or {}
threshold = float(decision.get("threshold", 0.5)) if isinstance(decision, dict) else 0.5
band = find_band(decision)
confusion = about.get("confusion") or {}
n_test = sum(int(v) for v in confusion.values()) if confusion else 0
healthy = health_response.status_code == 200 and health.get("status") == "ok"
st.session_state.setdefault("history", [])
st.session_state.setdefault("cmp_a", "The building is on fire, everyone get out now!")
st.session_state.setdefault("cmp_b", "This party is on fire, everyone get in here now!")

with st.sidebar:
    st.markdown("### 🌲 Model in use")
    if healthy:
        st.success("Service healthy · model verified")
    else:
        st.error(f"Service not ready ({health_response.status_code})")
    st.markdown(
        f"**Model** `{str(health.get('model_sha256', ''))[:12]}`  \n"
        f"**Model file** `{str(health.get('artifact_sha256', ''))[:12]}`  \n"
        f"**Matches the reported results:** {'yes' if health.get('model_matches_results') else 'no'}"
    )
    st.markdown("### How to use it")
    st.markdown(
        "1. Pick an example card or type a tweet, then press **Classify**.\n"
        f"2. Above **{threshold:.2f}** the tweet counts as a real disaster"
        + (f"; between **{band[0]:.2f}** and **{band[1]:.2f}** it is marked **unsure**." if band else ".")
        + "\n3. Gold words pushed towards *disaster*, blue words away from it.\n"
        "4. **Compare** two wordings, upload a **batch**, or download your **history**."
    )
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    machine(
        "health",
        status=health.get("status"),
        model_sha256=health.get("model_sha256"),
        artifact_sha256=health.get("artifact_sha256"),
        model_matches_results=health.get("model_matches_results"),
    )

chips = ["Calibrated logistic regression", f"Decision threshold {threshold:.2f}"]
if n_test:
    chips.append(f"Tested on {n_test:,} unseen tweets")
st.markdown(
    '<div class="hero"><div class="kicker">NextHikes IT Solutions · Project 7</div>'
    '<div class="title">Disaster Tweet Classifier</div>'
    '<div class="lead">Is a tweet reporting a real disaster, or just using the words? See the verdict, how sure the model is, '
    "and which words decided it.</div>"
    '<div class="chips">' + "".join(f"<span>{c}</span>" for c in chips) + "</div></div>",
    unsafe_allow_html=True,
)

tab_one, tab_compare, tab_batch, tab_history, tab_about = st.tabs(
    ["🔎 Classify a tweet", "⚖️ Compare two tweets", "📄 Batch (CSV)", "🕘 History", "📊 About the model"]
)

with tab_one:
    group = st.pills("Example type", list(GALLERY), default=list(GALLERY)[0], key="gallery", label_visibility="collapsed") or list(GALLERY)[0]
    for column, (title, tweet, picture, position) in zip(st.columns(4, gap="small"), GALLERY[group]):
        with column:
            st.markdown(
                f'<div class="card"><img src="{IMG}{picture}" style="object-position:{position}" alt="{html.escape(title)}">'
                f'<div class="cap"><b>{html.escape(title)}</b><span>{html.escape(tweet)}</span></div></div>',
                unsafe_allow_html=True,
            )
            st.button("Try it", on_click=use_example, args=(tweet,), key=f"example_{group}_{title}")
    with st.form("single"):
        st.text_area("Tweet text", key="tweet", height=90, placeholder="Type or paste a tweet here…")
        sent = st.form_submit_button("Classify", type="primary")
    run = sent or st.session_state.pop("run_example", False)
    text = str(st.session_state.get("tweet", ""))
    if run:
        client = app.test_client()
        status, answer, ok = score(client, text)
        if ok:
            p, disaster, unsure = judge(answer)
            st.markdown(banner(p, disaster, unsure) + gauge(p), unsafe_allow_html=True)
            try:
                effects = word_effects(client, text, p)
            except Exception:  # the explanation is a bonus; the verdict stands without it
                effects = {}
            left, right = st.columns([6, 5], gap="large")
            with left:
                st.markdown('<div class="section-title">The tweet, word by word</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="tweet">{highlight(text, effects)}</div>'
                    f'<div class="legend"><span class="sw" style="background:{DISASTER}"></span>pushed towards disaster'
                    f'<span class="sw" style="background:{SAFE}"></span>pushed away from it · stronger colour, bigger effect</div>',
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown('<div class="section-title">Which words decided it</div>', unsafe_allow_html=True)
                top = sorted(effects.values(), key=lambda item: -abs(item[1]))[:8]
                if not top:
                    st.caption("Too short or too long to explain word by word.")
                else:
                    words = pd.DataFrame(top, columns=["word", "points"])
                    words["direction"] = ["towards disaster" if v > 0 else "away from disaster" for v in words["points"]]
                    chart = (
                        alt.Chart(words)
                        .mark_bar(cornerRadius=4)
                        .encode(
                            x=alt.X("points:Q", title="Change in probability without the word (points)"),
                            y=alt.Y("word:N", sort=list(words["word"]), title=None),
                            color=alt.Color(
                                "direction:N",
                                scale=alt.Scale(domain=["towards disaster", "away from disaster"], range=[DISASTER, SAFE]),
                                legend=alt.Legend(orient="bottom", title=None),
                            ),
                            tooltip=["word", alt.Tooltip("points:Q", format="+.1f")],
                        )
                        .properties(height=30 * len(words) + 60)
                    )
                    st.altair_chart(chart)
            st.caption("Each word was removed in turn and the tweet scored again by the same model. This explains this one answer only.")
            st.session_state["history"].append(
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "tweet": text,
                    "verdict": "Real disaster" if disaster else "Not a disaster",
                    "probability": round(p, 4),
                    "unsure": unsure,
                }
            )
        else:
            st.error(f"The service did not classify this text ({status}): {answer.get('error', answer)}")
        machine("single", text_sha=short_sha(text.encode("utf-8")), http_status=status, **answer)

with tab_compare:
    st.markdown('<div class="section-title">Same words, different meaning?</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Type two versions of a tweet and see how the verdict and the probability change.</div>', unsafe_allow_html=True)
    with st.form("compare"):
        col_a, col_b = st.columns(2)
        col_a.text_area("Tweet A", key="cmp_a", height=90)
        col_b.text_area("Tweet B", key="cmp_b", height=90)
        go = st.form_submit_button("Compare", type="primary")
    if go:
        client = app.test_client()
        results = [score(client, str(st.session_state.get(k, ""))) for k in ("cmp_a", "cmp_b")]
        probabilities = []
        for column, name, (status, answer, ok) in zip(st.columns(2, gap="large"), ("A", "B"), results):
            with column:
                st.markdown(f'<div class="section-title">Tweet {name}</div>', unsafe_allow_html=True)
                if ok:
                    p, disaster, unsure = judge(answer)
                    probabilities.append(p)
                    st.markdown(banner(p, disaster, unsure, compact=True) + gauge(p), unsafe_allow_html=True)
                else:
                    st.error(f"Not classified ({status}): {answer.get('error', answer)}")
        if len(probabilities) == 2:
            delta = (probabilities[1] - probabilities[0]) * 100
            st.info(f"Tweet B is **{abs(delta):.1f} points {'more' if delta > 0 else 'less'}** likely to be a real disaster than tweet A.")

with tab_batch:
    st.markdown('<div class="section-title">Classify many tweets at once</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Upload a CSV file with one column named <code>text</code>. Each row gets a label and a probability.</div>', unsafe_allow_html=True
    )
    example_csv = pd.DataFrame({"text": [t for cards in GALLERY.values() for _, t, _, _ in cards]}).to_csv(index=False).encode("utf-8")
    st.download_button("Download an example file (12 tweets)", example_csv, file_name="example_tweets.csv", mime="text/csv")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        data = upload.getvalue()
        response = app.test_client().post("/predict_batch", data={"file": (io.BytesIO(data), upload.name)}, content_type="multipart/form-data")
        if response.status_code == 200:
            table = pd.read_csv(io.StringIO(response.data.decode("utf-8-sig")), keep_default_na=False)
            n_dis = int(sum(is_disaster(x) for x in table["label"])) if "label" in table.columns else 0
            c1, c2, c3 = st.columns(3)
            c1.metric("Tweets classified", f"{len(table):,}")
            c2.metric("Real disasters", f"{n_dis:,}")
            c3.metric("Share of disasters", f"{n_dis / len(table):.0%}" if len(table) else "–")
            if "probability" in table.columns and len(table):
                hist = (
                    alt.Chart(table)
                    .mark_bar(color=PALETTE["deep_lake"], opacity=0.85)
                    .encode(x=alt.X("probability:Q", bin=alt.Bin(maxbins=20), title="Probability of a real disaster"), y=alt.Y("count():Q", title="Tweets"))
                    .properties(height=200)
                )
                rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=PALETTE["deep_pine"], strokeDash=[5, 4], size=2).encode(x="t:Q")
                st.altair_chart(hist + rule)
            st.dataframe(table, hide_index=True)
            st.download_button("Download the predictions (CSV)", response.data, file_name="predictions.csv", mime="text/csv")
            labels = table["label"].tolist() if "label" in table.columns and len(table) <= 500 else None
            machine("batch", file_sha=short_sha(data), http_status=200, rows=len(table), labels=labels)
        else:
            problem = response.get_json(silent=True) or response.data.decode("utf-8", "replace")[:300]
            st.error(f"The file was not accepted ({response.status_code}): {problem}")
            machine("batch", file_sha=short_sha(data), http_status=response.status_code, error=problem)

with tab_history:
    history = st.session_state["history"]
    if not history:
        st.info("Tweets you classify during this visit appear here.")
    else:
        frame = pd.DataFrame(history[::-1])
        h1, h2, h3 = st.columns(3)
        h1.metric("Tweets classified", f"{len(frame):,}")
        h2.metric("Real disasters", f"{int((frame['verdict'] == 'Real disaster').sum()):,}")
        h3.metric("Marked unsure", f"{int(frame['unsure'].sum()):,}")
        st.dataframe(frame, hide_index=True)
        st.download_button("Download the history (CSV)", frame.to_csv(index=False).encode("utf-8"), file_name="classified_tweets.csv", mime="text/csv")
        st.button("Clear the history", on_click=clear_history)

with tab_about:
    st.markdown('<div class="section-title">How it works, in plain English</div>', unsafe_allow_html=True)
    st.markdown(
        "The model reads only the text of a tweet, as word and character patterns (TF-IDF), and turns them "
        "into **one number: the probability that the tweet reports a real disaster**. "
        f"Above **{threshold:.2f}** the tweet is labelled a disaster. "
        + (
            f"Close to that line, between **{band[0]:.2f}** and **{band[1]:.2f}**, the model could go either way, so those tweets are marked **unsure** for a person to check. "
            if band
            else ""
        )
        + "The threshold was fixed on validation data, and the model was then tested once on tweets it had never seen."
    )
    st.markdown(
        '<div class="pipe">'
        '<div class="step"><div class="s-i">🗂️</div><div class="s-t">Hand-labelled tweets</div><div class="s-d">5,436 to learn from · 1,360 sealed for the final test</div></div>'
        '<div class="arrow">➜</div>'
        '<div class="step"><div class="s-i">🧹</div><div class="s-t">Cleaning</div><div class="s-d">text normalised, duplicates and leaks checked</div></div>'
        '<div class="arrow">➜</div>'
        '<div class="step"><div class="s-i">🔤</div><div class="s-t">Features</div><div class="s-d">word TF-IDF and character 2- to 5-grams, 10,000 kept; sentiment, keyword, meta and embedding features were tested and dropped (§8.7)</div></div>'
        '<div class="arrow">➜</div>'
        '<div class="step"><div class="s-i">📈</div><div class="s-t">Model</div><div class="s-d">logistic regression (L2), chosen against the other models of Sections 9 and 10</div></div>'
        '<div class="arrow">➜</div>'
        f'<div class="step"><div class="s-i">🎯</div><div class="s-t">Calibration</div><div class="s-d">sigmoid-calibrated probabilities, threshold {threshold:.2f}</div></div>'
        '<div class="arrow">➜</div>'
        '<div class="step"><div class="s-i">🌐</div><div class="s-t">This app</div><div class="s-d">hash-pinned model, same answers as the tested service</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if confusion:
        tn, fp, fn, tp = (int(confusion.get(k, 0)) for k in ("tn", "fp", "fn", "tp"))
        accuracy = (tn + tp) / n_test if n_test else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        st.markdown(f'<div class="section-title">How it performs on {n_test:,} tweets it never saw</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy:.1%}")
        m2.metric("Precision (disaster)", f"{precision:.1%}")
        m3.metric("Recall (disaster)", f"{recall:.1%}")
        m4.metric("F1 (disaster)", f"{f1:.1%}")
        order = ["Not a disaster", "Real disaster"]
        cells = pd.DataFrame(
            [
                {"actual": "Not a disaster", "predicted": "Not a disaster", "count": tn},
                {"actual": "Not a disaster", "predicted": "Real disaster", "count": fp},
                {"actual": "Real disaster", "predicted": "Not a disaster", "count": fn},
                {"actual": "Real disaster", "predicted": "Real disaster", "count": tp},
            ]
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown('<div class="section-title">Confusion matrix</div>', unsafe_allow_html=True)
            base = alt.Chart(cells).encode(x=alt.X("predicted:N", sort=order, title="Predicted"), y=alt.Y("actual:N", sort=order, title="Actual"))
            heat = base.mark_rect(cornerRadius=8).encode(
                color=alt.Color("count:Q", scale=alt.Scale(range=[PALETTE["cloud_cream"], PALETTE["deep_lake"]]), legend=None)
            )
            numbers = base.mark_text(fontSize=24, fontWeight="bold").encode(
                text="count:Q", color=alt.condition(alt.datum.count > 300, alt.value("#FFFFFF"), alt.value(PALETTE["deep_pine"]))
            )
            st.altair_chart((heat + numbers).properties(height=300))
        with right:
            st.markdown('<div class="section-title">Scores</div>', unsafe_allow_html=True)
            scores = pd.DataFrame({"metric": ["Accuracy", "Precision", "Recall", "F1"], "value": [accuracy, precision, recall, f1]})
            bars = (
                alt.Chart(scores)
                .mark_bar(cornerRadius=5, color=PALETTE["deep_lake"])
                .encode(x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None), y=alt.Y("metric:N", sort=None, title=None))
            )
            labels_marks = bars.mark_text(align="left", dx=6, color=PALETTE["deep_pine"], fontWeight="bold").encode(text=alt.Text("value:Q", format=".1%"))
            st.altair_chart((bars + labels_marks).properties(height=300))
        st.markdown('<div class="section-title">What it gets wrong</div>', unsafe_allow_html=True)
        st.markdown(
            f"- **Missed disasters:** {fn} of {fn + tp} real-disaster tweets ({fn / (fn + tp):.0%}) were classed as *not a disaster*.\n"
            f"- **False alarms:** {fp} of {tn + fp} ordinary tweets ({fp / (tn + fp):.0%}) were flagged as a disaster.\n"
            "- The hardest tweets use disaster words in other senses, or mention a disaster without reporting one: try the "
            "**Figurative** and **Tricky** example cards on the first tab.\n"
            "- The full error analysis, by type of tweet, is in notebook 2, Section 11.7."
        )
    if about.get("limitations"):
        st.markdown('<div class="section-title">Limitations</div>', unsafe_allow_html=True)
        for item in about["limitations"]:
            st.markdown(f"- {item}")
    if about.get("metrics"):
        with st.expander("All metrics with their intervals"):
            try:
                st.dataframe(pd.DataFrame(about["metrics"]), hide_index=True)
            except ValueError:
                st.json(about["metrics"])
    machine("about", confusion=confusion, decision=decision, results_sha256=about.get("results_sha256"))

st.markdown(
    f'<div class="footer">Built by <b>Srishti Sharma</b> · NextHikes IT Solutions · Project 7 · '
    f'model <code>{str(health.get("model_sha256", ""))[:12]}</code> · <a href="{REPO_URL}" target="_blank">source on GitHub</a></div>',
    unsafe_allow_html=True,
)
