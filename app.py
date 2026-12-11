from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mental Health Signal",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

candidate_model_paths = [
    BASE_DIR / "models" / "mental_health_pipeline.joblib",
    BASE_DIR.parent / "models" / "mental_health_pipeline.joblib",
    Path(r"C:\Users\adity\OneDrive\Desktop\models\mental_health_pipeline.joblib"),
]
MODEL_PATH = next((p for p in candidate_model_paths if p.exists()), candidate_model_paths[0])

candidate_data_paths = [
    BASE_DIR / "Social_media_impact_on_life.csv",
    BASE_DIR / "data" / "Social_media_impact_on_life.csv",
    Path(r"C:\Users\adity\OneDrive\Desktop\internshipprojects\Social_media_impact_on_life.csv"),
]
DATA_PATH = next((p for p in candidate_data_paths if p.exists()), None)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        .stApp {
            background-color: #F4F6F4;
            color: #16221D;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 1.8rem;
            padding-bottom: 2.2rem;
        }
        [data-testid="stSidebar"] {
            display: none;
        }
        .eyebrow {
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #5A6B63;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .main-heading {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 2.3rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #13201A;
            margin: 0 0 0.3rem 0;
            line-height: 1.15;
        }
        .main-heading .serif-em {
            font-family: 'Instrument Serif', serif;
            font-style: italic;
            font-weight: 400;
            font-size: 2.5rem;
        }
        .sub-copy {
            font-size: 0.9rem;
            color: #5C6D65;
            margin-bottom: 1.4rem;
            line-height: 1.45;
        }
        .sec-label {
            font-size: 0.75rem;
            font-weight: 700;
            color: #1D5C46;
            margin: 0.8rem 0 0.5rem 0;
            padding-bottom: 0.25rem;
            border-bottom: 1px solid #EAEEEC;
        }
        .sec-label:first-child {
            margin-top: 0;
        }
        .field-hint {
            font-size: 0.68rem;
            color: #84938C;
            margin-top: -0.5rem;
            margin-bottom: 0.35rem;
        }
        div.stButton > button[kind="primary"] {
            background-color: #144A38;
            color: #111111;
            border: none;
            border-radius: 7px;
            padding: 0.55rem 1.25rem;
            font-weight: 600;
            font-size: 0.85rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0E3729;
            color: #111111;
        }
        .right-card-wrap [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, #16513D 0%, #0E382A 100%);
            border: none;
            border-radius: 16px;
            padding: 1.5rem 1.25rem;
            min-height: 530px;
        }
        .right-card-wrap, .right-card-wrap p, .right-card-wrap span, .right-card-wrap label {
            color: #111111;
        }
        .gauge-box {
            display: flex;
            justify-content: center;
            margin-top: 0.5rem;
        }
        .panel-heading {
            text-align: center;
            font-size: 1.05rem;
            font-weight: 600;
            color: #111111;
            margin: 0.6rem 0 0.25rem 0;
        }
        .panel-desc {
            text-align: center;
            font-size: 0.8rem;
            color: #144A38;
            line-height: 1.45;
            margin-bottom: 1rem;
        }
        .score-big {
            text-align: center;
            font-size: 2.2rem;
            font-weight: 700;
            color: #FF0000;
            margin-top: 0.4rem;
        }
        .score-sub {
            font-size: 0.95rem;
            font-weight: 400;
            color: #FF0000;
        }
        .status-tag {
            text-align: center;
            font-size: 0.8rem;
            font-weight: 600;
            color: #0E382A;
            background: rgba(20, 74, 56, 0.12);
            border-radius: 999px;
            padding: 0.28rem 0.8rem;
            width: fit-content;
            margin: 0.5rem auto 1rem auto;
        }
        .foot-note {
            font-size: 0.72rem;
            color: #6E7F77;
            margin-top: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline(path: Path):
    return joblib.load(path)


@st.cache_data
def load_dataset(path: Path | None):
    if path is not None and path.exists():
        return pd.read_csv(path)
    return None


def render_gauge(risk_prob: float | None):
    angle = -90.0 if risk_prob is None else (-90.0 + min(max(risk_prob, 0.0), 1.0) * 180.0)
    svg = (
        '<div class="gauge-box">'
        '<svg width="160" height="88" viewBox="0 0 160 88">'
        '<path d="M 16 78 A 64 64 0 0 1 144 78" fill="none" stroke="rgba(17,17,17,0.25)" stroke-width="7" stroke-linecap="round"/>'
        f'<line x1="80" y1="78" x2="80" y2="24" stroke="#0B2E22" stroke-width="2.5" stroke-linecap="round" transform="rotate({angle} 80 78)"/>'
        '<circle cx="80" cy="78" r="5" fill="#111111"/>'
        "</svg>"
        "</div>"
    )
    st.markdown(svg, unsafe_allow_html=True)


if not MODEL_PATH.exists():
    st.error(f"Model file nahi mili: {MODEL_PATH}")
    st.stop()

try:
    pipeline = load_pipeline(MODEL_PATH)
except Exception as exc:
    st.error(f"Model load karte waqt error aaya: {exc}")
    st.stop()

df = load_dataset(DATA_PATH)

platform_options = (
    sorted(df["Most_Used_Platform"].dropna().unique().tolist())
    if df is not None and "Most_Used_Platform" in df.columns
    else ["YouTube", "Instagram", "TikTok", "Facebook", "WhatsApp", "Twitter", "LinkedIn", "Snapchat"]
)

academic_options = (
    sorted(df["Academic_Level"].dropna().unique().tolist())
    if df is not None and "Academic_Level" in df.columns
    else ["Graduate", "Undergraduate", "High School"]
)

country_group_options = [
    "India", "Other", "USA", "Canada", "Australia", "UK", "Germany", "Rare_Country"
]

st.markdown('<p class="eyebrow">STUDENT WELLNESS ANALYTICS</p>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="main-heading">Mental Health <span class="serif-em">Signal</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-copy">A quick read on how habits, screen time, and stress are trending —<br>'
    "modeled from your daily rhythm, not a diagnosis.</p>",
    unsafe_allow_html=True,
)

form_col, panel_col = st.columns([1.45, 0.85], gap="large")

with form_col:
    with st.container(border=True):
        st.markdown('<p class="sec-label">01 Profile</p>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.number_input("Age", min_value=10, max_value=100, value=22, step=1)
            st.markdown('<p class="field-hint">10-100</p>', unsafe_allow_html=True)
        with p2:
            gender = st.selectbox("Gender", ["Male", "Female"], index=0)
        with p3:
            country_grouped = st.selectbox("Country", country_group_options, index=0)
            st.markdown('<p class="field-hint">Grouped region</p>', unsafe_allow_html=True)

        st.markdown('<p class="sec-label">02 Academic &amp; Digital Habits</p>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            acad_idx = academic_options.index("Graduate") if "Graduate" in academic_options else 0
            academic_level = st.selectbox("Academic level", academic_options, index=acad_idx)
        with d2:
            plat_idx = platform_options.index("YouTube") if "YouTube" in platform_options else 0
            platform = st.selectbox("Most-used platform", platform_options, index=plat_idx)

        d3, d4 = st.columns(2)
        with d3:
            affects_acad = st.selectbox("Affects academic performance", ["No", "Yes"], index=0)
        with d4:
            usage_hours = st.number_input(
                "Avg. daily screen time (hrs)",
                min_value=0.0,
                max_value=24.0,
                value=2.0,
                step=0.5,
            )

        st.markdown('<p class="sec-label">03 Lifestyle &amp; Stress</p>', unsafe_allow_html=True)
        l1, l2 = st.columns(2)
        with l1:
            sleep_hours = st.number_input(
                "Sleep / night (hrs)",
                min_value=0.0,
                max_value=16.0,
                value=6.0,
                step=0.5,
            )
        with l2:
            stress_level = st.select_slider(
                "Perceived stress level",
                options=["Low", "Medium", "High", "Very High"],
                value="Low",
            )

        submitted = st.button("Read my signal", type="primary")
        st.markdown(
            '<p class="foot-note">Educational screening demo only — not a medical or clinical diagnosis.</p>',
            unsafe_allow_html=True,
        )

with panel_col:
    st.markdown('<div class="right-card-wrap">', unsafe_allow_html=True)
    with st.container(border=True):
        if not submitted:
            render_gauge(None)
            st.markdown('<p class="panel-heading">Your score will appear here</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="panel-desc">Fill in the form and submit to generate a mental health signal from your habits.</p>',
                unsafe_allow_html=True,
            )
        else:
            input_df = pd.DataFrame(
                [
                    {
                        "Age": int(age),
                        "Gender": gender,
                        "Academic_Level": academic_level,
                        "Most_Used_Platform": platform,
                        "Affects_Academic_Performance": affects_acad,
                        "Avg_Daily_Usage_Hours": float(usage_hours),
                        "Sleep_Hours_Per_Night": float(sleep_hours),
                        "Country_Grouped": country_grouped,
                    }
                ]
            )

            prob = float(pipeline.predict_proba(input_df)[0, 1])
            score_10 = max(0.0, min(10.0, round((1.0 - prob) * 10.0, 1)))

            if prob >= 0.65:
                band = "Higher Risk Signal (below 6.0 pattern)"
            elif prob >= 0.40:
                band = "Moderate Watch Signal"
            else:
                band = "Lower Risk Signal (6.0 or above pattern)"

            render_gauge(prob)
            st.markdown('<p class="panel-heading">Signal Readout</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-desc">High-risk probability: <strong>{prob * 100:.1f}%</strong><br>Stress: {stress_level}</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="score-big">{score_10:.1f}<span class="score-sub">/10</span></p>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<p class="status-tag">{band}</p>', unsafe_allow_html=True)

            if st.button("Run another read"):
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)