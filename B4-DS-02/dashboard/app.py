
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text
import sys
from pathlib import Path

# Add the main project directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import engine

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CreditLens | Risk Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY = "#101827"
PANEL = "#172338"
CYAN = "#35D6E8"
VIOLET = "#9878FF"
MUTED = "#91A1B8"
WHITE = "#F3F6FC"


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F3F6FC;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #25334A;
}

[data-testid="stSidebar"] * {
    color: #DCE7F5;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(115deg, #172B49, #202044 65%, #183C4B);
    border: 1px solid #344866;
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 24px;
}

.hero-label {
    color: #7FE8F1;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 10px 0 5px 0;
}

.hero-subtitle {
    color: #B6C5D9;
    font-size: 14px;
}

.metric-card {
    background: linear-gradient(145deg, #192941, #121D30);
    border: 1px solid #2B3D58;
    border-radius: 16px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #9BAFC8;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-caption {
    color: #6FDCE8;
    font-size: 11px;
    margin-top: 5px;
}

.section-heading {
    color: #FFFFFF;
    font-size: 20px;
    font-weight: 700;
    margin: 18px 0 12px 0;
}

.info-panel {
    background: #172338;
    border: 1px solid #2A3B55;
    border-radius: 16px;
    padding: 20px;
}

.small-label {
    color: #91A1B8;
    font-size: 12px;
    font-weight: 600;
}

.big-number {
    color: #FFFFFF;
    font-size: 26px;
    font-weight: 800;
}

div[data-testid="stMetric"] {
    background: #172338;
    border: 1px solid #2A3B55;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #AABAD0;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

.stButton > button {
    background: linear-gradient(90deg, #19BFCF, #5379E9);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover {
    border: 1px solid #7FE8F1;
    color: white;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #172338;
    border-color: #344866;
}

.stTextInput label, .stSelectbox label {
    color: #DCE7F5 !important;
}

hr {
    border-color: #2A3B55;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE FUNCTIONS
# =========================================================

def read_data(query, params=None):
    with engine.connect() as connection:
        return pd.read_sql_query(
            text(query),
            connection,
            params=params or {}
        )


def get_metrics():
    query = """
        SELECT
            (SELECT COUNT(*) FROM applicants) AS applicants,
            (SELECT COUNT(*) FROM credit_predictions) AS predictions,
            (SELECT COUNT(*) FROM credit_decisions
                WHERE decision = 'APPROVE') AS approvals,
            (SELECT COUNT(*) FROM credit_decisions
                WHERE decision = 'MANUAL REVIEW') AS reviews,
            (SELECT COUNT(*) FROM credit_decisions
                WHERE decision = 'DECLINE') AS declines
    """
    return read_data(query).iloc[0]


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("# 💠 CreditLens")
    st.caption("RISK INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Executive Overview",
            "Applicant Intelligence",
            "Fairness & Governance"
        ],
        label_visibility="visible"
    )

    st.divider()




# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">CREDIT RISK • DECISION INTELLIGENCE</div>
    <div class="hero-title">Welcome to CreditLens.</div>
    <div class="hero-subtitle">
        A unified workspace for credit assessment, risk insights,
        policy decisions and responsible lending audits.
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    st.markdown("## Executive Overview")
    st.caption("A live summary of records stored in your CreditLens database.")

    try:
        m = get_metrics()

        values = [
            ("TOTAL APPLICANTS", m["applicants"], "Applicant records"),
            ("APPROVED", m["approvals"], "Policy approvals"),
            ("MANUAL REVIEW", m["reviews"], "Requires assessment"),
            ("DECLINED", m["declines"], "Policy declines")
        ]

        columns = st.columns(4)

        for col, (label, value, caption) in zip(columns, values):
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{int(value):,}</div>
                <div class="metric-caption">{caption}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([1.15, 0.85])

        with left:
            st.markdown(
                '<div class="section-heading">Decision Distribution</div>',
                unsafe_allow_html=True
            )

            decisions = read_data("""
                SELECT decision, COUNT(*) AS total
                FROM credit_decisions
                GROUP BY decision
            """)

            if not decisions.empty:
                fig = px.pie(
                    decisions,
                    names="decision",
                    values="total",
                    hole=0.68,
                    color="decision",
                    color_discrete_map={
                        "APPROVE": "#25D6A2",
                        "MANUAL REVIEW": "#F3B84B",
                        "DECLINE": "#FF647C"
                    }
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color=WHITE,
                    legend=dict(
                        orientation="h",
                        y=-0.12
                    ),
                    margin=dict(t=15, b=15, l=10, r=10),
                    height=340
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent"
                )

                st.plotly_chart(fig, width="stretch")

        with right:
            st.markdown(
                '<div class="section-heading">Risk Portfolio</div>',
                unsafe_allow_html=True
            )

            risks = read_data("""
                SELECT risk_band, COUNT(*) AS total
                FROM credit_decisions
                GROUP BY risk_band
                ORDER BY total DESC
            """)

            if not risks.empty:
                fig = px.bar(
                    risks,
                    x="total",
                    y="risk_band",
                    orientation="h",
                    color="risk_band",
                    color_discrete_sequence=[
                        "#35D6E8", "#9878FF",
                        "#F3B84B", "#FF647C"
                    ]
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color=WHITE,
                    showlegend=False,
                    height=340,
                    margin=dict(t=15, b=15, l=10, r=10),
                    xaxis_title="Applicants",
                    yaxis_title=""
                )

                st.plotly_chart(fig, width="stretch")

        st.markdown(
            '<div class="section-heading">Platform Statistics</div>',
            unsafe_allow_html=True
        )

        a, b, c = st.columns(3)

        a.metric("Stored Predictions", f"{int(m['predictions']):,}")
        b.metric(
            "Decision Records",
            f"{int(m['approvals'] + m['reviews'] + m['declines']):,}"
        )
        c.metric(
            "Decision Coverage",
            f"{(m['approvals'] + m['reviews'] + m['declines']) / max(m['applicants'], 1) * 100:.1f}%"
        )

        st.caption(
            "Statistics reflect database records, not unique live lending applications."
        )

    except Exception as e:
        st.error(f"Dashboard loading error: {e}")


# =========================================================
# APPLICANT INTELLIGENCE
# =========================================================

elif page == "Applicant Intelligence":

    st.markdown("## Applicant Intelligence")
    st.caption(
        "Explore an applicant's profile, predicted risk, "
        "policy outcome and model explanations."
    )

    applicant_id_input = st.text_input(
        "Applicant ID",
        placeholder="Enter an applicant ID, e.g. 100001"
    )

    if st.button("ANALYZE APPLICANT", width="content"):

        if not applicant_id_input.isdigit():
            st.warning("Enter a valid numeric applicant ID.")

        else:
            applicant_id = int(applicant_id_input)

            try:
                applicant = read_data("""
                    SELECT
                        a.applicant_id,
                        a.income,
                        a.credit_amount,
                        p.default_probability,
                        p.model_version,
                        d.decision,
                        d.risk_band,
                        d.interest_rate,
                        d.payment_income_ratio,
                        d.eligibility_issue,
                        d.decision_reason,
                        d.rate_tier
                    FROM applicants a
                    LEFT JOIN credit_predictions p
                        ON a.applicant_id = p.applicant_id
                    LEFT JOIN credit_decisions d
                        ON a.applicant_id = d.applicant_id
                    WHERE a.applicant_id = :id
                    ORDER BY p.predicted_at DESC NULLS LAST,
                             d.decision_date DESC NULLS LAST
                    LIMIT 1
                """, {"id": applicant_id})

                if applicant.empty:
                    st.error("No applicant found.")

                else:
                    d = applicant.iloc[0]

                    st.success(
                        f"Applicant #{applicant_id} loaded successfully."
                    )

                    st.markdown("### Applicant Profile")

                    p1, p2, p3 = st.columns(3)

                    p1.metric("Applicant ID", str(applicant_id))

                    p2.metric(
                        "Annual Income",
                        "N/A" if pd.isna(d["income"])
                        else f"₹{d['income']:,.0f}"
                    )

                    p3.metric(
                        "Credit Amount",
                        "N/A" if pd.isna(d["credit_amount"])
                        else f"₹{d['credit_amount']:,.0f}"
                    )

                    st.divider()

                    risk_col, decision_col = st.columns([1, 1])

                    with risk_col:
                        st.markdown("### Default Risk")

                        if pd.notna(d["default_probability"]):
                            probability = float(d["default_probability"])

                            gauge = go.Figure(
                                go.Indicator(
                                    mode="gauge+number",
                                    value=probability * 100,
                                    number={"suffix": "%"},
                                    title={"text": "Estimated Probability"},
                                    gauge={
                                        "axis": {"range": [0, 100]},
                                        "bar": {"color": CYAN},
                                        "bgcolor": PANEL,
                                        "steps": [
                                            {"range": [0, 5], "color": "#174B49"},
                                            {"range": [5, 10], "color": "#285B70"},
                                            {"range": [10, 20], "color": "#6B572B"},
                                            {"range": [20, 100], "color": "#642E45"}
                                        ]
                                    }
                                )
                            )

                            gauge.update_layout(
                                paper_bgcolor="rgba(0,0,0,0)",
                                font_color=WHITE,
                                height=290,
                                margin=dict(t=55, b=15, l=25, r=25)
                            )

                            st.plotly_chart(
                                gauge,
                                width="stretch"
                            )

                            st.caption(
                                f"Risk band: {d['risk_band']}"
                                if pd.notna(d["risk_band"])
                                else "Risk band unavailable"
                            )

                        else:
                            st.info("Prediction unavailable.")

                    with decision_col:
                        st.markdown("### Policy Outcome")

                        decision = d["decision"]

                        if pd.notna(decision):
                            decision = str(decision)

                            if decision == "APPROVE":
                                st.success(f"● {decision}")
                            elif decision == "DECLINE":
                                st.error(f"● {decision}")
                            else:
                                st.warning(f"● {decision}")

                        else:
                            st.info("Decision unavailable.")

                        st.markdown("**Decision explanation**")

                        st.write(
                            d["decision_reason"]
                            if pd.notna(d["decision_reason"])
                            else "No decision reason recorded."
                        )

                        st.markdown("**Payment-to-income ratio**")

                        st.write(
                            "N/A" if pd.isna(d["payment_income_ratio"])
                            else f"{d['payment_income_ratio']:.2f}%"
                        )

                        st.markdown("**Indicative interest rate**")

                        st.write(
                            "Not assigned"
                            if pd.isna(d["interest_rate"])
                            else f"{d['interest_rate']:.2f}%"
                        )

                    st.divider()

                    st.markdown("### Explainable AI • SHAP Reasons")

                    reasons = read_data("""
                        SELECT
                            reason_rank,
                            feature,
                            reason_description,
                            risk_direction,
                            shap_value
                        FROM explanation_reasons
                        WHERE applicant_id = :id
                        ORDER BY reason_rank
                    """, {"id": applicant_id})

                    if not reasons.empty:
                        st.dataframe(
                            reasons,
                            width="stretch",
                            hide_index=True
                        )
                    else:
                        st.info(
                            "No explanation record exists for this applicant. "
                            "The policy and SHAP datasets contain different cohorts."
                        )

            except Exception as e:
                st.error(f"Applicant analysis error: {e}")


# =========================================================
# FAIRNESS & GOVERNANCE
# =========================================================

elif page == "Fairness & Governance":

    st.markdown("## Fairness & Governance")
    st.caption(
        "Monitor group-level disparities across evaluated decision thresholds."
    )

    try:
        fairness = read_data("""
            SELECT
                threshold,
                group_name,
                demographic_parity_difference,
                equalized_odds_difference
            FROM fairness_audit
            ORDER BY threshold, group_name
        """)

        if fairness.empty:
            st.info("No audit records available.")

        else:
            st.markdown("### Audit Summary")

            f1, f2 = st.columns(2)

            f1.metric("Audit Records", len(fairness))
            f2.metric(
                "Thresholds Evaluated",
                fairness["threshold"].nunique()
            )

            st.markdown("### Fairness Audit Table")

            st.dataframe(
                fairness,
                width="stretch",
                hide_index=True
            )

            st.divider()

            st.markdown("### Demographic Parity Difference")

            dp = fairness.pivot(
                index="threshold",
                columns="group_name",
                values="demographic_parity_difference"
            )

            fig = px.line(
                dp,
                markers=True,
                color_discrete_sequence=[CYAN, VIOLET, "#F3B84B"]
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=WHITE,
                height=340,
                xaxis_title="Decision Threshold (%)",
                yaxis_title="Difference"
            )

            st.plotly_chart(fig, width="stretch")

            st.markdown("### Equalized Odds Difference")

            eo = fairness.pivot(
                index="threshold",
                columns="group_name",
                values="equalized_odds_difference"
            )

            fig = px.line(
                eo,
                markers=True,
                color_discrete_sequence=[CYAN, VIOLET, "#F3B84B"]
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=WHITE,
                height=340,
                xaxis_title="Decision Threshold (%)",
                yaxis_title="Difference"
            )

            st.plotly_chart(fig, width="stretch")

            st.warning(
                "Governance alert: Your previous audit results showed "
                "substantial group disparities at lower decision thresholds. "
                "A smaller disparity at a higher threshold does not establish "
                "fairness or make that threshold suitable for lending. "
                "Further model and policy validation is necessary."
            )

    except Exception as e:
        st.error(f"Fairness monitoring error: {e}")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    "<center style='color:#91A1B8;font-size:12px;'>"
    "CREDITLENS • INTELLIGENT CREDIT UNDERWRITING • 2026"
    "</center>",
    unsafe_allow_html=True
)
