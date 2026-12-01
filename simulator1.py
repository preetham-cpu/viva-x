from __future__ import annotations

import json
import html
import os
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq

from viva_core import (
    LEVELS,
    analyze_project,
    evaluate_demo_answer,
    extract_document_text,
    generate_demo_questions,
    load_history,
    new_session_id,
    save_history_session,
    transcribe_audio,
    
)
from pathlib import Path


env_path = Path(__file__).resolve().parent / ".env"

load_dotenv(dotenv_path=env_path)

# Get API key from Streamlit Cloud Secrets or local .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

if not GROQ_API_KEY:
    st.error("Groq API key not found. Configure Streamlit Secrets.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


st.set_page_config(
    page_title="VIVA-X | Project Defense Intelligence",
    page_icon=":material/flare:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Overview",
    "Student dashboard",
    "Project upload",
    "AI analysis",
    "Viva examination room",
    "Question bank",
    "Performance analytics",
    "Previous sessions",
    "Settings & profile",
]

for key, default in {
    "active_page": "Overview",
    "profile_name": "Student",
    "project_document": None,
    "project_analysis": None,
    "question_bank": [],
    "question_index": 0,
    "answer_records": [],
    "current_session_scores": [],
    "session_answer_count": 0,
    "bookmarked_questions": [],
    "latest_feedback": None,
    "session_finished": False,
    "intelligence_mode": "DEMO ANALYSIS",
    "assistant_mode": "DEMO ASSISTANT",
    "assistant_messages": [
        {
            "role": "assistant",
            "content": "VIVA-X support is online. Ask me about the interface or your project.",
        }
    ],
    "current_session_id": new_session_id(),
    "session_started_at": datetime.now(timezone.utc).isoformat(),
}.items():
    st.session_state.setdefault(key, default)


def api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        return None


def ask_live_ai(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    from groq import Groq

    client = Groq(api_key=api_key())
    options = {"response_format": {"type": "json_object"}} if json_mode else {}
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.35,
        max_completion_tokens=8192,
        **options,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI service returned an empty response.")
    return content


def live_project_analysis(text: str, filename: str) -> dict[str, object]:
    result = ask_live_ai(
        "Analyze a student's project document. Return JSON with keys: title, domain, "
        "architecture, technologies (array), modules (array), algorithms (array), "
        "complexity (integer 0-100), understanding_score (integer 0-100), "
        "technology_coverage (integer 0-100), testing_completeness (integer 0-100), "
        "weak_areas (array), summary (string). Use only evidence in the document. "
        "If a detail is missing, say it is not specified.",
        f"Filename: {filename}\nDocument text:\n{text[:14000]}",
        json_mode=True,
    )
    analysis = json.loads(result)
    required = {
        "title", "domain", "architecture", "technologies", "modules",
        "algorithms", "complexity", "understanding_score",
        "technology_coverage", "testing_completeness", "weak_areas", "summary",
    }
    if not required.issubset(analysis):
        raise ValueError("AI analysis did not include all expected report fields.")
    return analysis


def live_question_generation(project: dict[str, object], text: str) -> list[dict[str, str]]:
    result = ask_live_ai(
        "Create a context-aware project defense question bank. Return JSON with a "
        "'questions' array of 12 objects. Each object has 'level' (LEVEL 01 to LEVEL 04), "
        "'difficulty' (FOUNDATION, TECHNICAL, DEEP DIVE, EXPERT PANEL), 'topic', "
        "and 'question'. Use three questions per level. Questions must be specific to the "
        "provided project, technically accurate, and progressively challenging.",
        f"Project profile: {json.dumps(project)}\nDocument excerpt:\n{text[:10000]}",
        json_mode=True,
    )
    raw_questions = json.loads(result).get("questions", [])
    questions = []
    for item in raw_questions:
        if all(key in item for key in ("level", "difficulty", "topic", "question")):
            questions.append({key: str(item[key]) for key in ("level", "difficulty", "topic", "question")})
    if not questions:
        raise ValueError("AI question generation returned no usable questions.")
    return questions


def live_answer_feedback(
    question: str,
    answer: str,
    project: dict[str, object],
    document_text: str = "",
) -> dict[str, object]:
    result = ask_live_ai(
        "Act as a rigorous but supportive university project examiner. Return JSON with "
        "integer fields technical_accuracy, conceptual_clarity, depth, confidence (0-100), "
        "a short list missing_points, a suggested_answer string, a follow_up_question string, "
        "a reference_answer string, and an integer score (0-100). The reference_answer "
        "must be a concise, accurate model answer using only facts in the project document; "
        "if details are not documented, explicitly say they are unspecified. Grade only the "
        "answer provided. Do not invent project details. Give specific, constructive feedback.",
        f"Project profile: {json.dumps(project)}\n"
        f"Source document excerpt: {document_text[:12000]}\n"
        f"Question: {question}\nStudent answer: {answer}",
        json_mode=True,
    )
    feedback = json.loads(result)
    expected = {
        "score", "technical_accuracy", "conceptual_clarity", "depth", "confidence",
        "missing_points", "suggested_answer", "follow_up_question", "reference_answer",
    }
    if not expected.issubset(feedback):
        raise ValueError("AI feedback did not include all expected fields.")
    return feedback


def set_page(page: str) -> None:
    def set_page(page):
        st.session_state.active_page = page


def page_header(eyebrow: str, title: str, description: str = "") -> None:
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.caption(description)


def status_chip(label: str, live: bool = False) -> None:
    dot = "status-dot live" if live else "status-dot"
    st.markdown(
        f'<span class="status-chip"><i class="{dot}"></i>{label}</span>',
        unsafe_allow_html=True,
    )


def display_score_gauge(value: int, label: str) -> None:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"color": "#F3F0E8", "size": 32}},
        title={"text": label, "font": {"color": "#858A87", "size": 13}},
        gauge={
            "axis": {"range": [0, 100], "visible": False},
            "bar": {"color": "#D6FF3F", "thickness": 0.18},
            "bgcolor": "#292D2D",
            "borderwidth": 0,
            "steps": [{"range": [0, 100], "color": "#202323"}],
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=190,
        margin={"l": 16, "r": 16, "t": 28, "b": 10},
        font={"color": "#F3F0E8", "family": "Inter"},
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def project_profile() -> dict[str, object] | None:
    return st.session_state.project_analysis


def profile_summary() -> str:
    project = project_profile()
    if not project:
        return "Upload and analyze a project to unlock project-specific questions."
    return (
        f"Current project: {project['title']}. Domain: {project['domain']}. "
        f"Architecture: {project['architecture']}. Technologies: "
        f"{', '.join(project['technologies'][:8])}."
    )


def get_assistant_reply(question: str) -> tuple[str, str]:
    key = api_key()
    if key:
        answer = ask_live_ai(
            "You are VIVA-X, an assistant that can explain every product page and help "
            "students understand their uploaded project. Product pages: Overview, Student "
            "dashboard, Project upload, AI analysis, Viva examination room, Question bank, "
            "Performance analytics, Previous sessions, Settings & profile. Do not claim "
            "features or project facts that are not in the supplied context. Be concise.",
            f"Context: {profile_summary()}\nQuestion: {question}",
        )
        return answer, "LIVE AI"

    normalized = question.lower()
    known_answers = (
        (("upload", "file", "document", "ppt", "pdf", "docx"),
         "Open Project upload in the left navigation. Add a PDF, DOCX, PPTX, or TXT file, "
         "then select ANALYZE DOCUMENT. The document is processed in this session."),
        (("analysis", "architecture", "technology", "weak area"),
         "AI analysis shows the extracted project profile, a staged analysis timeline, "
         "architecture map, complexity, testing coverage, and weak areas."),
        (("viva", "exam", "answer", "difficulty", "question"),
         "Open Viva examination room, choose a difficulty level, answer the project-specific "
         "question in text or voice, and submit to receive scored feedback and a follow-up."),
        (("analytics", "score", "performance", "readiness"),
         "Performance analytics summarizes your recorded answers, topic strengths, difficulty "
         "progression, and knowledge gaps. Scores appear after you complete viva questions."),
        (("history", "previous session"),
         "Previous sessions lists viva sessions you have finished. Finish a session from the "
         "examination room to save it to this app's local history database."),
        (("theme", "color", "appearance", "settings"),
         "Settings & profile lets you update your display name and review the current AI mode. "
         "VIVA-X uses the Obsidian, Electric Amber, Acid Lime, and Warm Ivory palette."),
        (("overview", "navigation", "page", "where"),
         "Use the left navigation to visit the overview, dashboard, project upload, AI analysis, "
         "viva room, question bank, analytics, previous sessions, or settings."),
        (("ai", "demo", "intelligence", "api"),
         "No GROQ_API_KEY is configured, so generated analysis and feedback use clearly labeled "
         "rule-based demo mode. Add a Groq API key in the app environment to enable live AI."),
    )
    for keywords, answer in known_answers:
        if any(keyword in normalized for keyword in keywords):
            return answer, "DEMO ASSISTANT"
    return (
        "I can help with all VIVA-X pages and features, and with your analyzed project. "
        "For open-ended questions beyond the built-in product guide, configure a GROQ_API_KEY "
        "in Settings to enable live AI responses.",
        "DEMO ASSISTANT",
    )


def submit_assistant_question(question: str) -> None:
    st.session_state.assistant_messages.append({"role": "user", "content": question})
    try:
        reply, response_mode = get_assistant_reply(question)
        st.session_state.assistant_messages.append({"role": "assistant", "content": reply})
        st.session_state.assistant_mode = response_mode
    except Exception as error:
        st.session_state.assistant_messages.append(
            {"role": "assistant", "content": f"Assistant request failed: {error}"}
        )


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root {
            --bg: #090A0B; --panel: #111315; --surface: #171A1C;
            --lime: #D6FF3F; --amber: #FF9B42; --ivory: #F3F0E8;
            --muted: #858A87; --line: #292D2D;
        }
        html, body, [class*="css"] { font-family: Inter, sans-serif; }
        .stApp { background: #090A0B; color: var(--ivory); }
        [data-testid="stAppViewContainer"] {
            background-color: var(--bg);
            background-image:
                linear-gradient(rgba(214,255,63,.018) 1px, transparent 1px),
                linear-gradient(90deg, rgba(214,255,63,.018) 1px, transparent 1px);
            background-size: 56px 56px;
        }
        [data-testid="stAppViewContainer"]::after {
            content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
            opacity: .12; background: repeating-linear-gradient(0deg,
            transparent, transparent 3px, rgba(243,240,232,.028) 4px);
            animation: scan 14s linear infinite;
        }
        @keyframes scan { from { transform: translateY(-20px); } to { transform: translateY(20px); } }
        h1, h2, h3, [data-testid="stMetricValue"] { font-family: "Space Grotesk", sans-serif; letter-spacing: -.035em; }
        h1 { font-size: clamp(2.1rem, 4vw, 3.5rem); line-height: 1.02; }
        [data-testid="stSidebar"] { background: #0D0F10; border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .5rem .3rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] { color: var(--lime); }
        .eyebrow, .mono, .status-chip, .terminal, .step-label {
            font-family: "DM Mono", monospace; text-transform: uppercase; letter-spacing: .12em;
        }
        .eyebrow { color: var(--lime); font-size: .73rem; margin: 0 0 .45rem; }
        .mono { color: var(--muted); font-size: .68rem; }
        .status-chip {
            display: inline-flex; gap: .55rem; align-items: center; padding: .42rem .65rem;
            border: 1px solid var(--line); color: var(--muted); font-size: .63rem;
        }
        .status-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; background: var(--amber); }
        .status-dot.live { background: var(--lime); box-shadow: 0 0 12px var(--lime); animation: pulse 1.8s infinite; }
        @keyframes pulse { 50% { opacity: .35; box-shadow: 0 0 2px var(--lime); } }
        .hero-shell { display: grid; grid-template-columns: 1.08fr .92fr; gap: 1.5rem; min-height: 510px; align-items: center; }
        .hero-copy { padding: 2rem 0 2rem .2rem; }
        .hero-kicker { color: var(--lime); font: 500 .72rem "DM Mono", monospace; letter-spacing: .16em; }
        .hero-headline { font: 700 clamp(3.2rem, 6.7vw, 6.5rem)/.91 "Space Grotesk", sans-serif; letter-spacing: -.075em; margin: 1.2rem 0; }
        .hero-headline em { color: var(--lime); font-style: normal; }
        .hero-description { max-width: 560px; color: #B4B8B2; font-size: 1.05rem; line-height: 1.75; }
        .hero-visual {
            min-height: 430px; position: relative; overflow: hidden; border: 1px solid var(--line);
            background: radial-gradient(ellipse at center, rgba(214,255,63,.055), transparent 58%), #0B0D0E;
        }
        .hero-visual::before, .hero-visual::after { content: ""; position: absolute; width: 28px; height: 28px; border-color: var(--lime); border-style: solid; opacity: .7; }
        .hero-visual::before { left: 12px; top: 12px; border-width: 1px 0 0 1px; }
        .hero-visual::after { right: 12px; bottom: 12px; border-width: 0 1px 1px 0; }
        .orbital { position: absolute; width: 300px; height: 300px; left: 50%; top: 46%; transform: translate(-50%,-50%); }
        .orbit { position: absolute; border: 1px solid rgba(214,255,63,.24); border-radius: 50%; inset: 4%; animation: rotate 19s linear infinite; }
        .orbit.two { inset: 13%; border-color: rgba(255,155,66,.3); animation-duration: 13s; animation-direction: reverse; transform: rotateX(68deg); }
        .orbit.three { inset: 21%; border-color: rgba(214,255,63,.18); animation-duration: 26s; transform: rotateY(65deg); }
        @keyframes rotate { to { rotate: 360deg; } }
        .orbital svg { width: 100%; height: 100%; position: absolute; inset: 0; }
        .core-glow { fill: rgba(214,255,63,.08); stroke: var(--lime); stroke-width: 1; }
        .core-ring { fill: none; stroke: rgba(214,255,63,.42); stroke-width: .8; }
        .neuron { fill: var(--lime); filter: drop-shadow(0 0 5px #D6FF3F); }
        .neuron.amber { fill: var(--amber); filter: drop-shadow(0 0 5px #FF9B42); }
        .signal { stroke: rgba(214,255,63,.52); stroke-width: .8; stroke-dasharray: 4 5; animation: dash 2.5s linear infinite; }
        @keyframes dash { to { stroke-dashoffset: -40; } }
        .fragment { position: absolute; color: #A5ABA3; font: .65rem "DM Mono", monospace; letter-spacing: .08em; }
        .fragment.one { top: 22%; left: 7%; } .fragment.two { top: 55%; right: 5%; color: var(--amber); }
        .fragment.three { bottom: 18%; left: 12%; }
        .terminal { position: absolute; left: 22px; bottom: 22px; display: grid; gap: 7px; font-size: .59rem; color: #929891; }
        .terminal strong { color: var(--lime); font-weight: 500; }
        .hero-metrics { display: grid; grid-template-columns: repeat(3,1fr); border-block: 1px solid var(--line); margin: 1.4rem 0 2rem; }
        .hero-metric { padding: 1.25rem 1rem 1.25rem 0; border-right: 1px solid var(--line); }
        .hero-metric:last-child { border-right: 0; padding-left: 1rem; }
        .hero-metric:nth-child(2) { padding-left: 1rem; }
        .hero-metric strong { display: block; font: 600 1.2rem "Space Grotesk",sans-serif; color: var(--ivory); }
        .hero-metric span { color: var(--muted); font-size: .77rem; }
        .panel { border: 1px solid var(--line); background: rgba(17,19,21,.88); padding: 1.1rem; }
        .panel-lime { border: 1px solid rgba(214,255,63,.36); background: #D6FF3F; color: #090A0B; padding: 1.5rem; }
        .panel-lime * { color: #090A0B; }
        .question-panel { border: 1px solid rgba(214,255,63,.45); background: #111315; padding: clamp(1.3rem,3vw,2.4rem); position: relative; }
        .question-panel::before { content:""; position:absolute; width:22px; height:22px; left:-1px; top:-1px; border-left:2px solid var(--lime); border-top:2px solid var(--lime); }
        .difficulty { display:inline-block; padding:.3rem .55rem; border:1px solid var(--amber); color:var(--amber); font: .65rem "DM Mono",monospace; letter-spacing:.1em; }
        .difficulty.foundation { border-color:var(--lime); color:var(--lime); }
        .difficulty.deep-dive { border-color:#C99BFF; color:#C99BFF; }
        .difficulty.expert-panel { border-color:#FF6060; color:#FF7777; }
        .timeline { border-left:1px solid #444A45; margin:.6rem 0 .6rem .45rem; padding-left:1.15rem; }
        .timeline-step { position:relative; padding:.3rem 0 .8rem; color:#858A87; font-size:.86rem; }
        .timeline-step::before { content:""; position:absolute; width:8px; height:8px; border-radius:50%; left:-1.48rem; top:.62rem; background:#454A46; }
        .timeline-step.complete { color:var(--ivory); }
        .timeline-step.complete::before { background:var(--lime); box-shadow:0 0 9px rgba(214,255,63,.6); }
        .step-label { font-size:.63rem; color:var(--muted); }
        .arch-map { border:1px solid var(--line); background:#0D0F10; padding:1rem; }
        .arch-map svg { width:100%; height:auto; }
        .arch-node { fill:#171A1C; stroke:#454B45; stroke-width:1; }
        .arch-node.active { stroke:#D6FF3F; }
        .arch-line { fill:none; stroke:#D6FF3F; stroke-width:1.5; stroke-dasharray:5 6; animation:dash 2s linear infinite; }
        .arch-label { fill:#F3F0E8; font:12px Inter,sans-serif; }
        .feature-row { border-bottom:1px solid var(--line); padding:1rem 0; display:flex; gap:1rem; align-items:flex-start; }
        .feature-index { color:var(--lime); font: .72rem "DM Mono",monospace; min-width:35px; }
        .metric-strip [data-testid="stMetric"] { background:#111315; border:1px solid #292D2D; padding:1rem; }
        .stButton > button, .stDownloadButton > button { border-radius:2px; font-family:"DM Mono",monospace; letter-spacing:.04em; }
        .stButton > button[kind="primary"] { background:var(--lime); border:1px solid var(--lime); color:#090A0B; font-weight:700; }
        .stButton > button:hover { border-color:var(--lime); color:var(--lime); }
        .stButton > button[kind="primary"]:hover { color:#090A0B; filter:brightness(.92); }
        [data-testid="stFileUploader"] { border:1px dashed #555D55; background:#111315; }
        [data-testid="stFileUploader"]:hover { border-color:var(--lime); }
        .st-key-viva_x_assistant {
            position:fixed !important; right:22px !important; bottom:20px !important;
            left:auto !important; top:auto !important; z-index:9999 !important;
            width:fit-content !important;
        }
        .st-key-viva_x_assistant button[aria-haspopup="dialog"] {
            width:48px; height:48px; min-width:48px; padding:0;
            border-radius:50%; border:1px solid var(--lime); background:#D6FF3F;
            color:#090A0B; animation:assistant-glow 2.2s ease-in-out infinite;
        }
        .st-key-viva_x_assistant button[aria-haspopup="dialog"] > div { justify-content:center; }
        @keyframes assistant-glow {
            0%, 100% { box-shadow:0 0 8px 2px rgba(214,255,63,.42); }
            50% { box-shadow:0 0 22px 7px rgba(214,255,63,.62); }
        }
        [data-testid="stChatMessage"] { background:#171A1C; border:1px solid #292D2D; }
        div[data-testid="stProgress"] > div > div { background:var(--lime); }
        .stCaption { color:var(--muted); }
        @media (max-width: 850px) {
            .hero-shell { grid-template-columns:1fr; min-height:auto; }
            .hero-visual { min-height:340px; }
            .hero-headline { font-size:clamp(3rem,12vw,5rem); }
            .hero-metrics { grid-template-columns:1fr; }
            .hero-metric, .hero-metric:nth-child(2), .hero-metric:last-child { padding:1rem 0; border-right:0; border-bottom:1px solid var(--line); }
            .hero-metric:last-child { border-bottom:0; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()
live_key = api_key()
engine_label = "LIVE AI ENGINE" if live_key else "DEMO INTELLIGENCE"
profile_name = st.session_state.profile_name

with st.popover("AI", icon=":material/chat:", key="viva_x_assistant", width=360):
    st.markdown("### VIVA-X assistant")
    status_chip(engine_label, live=bool(live_key))
    messages = st.container(height=330)
    for message in st.session_state.assistant_messages:
        with messages.chat_message(message["role"]):
            st.write(message["content"])
    prompt = st.chat_input(
        "Ask about VIVA-X or your project",
        accept_audio=True,
        audio_sample_rate=16000,
        key="viva_x_chat_input",
    )
    if prompt:
        question = prompt.text.strip()
        if prompt.audio and not question:
            try:
                with st.spinner("Transcribing voice message..."):
                    question = transcribe_audio(
                        prompt.audio.getvalue(),
                        prompt.audio.name or "recording.wav",
                        api_key(),
                    )
            except ValueError as error:
                st.warning(str(error))
                question = ""
            except Exception as error:
                st.error(f"Voice transcription failed: {error}")
                question = ""
        if question:
            submit_assistant_question(question)
            st.rerun()

with st.sidebar:
    st.markdown(
        '<div style="font:700 1.3rem Space Grotesk,sans-serif;letter-spacing:-.04em">'
        '<span style="color:#D6FF3F">◈</span> VIVA<span style="color:#D6FF3F">-X</span>'
        '</div><div class="mono" style="margin:.25rem 0 1.2rem">PROJECT DEFENSE INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )
    status_chip(engine_label, live=bool(live_key))
    st.markdown("")
    page = st.radio(
        "Workspace navigation",
        PAGES,
        key="active_page",
        label_visibility="collapsed",
        format_func=lambda label: {
            "Overview": "◉  Overview",
            "Student dashboard": "▦  Student dashboard",
            "Project upload": "⇧  Project upload",
            "AI analysis": "⌁  AI analysis",
            "Viva examination room": "◎  Viva examination room",
            "Question bank": "≡  Question bank",
            "Performance analytics": "⌁  Performance analytics",
            "Previous sessions": "◷  Previous sessions",
            "Settings & profile": "⚙  Settings & profile",
        }[label],
    )
    st.markdown('<div style="height:25vh"></div>', unsafe_allow_html=True)
    st.markdown('<div class="mono">SYSTEM STATUS<br><strong style="color:#D6FF3F">● ONLINE</strong></div>', unsafe_allow_html=True)
    st.caption(f"Operator: {profile_name}")

project = project_profile()
questions = st.session_state.question_bank
history = load_history(profile_name)
scores = [int(item["score"]) for item in st.session_state.answer_records]
average_score = round(sum(scores) / len(scores)) if scores else 0


if page == "Overview":
    st.markdown(
        """
        <div class="hero-shell">
          <div class="hero-copy">
            <div class="hero-kicker">VIVA-X / INTELLIGENCE SYSTEM 01</div>
            <div class="hero-headline">DEFEND YOUR PROJECT.<br><em>MASTER EVERY QUESTION.</em></div>
            <p class="hero-description">Your AI-powered external examiner. Upload your project.
            Understand your architecture. Practice the questions that actually matter.</p>
            <div style="display:flex;gap:.7rem;flex-wrap:wrap;margin-top:1.8rem">
              <span class="status-chip"><i class="status-dot live"></i>EXAMINER READY</span>
              <span class="status-chip">DOCUMENTS STAY IN THIS SESSION</span>
            </div>
          </div>
          <div class="hero-visual">
            <div class="fragment one">NEURAL CORE / 00xF4</div>
            <div class="fragment two">SCANNING // ACTIVE</div>
            <div class="fragment three">MODEL CONFIDENCE: --</div>
            <div class="orbital">
              <div class="orbit"></div><div class="orbit two"></div><div class="orbit three"></div>
              <svg viewBox="0 0 300 300" role="img" aria-label="Animated AI examiner neural sphere">
                <circle class="core-ring" cx="150" cy="150" r="78"/>
                <circle class="core-ring" cx="150" cy="150" r="54"/>
                <circle class="core-glow" cx="150" cy="150" r="35"/>
                <path class="signal" d="M56 126 104 144 150 88 196 152 246 119M74 205 119 177 164 218 212 183"/>
                <circle class="neuron" cx="56" cy="126" r="4"/><circle class="neuron amber" cx="104" cy="144" r="3"/>
                <circle class="neuron" cx="150" cy="88" r="4"/><circle class="neuron" cx="196" cy="152" r="4"/>
                <circle class="neuron amber" cx="246" cy="119" r="3"/><circle class="neuron" cx="74" cy="205" r="3"/>
                <circle class="neuron" cx="119" cy="177" r="4"/><circle class="neuron amber" cx="164" cy="218" r="3"/>
                <circle class="neuron" cx="212" cy="183" r="4"/>
                <path d="M116 152h68M150 118v68" stroke="#D6FF3F" stroke-opacity=".5" stroke-width="1"/>
                <circle cx="150" cy="150" r="7" fill="#D6FF3F"/>
              </svg>
            </div>
            <div class="terminal">
              <span>SYSTEM STATUS: <strong>ONLINE</strong></span>
              <span>INTELLIGENCE ENGINE: <strong>{engine}</strong></span>
              <span>DOCUMENT ANALYSIS: <strong>{document_status}</strong></span>
              <span>LIVE SIGNAL <span class="wave">▂▅▃▇▅▂▆▃</span></span>
            </div>
          </div>
        </div>
        <div class="hero-metrics">
          <div class="hero-metric"><strong>360°</strong><span>Project analysis</span></div>
          <div class="hero-metric"><strong>04</strong><span>Progressive difficulty levels</span></div>
          <div class="hero-metric"><strong>∞</strong><span>Practice sessions</span></div>
        </div>
        """.replace(
            "{engine}", "ACTIVE" if live_key else "DEMO MODE"
        ).replace(
            "{document_status}", "READY" if st.session_state.project_document else "AWAITING UPLOAD"
        ),
        unsafe_allow_html=True,
    )
    cta_left, cta_right, _ = st.columns([1.2, 1.2, 3])
    with cta_left:
        if st.button("INITIALIZE SIMULATOR", type="primary", icon=":material/play_arrow:", width="stretch"):
            set_page("Project upload")
            st.rerun()
    with cta_right:
        if st.button("EXPLORE INTELLIGENCE", icon=":material/arrow_forward:", width="stretch"):
            set_page("AI analysis" if project else "Student dashboard")
            st.rerun()
    st.markdown("#### A defense system, not a flashcard app")
    feature_cols = st.columns(3)
    for column, number, title, description in zip(
        feature_cols,
        ("01", "02", "03"),
        ("Read the architecture", "Train under pressure", "Measure what matters"),
        (
            "Extract structure and technology signals directly from your project files.",
            "Progress from foundations to expert-panel questions grounded in your project.",
            "Turn each response into measurable strengths, gaps, and next steps.",
        ),
    ):
        with column:
            st.markdown(
                f'<div class="panel"><div class="feature-index">{number} / SYSTEM</div>'
                f'<h3>{title}</h3><span style="color:#858A87">{description}</span></div>',
                unsafe_allow_html=True,
            )

elif page == "Student dashboard":
    page_header("MISSION CONTROL / 01", "Your defense overview", "Live progress is based only on your uploaded project and submitted answers.")
    st.markdown('<div class="metric-strip">', unsafe_allow_html=True)
    metrics = st.columns(4)
    metrics[0].metric("PROJECTS ANALYZED", "1" if project else "0")
    metrics[1].metric("ANSWERS SUBMITTED", len(st.session_state.answer_records))
    metrics[2].metric("AVERAGE SCORE", f"{average_score}%" if scores else "--")
    metrics[3].metric("SAVED SESSIONS", len(history))
    st.markdown("</div>", unsafe_allow_html=True)
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("### Performance signal")
        if scores:
            frame = pd.DataFrame({"Answer": range(1, len(scores) + 1), "Score": scores})
            st.line_chart(frame, x="Answer", y="Score", color="#D6FF3F")
        else:
            st.markdown('<div class="panel"><span class="mono">NO ANSWERS RECORDED</span><p style="color:#858A87">Submit your first viva answer to activate performance tracking.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Readiness")
        display_score_gauge(average_score, "ANSWER READINESS" if scores else "AWAITING FIRST ANSWER")
        status_chip(engine_label, live=bool(live_key))
    st.markdown("### Current project")
    if project:
        p1, p2 = st.columns([2, 1])
        with p1:
            st.markdown(f'<div class="panel"><div class="eyebrow">ACTIVE DEFENSE FILE</div><h3>{project["title"]}</h3><p style="color:#858A87">{project["domain"]} · {project["architecture"]}</p></div>', unsafe_allow_html=True)
        with p2:
            st.metric("COMPLEXITY INDEX", f'{project["complexity"]}/100')
        st.write("Technologies: " + ", ".join(project["technologies"]))
    else:
        st.info("No project analyzed yet. Initialize your project to begin.")
        if st.button("OPEN PROJECT LABORATORY", type="primary"):
            set_page("Project upload")
            st.rerun()
    st.markdown("### System activity")
    st.markdown(
        f'<div class="terminal" style="position:static;background:#111315;padding:1rem">'
        f'<span>ENGINE: <strong>{engine_label}</strong></span>'
        f'<span>PROJECT: <strong>{"ANALYZED" if project else "NOT INITIALIZED"}</strong></span>'
        f'<span>SESSION: <strong>{"IN PROGRESS" if st.session_state.session_answer_count else "READY"}</strong></span></div>',
        unsafe_allow_html=True,
    )

elif page == "Project upload":
    page_header("DOCUMENT LABORATORY / 02", "Initialize your project", "Drop in your report or slides. VIVA-X extracts evidence before generating questions.")
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('<div class="panel"><div class="eyebrow">INGESTION PORTAL / PDF · DOCX · PPTX · TXT</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Select project document",
            type=["pdf", "docx", "pptx", "txt"],
            accept_multiple_files=False,
            key="project_file_upload",
            help="The uploaded document is held in the current Streamlit session. It is not automatically sent to an AI service.",
        )
        if uploaded:
            st.session_state.project_document = {
                "name": uploaded.name,
                "size": uploaded.size,
                "text": "",
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                st.session_state.project_document["text"] = extract_document_text(
                    uploaded.name, uploaded.getvalue()
                )
                st.success(f"Document ready · {uploaded.name} · {uploaded.size / 1024:.1f} KB")
            except (ValueError, OSError, ImportError) as error:
                st.error(f"Could not read this document: {error}")
        if st.session_state.project_document:
            document = st.session_state.project_document
            st.markdown(f'<div class="panel" style="margin-top:1rem"><span class="mono">DOCUMENT READY</span><h3>{html.escape(document["name"])}</h3><span style="color:#858A87">{document["size"] / 1024:.1f} KB · {len(document["text"].split())} extracted words</span></div>', unsafe_allow_html=True)
            if document["text"]:
                with st.expander("Preview extracted text"):
                    st.text(document["text"][:5000])
            else:
                st.warning("No searchable text was found. This may be a scanned PDF or an image-only document.")
            if st.button("ANALYZE DOCUMENT", type="primary", icon=":material/radar:", width="stretch"):
                with st.status("Running document intelligence pipeline", expanded=True) as status:
                    st.write("01 — Document ingestion")
                    st.write("02 — Architecture and technology identification")
                    st.write("03 — Implementation and weak-area analysis")
                    try:
                        project_result = analyze_project(document["name"], document["text"])
                        if live_key:
                            project_result.update(
                                live_project_analysis(document["text"], document["name"])
                            )
                            st.session_state.intelligence_mode = "LIVE AI"
                        else:
                            st.session_state.intelligence_mode = "DEMO ANALYSIS"
                        st.session_state.project_analysis = project_result
                        st.session_state.question_bank = (
                            live_question_generation(project_result, document["text"])
                            if live_key else generate_demo_questions(project_result)
                        )
                        status.update(label="Analysis complete", state="complete")
                    except (ValueError, json.JSONDecodeError) as error:
                        status.update(label="Analysis could not be completed", state="error")
                        st.error(str(error))
                    except Exception as error:
                        status.update(label="AI service error", state="error")
                        st.error(f"Analysis stopped because the AI service failed: {error}")
                if st.session_state.project_analysis:
                    set_page("AI analysis")
                    st.rerun()
            if st.button("REMOVE DOCUMENT", icon=":material/delete_outline:"):
                st.session_state.project_document = None
                st.session_state.project_analysis = None
                st.session_state.question_bank = []
                st.session_state.question_index = 0
                st.session_state.current_session_scores = []
                st.session_state.session_answer_count = 0
                st.session_state.session_finished = False
                st.session_state.pop("latest_feedback", None)
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("### Processing pipeline")
        steps = (
            ("01", "Document ingestion", "PDF, DOCX, PPTX, TXT"),
            ("02", "Architecture extraction", "Components and boundaries"),
            ("03", "Technology identification", "Frameworks and platforms"),
            ("04", "Implementation analysis", "Modules and algorithms"),
            ("05", "Weakness detection", "Testing, scale, security"),
            ("06", "Question generation", "Four levels of difficulty"),
        )
        for number, name, detail in steps:
            st.markdown(f'<div class="feature-row"><span class="feature-index">{number}</span><div><strong>{name}</strong><br><span style="color:#858A87;font-size:.8rem">{detail}</span></div></div>', unsafe_allow_html=True)
        st.caption("Live AI sends document text to Groq only when GROQ_API_KEY is configured. Demo mode analyzes locally.")

elif page == "AI analysis":
    page_header("INTELLIGENCE REPORT / 03", "Project analysis", "Evidence-led document profile and architecture signals.")
    if not project:
        st.info("Upload a project document to generate its analysis.")
        if st.button("OPEN PROJECT UPLOAD", type="primary"):
            set_page("Project upload")
            st.rerun()
    else:
        status_chip(st.session_state.get("intelligence_mode", "DEMO ANALYSIS"), live=st.session_state.get("intelligence_mode") == "LIVE AI")
        st.markdown("")
        st.markdown(f'<div class="panel-lime"><div class="eyebrow">PROJECT IDENTIFIED</div><h2>{html.escape(str(project["title"]))}</h2><p>{html.escape(str(project.get("summary", "Local document signals are summarized below. Fields not found in the document remain explicitly marked.")))}</p></div>', unsafe_allow_html=True)
        st.markdown("")
        score_cols = st.columns(4)
        score_cols[0].metric("UNDERSTANDING", f'{project.get("understanding_score", min(100, project["word_count"] // 5))}%')
        score_cols[1].metric("COMPLEXITY", f'{project["complexity"]}/100')
        score_cols[2].metric("TECH COVERAGE", f'{project.get("technology_coverage", min(100, len(project["technologies"]) * 16))}%')
        score_cols[3].metric("TEST COMPLETENESS", f'{project.get("testing_completeness", 100 - len(project.get("weak_areas", [])) * 20)}%')
        left, right = st.columns([1, 1.25])
        with left:
            st.markdown("### Analysis sequence")
            done_steps = ("Document ingestion", "Architecture extraction", "Technology identification", "Implementation analysis", "Weakness detection", "Question generation")
            st.markdown('<div class="timeline">' + "".join(
                f'<div class="timeline-step complete"><span class="step-label">{index:02d}</span> &nbsp;{label}</div>'
                for index, label in enumerate(done_steps, start=1)
            ) + "</div>", unsafe_allow_html=True)
            st.markdown("### Evidence map")
            st.write("**Domain** · " + str(project["domain"]))
            st.write("**Architecture** · " + str(project["architecture"]))
            st.write("**Technologies** · " + ", ".join(project["technologies"]))
            st.write("**Modules** · " + ", ".join(project["modules"]))
            st.write("**Algorithms** · " + ", ".join(project["algorithms"]))
        with right:
            st.markdown("### System topology")
            architecture = str(project["architecture"])
            st.markdown(
                f"""
                <div class="arch-map">
                <svg viewBox="0 0 620 330" role="img" aria-label="Project architecture map">
                  <path class="arch-line" d="M150 70 H300 M320 90 V145 M150 230 H300 M320 185 V145 M340 165 H490"/>
                  <rect class="arch-node active" x="30" y="40" width="160" height="62" rx="0"/>
                  <rect class="arch-node active" x="250" y="40" width="160" height="62" rx="0"/>
                  <rect class="arch-node" x="30" y="200" width="160" height="62" rx="0"/>
                  <rect class="arch-node active" x="250" y="130" width="160" height="62" rx="0"/>
                  <rect class="arch-node" x="430" y="200" width="160" height="62" rx="0"/>
                  <text class="arch-label" x="48" y="68">FRONTEND</text><text class="arch-label" x="48" y="88" style="fill:#858A87">Interface / client</text>
                  <text class="arch-label" x="268" y="68">BACKEND</text><text class="arch-label" x="268" y="88" style="fill:#858A87">{html.escape(architecture[:20])}</text>
                  <text class="arch-label" x="48" y="228">DATABASE</text><text class="arch-label" x="48" y="248" style="fill:#858A87">Not specified</text>
                  <text class="arch-label" x="268" y="158">AI / ML ENGINE</text><text class="arch-label" x="268" y="178" style="fill:#858A87">Detected algorithms</text>
                  <text class="arch-label" x="448" y="228">EXTERNAL APIs</text><text class="arch-label" x="448" y="248" style="fill:#858A87">Not specified</text>
                  <circle cx="320" cy="160" r="4" fill="#D6FF3F"/>
                </svg></div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("### Potential weak areas")
        weak_areas = project.get("weak_areas", [])
        if weak_areas:
            for gap in weak_areas:
                st.warning(f"{gap} — this was not clearly described in the document; prepare to explain it.")
        else:
            st.success("The document contains signals for testing, security, scalability, and deployment.")
        st.caption("Architecture boxes are an analysis scaffold. Unspecified components are deliberately not inferred as project facts.")
        st.button(
    "Viva examination room",
    on_click=set_page,
    args=("Viva examination room",)
)
        set_page("Viva examination room")
        st.rerun()

elif page == "Viva examination room":
    page_header("LIVE DEFENSE / 04", "AI examiner session", "One question at a time. Every score comes from your answer, not prefilled sample data.")
    if not project:
        st.warning("Analyze a project first. The examiner needs document context to ask relevant questions.")
        if st.button("INITIALIZE PROJECT", type="primary"):
            set_page("Project upload")
            st.rerun()
    else:
        if not questions:
            st.session_state.question_bank = generate_demo_questions(project)
            questions = st.session_state.question_bank
        if st.session_state.get("session_finished"):
            if st.button("START NEW VIVA SESSION", type="primary"):
                st.session_state.current_session_id = new_session_id()
                st.session_state.session_started_at = datetime.now(timezone.utc).isoformat()
                st.session_state.session_finished = False
                st.session_state.current_session_scores = []
                st.session_state.session_answer_count = 0
                st.session_state.question_index = 0
                st.session_state.pop("latest_feedback", None)
                st.rerun()
        current_index = st.session_state.question_index % len(questions)
        current_question = questions[current_index]
        level_index = next(
            (i for i, level in enumerate(LEVELS) if level[0] == current_question["level"]),
            0,
        )
        elapsed = int((datetime.now(timezone.utc) - datetime.fromisoformat(st.session_state.session_started_at)).total_seconds())
        minutes, seconds = divmod(elapsed, 60)
        top = st.columns([1.2, 1, 1, 1])
        top[0].markdown(f'<div class="mono">QUESTION {current_index + 1:02d} / {len(questions):02d}</div>', unsafe_allow_html=True)
        top[1].markdown(f'<span class="difficulty {current_question["difficulty"].lower().replace(" ", "-")}">{current_question["difficulty"]}</span>', unsafe_allow_html=True)
        top[2].markdown(f'<div class="mono">SESSION TIMER &nbsp; {minutes:02d}:{seconds:02d}</div>', unsafe_allow_html=True)
        top[3].markdown('<div class="mono" style="text-align:right;color:#D6FF3F">● EXAMINER ONLINE</div>', unsafe_allow_html=True)
        st.progress((current_index + 1) / len(questions), text=f"Level {level_index + 1} of 4 · {current_question['topic']}")
        st.markdown(
            f'<div class="question-panel"><div class="eyebrow">{html.escape(current_question["level"])} / {html.escape(current_question["difficulty"])}</div>'
            f'<h2 style="margin:.8rem 0 0;font-size:clamp(1.5rem,3vw,2.5rem)">{html.escape(current_question["question"])}</h2></div>',
            unsafe_allow_html=True,
        )
        answer_key = f"answer_text_{current_index}"
        voice_key = f"voice_answer_{current_index}"
        transcript_key = f"voice_transcript_{current_index}"
        with st.expander("Record a voice answer", icon=":material/mic:"):
            st.caption("Allow microphone access in your browser. The recording will be transcribed into the answer box for review.")
            voice_answer = st.audio_input("Record your answer", key=voice_key)
            if voice_answer and transcript_key not in st.session_state:
                try:
                    st.session_state[transcript_key] = transcribe_audio(
                        voice_answer.getvalue(),
                        voice_answer.name or "recording.wav",
                        api_key(),
                    )
                    st.success("Voice answer transcribed. Review it before submitting.")
                except ValueError as error:
                    st.warning(str(error))
                except Exception as error:
                    st.error(f"Voice transcription failed: {error}")
            if (
                transcript_key in st.session_state
                and not st.session_state.get(answer_key, "").strip()
            ):
                st.session_state[answer_key] = st.session_state[transcript_key]
        answer = st.text_area(
            "Your answer",
            key=answer_key,
            height=150,
            placeholder="Structure your answer: decision → reasoning → evidence → trade-off",
        )
        action_cols = st.columns([1.5, 1, 1, 2])
        with action_cols[0]:
            submit_answer = st.button("SUBMIT ANSWER", type="primary", icon=":material/send:")
        with action_cols[1]:
            if st.button("HINT", icon=":material/lightbulb:"):
                st.info(f"Consider the project context: {project['domain']}, {project['architecture']}, and {', '.join(project['technologies'][:3])}. Explain a reason and a trade-off.")
        with action_cols[2]:
            question_id = f"{current_question['level']}::{current_question['question']}"
            bookmarked = question_id in st.session_state.bookmarked_questions
            if st.button("SAVED" if bookmarked else "SAVE", icon=":material/bookmark:"):
                if bookmarked:
                    st.session_state.bookmarked_questions.remove(question_id)
                else:
                    st.session_state.bookmarked_questions.append(question_id)
                st.rerun()
        with action_cols[3]:
            if st.button("SKIP QUESTION", icon=":material/skip_next:"):
                st.session_state.question_index += 1
                st.session_state.pop("latest_feedback", None)
                st.rerun()
        if submit_answer:
            if not answer.strip():
                st.error("Write or transcribe an answer before submitting.")
            else:
                try:
                    feedback = (
                        live_answer_feedback(
                            current_question["question"],
                            answer,
                            project,
                            str((st.session_state.project_document or {}).get("text", "")),
                        )
                        if live_key else evaluate_demo_answer(current_question["question"], answer, project)
                    )
                    feedback["mode"] = "LIVE AI" if live_key else "DEMO SCORING"
                    st.session_state.latest_feedback = feedback
                    st.session_state.answer_records.append({
                        "question": current_question["question"],
                        "topic": current_question["topic"],
                        "level": current_question["level"],
                        "score": int(feedback["score"]),
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "answer": answer,
                    })
                    st.session_state.current_session_scores.append(int(feedback["score"]))
                    st.session_state.session_answer_count += 1
                    st.rerun()
                except (ValueError, json.JSONDecodeError) as error:
                    st.error(str(error))
                except Exception as error:
                    st.error(f"Feedback could not be generated: {error}")
        feedback = st.session_state.get("latest_feedback")
        if feedback:
            st.markdown("### Examiner feedback")
            status_chip(feedback["mode"], live=feedback["mode"] == "LIVE AI")
            st.metric("OVERALL ANSWER SCORE", f'{feedback["score"]}/100')
            feedback_cols = st.columns(4)
            for column, label, key in zip(
                feedback_cols,
                ("Technical accuracy", "Conceptual clarity", "Depth", "Confidence"),
                ("technical_accuracy", "conceptual_clarity", "depth", "confidence"),
            ):
                column.metric(label.upper(), f'{feedback[key]}%')
            st.markdown("**Missing technical points**")
            for missing_point in feedback["missing_points"]:
                st.write(f"- {missing_point}")
            st.markdown("**Reference answer**")
            st.info(feedback["reference_answer"])
            st.markdown("**Suggested answer structure**")
            st.info(feedback["suggested_answer"])
            if feedback.get("follow_up_question"):
                st.markdown("**Examiner follow-up**")
                st.write(feedback["follow_up_question"])
            elif not live_key:
                st.caption("A project-specific follow-up is generated with live AI; demo mode uses the question bank.")
            if st.button("NEXT QUESTION", type="primary", icon=":material/arrow_forward:"):
                st.session_state.question_index += 1
                st.session_state.pop("latest_feedback", None)
                st.rerun()
        if st.session_state.session_answer_count:
            st.markdown("")
            if st.button("FINISH AND SAVE SESSION", icon=":material/save:"):
                save_history_session(
                    st.session_state.current_session_id,
                    profile_name,
                    str(project["title"]),
                    st.session_state.session_started_at,
                    st.session_state.session_answer_count,
                    st.session_state.current_session_scores,
                )
                st.session_state.session_finished = True
                st.success("Viva session saved to local history.")
                st.rerun()

elif page == "Question bank":
    page_header("QUESTION INTELLIGENCE / 05", "Question bank", "Context-aware questions organized by four progressive examiner levels.")
    if not project:
        st.info("Upload and analyze a project to generate its question bank.")
        if st.button("OPEN PROJECT UPLOAD", type="primary"):
            set_page("Project upload")
            st.rerun()
    else:
        if not questions:
            st.session_state.question_bank = generate_demo_questions(project)
            questions = st.session_state.question_bank
        level_names = [level[0] + " — " + level[1] for level in LEVELS]
        selected_level = st.selectbox("Filter by difficulty", ["ALL LEVELS", *level_names])
        search = st.text_input("Search questions", placeholder="Search a topic or phrase", icon=":material/search:")
        show_bookmarks = st.toggle("Bookmarked only")
        visible = []
        for index, item in enumerate(questions):
            question_id = f"{item['level']}::{item['question']}"
            level_match = selected_level == "ALL LEVELS" or item["level"] in selected_level
            search_match = search.lower() in f"{item['question']} {item['topic']} {item['difficulty']}".lower()
            bookmark_match = not show_bookmarks or question_id in st.session_state.bookmarked_questions
            if level_match and search_match and bookmark_match:
                visible.append((index, item))
        st.caption(f"{len(visible)} questions · {len(st.session_state.bookmarked_questions)} bookmarked · Mode: {st.session_state.get('intelligence_mode', 'DEMO')}")
        for index, item in visible:
            with st.container(border=True):
                cols = st.columns([.5, 4, 1])
                cols[0].markdown(f'<span class="feature-index">{index + 1:02d}</span>', unsafe_allow_html=True)
                difficulty_class = html.escape(item["difficulty"].lower().replace(" ", "-"))
                cols[1].markdown(f'<span class="difficulty {difficulty_class}">{html.escape(item["difficulty"])}</span><p style="font-size:1.1rem;margin:.7rem 0">{html.escape(item["question"])}</p><span class="mono">{html.escape(item["topic"])}</span>', unsafe_allow_html=True)
                question_id = f"{item['level']}::{item['question']}"
                with cols[2]:
                    if st.button("UNSAVE" if question_id in st.session_state.bookmarked_questions else "SAVE", key=f"bookmark_{index}"):
                        if question_id in st.session_state.bookmarked_questions:
                            st.session_state.bookmarked_questions.remove(question_id)
                        else:
                            st.session_state.bookmarked_questions.append(question_id)
                        st.rerun()

elif page == "Performance analytics":
    page_header("PERFORMANCE INTELLIGENCE / 06", "Your knowledge gaps", "Track each recorded response; demo scores are heuristic, live scores are AI-generated.")
    if not st.session_state.answer_records:
        st.info("Complete viva questions to activate your personal performance analytics.")
        if st.button("START PRACTICE", type="primary"):
            set_page("Viva examination room")
            st.rerun()
    else:
        answers = st.session_state.answer_records
        scores_frame = pd.DataFrame(answers)
        kpis = st.columns(4)
        kpis[0].metric("OVERALL READINESS", f"{average_score}%")
        kpis[1].metric("TECHNICAL KNOWLEDGE", f"{round(scores_frame.score.mean())}%")
        kpis[2].metric("ANSWERS EVALUATED", len(answers))
        kpis[3].metric("BOOKMARKED", len(st.session_state.bookmarked_questions))
        left, right = st.columns([1, 1.2])
        with left:
            st.markdown("### Competency radar")
            competencies = {
                "Technical accuracy": average_score,
                "Conceptual clarity": average_score,
                "Depth": min(100, average_score + (5 if len(answers) > 2 else 0)),
                "Confidence": max(0, average_score - 4),
                "Communication": max(0, average_score - 2),
            }
            radar_values = list(competencies.values())
            radar_labels = list(competencies.keys())
            fig = go.Figure(go.Scatterpolar(
                r=radar_values + [radar_values[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                line={"color": "#D6FF3F", "width": 2},
                fillcolor="rgba(214,255,63,.13)",
            ))
            fig.update_layout(
                polar={"bgcolor": "rgba(0,0,0,0)", "radialaxis": {"range": [0, 100], "gridcolor": "#292D2D", "tickfont": {"color": "#858A87"}}, "angularaxis": {"gridcolor": "#292D2D", "tickfont": {"color": "#F3F0E8"}}},
                paper_bgcolor="rgba(0,0,0,0)", showlegend=False, height=360,
                margin={"l": 25, "r": 25, "t": 25, "b": 25},
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with right:
            st.markdown("### Score trajectory")
            trend = scores_frame.assign(Attempt=range(1, len(scores_frame) + 1))
            st.line_chart(trend, x="Attempt", y="score", color="#D6FF3F")
            st.markdown("### Difficulty progression")
            difficulty_order = ["LEVEL 01", "LEVEL 02", "LEVEL 03", "LEVEL 04"]
            difficulty_frame = (
                scores_frame.groupby("level", as_index=False)["score"].mean()
                .set_index("level").reindex(difficulty_order).dropna().reset_index()
            )
            if not difficulty_frame.empty:
                st.bar_chart(difficulty_frame, x="level", y="score", color="#FF9B42")
        st.markdown("### Topic signal")
        topic_frame = scores_frame.groupby("topic", as_index=False)["score"].mean().sort_values("score")
        st.bar_chart(topic_frame, x="topic", y="score", color="#D6FF3F")
        gaps = topic_frame[topic_frame["score"] < 70]
        if gaps.empty:
            st.success("No critical topic gaps detected from submitted answers. Continue with deeper difficulty levels.")
        else:
            for row in gaps.to_dict("records"):
                st.warning(f'{row["topic"]} — average {row["score"]:.0f}%. Revisit the related questions in the question bank.')

elif page == "Previous sessions":
    page_header("SESSION ARCHIVE / 07", "Previous sessions", "Completed viva sessions are stored in a local SQLite history database.")
    if history:
        frame = pd.DataFrame(history)
        frame = frame.rename(columns={
            "project_name": "Project",
            "started_at": "Started",
            "completed_at": "Finished",
            "question_count": "Answers",
            "average_score": "Average score",
        })
        frame["Average score"] = frame["Average score"].round(0).astype(int).astype(str) + "%"
        st.dataframe(frame, width="stretch", hide_index=True)
        st.caption(f"{len(history)} saved session(s) for {profile_name}.")
    else:
        st.markdown('<div class="panel"><div class="eyebrow">ARCHIVE EMPTY</div><h3>Your next defense starts here.</h3><p style="color:#858A87">Finish a viva session and it will appear in this local history.</p></div>', unsafe_allow_html=True)
        if st.button("ENTER EXAMINATION ROOM", type="primary"):
            set_page("Viva examination room")
            st.rerun()

elif page == "Settings & profile":
    page_header("OPERATOR SETTINGS / 08", "Profile & system", "Configure your local profile and inspect the active intelligence mode.")
    with st.form("profile_settings"):
        display_name = st.text_input("Display name", value=profile_name, max_chars=50)
        submitted = st.form_submit_button("SAVE PROFILE", type="primary")
        if submitted:
            st.session_state.profile_name = display_name.strip() or "Student"
            st.success("Profile updated.")
            st.rerun()
    st.markdown("### Intelligence engine")
    status_chip("LIVE GROQ AI" if live_key else "LOCAL DEMO MODE", live=bool(live_key))
    if live_key:
        st.success("GROQ_API_KEY is configured. Analysis, generated questions, examiner feedback, and assistant responses use live AI.")
    else:
        st.info("Demo mode is active. Document extraction is real; project signals and answer scores use transparent local heuristics. Add GROQ_API_KEY to the environment or Streamlit secrets to enable live model responses.")
    st.markdown("### Data & privacy")
    st.markdown(
        "- Uploaded document text remains in the current app session unless live AI is enabled.\n"
        "- Voice recordings are sent to Groq when a key is configured; demo-mode voice transcription uses Google's speech service.\n"
        "- Live AI sends the relevant document excerpt or answer to Groq for processing.\n"
        "- Completed session summaries are stored locally in `~/.viva-x/history.sqlite3`.\n"
        "- This prototype does not implement sign-in or multi-user account security."
    )
    if st.button("CLEAR CURRENT SESSION DATA", icon=":material/delete_sweep:"):
        for key in (
            "project_document",
            "project_analysis",
            "question_bank",
            "answer_records",
            "current_session_scores",
            "session_answer_count",
            "bookmarked_questions",
            "latest_feedback",
            "session_finished",
            "intelligence_mode",
            "assistant_messages",
            "assistant_mode",
            "question_index",
        ):
            st.session_state.pop(key, None)
        st.session_state.assistant_messages = [
            {
                "role": "assistant",
                "content": "VIVA-X support is online. Ask me about the interface or your project.",
            }
        ]
        st.session_state.assistant_mode = "DEMO ASSISTANT"
        st.session_state.question_index = 0
        st.session_state.session_answer_count = 0
        st.session_state.session_finished = False
        st.session_state.intelligence_mode = "DEMO ANALYSIS"
        st.session_state.current_session_id = new_session_id()
        st.session_state.session_started_at = datetime.now(timezone.utc).isoformat()
        st.success("Current in-memory project and practice data cleared. Saved session history is unchanged.")
        st.rerun()

