"""Document processing, demo intelligence, scoring, and local viva history."""

from __future__ import annotations

import io
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


HISTORY_DB = Path.home() / ".viva-x" / "history.sqlite3"

TECHNOLOGIES = (
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "React",
    "Angular", "Vue", "Node.js", "Flask", "Django", "FastAPI", "Streamlit",
    "TensorFlow", "PyTorch", "OpenCV", "MediaPipe", "scikit-learn",
    "PostgreSQL", "MySQL", "MongoDB", "SQLite", "Redis", "Firebase",
    "Docker", "Kubernetes", "AWS", "Azure", "GCP", "FAISS", "YOLO",
)

ALGORITHMS = (
    "neural network", "CNN", "convolutional neural network", "random forest",
    "decision tree", "K-means", "SVM", "support vector machine", "YOLO",
    "A*", "Dijkstra", "binary search", "sorting", "linear regression",
    "gradient descent", "face recognition", "object detection",
)

LEVELS = (
    ("LEVEL 01", "FOUNDATION"),
    ("LEVEL 02", "TECHNICAL"),
    ("LEVEL 03", "DEEP DIVE"),
    ("LEVEL 04", "EXPERT PANEL"),
)


def extract_document_text(filename: str, content: bytes) -> str:
    """Extract readable text from the supported project document formats."""
    extension = Path(filename).suffix.lower()
    if extension == ".txt":
        return content.decode("utf-8-sig", errors="replace")
    if extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if extension == ".docx":
        from docx import Document

        document = Document(io.BytesIO(content))
        sections = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            sections.extend(
                " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                for row in table.rows
            )
        return "\n".join(sections).strip()
    if extension == ".pptx":
        from pptx import Presentation

        presentation = Presentation(io.BytesIO(content))
        slides = []
        for slide_number, slide in enumerate(presentation.slides, start=1):
            shapes_text = [
                shape.text.strip()
                for shape in slide.shapes
                if getattr(shape, "has_text_frame", False) and shape.text.strip()
            ]
            if shapes_text:
                slides.append(f"Slide {slide_number}\n" + "\n".join(shapes_text))
        return "\n\n".join(slides).strip()
    raise ValueError("Supported file formats are PDF, DOCX, PPTX, and TXT.")


def analyze_project(filename: str, text: str) -> dict[str, object]:
    """Build a transparent, rule-based project profile for demo mode."""
    lines = [line.strip(" \t#-*") for line in text.splitlines() if line.strip()]
    title = next((line for line in lines if 8 <= len(line) <= 100), Path(filename).stem)
    searchable = text.lower()

    technologies = [
        technology
        for technology in TECHNOLOGIES
        if re.search(rf"(?<!\w){re.escape(technology.lower())}(?!\w)", searchable)
    ]
    algorithms = [
        algorithm
        for algorithm in ALGORITHMS
        if algorithm.lower() in searchable
    ]
    domain_signals = {
        "Artificial intelligence": ("machine learning", "artificial intelligence", "neural", "model training"),
        "Computer vision": ("computer vision", "image processing", "object detection", "face recognition"),
        "Web application": ("frontend", "web application", "browser", "user interface", "website"),
        "Data and analytics": ("analytics", "data pipeline", "visualization", "dataset"),
        "Internet of things": ("sensor", "iot", "microcontroller", "embedded"),
        "Healthcare": ("patient", "healthcare", "medical", "clinical"),
        "Education": ("student", "learning", "education", "classroom"),
    }
    domains = [
        domain for domain, terms in domain_signals.items()
        if any(term in searchable for term in terms)
    ]
    architecture_signals = (
        ("Microservices", ("microservice", "service-oriented")),
        ("Client-server", ("client-server", "client server", "rest api", "backend", "frontend")),
        ("Layered architecture", ("presentation layer", "business layer", "data layer", "three-tier")),
        ("Machine-learning pipeline", ("training data", "inference", "model training", "preprocessing")),
    )
    architecture = next(
        (name for name, signals in architecture_signals if any(signal in searchable for signal in signals)),
        "Not specified in document",
    )
    heading_lines = [
        line for line in lines
        if 3 <= len(line) <= 70 and (line.isupper() or line.endswith(":"))
    ]
    modules = [line.rstrip(":") for line in heading_lines[:6]]
    if not modules:
        modules = ["Requirements and core workflow", "Application interface", "Data processing"]
    complexity = min(
        96,
        max(18, 22 + len(technologies) * 5 + len(algorithms) * 7 + min(len(lines) // 8, 24)),
    )
    return {
        "title": title,
        "technologies": technologies or ["No technologies confidently detected"],
        "domain": ", ".join(domains[:2]) or "General software project",
        "architecture": architecture,
        "modules": modules,
        "algorithms": algorithms or ["No named algorithms confidently detected"],
        "complexity": complexity,
        "word_count": len(text.split()),
        "line_count": len(lines),
        "weak_areas": _find_weak_areas(searchable),
    }


def _find_weak_areas(text: str) -> list[str]:
    checks = (
        ("Testing strategy", ("unit test", "integration test", "test case", "testing")),
        ("Security considerations", ("security", "authentication", "authorization", "encryption")),
        ("Scalability", ("scalability", "load balancing", "horizontal scaling")),
        ("Deployment approach", ("deployment", "production", "container", "docker")),
    )
    return [label for label, signals in checks if not any(signal in text for signal in signals)]


def generate_demo_questions(project: dict[str, object]) -> list[dict[str, str]]:
    technologies = project["technologies"]
    technology = technologies[0] if technologies and "No technologies" not in technologies[0] else "your chosen technology"
    architecture = project["architecture"]
    modules = project["modules"]
    module = modules[0] if modules else "your main module"
    algorithms = project["algorithms"]
    algorithm = algorithms[0] if algorithms and "No named" not in algorithms[0] else "the main logic"

    return [
        {"level": "LEVEL 01", "difficulty": "FOUNDATION", "topic": "Project overview",
         "question": f"What problem does {project['title']} solve, and who benefits from it?"},
        {"level": "LEVEL 01", "difficulty": "FOUNDATION", "topic": "Project overview",
         "question": f"Walk me through the main workflow in {project['title']}."},
        {"level": "LEVEL 02", "difficulty": "TECHNICAL", "topic": "Technology choices",
         "question": f"Why did you choose {technology} for this project, and what alternatives did you consider?"},
        {"level": "LEVEL 02", "difficulty": "TECHNICAL", "topic": "Architecture",
         "question": f"Explain the {architecture} used in your project and how its components communicate."},
        {"level": "LEVEL 03", "difficulty": "DEEP DIVE", "topic": "Implementation",
         "question": f"Describe how {module} works internally and how you would test its edge cases."},
        {"level": "LEVEL 03", "difficulty": "DEEP DIVE", "topic": "Algorithms",
         "question": f"Explain {algorithm} in your project, including its trade-offs and limitations."},
        {"level": "LEVEL 04", "difficulty": "EXPERT PANEL", "topic": "Scalability",
         "question": "Your usage grows by 100 times overnight. Which part fails first, and how would you redesign it?"},
        {"level": "LEVEL 04", "difficulty": "EXPERT PANEL", "topic": "Reliability",
         "question": "A critical dependency becomes unavailable during a live demonstration. How does your system fail safely?"},
        {"level": "LEVEL 04", "difficulty": "EXPERT PANEL", "topic": "Security",
         "question": "What is the most serious threat to this system, and what concrete mitigation would you implement first?"},
    ]


def evaluate_demo_answer(question: str, answer: str, project: dict[str, object]) -> dict[str, object]:
    """Score answer substance with explicit, explainable demo-mode heuristics."""
    normalized = answer.lower()
    word_count = len(answer.split())
    technologies = [
        value for value in project["technologies"]
        if "No technologies" not in value and value.lower() in normalized
    ]
    reasoning = sum(
        marker in normalized
        for marker in ("because", "therefore", "trade-off", "however", "for example", "which means")
    )
    detail_score = min(100, word_count * 2)
    relevance_score = min(100, 45 + len(technologies) * 18 + reasoning * 10)
    clarity_score = min(100, 35 + min(word_count, 45) + reasoning * 8)
    accuracy_score = min(100, 50 + len(technologies) * 15 + reasoning * 8)
    score = round((detail_score + relevance_score + clarity_score + accuracy_score) / 4)
    missing = []
    if not technologies:
        missing.append("Connect your explanation to a specific technology or design decision.")
    if reasoning == 0:
        missing.append("Explain why the approach fits the requirements and mention a trade-off.")
    if word_count < 35:
        missing.append("Add a concrete implementation detail or example.")
    if not missing:
        missing.append("Discuss testing evidence and one limitation to make the answer more complete.")

    suggested = (
        f"For “{question}”, start with the decision, tie it to the project requirements, "
        "explain how it was implemented, compare one alternative, and close with a limitation "
        "or test result. This is a response structure, not a claim about undocumented implementation."
    )
    technologies_in_project = [
        value for value in project.get("technologies", [])
        if "No technologies" not in value
    ]
    evidence = [
        f"The project is titled {project.get('title', 'the project')} "
        f"and is classified as {project.get('domain', 'a software project')}."
    ]
    if project.get("architecture") != "Not specified in document":
        evidence.append(f"The document identifies a {project.get('architecture')} architecture.")
    if technologies_in_project:
        evidence.append(f"It names these technologies: {', '.join(technologies_in_project[:6])}.")
    modules = [
        value for value in project.get("modules", [])
        if value not in ("Requirements and core workflow", "Application interface", "Data processing")
    ]
    if modules:
        evidence.append(f"Documented modules include {', '.join(modules[:4])}.")
    reference_answer = (
        "A document-grounded reference answer: "
        + " ".join(evidence)
        + " To fully answer the examiner, explain how the relevant part works, why it was chosen, "
        "and what trade-off or test evidence supports it. The report does not establish additional "
        "implementation details, so verify those against your source code rather than guessing."
    )
    return {
        "score": score,
        "technical_accuracy": accuracy_score,
        "conceptual_clarity": clarity_score,
        "depth": detail_score,
        "confidence": relevance_score,
        "missing_points": missing,
        "suggested_answer": suggested,
        "reference_answer": reference_answer,
    }


def transcribe_audio(audio_bytes: bytes, filename: str, groq_api_key: str | None = None) -> str:
    """Transcribe browser-recorded WAV audio with Groq or the Google speech fallback."""
    if not audio_bytes:
        raise ValueError("The audio recording is empty. Please record your message again.")

    if groq_api_key:
        from groq import Groq

        response = Groq(api_key=groq_api_key).audio.transcriptions.create(
            file=(filename, audio_bytes),
            model="whisper-large-v3-turbo",
            response_format="json",
        )
        transcript = response.text
    else:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        recognizer.operation_timeout = 20
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            recording = recognizer.record(source)
        transcript = recognizer.recognize_google(recording, language="en-US")

    transcript = transcript.strip()
    if not transcript:
        raise ValueError("No speech was detected. Please speak clearly and try again.")
    return transcript


def start_history_db(db_path: Path = HISTORY_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=5)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS viva_sessions (
                session_id TEXT PRIMARY KEY,
                profile_name TEXT NOT NULL,
                project_name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                question_count INTEGER NOT NULL DEFAULT 0,
                average_score REAL NOT NULL DEFAULT 0
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


def save_history_session(
    session_id: str,
    profile_name: str,
    project_name: str,
    started_at: str,
    question_count: int,
    scores: list[int],
    db_path: Path = HISTORY_DB,
) -> None:
    start_history_db(db_path)
    completed_at = datetime.now(timezone.utc).isoformat()
    average_score = sum(scores) / len(scores) if scores else 0
    connection = sqlite3.connect(db_path, timeout=5)
    try:
        connection.execute(
            """
            INSERT INTO viva_sessions
                (session_id, profile_name, project_name, started_at,
                 completed_at, question_count, average_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                project_name = excluded.project_name,
                completed_at = excluded.completed_at,
                question_count = excluded.question_count,
                average_score = excluded.average_score
            """,
            (
                session_id,
                profile_name,
                project_name,
                started_at,
                completed_at,
                question_count,
                average_score,
            ),
        )
        connection.commit()
    finally:
        connection.close()


def load_history(profile_name: str, db_path: Path = HISTORY_DB) -> list[dict[str, object]]:
    if not db_path.exists():
        return []
    connection = sqlite3.connect(db_path, timeout=5)
    try:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT project_name, started_at, completed_at, question_count, average_score
            FROM viva_sessions
            WHERE profile_name = ?
            ORDER BY started_at DESC
            """,
            (profile_name,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def new_session_id() -> str:
    return str(uuid4())
