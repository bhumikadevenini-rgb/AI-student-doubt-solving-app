"""
AI Student Doubt Solving App
----------------------------
A 100% local, open-source interactive study assistant built with Streamlit,
pandas, and scikit-learn. It answers student doubts using a TF-IDF + Cosine
Similarity retrieval engine over a curated multi-subject knowledge base, solves
arithmetic and simple linear equations step-by-step, logs doubt history, supports
adding custom Q&A notes, and generates quick practice quizzes.
"""

import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from utils.doubt_engine import DoubtSolverEngine

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
DATA_DIR = "data"
KB_PATH = os.path.join(DATA_DIR, "knowledge_base.csv")
HISTORY_PATH = os.path.join(DATA_DIR, "doubt_history.json")

st.set_page_config(
    page_title="AI Student Doubt Solver",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper Functions for Data Persistence
# ---------------------------------------------------------------------------
@st.cache_data
def load_knowledge_base() -> pd.DataFrame:
    return pd.read_csv(KB_PATH)


def save_knowledge_base(df: pd.DataFrame) -> None:
    df.to_csv(KB_PATH, index=False)
    load_knowledge_base.clear()


def load_history() -> list:
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history: list) -> None:
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ---------------------------------------------------------------------------
# Initialize App State
# ---------------------------------------------------------------------------
kb_df = load_knowledge_base()
engine = DoubtSolverEngine(kb_df)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your **AI Student Doubt Solver**. Ask me any concept question "
                "in **Mathematics, Physics, Chemistry, Computer Science, Biology**, or "
                "give me a quick math expression like `solve 3x + 7 = 22` or `sqrt(144) * 5`."
            ),
        }
    ]

if "history" not in st.session_state:
    st.session_state.history = load_history()

if "quiz_items" not in st.session_state:
    st.session_state.quiz_items = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 Doubt Solver")
    st.caption("Local NLP Engine • Zero Paid APIs")

    subjects = ["All"] + sorted(kb_df["subject"].unique().tolist())
    selected_subject = st.selectbox("Filter by Subject", subjects)

    st.divider()
    st.subheader("💡 Try Asking:")
    sample_questions = [
        "How do I solve a quadratic equation?",
        "solve 4x - 8 = 12",
        "What is the difference between stack and queue?",
        "What is Bayes' Theorem?",
        "Explain Newton's laws of motion",
        "How does TF-IDF work?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state.pending_prompt = q

    st.divider()
    st.metric("Knowledge Base Topics", len(kb_df))
    st.metric("Doubts Asked", len(st.session_state.history))


# ---------------------------------------------------------------------------
# Main Interface Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_quiz, tab_kb, tab_history = st.tabs(
    ["💬 Ask a Doubt", "📝 Quick Quiz", "📚 Knowledge Base", "🕘 Doubt History"]
)

# --- TAB 1: CHAT / DOUBT SOLVING ---
with tab_chat:
    st.header("Ask Your Doubt")
    st.write("Get instant explanations, key formulas, and step-by-step math solutions.")

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Handle input from chat box or sidebar quick-ask button
    user_prompt = st.chat_input("Type your question or math expression here...")
    if "pending_prompt" in st.session_state:
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        math_sol, matches = engine.search(
            user_prompt, subject_filter=selected_subject, top_k=3
        )

        response_parts = []
        if math_sol:
            response_parts.append(math_sol)

        if matches:
            best = matches[0]
            response_parts.append(
                f"### {best['topic']} ({best['subject']})
"
                f"**Matched Question:** *{best['question']}*  
"
                f"**Confidence:** `{best['confidence']}%`

"
                f"{best['answer']}

"
                f"**Key Formula / Concept:** `{best['formula_or_code']}`"
            )
            if len(matches) > 1:
                related = "
".join(
                    [f"- **{m['topic']}** ({m['subject']}): *{m['question']}* (`{m['confidence']}%`)" for m in matches[1:]]
                )
                response_parts.append(f"**Related Topics:**
{related}")
        elif not math_sol:
            response_parts.append(
                "I couldn't find a strong match in the local knowledge base yet. "
                "Try rephrasing your question, switching the subject filter to **All**, "
                "or add your own note in the **Knowledge Base** tab!"
            )

        final_reply = "

---

".join(response_parts)
        st.session_state.messages.append({"role": "assistant", "content": final_reply})
        with st.chat_message("assistant"):
            st.markdown(final_reply)

        # Log doubt to history
        st.session_state.history.insert(
            0,
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "subject_filter": selected_subject,
                "query": user_prompt,
                "top_match": matches[0]["topic"] if matches else ("Math Solver" if math_sol else "No Match"),
                "confidence": matches[0]["confidence"] if matches else (100.0 if math_sol else 0.0),
            },
        )
        save_history(st.session_state.history)


# --- TAB 2: QUICK PRACTICE QUIZ ---
with tab_quiz:
    st.header("Practice Quiz Generator")
    st.write("Test your understanding of key formulas and concepts.")

    col1, col2 = st.columns([2, 1])
    with col1:
        quiz_subject = st.selectbox("Select Subject for Quiz", subjects, key="quiz_subj")
    with col2:
        num_q = st.slider("Number of Questions", 3, 10, 5)

    if st.button("Generate New Quiz", type="primary"):
        st.session_state.quiz_items = engine.generate_practice_quiz(quiz_subject, n=num_q)

    if st.session_state.quiz_items:
        score = 0
        for idx, item in enumerate(st.session_state.quiz_items):
            st.markdown(f"**Q{idx + 1} [{item['subject']} - {item['topic']}]:** {item['question']}")
            choice = st.radio(
                "Choose the matching formula/concept:",
                item["options"],
                key=f"quiz_q_{idx}",
                index=None,
            )
            if choice is not None:
                if choice == item["correct"]:
                    st.success("Correct!")
                    score += 1
                else:
                    st.error(f"Not quite. Correct answer: `{item['correct']}`")
                with st.expander("View explanation"):
                    st.write(item["explanation"])
            st.divider()

        st.info(f"**Current Score:** {score} / {len(st.session_state.quiz_items)}")


# --- TAB 3: KNOWLEDGE BASE MANAGER ---
with tab_kb:
    st.header("Knowledge Base Manager")
    st.write("Browse existing study topics or add your own custom Q&A pairs.")

    st.dataframe(kb_df[["subject", "topic", "question", "formula_or_code"]], use_container_width=True)

    st.subheader("➕ Add a Custom Doubt / Note")
    with st.form("add_note_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        new_subject = c1.text_input("Subject", placeholder="e.g., Mathematics")
        new_topic = c2.text_input("Topic", placeholder="e.g., Matrices")
        new_question = st.text_input("Question", placeholder="e.g., What is a determinant?")
        new_answer = st.text_area("Answer / Explanation")
        new_formula = st.text_input("Key Formula or Code Snippet (optional)", placeholder="det = ad - bc")
        new_keywords = st.text_input("Keywords (comma-separated)", placeholder="matrix, determinant, inverse")

        submitted = st.form_submit_button("Add to Knowledge Base")
        if submitted:
            if new_subject and new_topic and new_question and new_answer:
                new_id = f"custom_{len(kb_df) + 1:03d}"
                new_row = pd.DataFrame(
                    [
                        {
                            "id": new_id,
                            "subject": new_subject.strip(),
                            "topic": new_topic.strip(),
                            "question": new_question.strip(),
                            "answer": new_answer.strip(),
                            "formula_or_code": new_formula.strip() or "N/A",
                            "keywords": new_keywords.strip(),
                        }
                    ]
                )
                updated_df = pd.concat([kb_df, new_row], ignore_index=True)
                save_knowledge_base(updated_df)
                st.success(f"Added '{new_topic}' to the knowledge base! Refreshing...")
                st.rerun()
            else:
                st.warning("Please fill in Subject, Topic, Question, and Answer.")


# --- TAB 4: HISTORY ---
with tab_history:
    st.header("Doubt History")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            csv_data = hist_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download History (CSV)",
                data=csv_data,
                file_name="doubt_history.csv",
                mime="text/csv",
            )
        with col_b:
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                save_history([])
                st.rerun()
    else:
        st.write("No doubts logged yet. Ask a question in the **Ask a Doubt** tab!")
