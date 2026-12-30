# AI Student Doubt Solving App

A lightweight, 100% local, open-source AI study assistant that answers student doubts across Mathematics, Physics, Chemistry, Computer Science, Biology, and Study Skills—without requiring any paid API keys or internet connection.

## Features
- **Local NLP Doubt Retrieval**: Uses TF-IDF vectorization and Cosine Similarity (`scikit-learn`) to match student questions against a curated knowledge base and surface the best explanation, key formula, and related topics.
- **Built-in Safe Math Solver**: Evaluates arithmetic expressions (e.g., `sqrt(144) * 5`) and solves simple linear equations (e.g., `solve 4x - 8 = 12`) step-by-step using Python's `ast` module.
- **Interactive Practice Quiz Generator**: Auto-generates multiple-choice formula/concept quizzes filtered by subject with instant feedback and explanations.
- **Knowledge Base Manager**: Browse existing topics and add custom Q&A notes directly through the UI.
- **Doubt History Tracking**: Logs asked questions with timestamps and confidence scores, with one-click CSV export.

## Tech Stack
- **Python 3.9+**
- **Streamlit** (Interactive web UI)
- **pandas & numpy** (Data management & quiz sampling)
- **scikit-learn** (TF-IDF & Cosine Similarity NLP engine)

## Project Structure
```text
ai_student_doubt_solver/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── data/
│   └── knowledge_base.csv     # Ready-to-run multi-subject Q&A dataset
└── utils/
    ├── __init__.py
    └── doubt_engine.py        # NLP retrieval engine & safe math solver
```

## Setup & Run Locally
1. **Extract the project folder** and open a terminal inside `ai_student_doubt_solver/`.
2. **(Optional) Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
The app will automatically open in your browser at `http://localhost:8501`.
