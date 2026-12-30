"""
doubt_engine.py - Local NLP Retrieval & Safe Math Solver for Student Doubts.
Uses TF-IDF + Cosine Similarity (scikit-learn) and a safe AST-based math evaluator.
No paid API keys or internet access required.
"""

import ast
import math
import operator
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Safe operators allowed in the built-in math calculator
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": lambda x: math.sin(math.radians(x)),
    "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "log": math.log10,
    "ln": math.log,
    "abs": abs,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCTIONS:
        val = _SAFE_FUNCTIONS[node.id]
        if isinstance(val, (int, float)):
            return val
        raise ValueError(f"Function '{node.id}' requires parentheses.")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_FUNCTIONS.get(node.func.id)
        if callable(func):
            args = [_eval_node(a) for a in node.args]
            return func(*args)
    raise ValueError("Unsupported mathematical expression.")


def try_solve_math(query: str) -> Optional[str]:
    """
    Detects simple arithmetic or algebraic expressions (e.g., '25 * 4 + 10',
    'solve 2x + 5 = 15', 'sqrt(144)') and returns a step-by-step solution string.
    Returns None if the query is not a recognized math expression.
    """
    text = query.strip().lower()
    # Remove common phrasing
    cleaned = re.sub(r"^(what is|calculate|compute|evaluate|solve)\s+", "", text).strip(" ?.=")
    cleaned = cleaned.replace("^", "**").replace("×", "*").replace("÷", "/")

    # Check for simple linear equation: ax + b = c
    lin_match = re.fullmatch(
        r"([+-]?\s*\d*\.?\d*)\s*x\s*([+-]\s*\d+\.?\d*)?\s*=\s*([+-]?\s*\d+\.?\d*)",
        cleaned.replace(" ", ""),
    )
    if lin_match:
        a_str, b_str, c_str = lin_match.groups()
        a = -1.0 if a_str == "-" else (1.0 if a_str in ("", "+") else float(a_str))
        b = float(b_str) if b_str else 0.0
        c = float(c_str)
        if a == 0:
            return "Invalid linear equation: coefficient of x cannot be 0."
        rhs = c - b
        x_val = rhs / a
        return (
            f"**Step-by-step Linear Equation Solution:**\n"
            f"1. Equation: `{a:g}x {b:+g} = {c:g}`\n"
            f"2. Subtract `{b:g}` from both sides: `{a:g}x = {rhs:g}`\n"
            f"3. Divide by `{a:g}`: **`x = {x_val:g}`**"
        )

    # Check if expression looks purely mathematical
    if re.fullmatch(r"[\d\s\+\-\*\/\(\)\.\,a-z]+", cleaned) and any(ch.isdigit() for ch in cleaned):
        if any(op in cleaned for op in ["+", "-", "*", "/", "sqrt", "sin", "cos", "tan", "log", "ln"]):
            try:
                tree = ast.parse(cleaned, mode="eval")
                result = _eval_node(tree.body)
                return f"**Calculated Result:**\n`{cleaned}` = **`{round(result, 6):g}`**"
            except Exception:
                return None
    return None


class DoubtSolverEngine:
    """TF-IDF + Cosine Similarity retrieval engine over a student knowledge base."""

    def __init__(self, kb_df: pd.DataFrame):
        self.df = kb_df.copy().reset_index(drop=True)
        self.df["search_text"] = (
            self.df["subject"].fillna("")
            + " "
            + self.df["topic"].fillna("")
            + " "
            + self.df["question"].fillna("")
            + " "
            + self.df["keywords"].fillna("")
            + " "
            + self.df["answer"].fillna("")
        )
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["search_text"])

    def search(
        self,
        query: str,
        subject_filter: str = "All",
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> Tuple[Optional[str], List[Dict]]:
        """
        Returns (math_solution_or_None, list_of_matched_kb_dicts).
        """
        math_solution = try_solve_math(query)

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        results = []
        for idx, score in enumerate(scores):
            row = self.df.iloc[idx]
            if subject_filter != "All" and row["subject"] != subject_filter:
                continue
            if score >= min_score:
                results.append(
                    {
                        "id": row["id"],
                        "subject": row["subject"],
                        "topic": row["topic"],
                        "question": row["question"],
                        "answer": row["answer"],
                        "formula_or_code": row["formula_or_code"],
                        "confidence": round(float(score) * 100, 1),
                    }
                )

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return math_solution, results[:top_k]

    def generate_practice_quiz(self, subject_filter: str = "All", n: int = 5) -> List[Dict]:
        """Generates simple multiple-choice practice cards from the knowledge base."""
        pool = self.df if subject_filter == "All" else self.df[self.df["subject"] == subject_filter]
        if len(pool) == 0:
            return []
        sampled = pool.sample(n=min(n, len(pool)), random_state=None)
        quiz = []
        all_formulas = self.df["formula_or_code"].dropna().unique().tolist()

        for _, row in sampled.iterrows():
            correct = row["formula_or_code"]
            distractors = [f for f in all_formulas if f != correct]
            rng = np.random.default_rng()
            chosen_distractors = rng.choice(
                distractors, size=min(3, len(distractors)), replace=False
            ).tolist()
            options = chosen_distractors + [correct]
            rng.shuffle(options)
            quiz.append(
                {
                    "subject": row["subject"],
                    "topic": row["topic"],
                    "question": row["question"],
                    "options": options,
                    "correct": correct,
                    "explanation": row["answer"],
                }
            )
        return quiz
