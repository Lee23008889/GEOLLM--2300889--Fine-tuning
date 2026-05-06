# =========================
# Qwen3-1.7B BASE Inference + Keyword/Human Evaluation Template
# Fair comparison version for EN3300 V7 benchmark on Falcon
#
# Purpose:
#   - Run the unfine-tuned/base Qwen3-1.7B model on the same V7 benchmark.
#   - Use the same prompt style and same scoring logic as the fine-tuned
#     keyword/human evaluation script.
#   - Keep keyword_score as the only automated metric.
#   - Add blank human-evaluation columns so base and fine-tuned outputs can be
#     marked using the same human marking scheme.
#
# Main differences from the older base-eval script:
#   - removes passage ranking, semantic similarity, exact match and weighted score
#   - removes Hugging Face API scoring calls
#   - uses EN3300_Test_v7_benchmark.csv by default
#   - outputs the same scoring/human-evaluation columns as the fine-tuned script
# =========================

import os
import re
import warnings
from collections import Counter

import pandas as pd
import torch
from unsloth import FastLanguageModel

warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# USER SETTINGS
# =========================
PROJECT_DIR = "/shared/home1/c.c23008889/qwen3_falcon"

# Use the same underlying base model family as the LoRA fine-tuning script.
# You can override this in bash if needed, for example:
# MODEL_NAME="Qwen/Qwen3-1.7B" python run_qwen3_1p7b_base_v7_keyword_human_fair.py
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
)

MODEL_LABEL = os.getenv("MODEL_LABEL", "qwen3_1.7B_base_keyword_human")

ENABLE_THINKING = os.getenv("ENABLE_THINKING", "false").lower() == "true"
ENABLE_TYPE_CONDITIONING = os.getenv("ENABLE_TYPE_CONDITIONING", "true").lower() == "true"
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"

# Use the exact same benchmark file as the fine-tuned comparison run.
DATASET_PATH = os.getenv(
    "DATASET_PATH",
    f"{PROJECT_DIR}/EN3300_Test_v7_benchmark_keyword_human_v2.csv",
)

MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "1536"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "260"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.05"))
NUMBER_TOLERANCE = float(os.getenv("NUMBER_TOLERANCE", "0.05"))  # 5% tolerance

OUTPUT_DIR = os.getenv("OUTPUT_DIR", f"{PROJECT_DIR}/outputs")

RESULTS_FILE = os.getenv(
    "RESULTS_FILE",
    f"{OUTPUT_DIR}/test_results_{MODEL_LABEL}_keyword_human.txt",
)

PREDICTIONS_FILE = os.getenv(
    "PREDICTIONS_FILE",
    f"{OUTPUT_DIR}/test_predictions_{MODEL_LABEL}_keyword_human.csv",
)

SUMMARY_FILE = os.getenv(
    "SUMMARY_FILE",
    f"{OUTPUT_DIR}/test_summary_{MODEL_LABEL}_keyword_human.txt",
)

SUMMARY_CSV_FILE = os.getenv(
    "SUMMARY_CSV_FILE",
    f"{OUTPUT_DIR}/test_summary_{MODEL_LABEL}_keyword_human_by_type.csv",
)

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "You are a geotechnical engineering assistant. "
        "Prioritise technical correctness, correct geotechnical terminology, "
        "correct numerical values and correct units. "
        "Answer directly and concisely. Do not add unsupported information."
    ),
)

# Stopwords used only when a manual Required Keywords column is absent.
STOPWORDS = {
    "the", "and", "with", "from", "that", "this", "into", "their", "there",
    "which", "when", "where", "have", "has", "been", "were", "will", "would",
    "could", "should", "about", "between", "than", "then", "they", "them",
    "also", "such", "using", "used", "use", "for", "are", "was", "your", "you",
    "answer", "final", "question", "calculate", "determine", "explain", "describe",
    "given", "soil", "value", "values", "result", "therefore", "because", "hence",
}

# Same lightweight synonym map as the fine-tuned keyword/human script.
SYNONYMS = {
    "moisture content": ["water content"],
    "water content": ["moisture content"],
    "unit weight": ["bulk unit weight", "gamma", "γ"],
    "dry unit weight": ["dry density", "gamma dry", "γd"],
    "effective stress": ["effective vertical stress", "sigma prime", "σ'"],
    "pore water pressure": ["pore pressure", "u"],
    "shear strength": ["soil strength", "shearing resistance"],
    "friction angle": ["angle of shearing resistance", "phi", "φ"],
    "cohesion": ["c prime", "c'"],
    "liquid limit": ["ll"],
    "plastic limit": ["pl"],
    "plasticity index": ["pi"],
    "standard penetration test": ["spt"],
    "cone penetration test": ["cpt"],
    "coefficient of consolidation": ["cv", "c_v"],
}

# =========================
# TEXT HELPERS
# =========================

def normalize_nan(value) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    if value.lower() == "nan":
        return ""
    return value


def normalize_text(text: str) -> str:
    text = normalize_nan(text).lower()
    text = text.replace("γ", " gamma ")
    text = text.replace("φ", " phi ")
    text = text.replace("σ", " sigma ")
    text = re.sub(r"[^a-z0-9%./'+-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_unit(text: str) -> str:
    text = normalize_nan(text).lower().strip()
    replacements = {
        " ": "",
        "kn/m^3": "kn/m3",
        "knm-3": "kn/m3",
        "knm^-3": "kn/m3",
        "kilonewtonspercubicmetre": "kn/m3",
        "kilonewtonspercubicmeter": "kn/m3",
        "percent": "%",
        "percentage": "%",
        "degrees": "degree",
        "deg": "degree",
    }
    text = text.replace("³", "3")
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def normalize_question_type(qtype: str) -> str:
    qtype = normalize_nan(qtype)
    mapping = {
        "interprative judgement": "Interpretative Judgement",
        "interpretative judgement": "Interpretative Judgement",
        "basic recall": "Basic Recall",
        "procedural judgement": "Procedural Judgement",
        "negative testing": "Negative Testing",
        "numerical calculations": "Numerical Calculations",
    }
    return mapping.get(qtype.lower(), qtype)


def load_csv_robust(csv_path: str) -> pd.DataFrame:
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_error = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"Loaded CSV with encoding: {enc}")
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError as e:
            last_error = e
            print(f"Failed with encoding {enc}: {e}")

    raise RuntimeError(
        f"Could not read CSV file with tried encodings {encodings_to_try}.\n"
        f"Last error: {last_error}"
    )


def clean_prediction(text: str) -> str:
    text = normalize_nan(text)
    text = re.sub(r"<\|im_end\|>", "", text)
    text = re.sub(r"<\|endoftext\|>", "", text)
    return text.strip()


def extract_numbers(text: str):
    pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    nums = re.findall(pattern, normalize_nan(text))
    values = []
    for n in nums:
        try:
            values.append(float(n))
        except ValueError:
            pass
    return values


def number_present(required_value: float, prediction: str, tolerance: float = NUMBER_TOLERANCE) -> bool:
    pred_nums = extract_numbers(prediction)
    if not pred_nums:
        return False
    for p in pred_nums:
        if abs(required_value) < 1e-9:
            if abs(p - required_value) <= tolerance:
                return True
        else:
            rel_err = abs(p - required_value) / max(abs(required_value), 1e-9)
            if rel_err <= tolerance:
                return True
    return False


def phrase_present(keyword: str, prediction: str) -> bool:
    keyword_norm = normalize_text(keyword)
    pred_norm = normalize_text(prediction)

    if not keyword_norm:
        return False

    # Direct phrase match.
    if keyword_norm in pred_norm:
        return True

    # Synonym match.
    candidates = SYNONYMS.get(keyword_norm, [])
    for candidate in candidates:
        if normalize_text(candidate) in pred_norm:
            return True

    # Multi-word fallback: all meaningful words appear somewhere in the answer.
    words = [
        w for w in re.findall(r"[a-zA-Z0-9]+", keyword_norm)
        if len(w) >= 2 and w not in STOPWORDS
    ]
    if len(words) >= 2:
        pred_words = set(re.findall(r"[a-zA-Z0-9]+", pred_norm))
        return all(w in pred_words for w in words)

    return False


# =========================
# KEYWORD SCORING
# =========================

def split_required_keywords(value: str):
    value = normalize_nan(value)
    if not value:
        return []

    # Recommended separator is semicolon. Pipe is also accepted.
    parts = re.split(r"[;|]", value)
    return [p.strip() for p in parts if p.strip()]


def auto_keywords_from_reference(reference: str, qtype: str, max_keywords: int = 8):
    """
    Fallback only. For final evaluation, add a manual Required Keywords column.
    """
    reference = normalize_nan(reference)
    qtype = normalize_question_type(qtype)
    keywords = []

    if qtype == "Numerical Calculations":
        nums = extract_numbers(reference)
        if nums:
            # Use the last number as the likely final answer.
            keywords.append(f"NUMBER:{nums[-1]:g}")

        unit_patterns = [
            r"kN/m\^?3", r"kN/m3", r"kPa", r"MPa", r"m/s", r"mm", r"cm", r"m",
            r"%", r"percent", r"degree", r"degrees", r"g", r"kg", r"N", r"kN",
        ]
        for pat in unit_patterns:
            m = re.search(pat, reference, flags=re.IGNORECASE)
            if m:
                keywords.append(f"UNIT:{m.group(0)}")
                break

    words = [
        w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", normalize_text(reference))
        if len(w) >= 5 and w not in STOPWORDS
    ]

    counts = Counter(words)
    for word, _ in counts.most_common(max_keywords):
        if word not in keywords:
            keywords.append(word)

    return keywords[:max_keywords]


def get_required_keywords(row: dict):
    for col in [
        "Required Keywords",
        "required_keywords",
        "Required keywords",
        "Keywords",
        "keywords",
        "Key Terms",
        "key_terms",
    ]:
        if col in row and normalize_nan(row.get(col, "")):
            return split_required_keywords(row.get(col, ""))

    return auto_keywords_from_reference(
        row.get("Final Solution", ""),
        row.get("Type of Question", ""),
    )


def score_required_keywords(required_keywords, prediction: str):
    matched = []
    missed = []

    for kw in required_keywords:
        kw_clean = normalize_nan(kw)
        kw_upper = kw_clean.upper()

        if kw_upper.startswith("NUMBER:"):
            raw = kw_clean.split(":", 1)[1].strip()
            try:
                required_value = float(raw)
                ok = number_present(required_value, prediction)
            except ValueError:
                ok = phrase_present(raw, prediction)

        elif kw_upper.startswith("UNIT:"):
            raw = kw_clean.split(":", 1)[1].strip()
            pred_unit_norm = normalize_unit(prediction)
            required_unit_norm = normalize_unit(raw)
            ok = required_unit_norm in pred_unit_norm if required_unit_norm else False

        else:
            ok = phrase_present(kw_clean, prediction)

        if ok:
            matched.append(kw_clean)
        else:
            missed.append(kw_clean)

    if not required_keywords:
        score = 1.0
    else:
        score = len(matched) / len(required_keywords)

    return score, matched, missed


def keyword_band(score: float) -> str:
    if score >= 0.85:
        return "Strong"
    if score >= 0.70:
        return "Good"
    if score >= 0.50:
        return "Partial"
    return "Weak"


# =========================
# PROMPT BUILDING
# =========================

def build_user_content(row: dict) -> str:
    q = normalize_nan(row.get("Question", ""))
    qtype = normalize_question_type(row.get("Type of Question", ""))

    if not ENABLE_TYPE_CONDITIONING or not qtype:
        return q

    if qtype == "Numerical Calculations":
        objective = (
            "Solve the calculation correctly. Show only essential formula/substitution steps. "
            "Give the final value with the correct unit."
        )
    elif qtype == "Basic Recall":
        objective = (
            "Define the concept clearly and include the key geotechnical terms needed for correctness."
        )
    elif qtype == "Procedural Judgement":
        objective = (
            "State the recommended procedure or decision, then give the engineering reason."
        )
    elif qtype == "Interpretative Judgement":
        objective = (
            "Interpret the engineering meaning of the information and justify the conclusion."
        )
    elif qtype == "Negative Testing":
        objective = (
            "State whether the claim/procedure is correct or incorrect, correct it if needed, "
            "and explain the reason."
        )
    else:
        objective = "Answer the question accurately using geotechnical engineering reasoning."

    return (
        f"Question type: {qtype}\n"
        f"Answer objective: {objective}\n"
        f"Question: {q}"
    )


# =========================
# MAIN SCRIPT
# =========================

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Run this on a GPU node, not the login node.")

    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))
    print("Base model name:", MODEL_NAME)
    print("Model label:", MODEL_LABEL)
    print("Thinking mode:", ENABLE_THINKING)
    print("Type conditioning:", ENABLE_TYPE_CONDITIONING)
    print("Load in 4-bit:", LOAD_IN_4BIT)
    print("Dataset path:", DATASET_PATH)
    print("Predictions file:", PREDICTIONS_FILE)
    print("Results file:", RESULTS_FILE)
    print("Summary file:", SUMMARY_FILE)
    print("Automated metrics: keyword_score only")
    print()

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset CSV not found:\n{DATASET_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PREDICTIONS_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_CSV_FILE), exist_ok=True)

    df = load_csv_robust(DATASET_PATH)
    required = ["Question"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    for col in ["Type of Question", "Question", "Mid-step calcs", "Final Solution", "Required Keywords"]:
        if col not in df.columns:
            df[col] = ""

    df["Type of Question"] = df["Type of Question"].map(normalize_question_type)
    df["Question"] = df["Question"].map(normalize_nan)
    df["Mid-step calcs"] = df["Mid-step calcs"].map(normalize_nan)
    df["Final Solution"] = df["Final Solution"].map(normalize_nan)
    df["Required Keywords"] = df["Required Keywords"].map(normalize_nan)

    df = df[df["Question"] != ""].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("Dataset contains 0 usable questions after cleaning.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        load_in_8bit=False,
        full_finetuning=False,
    )
    FastLanguageModel.for_inference(model)

    predictions = []
    txt_lines = [
        f"MODEL_LABEL: {MODEL_LABEL}",
        f"MODEL_NAME: {MODEL_NAME}",
        f"DATASET_PATH: {DATASET_PATH}",
        f"ENABLE_THINKING: {ENABLE_THINKING}",
        f"ENABLE_TYPE_CONDITIONING: {ENABLE_TYPE_CONDITIONING}",
        "AUTOMATED METRIC: keyword_score only",
        "HUMAN EVALUATION: fill the human_* columns in the CSV manually",
        "NOTE: This is the base model comparison run, using the same scoring columns as the fine-tuned run.",
        "=" * 100,
        "",
    ]

    for i, row in enumerate(df.to_dict(orient="records"), start=1):
        question = row["Question"]
        qtype = row.get("Type of Question", "")
        reference_final = row.get("Final Solution", "")
        required_keywords = get_required_keywords(row)
        user_content = build_user_content(row)

        messages = []
        if SYSTEM_PROMPT.strip():
            messages.append({"role": "system", "content": SYSTEM_PROMPT.strip()})
        messages.append({"role": "user", "content": user_content})

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )

        inputs = tokenizer(text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        answer = clean_prediction(tokenizer.decode(new_tokens, skip_special_tokens=True))

        k_score, matched_keywords, missed_keywords = score_required_keywords(required_keywords, answer)
        k_band = keyword_band(k_score)

        predictions.append(
            {
                "question_id": i,
                "Type of Question": qtype,
                "Question": question,
                "Mid-step calcs": row.get("Mid-step calcs", ""),
                "Final Solution": reference_final,
                "Required Keywords": "; ".join(required_keywords),
                "model_prediction": answer,
                "matched_keywords": "; ".join(matched_keywords),
                "missed_keywords": "; ".join(missed_keywords),
                "keyword_score": round(k_score, 4),
                "keyword_band": k_band,
                # Human evaluation columns to fill manually after generation.
                "human_accuracy_0_2": "",
                "human_completeness_0_1": "",
                "human_reasoning_0_1": "",
                "human_units_or_calculation_0_1": "",
                "human_total_0_5": "",
                "human_band": "",
                "human_error_type": "",
                "human_notes": "",
            }
        )

        txt_lines.extend(
            [
                f"QUESTION {i}",
                f"TYPE: {qtype}",
                question,
                "",
                "BASE MODEL ANSWER",
                answer,
                "",
                "REFERENCE FINAL SOLUTION",
                reference_final,
                "",
                "REQUIRED KEYWORDS",
                "; ".join(required_keywords),
                "",
                f"KEYWORD SCORE: {k_score:.4f} | BAND: {k_band}",
                f"MATCHED: {'; '.join(matched_keywords)}",
                f"MISSED: {'; '.join(missed_keywords)}",
                "",
                "-" * 100,
                "",
            ]
        )

        print(f"[{i}/{len(df)}] {qtype} | keyword_score={k_score:.4f} | band={k_band}")

    out_df = pd.DataFrame(predictions)
    out_df["keyword_score"] = pd.to_numeric(out_df["keyword_score"], errors="coerce")
    out_df.to_csv(PREDICTIONS_FILE, index=False)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines))

    type_summary = (
        out_df.groupby("Type of Question", dropna=False)
        .agg(
            questions=("Question", "count"),
            avg_keyword_score=("keyword_score", "mean"),
            strong_count=("keyword_band", lambda x: (x == "Strong").sum()),
            good_count=("keyword_band", lambda x: (x == "Good").sum()),
            partial_count=("keyword_band", lambda x: (x == "Partial").sum()),
            weak_count=("keyword_band", lambda x: (x == "Weak").sum()),
        )
        .reset_index()
    )
    type_summary.to_csv(SUMMARY_CSV_FILE, index=False)

    overall = {
        "samples": len(out_df),
        "avg_keyword_score": float(out_df["keyword_score"].mean()) if len(out_df) else 0.0,
        "strong_count": int((out_df["keyword_band"] == "Strong").sum()),
        "good_count": int((out_df["keyword_band"] == "Good").sum()),
        "partial_count": int((out_df["keyword_band"] == "Partial").sum()),
        "weak_count": int((out_df["keyword_band"] == "Weak").sum()),
    }

    summary_lines = [
        f"MODEL_LABEL: {MODEL_LABEL}",
        f"MODEL_NAME: {MODEL_NAME}",
        f"DATASET_PATH: {DATASET_PATH}",
        f"samples: {overall['samples']}",
        f"avg_keyword_score: {overall['avg_keyword_score']:.4f}",
        f"strong_count: {overall['strong_count']}",
        f"good_count: {overall['good_count']}",
        f"partial_count: {overall['partial_count']}",
        f"weak_count: {overall['weak_count']}",
        "",
        "By question type:",
        type_summary.to_string(index=False),
        "",
        "Human scoring columns are included in the prediction CSV but must be filled manually.",
        "Recommended human_total_0_5 banding:",
        "  4.5-5.0 = Excellent",
        "  3.5-4.49 = Good",
        "  2.5-3.49 = Acceptable",
        "  0-2.49 = Poor",
    ]

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print()
    print(f"Saved base predictions + human template to: {PREDICTIONS_FILE}")
    print(f"Saved readable results to              : {RESULTS_FILE}")
    print(f"Saved summary text to                  : {SUMMARY_FILE}")
    print(f"Saved summary CSV to                   : {SUMMARY_CSV_FILE}")
    print(f"Average keyword score                  : {overall['avg_keyword_score']:.4f}")
    print()
    print("By question type:")
    print(type_summary.to_string(index=False))


if __name__ == "__main__":
    main()
