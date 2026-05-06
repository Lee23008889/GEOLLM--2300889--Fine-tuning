# =========================
# Qwen3-1.7B instruct fine-tuning from local CSV on Falcon (Linux/Slurm)
# High-LoRA variant for boundary testing, with stricter format conditioning
# and better train/validation handling for EN3300-style datasets.
# =========================

import os
import gc
import json
import random
import warnings
from collections import Counter

import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    Trainer,
    TrainingArguments,
    TextStreamer,
    EarlyStoppingCallback,
    default_data_collator,
)

from unsloth import FastLanguageModel

warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
#USER SETTINGS
# =========================
PROJECT_DIR = "/shared/home1/c.c23008889/qwen3_falcon"

CSV_PATH = os.getenv(
    "CSV_PATH",
    f"{PROJECT_DIR}/EN3300_Train_v8_descriptive_reference.csv",
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
)
#change name of output directory for each config run
OUTPUT_DIR = os.getenv(
    "OUTPUT_DIR",
    f"{PROJECT_DIR}/outputs/qwen3_1.7B_instruct_lora_v5_keyword_correctness_r32_a64",
)

CACHE_DIR = os.getenv(
    "HF_HOME",
    f"{PROJECT_DIR}/.cache/huggingface",
)

MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "1536"))


LORA_RANK = int(os.getenv("LORA_RANK", "32"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))

LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1.0e-5"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.01"))
NUM_TRAIN_EPOCHS = float(os.getenv("NUM_TRAIN_EPOCHS", "14"))
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "5"))

PER_DEVICE_TRAIN_BATCH_SIZE = int(os.getenv("PER_DEVICE_TRAIN_BATCH_SIZE", "4"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.getenv("PER_DEVICE_EVAL_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))

VALIDATION_SPLIT = float(os.getenv("VALIDATION_SPLIT", "0.15"))
EARLY_STOPPING_PATIENCE = int(os.getenv("EARLY_STOPPING_PATIENCE", "2"))
SEED = int(os.getenv("SEED", "3407"))

USE_MID_STEP_CALCS = os.getenv("USE_MID_STEP_CALCS", "true").lower() == "true"
ENABLE_TYPE_CONDITIONING = os.getenv("ENABLE_TYPE_CONDITIONING", "true").lower() == "true"
STRIP_FORMAT_PREFIXES = os.getenv("STRIP_FORMAT_PREFIXES", "true").lower() == "true"

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "You are a geotechnical engineering assistant. "
        "Prioritise technical correctness, core engineering concepts, correct numerical values and correct units. "
        "Answer concisely, but include the essential terms needed to make the answer scientifically complete. "
        "For judgement questions, state the decision and the engineering reason. "
        "For numerical calculations, show the governing formula, substitution and final answer with units. "
        "Do not add unsupported facts or irrelevant labels."
    ),
)

AGGRESSIVE_MODE = os.getenv("AGGRESSIVE_MODE", "false").lower() == "true"
#================
# HELPERS
#================

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", CACHE_DIR)
    os.environ.setdefault("TRANSFORMERS_CACHE", CACHE_DIR)
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(CACHE_DIR, "datasets"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(CACHE_DIR, "hub"))

    os.makedirs(PROJECT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_DIR, "logs"), exist_ok=True)


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Make sure the job is running on a GPU node."
        )


def normalize_nan(value) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    if value.lower() == "nan":
        return ""
    return value


def clean_column_names(ds: Dataset) -> Dataset:
    return ds.rename_columns({c: c.strip() for c in ds.column_names})


def load_csv_robust(csv_path: str) -> Dataset:
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_error = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"Loaded CSV with encoding: {enc}")
            df.columns = df.columns.str.strip()
            return Dataset.from_pandas(df, preserve_index=False)
        except UnicodeDecodeError as e:
            last_error = e
            print(f"Failed with encoding {enc}: {e}")

    raise RuntimeError(
        f"Could not read CSV file with tried encodings {encodings_to_try}.\n"
        f"Last error: {last_error}"
    )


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


def expected_prefix_for_type(qtype: str) -> str:
    qtype = normalize_question_type(qtype)
    mapping = {
        "Basic Recall": "Definition:",
        "Procedural Judgement": "Procedure:",
        "Interpretative Judgement": "Interpretation:",
        "Negative Testing": "Correct judgement:",
        "Numerical Calculations": "Final answer:",
    }
    return mapping.get(qtype, "")


def strip_format_prefix(answer: str) -> str:
    known_prefixes = [
        "Definition:",
        "Procedure:",
        "Interpretation:",
        "Correct judgement:",
        "Final answer:",
    ]
    cleaned = normalize_nan(answer)
    for prefix in known_prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            return cleaned[len(prefix):].strip()
    return cleaned


def filter_valid_rows(raw: Dataset) -> Dataset:
    rows = []
    dropped = 0

    for row in raw:
        q = normalize_nan(row.get("Question", ""))
        a = normalize_nan(row.get("Final Solution", ""))
        qtype = normalize_question_type(row.get("Type of Question", ""))

        if not q or not a:
            dropped += 1
            continue

        row["Question"] = q
        row["Final Solution"] = a
        row["Type of Question"] = qtype

        if "Mid-step calcs" in row:
            row["Mid-step calcs"] = normalize_nan(row.get("Mid-step calcs", ""))

        rows.append(row)

    filtered = Dataset.from_list(rows)
    print(f"Valid rows kept: {len(filtered)} | Dropped rows: {dropped}")
    return filtered


def coerce_final_solution(row: dict) -> str:
    qtype = normalize_question_type(row.get("Type of Question", ""))
    final_answer = normalize_nan(row.get("Final Solution", ""))
    if not final_answer:
        return final_answer

    expected_prefix = expected_prefix_for_type(qtype)
    if not expected_prefix:
        return final_answer

    if final_answer.lower().startswith(expected_prefix.lower()):
        return final_answer

    known_prefixes = [
        "Definition:",
        "Procedure:",
        "Interpretation:",
        "Correct judgement:",
        "Final answer:",
    ]
    cleaned = final_answer
    for prefix in known_prefixes:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()
            break

    return f"{expected_prefix} {cleaned}"


def build_user_content(row: dict) -> str:
    q = normalize_nan(row["Question"])
    qtype = normalize_question_type(row.get("Type of Question", ""))

    if not ENABLE_TYPE_CONDITIONING or not qtype:
        return q

    if qtype == "Numerical Calculations":
        objective = (
            "Use the governing formula, substitute the given values, and give the final numerical answer with the correct unit. "
            "The final answer must be numerically correct, not just similar in wording."
        )
    elif qtype == "Basic Recall":
        objective = "Give a concise definition and include the essential technical terms used in geotechnical engineering."
    elif qtype == "Procedural Judgement":
        objective = "State the correct action and explain why the procedure protects the validity of the test result."
    elif qtype == "Interpretative Judgement":
        objective = "Interpret the observed behaviour and link it to the relevant soil mechanics concept."
    elif qtype == "Negative Testing":
        objective = "State whether the claim is correct or incorrect, correct the error, and explain the engineering reason."
    else:
        objective = "Answer technically and concisely using the relevant engineering concepts."

    return (
        f"Question type: {qtype}\n"
        f"Answer objective: {objective}\n"
        f"Question: {q}"
    )


def build_assistant_answer(row: dict) -> str:
    qtype = normalize_question_type(row.get("Type of Question", ""))
    final_answer = coerce_final_solution(row)
    if STRIP_FORMAT_PREFIXES:
        final_answer = strip_format_prefix(final_answer)
    mid = normalize_nan(row.get("Mid-step calcs", ""))

    if USE_MID_STEP_CALCS and mid and qtype == "Numerical Calculations":
        return f"{mid}\n\nFinal answer: {final_answer}"

    return final_answer


def tokenize_supervised_dataset(raw_dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_input_ids = []
    all_attention_mask = []
    all_labels = []

    for row in raw_dataset:
        assistant = build_assistant_answer(row)
        user_content = build_user_content(row)

        prompt_messages = []
        if SYSTEM_PROMPT.strip():
            prompt_messages.append({"role": "system", "content": SYSTEM_PROMPT.strip()})
        prompt_messages.append({"role": "user", "content": user_content})

        full_messages = prompt_messages + [{"role": "assistant", "content": assistant}]

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        full_text = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )

        prompt_enc = tokenizer(
            prompt_text,
            truncation=True,
            max_length=max_length,
            padding=False,
        )

        full_enc = tokenizer(
            full_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]
        prompt_len = min(len(prompt_enc["input_ids"]), len(input_ids))

        labels = input_ids.copy()
        labels[:prompt_len] = [-100] * prompt_len
        labels = [tok if mask == 1 else -100 for tok, mask in zip(labels, attention_mask)]

        all_input_ids.append(input_ids)
        all_attention_mask.append(attention_mask)
        all_labels.append(labels)

    return Dataset.from_dict(
        {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_mask,
            "labels": all_labels,
        }
    )


def dataset_to_rows(ds: Dataset):
    return [dict(ds[i]) for i in range(len(ds))]


def stratified_train_eval_split(raw: Dataset, test_size: float, seed: int) -> DatasetDict:
    rows = dataset_to_rows(raw)
    by_type = {}
    for row in rows:
        qtype = normalize_question_type(row.get("Type of Question", "")) or "UNKNOWN"
        by_type.setdefault(qtype, []).append(row)

    rng = random.Random(seed)
    train_rows = []
    eval_rows = []

    for qtype, group in by_type.items():
        rng.shuffle(group)
        if len(group) == 1:
            train_rows.extend(group)
            continue

        n_eval = max(1, int(round(len(group) * test_size)))
        if n_eval >= len(group):
            n_eval = len(group) - 1

        eval_rows.extend(group[:n_eval])
        train_rows.extend(group[n_eval:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(eval_rows),
        }
    )


def save_run_config(path: str, config: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def print_type_distribution(name: str, ds: Dataset) -> None:
    counts = Counter(normalize_question_type(x.get("Type of Question", "")) for x in ds)
    print(f"{name} type distribution:")
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}")
    print()


def resolve_eval_strategy() -> dict:
    try:
        TrainingArguments(output_dir="/tmp/oaicheck", evaluation_strategy="epoch")
        return {"evaluation_strategy": "epoch"}
    except TypeError:
        return {"eval_strategy": "epoch"}


def main():
    configure_runtime()
    set_seed()
    require_cuda()

    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))
    print("CSV_PATH:", CSV_PATH)
    print("MODEL_NAME:", MODEL_NAME)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("CACHE_DIR:", CACHE_DIR)
    print("USE_MID_STEP_CALCS:", USE_MID_STEP_CALCS)
    print("ENABLE_TYPE_CONDITIONING:", ENABLE_TYPE_CONDITIONING)
    print("STRIP_FORMAT_PREFIXES:", STRIP_FORMAT_PREFIXES)
    print("AGGRESSIVE_MODE:", AGGRESSIVE_MODE)
    print()

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found:\n{CSV_PATH}")

#=================
#Load model + tokenizer
#=================

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )

#===================
#Load and clean CSV
#================== 


    raw = load_csv_robust(CSV_PATH)
    raw = clean_column_names(raw)

    keep_cols = [
        c for c in ["Type of Question", "Question", "Mid-step calcs", "Final Solution"]
        if c in raw.column_names
    ]
    raw = raw.select_columns(keep_cols)
    raw = filter_valid_rows(raw)

    if len(raw) < 20:
        raise ValueError(
            f"Dataset too small after filtering: {len(raw)} rows. "
            "Need more data for a meaningful train/validation split."
        )

    print("CSV columns:", raw.column_names)
    print("First row:", raw[0])
    print("Total usable rows:", len(raw))
    print()

    split = stratified_train_eval_split(raw, test_size=VALIDATION_SPLIT, seed=SEED)
    raw_train = split["train"]
    raw_eval = split["test"]

    print(f"Train rows: {len(raw_train)}")
    print(f"Eval rows : {len(raw_eval)}")
    print()
    print_type_distribution("Train", raw_train)
    print_type_distribution("Eval", raw_eval)

    train_dataset = tokenize_supervised_dataset(raw_train, tokenizer, MAX_SEQ_LENGTH)
    eval_dataset = tokenize_supervised_dataset(raw_eval, tokenizer, MAX_SEQ_LENGTH)

    print("Tokenized train rows:", len(train_dataset))
    print("Tokenized eval rows :", len(eval_dataset))
    print("Sequence length     :", len(train_dataset[0]["input_ids"]))
    print()

    bf16 = torch.cuda.is_bf16_supported()
    fp16 = not bf16
    gradient_checkpointing = True
    eval_strategy_kwargs = resolve_eval_strategy()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        report_to="none",
        fp16=fp16,
        bf16=bf16,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=gradient_checkpointing,
        max_grad_norm=1.0,
        **eval_strategy_kwargs,
    )

    run_config = {
        "CSV_PATH": CSV_PATH,
        "MODEL_NAME": MODEL_NAME,
        "OUTPUT_DIR": OUTPUT_DIR,
        "MAX_SEQ_LENGTH": MAX_SEQ_LENGTH,
        "LORA_RANK": LORA_RANK,
        "LORA_ALPHA": LORA_ALPHA,
        "LORA_DROPOUT": LORA_DROPOUT,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "NUM_TRAIN_EPOCHS": NUM_TRAIN_EPOCHS,
        "WARMUP_STEPS": WARMUP_STEPS,
        "PER_DEVICE_TRAIN_BATCH_SIZE": PER_DEVICE_TRAIN_BATCH_SIZE,
        "PER_DEVICE_EVAL_BATCH_SIZE": PER_DEVICE_EVAL_BATCH_SIZE,
        "GRADIENT_ACCUMULATION_STEPS": GRADIENT_ACCUMULATION_STEPS,
        "VALIDATION_SPLIT": VALIDATION_SPLIT,
        "EARLY_STOPPING_PATIENCE": EARLY_STOPPING_PATIENCE,
        "USE_MID_STEP_CALCS": USE_MID_STEP_CALCS,
        "ENABLE_TYPE_CONDITIONING": ENABLE_TYPE_CONDITIONING,
        "STRIP_FORMAT_PREFIXES": STRIP_FORMAT_PREFIXES,
        "SYSTEM_PROMPT": SYSTEM_PROMPT,
    }
    save_run_config(os.path.join(OUTPUT_DIR, "run_config.json"), run_config)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    trainer_stats = trainer.train()

    print("\nTraining complete.")
    print(trainer_stats)

    eval_metrics = trainer.evaluate()
    print("\nFinal eval metrics:")
    print(eval_metrics)

    with open(os.path.join(OUTPUT_DIR, "final_eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nSaved LoRA + tokenizer to:\n{OUTPUT_DIR}")

    try:
        FastLanguageModel.for_inference(model)

        test_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Question type: Numerical Calculations\n"
                    "Answer objective: Use the formula, substitution and final answer with correct units.\n"
                    "Question: A soil specimen has a wet mass of 104.12 g and a dry mass of 95.56 g. "
                    "Calculate the moisture content."
                ),
            },
        ]

        test_text = tokenizer.apply_chat_template(
            test_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        print("\nInference smoke test:")
        _ = model.generate(
            **tokenizer(test_text, return_tensors="pt").to("cuda"),
            max_new_tokens=200,
            do_sample=False,
            streamer=TextStreamer(tokenizer, skip_prompt=True),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    except Exception as e:
        print(f"\nInference smoke test skipped due to error: {e}")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
