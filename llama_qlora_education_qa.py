# -*- coding: utf-8 -*-
"""
Llama QLoRA Education QA

End-to-end experiment script for educational question answering with Meta Llama
Instruct models. The workflow covers dataset cleaning, prompt formatting,
baseline inference, QLoRA fine-tuning, and baseline-vs-fine-tuned evaluation.

Notes:
- Place datasets under data/ before running.
- Generated CSV/JSON/model outputs are written under outputs/.
- Meta Llama model access requires Hugging Face authentication outside this script.
"""

from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value)

# Colab install and interactive authentication commands were removed for
# script portability. Install requirements.txt and authenticate with
# `huggingface-cli login` before running gated Llama models.

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

model_id = "meta-llama/Llama-3.2-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
print("Model loaded")

from transformers import AutoTokenizer
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

tokenizer = AutoTokenizer.from_pretrained(model_id)
print("Tokenizer loaded")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

print("Pad token:", tokenizer.pad_token)
print("Padding side:", tokenizer.padding_side)

model = prepare_model_for_kbit_training(model)
print("Model prepared for k-bit training")

qlora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
print("QLoRA config created")

model = get_peft_model(model, qlora_config)
print("QLoRA adapters attached")

model.print_trainable_parameters()

print(type(model))

"""## Dataset Preprocessing
### The dataset is cleaned and checked for duplicates before training.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict

# Colab/Hugging Face interactive setup removed for script portability

# Colab/Hugging Face interactive setup removed for script portability

import os

# Colab/Hugging Face interactive setup removed for script portability

file_path = str(DATA_DIR / "full_dataset.csv")

import pandas as pd

file_path = str(DATA_DIR / "full_dataset.csv")
df = pd.read_csv(file_path)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

display(df.head(10))

print("\nData types:")
print(df.dtypes)

print("\nNull values:")
print(df.isnull().sum())

df["input"] = df["input"].astype(str).str.strip()
df["target"] = df["target"].astype(str).str.strip()

print("Whitespace cleaned")
display(df.head(10))

df = df[(df["input"] != "") & (df["target"] != "")]
df = df.dropna(subset=["input", "target"]).reset_index(drop=True)

print("Shape after removing empty/null rows:", df.shape)

before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
after = len(df)

print("Rows before deduplication:", before)
print("Rows after deduplication:", after)
print("Removed exact duplicates:", before - after)

duplicate_inputs = df[df.duplicated(subset=["input"], keep=False)].sort_values("input")
print("Number of rows with repeated input questions:", len(duplicate_inputs))
display(duplicate_inputs.head(20))

df["input_word_count"] = df["input"].str.split().str.len()
df["target_word_count"] = df["target"].str.split().str.len()

print("Input word count summary:")
print(df["input_word_count"].describe())

print("\nTarget word count summary:")
print(df["target_word_count"].describe())

df = df.drop(columns=["input_word_count", "target_word_count"])
print(df.columns.tolist())
print("Final cleaned shape:", df.shape)

before = len(df)
df = df.drop_duplicates(subset=["input"], keep="first").reset_index(drop=True)
after = len(df)

print("Rows before removing repeated input questions:", before)
print("Rows after removing repeated input questions:", after)
print("Removed rows with repeated input questions:", before - after)

remaining_duplicate_inputs = df["input"].duplicated().sum()
print("Remaining duplicate input questions:", remaining_duplicate_inputs)
print("Final cleaned shape:", df.shape)

"""## Train Test Val for the model
### The dataset is divided into training, validation, and test sets, then converted into the prompt format used by the model.
"""

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    shuffle=True
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)
print("Test shape:", test_df.shape)

def format_example(row):
    return {
        "text": (
            "<|begin_of_text|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            "Answer the following educational question.\n\n"
            f"Question: {row['input']}"
            "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{row['target']}"
            "<|eot_id|>"
        )
    }

train_formatted = train_df.apply(format_example, axis=1, result_type="expand")
val_formatted = val_df.apply(format_example, axis=1, result_type="expand")
test_formatted = test_df.apply(format_example, axis=1, result_type="expand")

print("Formatted train shape:", train_formatted.shape)
print("Formatted validation shape:", val_formatted.shape)
print("Formatted test shape:", test_formatted.shape)

print(train_formatted.iloc[0]["text"])
print("\n" + "=" * 100 + "\n")
print(train_formatted.iloc[1]["text"])

train_dataset = Dataset.from_pandas(train_formatted)
val_dataset = Dataset.from_pandas(val_formatted)
test_dataset = Dataset.from_pandas(test_formatted)

dataset_dict = DatasetDict({
    "train": train_dataset,
    "validation": val_dataset,
    "test": test_dataset
})

print(dataset_dict)

for split in dataset_dict.keys():
    cols_to_remove = [col for col in dataset_dict[split].column_names if col.startswith("__index_level_0__")]
    if cols_to_remove:
        dataset_dict[split] = dataset_dict[split].remove_columns(cols_to_remove)

print(dataset_dict)
print(dataset_dict["train"][0])

"""## Baseline Inference
### The baseline model is tested on a sample of the test set, and its predictions are evaluated using exact match.
"""

import re
import torch
import pandas as pd
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

baseline_test_df = test_df.sample(n=100, random_state=42).reset_index(drop=True)

print("Baseline test subset shape:", baseline_test_df.shape)
display(baseline_test_df.head(5))

baseline_tokenizer = AutoTokenizer.from_pretrained(model_id)

if baseline_tokenizer.pad_token is None:
    baseline_tokenizer.pad_token = baseline_tokenizer.eos_token

baseline_tokenizer.padding_side = "right"

print("Baseline tokenizer loaded")
print("Pad token:", baseline_tokenizer.pad_token)

baseline_bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

baseline_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=baseline_bnb_config,
    device_map="auto"
)

print("Fresh baseline model loaded")

def build_prompt(question):
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Answer the following educational question.\n\n"
        f"Question: {question}"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

def normalize_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text

def extract_assistant_answer(decoded_text):
    marker = "<|start_header_id|>assistant<|end_header_id|>"
    if marker in decoded_text:
        answer = decoded_text.split(marker, 1)[1]
    else:
        answer = decoded_text

    answer = answer.replace("<|eot_id|>", "").replace("<|end_of_text|>", "")
    return answer.strip()

baseline_predictions = []

for _, row in tqdm(baseline_test_df.iterrows(), total=len(baseline_test_df)):
    prompt = build_prompt(row["input"])
    inputs = baseline_tokenizer(prompt, return_tensors="pt").to(baseline_model.device)

    with torch.no_grad():
        outputs = baseline_model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=baseline_tokenizer.eos_token_id
        )

    decoded = baseline_tokenizer.decode(outputs[0], skip_special_tokens=False)
    prediction = extract_assistant_answer(decoded)

    baseline_predictions.append({
        "input": row["input"],
        "target": row["target"],
        "prediction": prediction
    })

print("Baseline inference completed")

baseline_results_df = pd.DataFrame(baseline_predictions)

baseline_results_df["target_norm"] = baseline_results_df["target"].apply(normalize_text)
baseline_results_df["prediction_norm"] = baseline_results_df["prediction"].apply(normalize_text)

baseline_results_df["exact_match"] = (
    baseline_results_df["target_norm"] == baseline_results_df["prediction_norm"]
).astype(int)

baseline_em = baseline_results_df["exact_match"].mean()

print(f"Baseline Exact Match: {baseline_em:.4f}")
display(baseline_results_df.head(10))

print("Correct baseline predictions:")
display(baseline_results_df[baseline_results_df["exact_match"] == 1].head(10))

print("\nIncorrect baseline predictions:")
display(baseline_results_df[baseline_results_df["exact_match"] == 0].head(10))

baseline_results_path = str(OUTPUT_DIR / "baseline_results.csv")
baseline_results_df.to_csv(baseline_results_path, index=False)

print("Baseline results saved to:", baseline_results_path)

"""## Fine-tuning configuration
### Define the main settings for QLoRa fine-tuning.
"""

text_lengths = [len(tokenizer(x["text"], truncation=False)["input_ids"]) for x in dataset_dict["train"].select(range(500))]

print("Min token length:", min(text_lengths))
print("Max token length:", max(text_lengths))
print("Average token length:", sum(text_lengths) / len(text_lengths))

max_seq_length = 128
print("Max sequence length set to:", max_seq_length)

training_args = SFTConfig(
    output_dir=str(OUTPUT_DIR / "llama32_3b_qlora_edu"),
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    weight_decay=0.001,
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=200,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    fp16=False,
    bf16=False,
    max_length=max_seq_length,
    dataset_text_field="text",
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    report_to="none",
    optim="paged_adamw_8bit"
)

print("Training arguments recreated")

sample_batch = dataset_dict["train"].select(range(2))
for i in range(2):
    tokens = tokenizer(sample_batch[i]["text"], truncation=True, max_length=max_seq_length)
    print(f"Sample {i} token count:", len(tokens["input_ids"]))

dtypes = {}
for name, param in model.named_parameters():
    if param.requires_grad:
        dtype = str(param.dtype)
        dtypes[dtype] = dtypes.get(dtype, 0) + 1

print("Trainable parameter dtypes:", dtypes)

for name, param in model.named_parameters():
    if param.requires_grad:
        param.data = param.data.float()

print("All trainable parameters cast to float32")

"""## Model Training
### Model is fine-tuned on the training dataset.
"""

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset_dict["train"],
    eval_dataset=dataset_dict["validation"],
    processing_class=tokenizer,
)

train_result = trainer.train()
print("Training completed")
print(train_result)

print(train_result)

save_path = str(OUTPUT_DIR / "llama32_3b_qlora_edu" / "final_adapter")

trainer.model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("Saved fine-tuned adapter and tokenizer to:", save_path)

trainer.remove_callback(type(trainer.callback_handler.callbacks[-1]))
print("Last callback removed")
print(trainer.callback_handler.callbacks)

"""## Validation after Training
### The trained model is evaluated on the validation set to measure its performance after fine-tuning.
"""

eval_results = trainer.evaluate()
print(eval_results)

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

save_path = str(OUTPUT_DIR / "llama32_3b_qlora_edu" / "final_adapter")

inference_bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

ft_base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=inference_bnb_config,
    device_map="auto"
)

ft_model = PeftModel.from_pretrained(ft_base_model, save_path)
ft_tokenizer = AutoTokenizer.from_pretrained(save_path)

if ft_tokenizer.pad_token is None:
    ft_tokenizer.pad_token = ft_tokenizer.eos_token

ft_tokenizer.padding_side = "right"

print("Fine-tuned model loaded for inference")

ft_predictions = []

for _, row in tqdm(baseline_test_df.iterrows(), total=len(baseline_test_df)):
    prompt = build_prompt(row["input"])
    inputs = ft_tokenizer(prompt, return_tensors="pt").to(ft_model.device)

    with torch.no_grad():
        outputs = ft_model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=ft_tokenizer.eos_token_id
        )

    decoded = ft_tokenizer.decode(outputs[0], skip_special_tokens=False)
    prediction = extract_assistant_answer(decoded)

    ft_predictions.append({
        "input": row["input"],
        "target": row["target"],
        "prediction": prediction
    })

print("Fine-tuned inference completed")

ft_results_df = pd.DataFrame(ft_predictions)

ft_results_df["target_norm"] = ft_results_df["target"].apply(normalize_text)
ft_results_df["prediction_norm"] = ft_results_df["prediction"].apply(normalize_text)

ft_results_df["exact_match"] = (
    ft_results_df["target_norm"] == ft_results_df["prediction_norm"]
).astype(int)

ft_em = ft_results_df["exact_match"].mean()

print(f"Fine-tuned Exact Match: {ft_em:.4f}")
display(ft_results_df.head(10))

"""## Comparison and Results
### Compares the baseline and fine-tuned results, shows example outputs, and saves the final result files.
"""

comparison_df = pd.DataFrame({
    "Model": ["Baseline Llama 3.2 3B Instruct", "Fine-tuned Llama 3.2 3B Instruct (QLoRA)"],
    "Exact_Match": [baseline_em, ft_em]
})

display(comparison_df)

comparison_examples_df = baseline_results_df[["input", "target", "prediction", "exact_match"]].copy()
comparison_examples_df = comparison_examples_df.rename(columns={
    "prediction": "baseline_prediction",
    "exact_match": "baseline_exact_match"
})

comparison_examples_df["ft_prediction"] = ft_results_df["prediction"]
comparison_examples_df["ft_exact_match"] = ft_results_df["exact_match"]

display(comparison_examples_df.head(30))

ft_results_df.to_csv(OUTPUT_DIR / "finetuned_results.csv", index=False)
comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
comparison_examples_df.to_csv(OUTPUT_DIR / "prediction_comparison_examples.csv", index=False)

print("Saved:")
print(OUTPUT_DIR / "finetuned_results.csv")
print(OUTPUT_DIR / "model_comparison.csv")
print(OUTPUT_DIR / "prediction_comparison_examples.csv")

"""# **Llama 3.1-8B Model**:

## Installations and Model Configurations
"""

# Colab install command removed; see requirements.txt

import re
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset

# Colab/Hugging Face interactive setup removed for script portability
# Colab/Hugging Face interactive setup removed for script portability

import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

"""## Model Loading"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "meta-llama/Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)

prompt = "You are a helpful assistant for higher education students. Explain what a prerequisite course is in simple words."

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    do_sample=True,
    temperature=0.7,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

import zipfile
import pandas as pd

zip_path = str(DATA_DIR / "nlpdataset.zip")

with zipfile.ZipFile(zip_path, "r") as z:
    print("Files inside zip:", z.namelist())

"""## Preprocessing & Cleaning"""

import zipfile
import pandas as pd

zip_path = str(DATA_DIR / "nlpdataset.zip")

with zipfile.ZipFile(zip_path, "r") as z:
    with z.open("full_dataset.csv") as f:
        df = pd.read_csv(f)

print(df.head())
print(df.shape)
print(df.columns)

import re

df = df[["input", "target"]].copy()
df = df.dropna()

def clean_text(text):
    text = str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["input"] = df["input"].apply(clean_text)
df["target"] = df["target"].apply(clean_text)

df = df[(df["input"] != "") & (df["target"] != "")]
df = df.drop_duplicates()

print(df.shape)
df.head()

"""## Train / Test Split"""

from sklearn.model_selection import train_test_split

train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

def make_prompt(question):
    return f"""### Instruction:
Answer the following higher-education question using only the short exact answer.
Do not explain.
Do not add extra words.

### Input:
{question}

### Response:
"""

def generate_answer(question, max_new_tokens=5):
    prompt = make_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True
    )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "### Response:" in full_text:
        answer = full_text.split("### Response:")[-1].strip()
    else:
        answer = full_text.strip()

    answer = answer.split("\n")[0].strip()
    return answer

for i in range(5):
    sample = test_df.iloc[i]
    pred = generate_answer(sample["input"])

    print("=" * 80)
    print("INPUT:", sample["input"])
    print("TRUE:", sample["target"])
    print("PRED:", pred)
    print()

"""## Baseline Evaluation"""

baseline_subset = test_df.sample(n=200, random_state=42).reset_index(drop=True)
print(baseline_subset.shape)

baseline_results = baseline_subset.copy()
baseline_results["prediction"] = baseline_results["input"].apply(generate_answer)

baseline_results.head()

baseline_results["target_clean"] = baseline_results["target"].astype(str).str.strip().str.lower()
baseline_results["pred_clean"] = baseline_results["prediction"].astype(str).str.strip().str.lower()

baseline_results["exact_match"] = baseline_results["pred_clean"] == baseline_results["target_clean"]

print("Baseline Exact Match / Accuracy:", baseline_results["exact_match"].mean())

"""## Metrics and Formatting"""

# Colab install command removed; see requirements.txt

import evaluate

rouge = evaluate.load("rouge")

predictions = baseline_results["prediction"].astype(str).tolist()
references = baseline_results["target"].astype(str).tolist()

rouge_score = rouge.compute(
    predictions=predictions,
    references=references
)

print("ROUGE-1:", rouge_score["rouge1"])
print("ROUGE-2:", rouge_score["rouge2"])
print("ROUGE-L:", rouge_score["rougeL"])

def format_example(row):
    return f"""### Instruction:
Answer the following higher-education question using only the short exact answer.
Do not explain.
Do not add extra words.

### Input:
{row['input']}

### Response:
{row['target']}"""

train_df = train_df.copy()
val_df = val_df.copy()

train_df["text"] = train_df.apply(format_example, axis=1)
val_df["text"] = val_df.apply(format_example, axis=1)

from transformers import AutoTokenizer
import numpy as np

model_name = "meta-llama/Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)

train_df["token_length"] = train_df["text"].apply(
    lambda x: len(tokenizer(x, truncation=False)["input_ids"])
)

val_df["token_length"] = val_df["text"].apply(
    lambda x: len(tokenizer(x, truncation=False)["input_ids"])
)

print("TRAIN")
print("Min:", train_df["token_length"].min())
print("Max:", train_df["token_length"].max())
print("Mean:", train_df["token_length"].mean())
print("95th percentile:", np.percentile(train_df["token_length"], 95))

print("\nVALIDATION")
print("Min:", val_df["token_length"].min())
print("Max:", val_df["token_length"].max())
print("Mean:", val_df["token_length"].mean())
print("95th percentile:", np.percentile(val_df["token_length"], 95))

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.hist(train_df["token_length"], bins=50, edgecolor="black")
plt.axvline(128, linestyle="--", label="128 tokens")
plt.axvline(256, linestyle="--", label="256 tokens")
plt.xlabel("Token Length")
plt.ylabel("Number of Samples")
plt.title("Training Set Token Length Distribution")
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.hist(val_df["token_length"], bins=50, edgecolor="black")
plt.axvline(128, linestyle="--", label="128 tokens")
plt.axvline(256, linestyle="--", label="256 tokens")
plt.xlabel("Token Length")
plt.ylabel("Number of Samples")
plt.title("Validation Set Token Length Distribution")
plt.legend()
plt.show()

TRAIN_SUBSET_SIZE = 2000
VAL_SUBSET_SIZE = 200

train_small = train_df.sample(n=min(TRAIN_SUBSET_SIZE, len(train_df)), random_state=42).reset_index(drop=True)
val_small = val_df.sample(n=min(VAL_SUBSET_SIZE, len(val_df)), random_state=42).reset_index(drop=True)

print("train_small:", train_small.shape)
print("val_small:", val_small.shape)

from datasets import Dataset

train_dataset = Dataset.from_pandas(train_small[["text"]], preserve_index=False)
val_dataset = Dataset.from_pandas(val_small[["text"]], preserve_index=False)

# Colab install command removed; see requirements.txt

baseline_results.to_csv(OUTPUT_DIR / "baseline_results.csv", index=False)

import json

baseline_metrics = {
    "exact_match": float(baseline_results["exact_match"].mean()),
    "rouge1": 0.22124122807017532,
    "rouge2": 0.026176470588235294,
    "rougeL": 0.2218026315789473,
}

with open(OUTPUT_DIR / "baseline_metrics.json", "w") as f:
    json.dump(baseline_metrics, f, indent=2)

baseline_subset.to_csv(OUTPUT_DIR / "baseline_subset.csv", index=False)

import gc, torch

try:
    del model
except:
    pass

gc.collect()
torch.cuda.empty_cache()

"""## Fine-tuning Setup"""

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
MAX_SEQ_LENGTH = 64

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map={"": 0},
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

from trl import SFTTrainer, SFTConfig

sft_config = SFTConfig(
    output_dir="qlora_outputs",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    learning_rate=2e-4,
    logging_steps=10,
    eval_steps=50,
    eval_strategy="steps",
    save_strategy="no",
    fp16=False,
    bf16=False,
    optim="paged_adamw_8bit",
    lr_scheduler_type="linear",
    warmup_steps=5,
    weight_decay=0.01,
    report_to="none",
    seed=42,
    max_length=MAX_SEQ_LENGTH,
    packing=False,
    dataset_text_field="text",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=sft_config,
)

"""## Training and Evaluation"""

trainer.train()

def generate_ft_answer(question, max_new_tokens=5):
    prompt = make_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "### Response:" in full_text:
        answer = full_text.split("### Response:")[-1].strip()
    else:
        answer = full_text.strip()

    answer = answer.split("\n")[0].strip()
    return answer

import pandas as pd

baseline_subset = pd.read_csv(OUTPUT_DIR / "baseline_subset.csv")
print(baseline_subset.shape)
baseline_subset.head()

"""## Fine-tuning Results and Comparison"""

finetuned_results = baseline_subset.copy()
finetuned_results["prediction"] = finetuned_results["input"].apply(generate_ft_answer)

finetuned_results["target_clean"] = finetuned_results["target"].astype(str).str.strip().str.lower()
finetuned_results["pred_clean"] = finetuned_results["prediction"].astype(str).str.strip().str.lower()

finetuned_results["exact_match"] = finetuned_results["pred_clean"] == finetuned_results["target_clean"]

print("Fine-tuned Exact Match / Accuracy:", finetuned_results["exact_match"].mean())
finetuned_results.head()

import evaluate

rouge = evaluate.load("rouge")

rouge_score_ft = rouge.compute(
    predictions=finetuned_results["prediction"].astype(str).tolist(),
    references=finetuned_results["target"].astype(str).tolist()
)

print("Fine-tuned ROUGE-1:", rouge_score_ft["rouge1"])
print("Fine-tuned ROUGE-2:", rouge_score_ft["rouge2"])
print("Fine-tuned ROUGE-L:", rouge_score_ft["rougeL"])

comparison = {
    "baseline_exact_match": 0.0,
    "finetuned_exact_match": float(finetuned_results["exact_match"].mean()),
    "baseline_rouge1": 0.22124122807017532,
    "finetuned_rouge1": float(rouge_score_ft["rouge1"]),
    "baseline_rouge2": 0.026176470588235294,
    "finetuned_rouge2": float(rouge_score_ft["rouge2"]),
    "baseline_rougeL": 0.2218026315789473,
    "finetuned_rougeL": float(rouge_score_ft["rougeL"]),
}

comparison

finetuned_results.to_csv(OUTPUT_DIR / "finetuned_results.csv", index=False)

