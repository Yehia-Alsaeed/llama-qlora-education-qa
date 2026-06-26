# Llama QLoRA Education QA

This repository contains a Python experiment script for building an educational question-answering system with Meta Llama Instruct models. The project compares baseline Llama outputs against QLoRA fine-tuned versions on a higher-education QA dataset.

The workflow focuses on practical NLP model adaptation: dataset cleaning, prompt formatting, baseline inference, parameter-efficient fine-tuning, and evaluation with exact match and ROUGE metrics.

## Project Highlights

- Built an education-focused question-answering workflow using Llama Instruct models.
- Cleaned and prepared a dataset of higher-education question-answer pairs.
- Converted examples into instruction-style prompts for supervised fine-tuning.
- Evaluated baseline Llama model behavior before fine-tuning.
- Applied QLoRA with 4-bit quantization and LoRA adapters for memory-efficient fine-tuning.
- Compared baseline and fine-tuned outputs using Exact Match and ROUGE metrics.
- Saved model comparison outputs, predictions, and metric files for review.

## Main Script

| File | Description |
| --- | --- |
| `llama_qlora_education_qa.py` | Cleaned Python export of the NLP experiment covering dataset preprocessing, Llama baseline inference, QLoRA fine-tuning, and evaluation |

## Methodology

1. Load the educational QA dataset.
2. Clean whitespace, remove null rows, remove duplicates, and remove repeated questions.
3. Split the data into training, validation, and test sets.
4. Format each sample as an instruction-following prompt.
5. Run baseline inference with Meta Llama Instruct models.
6. Fine-tune with QLoRA using LoRA adapters and 4-bit quantization.
7. Evaluate baseline and fine-tuned predictions with Exact Match and ROUGE.
8. Export prediction files and model comparison outputs.

## Results Summary

The report and script show that QLoRA fine-tuning improved performance over the baseline Llama models for this educational QA task.

| Model | Setup | Exact Match |
| --- | --- | ---: |
| Llama 3.2 3B Instruct | Baseline | 0.000 |
| Llama 3.2 3B Instruct | QLoRA fine-tuned | 0.660 |
| Llama 3.1 8B Instruct | Baseline | 0.000 |
| Llama 3.1 8B Instruct | QLoRA fine-tuned | 0.595 |

Key takeaway: parameter-efficient QLoRA fine-tuning was the main driver of improvement. In this experiment, the smaller Llama 3.2 3B model achieved the stronger exact-match score after fine-tuning.

Detailed metric notes are available in [docs/results.md](docs/results.md).

Safe illustrative prompt examples are available in [sample_prompts.md](sample_prompts.md).

## Repository Structure

```text
llama_qlora_education_qa.py   Main experiment script
docs/results.md               Exact-match and ROUGE result notes
sample_prompts.md             Safe example prompts and target answer style
requirements.txt              Python dependencies
```

## Data Setup

The dataset is not included in this repository. To rerun the script locally, create a `data/` folder and provide the dataset files used by the experiment:

```text
data/full_dataset.csv
data/nlpdataset.zip
```

Generated outputs are written to:

```text
outputs/
```

## Requirements

This project requires:

- Python
- CUDA-capable GPU for practical model loading and fine-tuning
- Hugging Face account with access to the gated Meta Llama models
- Hugging Face authentication before running the script

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT / LoRA
- TRL `SFTTrainer`
- BitsAndBytes 4-bit quantization
- Evaluate / ROUGE
- pandas
- scikit-learn
