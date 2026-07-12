# Llama QLoRA Education QA

An end-to-end NLP pipeline for building an educational question-answering system using Meta Llama Instruct models. This project demonstrates practical AI model adaptation, leveraging parameter-efficient fine-tuning (PEFT) to significantly improve domain-specific performance.

## 🛠️ Tech Stack
- **Frameworks & Libraries:** PyTorch, Hugging Face (Transformers, Datasets), TRL (`SFTTrainer`)
- **Techniques:** QLoRA, LoRA (PEFT), 4-bit Quantization (BitsAndBytes)
- **Data & Evaluation:** pandas, scikit-learn, Evaluate (Exact Match, ROUGE)

## 🧠 Key Features & Methodology
The workflow focuses on a complete, production-ready NLP adaptation pipeline:
1. **Data Engineering:** Cleaned, deduplicated, and preprocessed a dataset of higher-education question-answer pairs, formatting them into instruction-style prompts.
2. **Baseline Inference:** Evaluated the out-of-the-box behavior of Meta Llama Instruct models on the dataset to establish a performance baseline.
3. **Memory-Efficient Fine-Tuning:** Applied QLoRA with 4-bit quantization and LoRA adapters, allowing the massive models to be trained efficiently on limited GPU hardware.
4. **Evaluation:** Compared the baseline and fine-tuned outputs using rigorous NLP metrics (Exact Match and ROUGE).

## 📊 Results Summary

The baseline models struggled with the specific format of the educational QA dataset. By implementing QLoRA fine-tuning, the models were able to learn the exact target format, drastically improving the Exact Match scores.

| Model | Setup | Exact Match |
| --- | --- | ---: |
| Llama 3.2 3B Instruct | Baseline | 0.000 |
| Llama 3.2 3B Instruct | QLoRA fine-tuned | **0.660** |
| Llama 3.1 8B Instruct | Baseline | 0.000 |
| Llama 3.1 8B Instruct | QLoRA fine-tuned | **0.595** |

**Key takeaway: parameter-efficient QLoRA fine-tuning was the main driver of improvement. In this experiment, the smaller Llama 3.2 3B model achieved a stronger exact-match score after fine-tuning.**

Detailed metric notes are available in [docs/results.md](docs/results.md).

Safe illustrative prompt examples are available in [sample_prompts.md](sample_prompts.md).

## 📁 Main Script & Repository Structure

| File | Description |
| --- | --- |
| `llama_qlora_education_qa.py` | Cleaned Python export of the NLP experiment covering dataset preprocessing, Llama baseline inference, QLoRA fine-tuning, and evaluation |

```text
llama_qlora_education_qa.py   Main experiment script
docs/results.md               Exact-match and ROUGE result notes
sample_prompts.md             Safe example prompts and target answer style
requirements.txt              Python dependencies
```
