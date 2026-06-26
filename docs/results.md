# Results

This document summarizes the evaluation results reported by the experiment script and project report.

## Exact Match Comparison

Exact Match measures whether the generated answer matches the target answer after normalization. It is strict, but useful for short-answer educational QA where the expected output is often a concise fact, number, course name, or yes/no answer.

| Model | Setup | Exact Match | Notes |
| --- | --- | ---: | --- |
| Llama 3.2 3B Instruct | Baseline | 0.000 | Untuned model produced generic or non-target-style answers |
| Llama 3.2 3B Instruct | QLoRA fine-tuned | 0.660 | Best exact-match score in the experiment |
| Llama 3.1 8B Instruct | Baseline | 0.000 | Untuned model did not produce exact target matches on the evaluation subset |
| Llama 3.1 8B Instruct | QLoRA fine-tuned | 0.595 | Strong improvement after fine-tuning, but lower exact match than the 3B run |

## ROUGE Comparison

The public script stores the baseline ROUGE values for the Llama 3.1 8B experiment and computes the fine-tuned ROUGE values at runtime. The report states that the Llama 3.1 8B fine-tuned run improved ROUGE, but the fixed fine-tuned ROUGE numbers are generated when the script is executed.

| Model | Setup | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | ---: | ---: | ---: |
| Llama 3.1 8B Instruct | Baseline | 0.2212 | 0.0262 | 0.2218 |
| Llama 3.1 8B Instruct | QLoRA fine-tuned | Generated at runtime | Generated at runtime | Generated at runtime |

## Interpretation

QLoRA fine-tuning was the main source of improvement across the experiment. Both baseline Llama models scored 0.000 exact match, which shows that general instruction-tuned behavior was not enough for the short-answer format expected by the dataset.

The fine-tuned Llama 3.2 3B model achieved the best exact-match result at 0.660, outperforming the fine-tuned Llama 3.1 8B result of 0.595. This suggests that, for this dataset and training setup, smaller model size did not prevent strong task adaptation. The result also supports the practical value of parameter-efficient fine-tuning when compute and memory are limited.

## Output Files

When the script is run, it writes generated evaluation artifacts under `outputs/`, including:

```text
outputs/baseline_results.csv
outputs/baseline_metrics.json
outputs/baseline_subset.csv
outputs/finetuned_results.csv
outputs/model_comparison.csv
outputs/prediction_comparison_examples.csv
```
