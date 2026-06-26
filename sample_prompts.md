# Sample Prompts

These examples show the intended input/output style for the educational QA task. They are illustrative examples, not copied dataset records.

## Prompt Format

```text
Answer the following higher-education question.

Question: <question>
```

The fine-tuning target is a short answer, so the model is expected to respond with only the needed phrase, number, or yes/no answer.

## Examples

### Example 1

Input:

```text
Answer the following higher-education question.

Question: What is a prerequisite course?
```

Expected style:

```text
A course required before another course
```

### Example 2

Input:

```text
Answer the following higher-education question.

Question: What does GPA stand for?
```

Expected style:

```text
Grade Point Average
```

### Example 3

Input:

```text
Answer the following higher-education question.

Question: Can a student usually register for a course after the add/drop deadline?
```

Expected style:

```text
No
```

### Example 4

Input:

```text
Answer the following higher-education question.

Question: What office usually handles official academic transcripts?
```

Expected style:

```text
Registrar's office
```

## Why Short Answers Matter

The evaluation uses strict metrics such as Exact Match, so concise answers are important. A long explanation can be useful in a real assistant, but it may score poorly if the target answer expects a short phrase.
