# Aletheia: Self-Verifying Reasoning Project (PRO EDITION)

**A Google Tunix Hackathon Submission**

Aletheia is a reasoning model that "shows its work" by verifying its own logic before producing a final answer. This "Pro" version includes **Direct Preference Optimization (DPO)** and **Self-Consistency (Voting)**.

## 📂 Project Structure

- `dataset_generator.py`: **[Advanced]** Generates "Chosen" vs "Rejected" reasoning pairs for DPO.
- `train_tpu.py`: Standard SFT training script (Start here).
- `train_dpo.py`: **[Advanced]** DPO Preference Learning script.
- `inference.py`: **[Advanced]** Runs 4x Self-Consistency paths and votes on the best answer.
- `model_config.py`: Configuration for Gemma 2 2B + TPU.

## 🚀 How to Run

### 1. Data Generation (DPO Pairs)
Run locally to generate the advanced dataset:
```bash
python dataset_generator.py
```
This creates `data/train_dpo.jsonl`.

### 2. Kaggle Training (Two Stages)
Upload the folder to Kaggle (TPU v3-8).

**Stage 1: SFT (Foundation)**
```bash
python train_tpu.py
```

**Stage 2: DPO (Alignment) [Optional but Powerful]**
```bash
python train_dpo.py
```

### 3. Advanced Inference
To see "Self-Consistency" in action (Majority Voting):
```bash
python inference.py
```

## 🧠 The "Pro" Architecture
1.  **SFT**: Teaches the XML structure `<reasoning>...<verification>`.
2.  **DPO**: Teaches the model to *prefer* robust verification over lazy checks.
3.  **Test-Time Compute**: We generate multiple reasoning paths and filter out those where self-verification fails.
