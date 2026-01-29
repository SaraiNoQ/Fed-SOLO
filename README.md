# Fed-SOLO

```bash
python run_fed.py \
  --model_name Qwen/Qwen2.5-0.5B-Instruct \
  --dataset_name ./natural-instructions \
  --streaming 1 \
  --num_clients 5 \
  --client_task_mode keyword \
  --keyword_categories QA_Silo Logic_Reasoning_Silo Categorization_Silo Sentiment_Silo Generation_Silo \
  --tasks_per_category 10 \
  --num_rounds 10 \
  --k_init 3 --k_max 12 \
  --top_m 2 \
  --use_4bit 1 \
  --seq_len 1792 \
  --eval_every 2 \
  --log_dir runs/exp
```
