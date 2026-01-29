from dataclasses import dataclass
from typing import Tuple

@dataclass
class FedVEMoEConfig:
    num_rounds: int = 5
    num_clients: int = 6

    k_init: int = 4   
    k_max: int = 12   
    top_m: int = 2    

    tau: float = 2.0  
    gamma: float = 1.0
    lambda_consistency: float = 0.1

    local_steps: int = 2
    lr_server: float = 1.0
    lr_client: float = 5e-4
    weight_decay: float = 0.0

    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_linear_keywords: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj"
    )

    use_4bit: bool = True
    seq_len: int = 1792
    micro_batch: int = 4
    grad_accum: int = 4
    max_train_batches_per_round: int = 256 # training 10*2*256 batches data
    max_probe_batches: int = 8 # 专家探测，越大随机性越高
    max_eval_batches: int = 256 # 测试ppl
    max_gen_eval_examples: int = 512 #测试em/rougel
    gen_max_new_tokens: int = 1024

    birth_patience: int = 2
    birth_reject_rate: float = 0.1
    reject_conf_threshold: float = 0.45
    prune_patience: int = 3
    prune_util_threshold: float = 0.02
    merge_similarity_threshold: float = 0.995

    use_dp: bool = False
    dp_clip_norm: float = 1.0
    dp_noise_std: float = 0.0

@dataclass
class DataConfig:
    dataset_name: str = "./natural-instructions"
    streaming: bool = True
    client_task_mode: str = "keyword"
    client_task_json: str = ""
    keyword_categories: Tuple[str, ...] = ("translation", "reasoning", "code", "rewriting")
    tasks_per_category: int = 2
    seed: int = 42
