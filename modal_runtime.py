"""六项实验共用的 Modal 镜像、卷和 Qwen LoRA 初始化。"""

from pathlib import Path

import modal


MOUNT = Path("/experiment")
VOLUME = modal.Volume.from_name("agentic-rl-grpo", create_if_missing=True)
CORE_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.9.1", "transformers==5.6.2", "peft==0.19.1", "pyarrow==22.0.0")
    .env({"HF_HOME": str(MOUNT / "huggingface")})
)
IMAGE = CORE_IMAGE.add_local_python_source("grpo", "math_data", "modal_runtime")
GPU_RESOURCES = {
    "gpu": ["L4", "A10", "L40S", "A100-40GB"],
    "cpu": 2,
    "memory": 24576,
    "timeout": 20 * 60,
    "volumes": {str(MOUNT): VOLUME},
}


def load_pretrained(seed):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    import grpo

    torch.manual_seed(seed)
    print(f"Loading {grpo.MODEL} on {torch.cuda.get_device_name()}", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        grpo.MODEL, revision=grpo.MODEL_REVISION, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    )
    tokenizer = AutoTokenizer.from_pretrained(grpo.MODEL, revision=grpo.MODEL_REVISION)
    return model, tokenizer


def load_policy(seed, learning_rate=4e-5):
    import torch
    from peft import LoraConfig, get_peft_model

    model, tokenizer = load_pretrained(seed)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
            "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj",
        ],
    ))
    # BF16 模型采样和计算梯度都沿用相同模式，以便比较新旧 logprob。
    model.eval()
    model.print_trainable_parameters()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=learning_rate, betas=(0.9, 0.95))
    return model, tokenizer, optimizer
