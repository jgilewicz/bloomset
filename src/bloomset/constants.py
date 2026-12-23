HF_ORG = "Efficient-Large-Model"
DEFAULT_MODEL = "sana-sprint-1.6b"
VARIANTS: dict[str, str] = {
    "sana-sprint-1.6b": f"{HF_ORG}/Sana_Sprint_1.6B_1024px_diffusers",
    "sana-sprint-0.6b": f"{HF_ORG}/Sana_Sprint_0.6B_1024px_diffusers",
}
DEFAULT_STEPS: dict[str, int] = {
    "sana-sprint-1.6b": 150,
    "sana-sprint-0.6b": 75,
}
SUPPORTED_DEVICES = ("cuda", "mps", "cpu")
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
ADAPTER_NAME = "default"
CONFIG_NAME = "config.json"
TRAIN_DIR_NAME = "train"
ADAPTER_DIR_NAME = "adapter"
SAMPLES_DIR_NAME = "samples"
TRAIN_METADATA_NAME = "metadata.jsonl"
LOSS_LOG_NAME = "losses.jsonl"
SAMPLES_METADATA_NAME = "metadata.jsonl"
FINETUNE_CONFIG_NAME = "finetune_config.json"
METADATA_REQUIRED_FIELDS = ("file_name", "label", "class_name")
CACHE_BATCH_SIZE = 1
CACHE_GPU_MAX_BYTES = 1024**3
