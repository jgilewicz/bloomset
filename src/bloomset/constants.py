HF_ORG = "Efficient-Large-Model"
DEFAULT_MODEL = "sana-0.6b"
VARIANTS: dict[str, str] = {
    "sana-1.6b": f"{HF_ORG}/Sana_1600M_512px_diffusers",
    "sana-0.6b": f"{HF_ORG}/Sana_600M_512px_diffusers",
}
# chosen by a samples-only sweep on fold-0 train (KID), not by test accuracy
DEFAULT_STEPS: dict[str, int] = {
    "sana-1.6b": 2400,
    "sana-0.6b": 2400,
}
SUPPORTED_DEVICES = ("cuda", "mps", "cpu")
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
MAX_GRAD_NORM = 1.0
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
STAGE_DOWNLOAD = "download weights"
STAGE_LOAD = "load model"
STAGE_PREPARE = "prepare training set"
STAGE_ENCODE = "encode cache"
STAGE_FINETUNE = "finetune"
STAGE_GENERATE = "generate"
PROGRESS_REFRESH_PER_SECOND = 4
NON_TTY_LINES_PER_BAR = 10
LOSS_SMOOTHING = 0.9
TRITON_FUSION_WARNING = "TRITON_DEFAULT_FP_FUSION is unset"
