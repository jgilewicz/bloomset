DATASET_ID = "AI-Lab-Makerere/beans"
SEED = 0
SUBSET_PER_CLASS = 100
N_FOLDS = 5
SYNTHETIC_PER_CLASS = 100
NUM_CLASSES = 3
# about 60 epochs of the 240-image original arm at batch 32
STEPS = 480
EVAL_EVERY = 20
IMAGE_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
ARMS = ("original", "classic", "synthetic", "classic_synthetic")
COMPARISONS = (
    ("classic", "original"),
    ("synthetic", "original"),
    ("classic_synthetic", "original"),
    ("synthetic", "classic"),
    ("classic_synthetic", "classic"),
)
# chosen by a samples-only sweep on fold-0 train (KID), not by test accuracy
FINETUNE_STEPS: dict[str, int] = {
    "sana-0.6b": 2400,
    "sana-1.6b": 2400,
}
LORA_RANK = 2
LORA_ALPHA = 2
GENERATE_STEPS = 20
ALPHA = 0.05
WANDB_PROJECT = "bloomset-beans"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CAPTIONS: dict[str, str] = {
    "angular_leaf_spot": (
        "a close-up photo of a bean plant leaf with angular leaf spot disease, "
        "small brown angular lesions, in a field"
    ),
    "bean_rust": (
        "a close-up photo of a bean plant leaf with bean rust disease, "
        "small orange-brown rust pustules, in a field"
    ),
    "healthy": "a close-up photo of a healthy green bean plant leaf in a field",
}
