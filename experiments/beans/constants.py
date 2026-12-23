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
ARMS = ("original", "classic", "synthetic")
COMPARISONS = ("original", "classic")
ALPHA = 0.05
WANDB_PROJECT = "bloomset-beans"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
