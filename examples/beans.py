import time
from pathlib import Path

from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from bloomset import Bloomset

bs = Bloomset(
    model="sana-0.6b",  # or "sana-1.6b"
    output_dir=Path("out") / time.strftime("%Y%m%d-%H%M%S"),  # new dir per run
    device="cuda",  # "cuda", "mps" or "cpu"
    steps=2400,  # LoRA fine-tuning steps
    rank=16,  # LoRA rank
    num_steps=10,  # generation steps
    guidance_scale=4.5,  # classifier-free guidance
    captions={  # one training caption per class folder
        "angular_leaf_spot": (
            "a close-up photo of a bean plant leaf with angular leaf spot "
            "disease, small brown angular lesions, in a field"
        ),
        "bean_rust": (
            "a close-up photo of a bean plant leaf with bean rust disease, "
            "small orange-brown rust pustules, in a field"
        ),
        "healthy": (
            "a close-up photo of a healthy green bean plant leaf in a field"
        ),
    },
)
dataset = bs.run(Path("beans_subset"), per_class=10)

synthetic = dataset.synthetic_subset()
grid = bs.output_dir / "samples.png"
save_image([to_tensor(image) for image, _ in synthetic], grid, nrow=10)
print(f"{len(dataset) - len(synthetic)} real, {len(synthetic)} synthetic")
print(f"samples: {bs.store.samples_dir}\ngrid: {grid}")
