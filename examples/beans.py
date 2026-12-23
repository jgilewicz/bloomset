import sys
from pathlib import Path

from bloomset import Bloomset

data = Path(sys.argv[1] if len(sys.argv) > 1 else "beans_subset")
for model in ("sana-sprint-1.6b", "sana-sprint-0.6b"):
    bs = Bloomset(model=model, output_dir=Path("out") / model)
    bs.fit(data)
    ds = bs.augment(per_class=100)
    print(f"{model}: {len(ds)} ({len(ds.synthetic_subset())} synthetic)")
