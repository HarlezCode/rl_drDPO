import datasets
from preference_datasets import shp_score_filter

SEED = 5
N_SAMPLES = 100000
SAVE_PATH = "./output/shp_filtered_100k"


dataset = datasets.load_dataset(
    "./datasets/SHP",
    split="train"
)

print(f"Original dataset size: {len(dataset)}")

filtered = dataset.filter(shp_score_filter)

print(f"After filtering: {len(filtered)}")

if len(filtered) < N_SAMPLES:
    raise ValueError(
        f"Only {len(filtered)} pairs remain after filtering."
    )

sampled = filtered.shuffle(seed=SEED).select(
    range(N_SAMPLES)
)

sampled.save_to_disk(SAVE_PATH)

print(f"Saved {len(sampled)} pairs to {SAVE_PATH}")