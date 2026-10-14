#splitting the data using a holdout method. Will split by index.

#this code outputs 3 txt files: training, verifying, testing
#bottom of the file shows how to add data from the txt files to other program.

import random

ids = list(range(1, 61))

#setting seed to 42 so randomness happens the same for everyone
random.seed(42)
random.shuffle(ids)

#70/15/15 order
train = sorted(ids[:42])
val   = sorted(ids[42:51])
test  = sorted(ids[51:])


#writes to txt file for whatever split we want.
for name, group in [("train", train), ("val", val), ("test", test)]:
    with open(f"{name}.txt", "w") as f:
        f.write("\n".join(f"{i:03d}" for i in group))


#how to load data in other files
"""quads = ["upper_left", "upper_right", "lower_left", "lower_right"]

def load_ids(split):
    with open(f"{split}.txt") as f:
        return [line.strip() for line in f if line.strip()]

def tile_paths(id_):
    for q in quads:
        yield (
            f"transforms/images/{id_}_image_{q}.png",
            f"transforms/masks/{id_}_mask_{q}.png",
            f"transforms/annotations/{id_}_annotation_{q}.png",
        )"""