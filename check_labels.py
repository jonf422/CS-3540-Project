import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pixel_annotations import png_to_labels

id_ = "001"   # change this to look at other images

img = np.array(Image.open(f"data/images/{id_}_image.png").convert("RGB"))
lab = png_to_labels(f"data/annotations/{id_}_annotation.png")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(img); ax[0].set_title("photo")
ax[1].imshow(img)
ax[1].imshow(np.ma.masked_equal(lab, 0), cmap="autumn", alpha=0.5, vmin=1, vmax=2)
ax[1].set_title("weed = red (1), crop = yellow (2)")
plt.savefig("check_labels.png", dpi=120)
plt.show()