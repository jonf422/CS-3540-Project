import numpy as np
from scipy import ndimage

SIZES = [9, 21, 41] # feature window sizes in pixels

# excess green, how much greener the pixel is than red or blue
def exg(img):

    total = img.sum(axis = 2) + 1e-6
    r, g, b = img[..., 0] / total, img[..., 1] / total, img[..., 2] / total

    return 2 * g - r - b


# how bright the pixel is
def brightness(img):

    return img.max(axis = 2)


# how far the pixel is from the nearest soil pixel
def dist_to_soil(plant):

    return ndimage.distance_transform_edt(plant)


# fraction of the window that is plant
def plant_fraction(plant, size):

    return ndimage.uniform_filter(plant.astype(np.float32), size)


# average edge strength in the window
def edge_density(img, size):

    gray = img.mean(axis = 2)
    edges = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))

    return ndimage.uniform_filter(edges, size)


# largest leaf thickness in the window
def thickest_nearby(dist, size):

    return ndimage.maximum_filter(dist, size)


# extracts features for one image
def extract_features(img, plant):

    img = img.astype(np.float32) / 255.0
    dist = dist_to_soil(plant)

    feats = {"exg": exg(img), "brightness": brightness(img), "dist_to_soil": dist}

    for size in SIZES:

        feats[f"plant_fraction_{size}"] = plant_fraction(plant, size)
        feats[f"edge_density_{size}"] = edge_density(img, size)
        feats[f"thickest_nearby_{size}"] = thickest_nearby(dist, size)

    names = list(feats)

    return np.stack([feats[n] for n in names], axis = -1).astype(np.float32), names

