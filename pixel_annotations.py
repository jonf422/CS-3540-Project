#take the annotation images classify them green as a 1, the red as a 2, and the black as a 0.
from PIL import Image
import numpy as np
import os

PREPROCESSED_ANNOTATION_PATH = "data/annotations"
POSTPROCESSED_ANNOTATION_PATH = "data/postprocessed_annotations"


def process_annotations(start=1, end=61, delete_old_annotations=True):

    # deletes old annotations
    if delete_old_annotations:

        for file_name in os.listdir(POSTPROCESSED_ANNOTATION_PATH):

            path = os.path.join(POSTPROCESSED_ANNOTATION_PATH, file_name)
            if os.path.isfile(path) or os.path.islink(path):

                os.remove(path)

    # loop through all files in directory
    for file_index in range(start, end):

        img, file_name = load_png(file_index)

        x, y = img.size
        pxls = img.load()

        annotations = annotate(pxls, x, y)

        path = os.path.join(POSTPROCESSED_ANNOTATION_PATH, file_name)
        np.save(path, annotations)



def load_png(file_index):

    # get file number
    if file_index < 10:

        file_number = "00" + str(file_index)

    elif file_index > 9 and file_index < 100:

        file_number = "0" + str(file_index)

    else:

        file_number = file_index

    # load png
    file_name = file_number + "_annotation.png"
    path = os.path.join(PREPROCESSED_ANNOTATION_PATH, file_name)
    img = Image.open(path).convert("RGBA")

    return img, file_name

def annotate(pxls, x_len=1296, y_len=966):

    annotations = np.zeros((x_len, y_len), dtype=int) # store data here

    # process the pixels
    for y in range(y_len):

        for x in range(x_len):

            if pxls[x,y] == (255, 0, 0, 255): # red

                annotations[x][y] = 2

            elif pxls[x,y] == (0, 255, 0, 255): # green

                annotations[x][y] = 1

    return annotations

if __name__ == "__main__":

    process_annotations()
