import os
import cv2 as cv
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data")
SAVE_PATH = os.path.join(BASE_DIR, "transforms")

for i in range(1, 61):
    ann = cv.imread(os.path.join(DATA_PATH, "annotations", f"{i:03d}_annotation.png"))
    img = cv.imread(os.path.join(DATA_PATH, "images", f"{i:03d}_image.png"))
    mask = cv.imread(os.path.join(DATA_PATH, "masks", f"{i:03d}_mask.png"))

    #print("shape of annotation image: ", ann.shape[:2]) # should all match
    #print("shape of image: ", img.shape[:2])
    #print("shape of mask: ", mask.shape[:2])

    h, w  = ann.shape[:2]
    for (_name, _data) in [("annotation", ann), ("image", img), ("mask", mask)]:
        #slice image into quadrangs
        _ul = _data[:h//2, :w//2] #upper_left
        _ur = _data[:h//2, w//2:] #upper_right
        _ll = _data[h//2:, :w//2] #lower_left
        _lr = _data[h//2:, w//2:] #lower_right


        cv.imwrite(os.path.join(SAVE_PATH, f"{_name}s", f"{i:03d}_{_name}_upper_left.png"), _ul)
        cv.imwrite(os.path.join(SAVE_PATH, f"{_name}s", f"{i:03d}_{_name}_upper_right.png"), _ur)
        cv.imwrite(os.path.join(SAVE_PATH, f"{_name}s", f"{i:03d}_{_name}_lower_left.png"), _ll)
        cv.imwrite(os.path.join(SAVE_PATH, f"{_name}s", f"{i:03d}_{_name}_lower_right.png"), _lr)



''' 
#origial image
cv.namedWindow("Original Image", cv.WINDOW_NORMAL)
cv.resizeWindow("Original Image", 600, 600)
cv.imshow("Original Image", image)

#upper left corner image
cv.namedWindow("upper_left Image", cv.WINDOW_NORMAL)
cv.resizeWindow("upper_left Image", 600, 600)
cv.imshow("upper_left Image", upper_left)

#upper right corner image
cv.namedWindow("upper_right Image", cv.WINDOW_NORMAL)
cv.resizeWindow("upper_right Image", 600, 600)
cv.imshow("upper_right Image", upper_right)

#lower left corner image
cv.namedWindow("lower_left Image", cv.WINDOW_NORMAL)
cv.resizeWindow("lower_left Image", 600, 600)
cv.imshow("lower_left Image", lower_left)

#lower right corner image
cv.namedWindow("lower_right Image", cv.WINDOW_NORMAL)
cv.resizeWindow("lower_right Image", 600, 600)
cv.imshow("lower_right Image", lower_right)
cv.waitKey(0)
cv.destroyAllWindows()'''