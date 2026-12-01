import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
from skimage.filters import threshold_local
import imutils
from sklearn.cluster import DBSCAN
from array import *
import math

import ImageProcessor # Import the ImageProcessor class from the ImageProcessor.py file


# A color-range dictionary for the colors used to support the contour detection in the ImageProcessor.py file.
# Only the explicitly defined colors here are supported
# The structure is as follows: {color: (lower_bound, upper_bound)}
color_ranges = {
    "blue": (np.array([85, 60, 60]), np.array([135, 255, 255]))
}

