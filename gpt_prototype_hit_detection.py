import cv2 as cv
import numpy as np
from skimage.filters import threshold_local
import imutils

# Replace 'IMG_9664.jpg' with the path to the image file
image_path = 'IMG_9664.jpg'

# Helper function to sort points from left to right
def sort_points_left_to_right(points):
    return points[np.argsort(points[:, 0])]

# Helper function to calculate the euclidean distances between each point
def calculate_distances(points):
    distances_dict = {}
    for i, point1 in enumerate(points):
        for j, point2 in enumerate(points):
            if i != j:
                distances_dict.setdefault(i, {})[j] = int(cv.norm(point1, point2, cv.NORM_L2))
    return distances_dict

# Load the image
image = cv.imread(image_path)
orig = image.copy()

# Convert the image to grayscale
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

# Manually defined points for the four-point perspective transform
coords = [(135, 301), (1417, 313), (1432, 1603), (106, 1599)]
manual_points = np.array(coords, dtype="float32")

from cv_nerf_accuracy_finder import four_point_transform

# Apply the four-point transform to obtain a top-down view of the original image
warped = four_point_transform(orig, manual_points)

# Convert the warped image to grayscale, then apply a local threshold to get a binary image
warped_gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
T = threshold_local(warped_gray, 11, offset = 10, method = "gaussian")
warped_binary = (warped_gray > T).astype("uint8") * 255

# Find contours which correspond to the hit points on the target
contours, _ = cv.findContours(warped_binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# Calculate the center of each contour (hit point)
hit_points = [cv.minEnclosingCircle(cnt)[0] for cnt in contours]
hit_points = np.array(hit_points, dtype="float32")

# Sort the hit points from left to right
sorted_points = sort_points_left_to_right(hit_points)

# Calculate distances between hit points
distances = calculate_distances(sorted_points)

# Show the results
cv.imshow("Warped Binary", warped_binary)
cv.waitKey(0)
cv.destroyAllWindows()

# Return the sorted points and their distances
print(sorted_points)
print(distances)

for (x, y) in sorted_points:
    # Draw a small circle at the point (x, y)
    cv.circle(image, (int(x), int(y)), radius=5, color=(0, 255, 0), thickness=-1)

# To display the image using OpenCV's imshow function
cv.imshow('Image with plotted points', imutils.resize(image, height = 1000))
cv.waitKey(0)
cv.destroyAllWindows()