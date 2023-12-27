import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
from skimage.filters import threshold_local
import imutils
from sklearn.cluster import DBSCAN
from array import *

"""This is a prototype script for automatically generating a mapping of Nerf 
darts in an image to their corresponding points on a dartboard. It assumes a
pre-measured target size (and simple geometric shape of a square or circle) mounted
on a flat surface at a measured distance. It is ideal for this target to be high 
contrast with respect to the background. One must preplot hits on the target with
some form of image editing software before use."""

# TODO: Add an input for the target size and distance from the camera for scale conversion, implement
# a target shot distance mapping algorithm, analysis functions. Then, after this initial prototype, a
# conversion to OOP-style code should be implemented. Then, a GUI is a goal for implementation and 
# flexible parameter input.

manual_tag = False # Toggle between manual and automatic target cropping
coords = [(135,301), (1417,313), (1432,1603), (106,1599)]

manual_points = np.array([coords], dtype=np.int32)

# 1. Load the image
# I need to edit an outline over the target in order to get edge detection and
# perspective correction to work. This is because my sample image is not at all
# ideal for this script.
# image = cv.imread('IMG_9664_color.jpg') # This is the BCAR data
image = cv.imread('toyex1.jpg')
orig = image.copy()

# 2. Preprocess the image
# This should identify the target with edge detection, perform perspective correction,
# and crop to the target area. 

gray = cv.cvtColor(image, cv.COLOR_BGR2HSV)
blurred = cv.GaussianBlur(gray, (5, 5), 0)
edges = cv.Canny(blurred, 250, 255)

cv.imshow("175/255 thresholded edge map", edges)
cv.waitKey(0)

# 3. Calculate scale conversion factor: given that the target area has now been cropped
# a scale conversion factor can be assumed based off its known size and resolution to
# develop a conversion factor for mm/pixel.

# Credit to pyimagesearch.com for the following two functions

def order_points(pts):
	# initialize a list of coordinates that will be ordered
	# such that the first entry in the list is the top-left,
	# the second entry is the top-right, the third is the
	# bottom-right, and the fourth is the bottom-left
	rect = np.zeros((4, 2), dtype = "float32")
	# the top-left point will have the smallest sum, whereas
	# the bottom-right point will have the largest sum
	s = pts.sum(axis = 1)
	rect[0] = pts[np.argmin(s)]
	rect[2] = pts[np.argmax(s)]
	# now, compute the difference between the points, the
	# top-right point will have the smallest difference,
	# whereas the bottom-left will have the largest difference
	diff = np.diff(pts, axis = 1)
	rect[1] = pts[np.argmin(diff)]
	rect[3] = pts[np.argmax(diff)]
	# return the ordered coordinates
	return rect

def four_point_transform(image, pts):
	# obtain a consistent order of the points and unpack them
	# individually
	rect = order_points(pts)
	(tl, tr, br, bl) = rect
	# compute the width of the new image, which will be the
	# maximum distance between bottom-right and bottom-left
	# x-coordiates or the top-right and top-left x-coordinates
	widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
	widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
	maxWidth = max(int(widthA), int(widthB))
	# compute the height of the new image, which will be the
	# maximum distance between the top-right and bottom-right
	# y-coordinates or the top-left and bottom-left y-coordinates
	heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
	heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
	maxHeight = max(int(heightA), int(heightB))
	# now that we have the dimensions of the new image, construct
	# the set of destination points to obtain a "birds eye view",
	# (i.e. top-down view) of the image, again specifying points
	# in the top-left, top-right, bottom-right, and bottom-left
	# order
	dst = np.array([
		[0, 0],
		[maxWidth - 1, 0],
		[maxWidth - 1, maxHeight - 1],
		[0, maxHeight - 1]], dtype = "float32")
	# compute the perspective transform matrix and then apply it
	M = cv.getPerspectiveTransform(rect, dst)
	warped = cv.warpPerspective(image, M, (maxWidth, maxHeight))
	# return the warped image
	return warped

# find the contours in the edged image, keeping only the
# largest ones, and initialize the screen contour
if (manual_tag == False):
	cnts = cv.findContours(edges.copy(), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
	cnts = imutils.grab_contours(cnts)
	cnts = sorted(cnts, key = cv.contourArea, reverse = True)[:5]
	# loop over the contours
	for c in cnts:
		# approximate the contour
		peri = cv.arcLength(c, True)
		approx = cv.approxPolyDP(c, 0.02 * peri, True)
		# if our approximated contour has four points, then we
		# can assume that we have found our screen
		if len(approx) == 4:
			screenCnt = approx
			break
	# show the contour (outline) of the piece of paper
	print("STEP 2: Find contours of paper")
	cv.drawContours(image, [screenCnt], -1, (0, 255, 0), 2)
	cv.imshow("Outline", image)
	cv.waitKey(0)
	cv.destroyAllWindows()
	warped = four_point_transform(orig, screenCnt.reshape(4, 2))
else:
	cv.drawContours(image, [manual_points], -1, (0, 255, 0), 2)
	cv.imshow("Outline", image)
	cv.waitKey(0)
	cv.destroyAllWindows()

	# apply the four point transform to obtain a top-down
	# view of the original image
	warped = four_point_transform(orig, manual_points.reshape(4, 2))
      
# convert the warped image to grayscale, then threshold it
# to give it that 'black and white' paper effect
# warped = cv.cvtColor(warped, cv.COLOR_HSV2BGR)
T = threshold_local(warped, 11, offset = 10, method = "gaussian")
# warped = (warped > T).astype("uint8") * 255
# show the original and scanned images
print("STEP 3: Apply perspective transform")
cv.imshow("Original", imutils.resize(orig, height = 650))
cv.imshow("Scanned", imutils.resize(warped, height = 650))
cv.waitKey(0)

# output_path = 'IMG_9664_warped.jpg'
# cv.imwrite(output_path, warped)

# 4. Identify hit points and return their coordinates into a nested array of tuples
# (x, y) where x and y are the coordinates of the center of the hit.
# ...

# Credit to GPT-4 for the following code that we settled upon after a long discussion
# and much trial and error

# The mechanism of hit point detection is as follows:
# - Since the target is pre-plotted with points in a distinct color, we can use a color mask
#   with morphological operations and a threshold to isolate the hit points
# - There is still noise in the mask, so we use contour detection to find the hit points
# - We calculate the number of hits at each point by comparing the area of the contour to the
#   average contour area. This is necessary because dbscan will eliminate any closely clustered
#   points.
# - Any cluster with significantly larger than average area is considered to be 

print("STEP 4: Identify hit points")
# Convert the warped image to HSV color space for color thresholding
hsv = cv.cvtColor(warped, cv.COLOR_BGR2HSV)

# Define the HSV range for blue
lower_blue = np.array([85, 60, 60])
upper_blue = np.array([135, 255, 255])

# Create a mask that captures areas of the image that are blue
blue_mask = cv.inRange(hsv, lower_blue, upper_blue)

# Apply morphological operations to clean up the mask
kernel = np.ones((3, 3), np.uint8)
blue_mask_cleaned = cv.morphologyEx(blue_mask, cv.MORPH_OPEN, kernel)
blue_mask_cleaned = cv.morphologyEx(blue_mask_cleaned, cv.MORPH_CLOSE, kernel)

# Find contours in the cleaned mask
contours, _ = cv.findContours(blue_mask_cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# Define the minimum area for a contour to be considered a valid hit point
min_contour_area = 25

# Calculate areas and filter out the small ones
filtered_contours = [(cnt, cv.contourArea(cnt)) for cnt in contours if cv.contourArea(cnt) >= min_contour_area]

# Calculate the mean area of the filtered contours
mean_area = np.mean([area for _, area in filtered_contours])

# Initialize lists to store the centroids and hit counts
centroids = []
hit_counts = []

# Process each contour
for contour, area in filtered_contours:
    M = cv.moments(contour)
    # Avoid division by zero
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        
        # Calculate the number of hits based on the area relative to the average
        n_hits = 1
        while area > (1.5 + (n_hits - 1)) * mean_area and n_hits <= 50:
            n_hits += 1
        # Correct overcounting
        if area <= (1.5 + (n_hits - 2)) * mean_area:
            n_hits -= 1
        
        # Add the centroid and the hit count to the lists
        centroids.append((cX, cY))
        hit_counts.append(n_hits)

# Apply DBSCAN clustering to group centroids that are close to each other
dbscan = DBSCAN(eps=15, min_samples=1).fit(np.array(centroids))

# Draw the centroids on the original image
output_image = cv.cvtColor(blue_mask_cleaned, cv.COLOR_GRAY2BGR)
unique_labels = set(dbscan.labels_)
for idx, (x, y) in enumerate(centroids):
    # Choose a color based on the label
    label = dbscan.labels_[idx]
    if label in unique_labels:
        # Draw the centroid
        cv.circle(output_image, (x, y), 5, (0, 255, 0), -1)
        unique_labels.remove(label)  # Remove the label to not draw it again

# Save the result image with detected centroids
# output_path = '/mnt/data/IMG_9664_warped_centroids_color_mask.jpg'
# cv.imwrite(output_path, output_image)
        
cv.imshow("Original", imutils.resize(output_image, height = 1000))
cv.waitKey(0)

# Prepare the output list with coordinates and the number of hits at these coordinates
output_list = list(zip(centroids, hit_counts))

print(output_list)

# output_path, output_list

# 5. Sort these hitpoints into an array of tuples (x, y) where x and y are the coordinates
# and each indice represents a shot nuj0000000



# 6. Generate a dictionary of relative distances of each shot plot to all the other
# points on the target. This will need to be generated by finding the euclidean distance
# between each point and every other point. This will be a nested dictionary of the form:
# {point1: {point2: distance, point3: distance, ...}, point2: {point1: distance, ...}, ...}

# Further analysis and processing
# ...
