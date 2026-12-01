import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
from skimage.filters import threshold_local
import imutils
from sklearn.cluster import DBSCAN
from array import *
import math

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

manual_tag = True # Toggle between manual and automatic target cropping
# coords = [(135,301), (1417,313), (1432,1603), (106,1599)]

# coords = [(271,381), (729,339), (716,933), (263,922)] # 14.5 bore version
# coords = [(269,374), (728,327), (714,924), (263,914)] # BCAR DZ Max shoot
# coords = [(324, 497), (598,540), (598,943), (312, 945)] # 6.5 4 BCAR Trion DZ Max shoot
# coords = [(494, 98), (835,174), (830,549), (491, 546)] # 5.5 3 BCAR Lynx DZ Max shoot
# coords = [(574, 143), (891,204), (905, 563), (564, 573)] # 5.5 3BCAR Lynx DZ Max Kury SF-X3 shoot
# coords = [(532, 83), (923, 212), (950, 674), (525, 745)]
# coords = [(540,66), (934, 193), (971, 666), (555, 755)]
# coords = [(538,100), (911, 124), (943, 536), (535, 553)]
# coords = [(565,154), (927, 187), (942, 597), (552, 604)]
# coords = [(493, 304), (629, 298), (617, 469), (481, 465)]
# coords = [(988, 609), (1259, 596), (1233, 937), (962, 930)] # "AI" upscaled
# coords = [(1011, 613), (1280, 600), (1254, 940), (984, 932)] # "AI" upscaled
# coords = [(262, 140), (484, 153), (485, 291), (252, 273)]
# coords = [(384,385), (726, 417), (719, 906), (392, 921)]
# coords = [(349,471), (689, 509), (676, 990), (353, 1005)]
# coords = [(361, 548), (696, 586), (687, 1067), (360, 1079)]
# coords = [(1034, 334), (1028, 586), (840, 584), (847, 323)]
# coords = [(1014, 329), (1008,584), (819, 582), (825, 317)]
# coords = [(1033, 270), (1026, 594), (782, 591), (792, 242)]
# coords = [(1084, 259), (1079, 590), (826, 590), (834, 238)]
# coords = [(965, 328), (963, 596), (758, 595), (762, 316)]
# coords = [(1078, 328), (1079, 587), (885, 588), (885, 319)]
# coords = [(1074, 281), (1067, 549), (864, 542), (875, 264)]
coords = [(1095, 263), (1097, 565), (865, 564), (867, 254)]
# coords = [(1090, 245), (1081, 551), (844, 542), (856, 225)]

target_width = 411 # 430 for splatter paper # Size in mm of the target
# 558 for DZ max

manual_points = np.array([coords], dtype=np.int32)

# 1. Load the image
# I need to edit an outline over the target in order to get edge detection and
# perspective correction to work. This is because my sample image is not at all
# ideal for this script.
# image = cv.imread('IMG_9664_color.jpg') # This is the BCAR data
# image = cv.imread('39.5DBHC 50ft 14.5Bore.jpg') # 14.5mm bore DZ Max Data
# image = cv.imread('39.5DBHC BCAR 50ft.jpg') # 14.5mm bore DZ Max Data
# image = cv.imread('6.5deg4BCARTrion.jpg') # 6.5 deg DZ Max Data
# image = cv.imread('Lynx18in5.5BCARTest.jpg') # 5.5 deg Lynx DZ Max Data SF-X6
# image = cv.imread('lynx47cmkuryv2.jpg') # 5.5 deg Lynx DZ Max Kury 47mm Data SF-X3
# image = cv.imread('proteanstbcarhe1.2.jpg') # Straight BCAR Manshee Protean HE 1.2 Data
# image = cv.imread('proteanhe1.2.jpg')
# image = cv.imread('protean7.5bcarhe1.2outdel.jpg') # 7.5 deg BCAR Protean HE 1.2 Data
# image = cv.imread('proteanstbcarhe1.2v2.jpg') # 7.5 deg BCAR Protean HE 1.2 Data second plot
# image = cv.imread('voidrunner_fresh_he_50ft_19.2-up.jpeg') # Voidrunner 19.2. BCAR data
# image = cv.imread('voidrunner_he_shoot_2-transformed.jpeg')
# image = cv.imread('force_scale_stinger.jpg')
# image = cv.imread('strix_init_pwm_nitro.jpg')
# image = cv.imread('strix_pid_feedpathconstraint_nitro.jpg')
# image = cv.imread('strixPID_rippcar_nitro.jpg')
# image = cv.imread('strix_nitro_21rollernbcar_dense.jpg')
#image = cv.imread('strix_nitro_long_nbcar_35ft_12p7.jpg')
# image = cv.imread('strixnitro27nbcarlong12p7.jpg')
# image = cv.imread('strix_nitro_14mm_bore.jpg')
# image = cv.imread('strix_nitro_150_bcar.jpg')
# image = cv.imread('strix_nitro_defaultbcar_retest.jpg')
# image = cv.imread('protean_nitro_db38p5.jpg')
image = cv.imread('t19_accufake_nitrofoam_fl_35ft_14bore.jpg')
# image = cv.imread('t19_accufake_reglue_oppside_14bore.jpg')

# image = cv.imread('IMG_1245.jpg')
# image = cv.imread('toyex1.djpg'))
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
lower_blue = np.array([100, 60, 60])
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
min_contour_area = 20

# Calculate areas and filter out the small ones
filtered_contours = [(cnt, cv.contourArea(cnt)) for cnt in contours if cv.contourArea(cnt) >= min_contour_area]

# Calculate the mean area of the filtered contours
# mean_area = np.mean([area for _, area in filtered_contours])

# Find the minimum area of the filtered contours to find a lower bound for the size of a hit,
# which is also more representative of the actual size of a hit.
min_contour = min(filtered_contours, key=lambda x: x[1])
shot_area = min_contour[1]

# Initialize lists to store the centroids and hit counts
centroids = []
hit_counts = []

# l_area_bound doesn't really function as a lower bound, but is more of a parameter
# to be tuned with respect to what one would want to be the minimum for multiple
# hit detections, and multishot_threshold to be sufficiently high to avoid overcounting
# but also catch most hits. Fundamentally, these can't be tuned ideally for
# everything, so one to-do is to implement a manual override.

# Intrinsically, this works poorly on datasets where there are MANY merged contours, as the average area ends
# up being too large.
l_area_bound = 0.9
multishot_threshold = 0.95
# Process each contour
for contour, area in filtered_contours:
    M = cv.moments(contour)
    # Avoid division by zero
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        
        # Calculate the number of hits based on the area relative to the average
        n_hits = 1
        
		# Calculate the number of hits based on the area relative to the average
        # Want to make an arithmetic series of the form: l_area_bound + multishot_threshold*(n_hits)
        while area > (l_area_bound + multishot_threshold*(n_hits)) * shot_area and n_hits <= 50:
            n_hits += 1
        # Correct overcounting with the last value in the series
        if area <= (l_area_bound + multishot_threshold*(n_hits - 1)) * shot_area:
            # Given that we've already filtered out the too-small contours we can always assume
            # that there is one hit
            if n_hits == 1:
                pass
            else:
                n_hits -= 1
        
        # Add the centroid and the hit count to the lists
        centroids.append((cX, cY))
        hit_counts.append(n_hits)

# Apply DBSCAN clustering to group centroids that are close to each other
dbscan = DBSCAN(eps=13, min_samples=1).fit(np.array(centroids))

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
        
cv.imshow("Original", imutils.resize(output_image, height = 650))
cv.waitKey(0)

# Prepare the output list with coordinates and the number of hits at these coordinates
identified_points = list(zip(centroids, hit_counts))

print(identified_points)

# output_path, output_list

# 5. Sort these hitpoints into an array of tuples (x, y) where x and y are the coordinates
# and each indice represents a shot 

# First, we want to build an array with the points in the first place, where index is the
# point number and value is a tuple of the pixel points.

point_array = []
for i in identified_points:
    for j in range(i[1]): # Append the given point coordinate the amount of times it occurs
    	point_array.append(i[0]) # Append the point coordinate
         
print(point_array)
         
# In the meantime, define a helper function for euclidean distance by pixels:
         
def euclid_pix(point1, point2):
    """
    Takes as its input two pixel points and gives a euclidean distance between these two points
    rounded to two decimal places
    """
    return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

# 6. Generate a dictionary of relative distances of each shot plot to all the other
# points on the target. This will need to be generated by finding the euclidean distance
# between each point and every other point. This will be a nested dictionary of the form:
# {point1: {point2: distance, point3: distance, ...}, point2: {point1: distance, ...}, ...}

# This step is necessarily O(n^2) in time complexity. Fortunately, the input size will probably never
# exceed the low triple digits (and I'd argue that the clustering algorithms and "multiple shot" cases
# break down and are no longer accurate in such cases)
shot_dist_map = {}
for i in range(len(point_array)):
    shot_dist_map[i] = {}
    for j in range(len(point_array)):
        if i != j:
            shot_dist_map[i][j] = euclid_pix(point_array[i], point_array[j])
            
print(shot_dist_map)

# Perform conversion between pixels and mm

real_shot_coords = []
for i in point_array:
    # Find the coordinates of each point in mm instead of pixel locations.
	real_shot_coords.append((round(i[0] * target_width / warped.shape[1], 2), round(i[1] * target_width / warped.shape[1], 2)))

real_dist_map = {}
for i in shot_dist_map:
    real_dist_map[i] = {}
    for j in shot_dist_map[i]:
        real_dist_map[i][j] = round(shot_dist_map[i][j] * target_width / warped.shape[1], 2)
     
print(real_dist_map)

# Assuming real_shot_coords is a list of tuples, where each tuple is (x, y) coordinates of a shot in mm
real_shot_coords = [(x * target_width / warped.shape[1], y * target_width / warped.shape[1]) for x, y in point_array]

# Convert the list of tuples into a NumPy array for easier calculations
coords_array = np.array(real_shot_coords)

# Calculate the average (centroid) of the x and y coordinates
centroid = np.mean(coords_array, axis=0)

# The centroid is now a tuple (avg_x, avg_y) representing the center point average of all shots
print("Center Point Average (mm):", tuple(centroid))

# Calculate maximum spread, maximum horizontal spread, and maximum vertical spread.

# Calculate maximum spread, maximum horizontal spread, and maximum vertical spread

max_spread = max([max(dist.values()) for dist in real_dist_map.values()])

max_horizontal_spread = max(abs(point1[0] - point2[0]) * target_width / warped.shape[1] for point1 in point_array for point2 in point_array)

max_vertical_spread = max(abs(point1[1] - point2[1]) * target_width / warped.shape[1] for point1 in point_array for point2 in point_array)

print("Maximum Spread (mm):", max_spread)
print("Maximum Horizontal Spread (mm):", max_horizontal_spread)
print("Maximum Vertical Spread (mm):", max_vertical_spread)

def euclid_distance(point1, point2):
    return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

# Calculate the distance of each shot to the centroid
distances_to_centroid = [euclid_distance((x, y), centroid) for x, y in real_shot_coords]

# Calculate the average distance
average_distance_to_center = sum(distances_to_centroid) / len(distances_to_centroid)

# Display the average distance in your preferred unit (mm or inches)
print(f"Average Distance to Center: {average_distance_to_center:.2f} mm")

# Calculate the standard deviation of these distances
std_dev_distance = np.std(distances_to_centroid)

print("Standard Deviation of Distances to Centroid (mm):", std_dev_distance)

# Conversion factor
mm_to_inches = 1 / 25.4

# Assuming max_spread, max_horizontal_spread, max_vertical_spread, and std_dev_distance are already calculated in mm
max_spread_inches = max_spread * mm_to_inches
max_horizontal_spread_inches = max_horizontal_spread * mm_to_inches
max_vertical_spread_inches = max_vertical_spread * mm_to_inches
avg_distance_to_center_inches = average_distance_to_center * mm_to_inches
std_dev_distance_inches = std_dev_distance * mm_to_inches

# Display the results in inches
print(f"Maximum Spread (in): {max_spread_inches:.2f}")
print(f"Maximum Horizontal Spread (in): {max_horizontal_spread_inches:.2f}")
print(f"Maximum Vertical Spread (in): {max_vertical_spread_inches:.2f}")
print(f"Standard Deviation of Distances to Centroid (in): {std_dev_distance_inches:.2f}")
print(f"This means each shot has a 68% chance of landing within {(std_dev_distance_inches*2):.2f} inches.")
print(f"Average Distance to Center (in): {avg_distance_to_center_inches:.2f}")
print(f"This also means the average shot will land within {(avg_distance_to_center_inches*2):.2f} inches.")