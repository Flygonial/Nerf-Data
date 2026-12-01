import cv2 as cv
import numpy as np
import imutils
from sklearn.cluster import DBSCAN
from array import *

"""
Class definition for image pre-processing to configure a shot plot for hit detection by color detection. Performs
a 4-point-transform on the corners of the target, and then applies a few filtering techniques to prepare the image
for contour detection.

Designed to accept the following inputs for the constructor:

    - im_path: path to the image file
    - corner_coords: the corner coordinates of the target area, to be used with a four-point transform

A given instance of the class will have the fields of:

    - image: the image object itself
    - filt_contours: the filtered contours of the image
    - centroids: the corresponding pixel centroids of each contour
    - hit_counts: the number of hits detected in each contour
    - mean_area: the mean area of each hit contour in the image

Dynamically assigned fields that are only defined in the constructor for good practice include:

    - warped: the 4-point-transformed image
    - hsv_image: the image in HSV format, provided mostly for visualization purposes
    - mask_cleaned: the cleaned mask of the image, after morphological operations
"""

class ImageProcessor:
    def __init__(self, im_path, corner_coords):
        self.image = cv.imread(im_path)
        # self.corner_coords = corner_coords # This shouldn't actually need to be initialized and can be passed through a method
        self.warped = None
        self.hsv_image = None
        self.mask_cleaned = None
        self.filt_contours = []
        self.centroids = []
        self.hit_counts = []
        self.mean_area = 0

    # Spliced and derived from PyImageSearch
    def four_point_transform(self, coords):
        """
        Given a set of coordinates that correspond to the corners of the target, this method will apply a
        4-point-transform to the image to correct for any skew from filming the shot plot itself, while also 
        reducing the area of the image to only the target itself.
        """
        # initialize a list of coordinates that will be ordered
        # such that the first entry in the list is the top-left,
        # the second entry is the top-right, the third is the
        # bottom-right, and the fourth is the bottom-left
        rect = np.zeros((4, 2), dtype = "float32")

        # the top-left point will have the smallest sum, whereas
        # the bottom-right point will have the largest sum
        s = coords.sum(axis = 1)
        rect[0] = coords[np.argmin(s)]
        rect[2] = coords[np.argmax(s)]

        # now, compute the difference between the points, the
        # top-right point will have the smallest difference,
        # whereas the bottom-left will have the largest difference
        diff = np.diff(coords, axis = 1)
        rect[1] = coords[np.argmin(diff)]
        rect[3] = coords[np.argmax(diff)]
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
        warped = cv.warpPerspective(self.image, M, (maxWidth, maxHeight))
        # return the warped image
        self.warped = warped
        return self.warped
    
    def contour_detector(self, lower, upper):
        """
        Method to detect contours in the image, given a lower and upper color range. This method will apply a mask
        to the image to capture the color range, and then apply morphological operations to clean up the mask. It will
        then find the contours in the cleaned mask, filter out the small ones, and calculate the mean area of the filtered
        contours. The centroids and hit counts will be stored in lists.
        """
        # lower is the lower color range, whereas upper is the upper color range
        # Create a mask that captures areas of the image that are blue
        mask = cv.inRange(self.hsv_image, lower, upper)

        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        self.mask_cleaned = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        self.mask_cleaned = cv.morphologyEx(self.mask_cleaned, cv.MORPH_CLOSE, kernel)

        # Find contours in the cleaned mask
        contours, _ = cv.findContours(self.mask_cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # Define the minimum area for a contour to be considered a valid hit point
        min_contour_area = 25

        # Calculate areas and filter out the small ones
        self.filt_contours = [(cnt, cv.contourArea(cnt)) for cnt in contours if cv.contourArea(cnt) >= min_contour_area]

        # Calculate the mean area of the filtered contours
        self.mean_area = np.mean([area for _, area in self.filt_contours])

    def n_hit_detector(self, l_area_bound, multishot_threshold):
        """
        Operates on the centroids and hit_counts fields in the class to sort the contours by an arithmetic series
        based hit detection algorithm. The algorithm is based on the area of the contour relative to the mean area,
        with the parameters of l_area_bound and multishot_threshold to be passed in.
        """
        # l_area_bound doesn't really function as a lower bound, but is more of a parameter
        # to be tuned with respect to what one would want to be the minimum for multiple
        # hit detections, and multishot_threshold to be sufficiently high to avoid overcounting
        # but also catch most hits. Fundamentally, these can't be tuned ideally for
        # everything, so one to-do is to implement a manual override.
        # l_area_bound = 0.5
        # multishot_threshold = 0.7

        # Process each contour with respect to the arithmetic series defined by l_area_bound and multishot_threshold
        # for contour and n-hit classification
        for contour, area in self.filt_contours:
            M = cv.moments(contour)
            # Avoid division by zero case
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                # Calculate the number of hits based on the area relative to the average
                n_hits = 1
                
                # Calculate the number of hits based on the area relative to the average
                # Want to make an arithmetic series of the form: l_area_bound + multishot_threshold*(n_hits)
                while area > (l_area_bound + multishot_threshold*(n_hits)) * self.mean_area and n_hits <= 50:
                    n_hits += 1
                # Correct overcounting with the last value in the series
                if area <= (l_area_bound + multishot_threshold*(n_hits - 1)) * self.mean_area:
                    n_hits -= 1
                
                # Add the centroid and the hit count to the lists
                self.centroids.append((cX, cY))
                self.hit_counts.append(n_hits)

    def display_hits(self):
        # Apply DBSCAN clustering to group centroids that are close to each other
        dbscan = DBSCAN(eps=15, min_samples=1).fit(np.array(self.centroids))
        # Draw the centroids on the original image
        output_image = cv.cvtColor(self.mask_cleaned, cv.COLOR_GRAY2BGR)
        unique_labels = set(dbscan.labels_)
        for idx, (x, y) in enumerate(self.centroids):
            # Choose a color based on the label
            label = dbscan.labels_[idx]
            if label in unique_labels:
                # Draw the centroid
                cv.circle(output_image, (x, y), 5, (0, 255, 0), -1)
                unique_labels.remove(label)  # Remove the label to not draw it again

        cv.imshow("Detected hits", imutils.resize(output_image, height = 650))
        cv.waitKey(0)