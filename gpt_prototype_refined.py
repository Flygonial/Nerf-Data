import cv2 as cv
import numpy as np
import imutils

# Load the image with annotated hit points
image_path = 'IMG_9664_color.jpg'
image = cv.imread(image_path)

# Convert the image to HSV color space
hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)

# Use the previously defined HSV range that gave the best results
lower_blue = np.array([85, 80, 80])
upper_blue = np.array([125, 255, 255])

# Threshold the HSV image to get only blue colors
mask = cv.inRange(hsv, lower_blue, upper_blue)

# Apply morphological operations to remove small noise and separate close points
# Use a smaller kernel for erosion to gently separate close points
kernel_erode = np.ones((2, 2), np.uint8)
mask_eroded = cv.erode(mask, kernel_erode, iterations=1)

# Use a similar small kernel for dilation to restore the size of points without merging them
kernel_dilate = np.ones((2, 2), np.uint8)
mask_dilated = cv.dilate(mask_eroded, kernel_dilate, iterations=1)

# Find contours in the mask after morphological operations
contours, _ = cv.findContours(mask_dilated, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# Draw the detected hit points on the image
for cnt in contours:
    # Calculate the center of the contour
    M = cv.moments(cnt)
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        # Draw a circle at the center
        cv.circle(image, (cX, cY), 5, (0, 255, 0), -1)

# Save the result image with detected hit points
cv.imshow("Original", imutils.resize(image, height = 1000))
cv.waitKey(0)
output_path = 'IMG_9664_marked.jpg'
cv.imwrite(output_path, image)

# Return the path to the output image
output_path
