import numpy as np

from src.perspective import four_point_transform
from src.load import load_image, show
from src.preprocess import preprocess
from src.detect_document import find_document_contour
import cv2

image = load_image("data/raw/doc.jpg")
edges = preprocess(image)
doc_contours = find_document_contour(edges)

#cv2.drawContours(image, doc_contours, -1, (0, 255, 0), 5)

#for i, point in enumerate(doc_contours[0]):
#    x, y = point[0]
#    cv2.circle(image, (x, y), 10, (0, 0, 255), -1)
#    cv2.putText(image, str(i), (x + 10, y),
#                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

warped = four_point_transform(load_image("data/raw/doc.jpg"), doc_contours[0])
print("Warped min/max per channel:", warped.min(), warped.max())
print("Warped unique colors:", np.unique(warped.reshape(-1, 3), axis=0).shape)

show(image, "Original")
show(warped, "Scanned")
