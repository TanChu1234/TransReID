import numpy as np
from skimage.transform import SimilarityTransform

landmark = np.array([[38.0,51.0],[73.0,51.0],[56.0,71.0],[41.0,92.0],[70.0,92.0]])
dst = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])

t1 = SimilarityTransform()
t1.estimate(landmark, dst)
m1 = t1.params[0:2,:]

t2 = SimilarityTransform.from_estimate(landmark, dst)
m2 = t2.params[0:2,:]

print("Old matrix:\n", m1)
print("New matrix:\n", m2)
print("Same result:", np.allclose(m1, m2))
