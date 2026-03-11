import h5py
import numpy as np
f = h5py.File('datasets/glove-200-angular.hdf5', 'r')
train = f['train'][:]
norms = np.linalg.norm(train[:10], axis=1)
print(norms)
