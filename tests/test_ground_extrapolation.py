import numpy as np
from scipy.spatial import cKDTree
from aether.scene.ground import _extrapolate


def test_sparse_surface_outlier_cannot_create_unbounded_extrapolation():
    yy,xx=np.meshgrid(np.linspace(-.1,.1,5),np.linspace(-10,10,9))
    centers=np.column_stack([xx.ravel(),yy.ravel()])
    heights=.05*centers[:,0]+.02*centers[:,1]
    heights[len(heights)//2]=-20.
    grid=np.array([[0.,0.],[2.,0.],[0.,2.],[2.,2.]])
    predicted=_extrapolate(cKDTree(centers),centers,heights,grid,(2,2),30.,np.zeros(4))
    np.testing.assert_allclose(predicted,.05*grid[:,0]+.02*grid[:,1],atol=.03)
