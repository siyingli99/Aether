import numpy as np
from scipy.spatial import cKDTree

from aether.scene.ground import surface_cells, surface_cells_local_plane, local_plane_surface


def _inclined_samples():
    rng=np.random.default_rng(76)
    cells=np.stack(np.meshgrid(np.arange(30),np.arange(10)),axis=-1).reshape(-1,2)
    xy=np.repeat(cells,60,axis=0)+rng.beta(1,5,(len(cells)*60,2))
    return np.column_stack([xy,.09*xy[:,0]+.02*xy[:,1]+1])


def test_nonuniform_samples_preserve_inclined_plane_and_coverage():
    samples=_inclined_samples()
    old_xy,old_z=surface_cells(samples)
    assert np.abs(old_z-(.09*old_xy[:,0]+.02*old_xy[:,1]+1)).mean()>.03
    xy,z=surface_cells_local_plane(samples)
    assert len(xy)==300
    np.testing.assert_allclose(z,.09*xy[:,0]+.02*xy[:,1]+1,atol=1e-10)


def test_interpolation_preserves_grade_between_nonuniform_supports():
    xy,z=surface_cells_local_plane(_inclined_samples())
    queries=np.array([[2.6,2.8],[10.5,6.2],[22.3,3.7]])
    estimate,distance=local_plane_surface(cKDTree(xy),xy,z,queries)
    assert np.isfinite(distance).all()
    np.testing.assert_allclose(estimate,.09*queries[:,0]+.02*queries[:,1]+1,atol=2e-7)


def test_raised_objects_rejected_relative_to_sloping_road():
    road=_inclined_samples()
    roof=road[(road[:,0]>14)&(road[:,0]<17)&(road[:,1]>3)&(road[:,1]<5)].copy()
    roof[:,2]+=1.4
    xy,z=surface_cells_local_plane(np.vstack([road,roof]))
    np.testing.assert_allclose(z,.09*xy[:,0]+.02*xy[:,1]+1,atol=1e-10)


def test_empty_and_unsupported_queries_are_explicit():
    xy,z=surface_cells_local_plane(np.empty((0,3)))
    assert xy.shape==(0,2) and len(z)==0
    xy,z=surface_cells_local_plane(_inclined_samples())
    estimate,distance=local_plane_surface(cKDTree(xy),xy,z,np.array([[1000.,1000.]]))
    assert np.isinf(distance[0]) and np.isfinite(estimate[0])
