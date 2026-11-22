"""Conditional marker deletion and inertial-force perturbation, no GT needed."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.root_sensitivity import leave_one_translation
from motiogen.evalkit.x.derivatives import differentiate


def test_leave_one_translation_is_subset_fit_minus_full_fit():
    rng=np.random.default_rng(19);residual=rng.normal(size=(20,9,3))*.004
    shifts=leave_one_translation(residual)
    for j in range(9):
        expected=np.delete(residual,j,axis=1).mean(axis=1)-residual.mean(axis=1)
        np.testing.assert_allclose(shifts[:,j],expected,atol=1e-17)
    # Coherent motion is invisible: this diagnostic is not a true error bound.
    np.testing.assert_allclose(leave_one_translation(np.ones((20,9,3))*.02),0,atol=1e-17)


def test_root_translation_force_perturbation_is_mass_times_acceleration():
    times=np.linspace(0,1,101);centers=np.zeros((101,3,3));centers[:,:,1]=[.2,.7,1.3]
    mass=np.array([10.,20.,30.]);shift=np.stack([.002*times**4,.004*times**2,np.zeros_like(times)],axis=1)
    before=np.einsum('tbi,b->ti',differentiate(centers,times,2),mass)
    after=np.einsum('tbi,b->ti',differentiate(centers+shift[:,None],times,2),mass)
    np.testing.assert_allclose(after-before,mass.sum()*differentiate(shift,times,2),atol=1e-9)


def test_too_few_observed_markers_cannot_be_silently_filled():
    residual=np.zeros((8,4,3));residual[3,0]=np.nan
    with pytest.raises(ValueError,match='At least four'):leave_one_translation(residual)
