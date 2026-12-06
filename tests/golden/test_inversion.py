import warnings

import numpy as np

import fabulous as fab


def test_sets_from_pvalues_reproduce_lf2i_which_differs_only_at_ties(recorded, data):
    # lf2i accepts p >= α and fabulous p > α (spec §1); the recorded p have no ties at α
    assert not (data["p"] == 0.1).any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fab.GridWarning)  # uniform p reach the boundary
        sets = fab.PValues(data["p"], data["grid_1d"]).sets(0.9)
    np.testing.assert_array_equal(sets.mask[:, 0], recorded["neyman_pvalues"])
