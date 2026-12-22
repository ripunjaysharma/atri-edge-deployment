import numpy as np

from tree_mimic import fidelity


def test_fidelity_compares_against_teacher_not_labels():
    labels = np.array([0, 1, 2, 3, 4, 5])
    teacher_pred = np.array([1, 1, 2, 0, 4, 9])   # the teacher gets some wrong
    tree_pred = teacher_pred.copy()               # the tree copies the teacher exactly

    # against the teacher the tree is perfect, against the real labels it is not
    assert fidelity(tree_pred, teacher_pred) == 1.0
    assert (tree_pred == labels).mean() < 1.0


def test_fidelity_is_a_fraction():
    teacher_pred = np.array([0, 1, 2, 3])
    tree_pred = np.array([0, 1, 0, 0])
    assert fidelity(tree_pred, teacher_pred) == 0.5
