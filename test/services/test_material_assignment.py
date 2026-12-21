import unittest

from app.services.material_assignment import maximum_weight_unique_assignment


class TestMaximumWeightUniqueAssignment(unittest.TestCase):
    def test_finds_global_optimum_when_greedy_choice_is_worse(self):
        assignment = maximum_weight_unique_assignment(((9, 8), (8, 0)))

        self.assertEqual(assignment, (1, 0))

    def test_square_repeated_favorite_uses_every_material_once(self):
        weights = tuple(tuple(10 if column == 0 else 1 for column in range(30)) for _ in range(30))

        assignment = maximum_weight_unique_assignment(weights)

        self.assertEqual(len(assignment), 30)
        self.assertEqual(set(assignment), set(range(30)))

    def test_rectangular_pool_selects_one_unique_material_per_segment(self):
        weights = tuple(tuple(0 for _ in range(47)) for _ in range(30))

        assignment = maximum_weight_unique_assignment(weights)

        self.assertEqual(assignment, tuple(range(30)))

    def test_equal_scores_prefer_lower_upload_indices_in_segment_order(self):
        assignment = maximum_weight_unique_assignment(((5, 5, 5), (5, 5, 5)))

        self.assertEqual(assignment, (0, 1))

    def test_rejects_invalid_matrices(self):
        invalid_matrices = (
            (),
            ((1, 2), (3,)),
            ((1,), (2,)),
        )

        for weights in invalid_matrices:
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    maximum_weight_unique_assignment(weights)


if __name__ == "__main__":
    unittest.main()
