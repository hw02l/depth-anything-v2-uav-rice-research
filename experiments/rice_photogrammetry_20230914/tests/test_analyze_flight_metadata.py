import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from analyze_flight_metadata import haversine_m, percentile


class FlightMetadataGeometryTests(unittest.TestCase):
    def test_haversine_zero_distance(self):
        self.assertAlmostEqual(haversine_m((39.7, 141.1), (39.7, 141.1)), 0.0, places=9)

    def test_haversine_one_degree_at_equator(self):
        self.assertAlmostEqual(haversine_m((0.0, 0.0), (0.0, 1.0)), 111195.08, delta=5.0)

    def test_percentile_interpolates(self):
        self.assertAlmostEqual(percentile([0.0, 10.0], 0.25), 2.5)

    def test_percentile_empty(self):
        self.assertIsNone(percentile([], 0.5))


if __name__ == "__main__":
    unittest.main()
