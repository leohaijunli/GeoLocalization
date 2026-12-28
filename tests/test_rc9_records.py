import unittest
from experiments.verify_rc9_records import verify

class ArchivedResults(unittest.TestCase):
    def test_paired_metrics(self):
        verify()
