import unittest
from pathlib import Path
import pandas as pd
from backend import server
class Splits(unittest.TestCase):
 def test_disjoint(self):
  for kind in ('mobility','vitals'):
   sets=[set(pd.read_csv(Path('datasets')/kind/(name+'.csv')).sample_id) for name in ('train','validation','test')]
   self.assertTrue(all(sets)); self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
 def test_ecg_records(self):
  sets=[set((Path('datasets/ecg')/(name+'.txt')).read_text().split()) for name in ('train','validation','test')]
  self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
  for rec in set.union(*sets):
   for ext in ('hea','dat','atr'): self.assertTrue(Path(f'datasets/ecg_samples/{rec}.{ext}').exists())
