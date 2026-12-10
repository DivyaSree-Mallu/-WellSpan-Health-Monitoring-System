import unittest,tempfile
from pathlib import Path
from backend import server as s
from backend.ecg import recorded
class ECG(unittest.TestCase):
 def test_recorded(self):
  for rec in ('100','101','102'):
   r=recorded(rec); self.assertEqual(len(r['signal']),3600); self.assertEqual(r['frequency'],360)
 def test_synthetic(self):
  with tempfile.TemporaryDirectory() as t:
   old=s.DB;s.DB=Path(t)/'test.db'
   try:
    s.init(); p=s.route('GET','/api/patients',{})[0]['id']; r=s.route('POST','/api/ecg/synthetic',{'patient_id':p,'scenario':'regular'}); self.assertEqual(len(r['signal']),2500); self.assertAlmostEqual(sum(r['probabilities'].values()),1); self.assertEqual(len(s.route('GET','/api/history',{'patient_id':p})['patient_ecg_events']),1)
   finally:s.DB=old
