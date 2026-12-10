import tempfile, unittest
from pathlib import Path
from backend import server as s
class Simulation(unittest.TestCase):
 def test_simulation(self):
  with tempfile.TemporaryDirectory() as t:
   old=s.DB;s.DB=Path(t)/'demo.db'
   try:
    s.init(); pid=s.route('GET','/api/patients',{})[0]['id']
    r=s.route('POST','/api/simulate',dict(patient_id=pid,scenario='stress'))
    self.assertEqual(set(r),{'vitals','mobility','platform'})
    h=s.route('GET','/api/history',dict(patient_id=pid))
    self.assertEqual(h['patient_vitals'][0]['source'],'SYNTHETIC_DEMO')
    self.assertEqual(h['sensor_events'][0]['source'],'SYNTHETIC_DEMO')
    self.assertTrue(any(a['category']=='pressure_imbalance' for a in h['safety_alerts']))
    with self.assertRaises(ValueError):s.route('POST','/api/simulate',dict(patient_id=pid,scenario='invalid'))
   finally:s.DB=old
