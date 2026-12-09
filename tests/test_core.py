import unittest,tempfile
from pathlib import Path
from backend import server as s
class Core(unittest.TestCase):
 def test_workflow(self):
  with tempfile.TemporaryDirectory() as t:
   old=s.DB;s.DB=Path(t)/'test.db'
   try:
    s.init(); p=s.route('GET','/api/patients',{})[0]['id']; q=s.route('POST','/api/patients',{'code':'T2','name':'Demo Two','age':20})[-1]['id']; d={'patient_id':p,'heart_rate':78,'spo2':98,'temperature':36.8}; print('Vital:',s.analyze('vitals',d)); print('Mobility:',s.analyze('mobility',{'patient_id':p,**dict(zip(s.FEATURES,[1,.03,1.05,2,1,3,.03]))})); r=s.analyze('platform',dict(patient_id=p,zone1=10,zone2=30,zone3=20,zone4=20,pulses=100,ppr=20,circumference=2,voltage=9,current=.5,mode='bed',occupancy='occupied')); self.assertEqual(r['distance_m'],10); h=s.route('GET','/api/history',{'patient_id':p}); self.assertEqual(len(h['safety_alerts']),2); self.assertEqual(len(h['analysis_results']),3); self.assertFalse(s.route('GET','/api/history',{'patient_id':q})['analysis_results']); s.route('POST','/api/ack',{'patient_id':p,'id':h['safety_alerts'][0]['id']}); self.assertEqual(s.route('GET','/api/history',{'patient_id':p})['safety_alerts'][0]['status'],'ACKNOWLEDGED'); self.assertRaises(ValueError,s.analyze,'vitals',{**d,'spo2':101}); self.assertTrue(s.route('POST','/api/csv',{'csv':','.join(s.FEATURES)+'\n1,.03,1.05,2,1,3,.03'}))
   finally:s.DB=old
if __name__=='__main__':unittest.main()
