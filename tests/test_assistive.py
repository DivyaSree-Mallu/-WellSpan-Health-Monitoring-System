import tempfile, unittest
from pathlib import Path
from backend import database, assistive
class AssistiveTests(unittest.TestCase):
 def test_lifecycle(self):
  with tempfile.TemporaryDirectory() as tmp:
   db=Path(tmp)/'test.db'; database.init(db)
   connect=lambda:database.connect(db)
   with connect() as c: pid=c.execute('SELECT id FROM patients').fetchone()[0]
   def call(method,path,**d): return assistive.route(method,path,{'patient_id':pid,**d},connect,database.stamp)
   rows=call('POST','/api/assistive',kind='sos'); self.assertEqual(rows[0]['status'],'PENDING'); rid=rows[0]['id']
   with self.assertRaises(ValueError): call('POST','/api/assistive/status',id=rid,status='RESOLVED')
   self.assertEqual(call('POST','/api/assistive/status',id=rid,status='ACKNOWLEDGED')[0]['status'],'ACKNOWLEDGED')
   self.assertEqual(call('POST','/api/assistive/status',id=rid,status='RESOLVED')[0]['status'],'RESOLVED')
   self.assertEqual(len(call('GET','/api/assistive')),1)
   with self.assertRaises(ValueError): call('POST','/api/assistive',kind='invalid')
 def test_details_and_sos_alert(self):
  with tempfile.TemporaryDirectory() as tmp:
   db=Path(tmp)/'test.db'; database.init(db)
   connect=lambda:database.connect(db)
   with connect() as c: pid=c.execute('SELECT id FROM patients').fetchone()[0]
   def call(kind,note=''): return assistive.route('POST','/api/assistive',{'patient_id':pid,'kind':kind,'note':note},connect,database.stamp)
   self.assertEqual(call('restroom','Demo detail')[0]['note'],'Demo detail')
   self.assertEqual(call('other')[0]['kind'],'other')
   with self.assertRaises(ValueError): call('rest','x'*301)
   call('sos')
   with connect() as c: self.assertEqual(c.execute("SELECT count(*) FROM safety_alerts WHERE patient_id=? AND category='assistive_sos'",(pid,)).fetchone()[0],1)
