import unittest, sqlite3, tempfile
from contextlib import closing
from pathlib import Path
from backend.database import init
from backend.migrations import LATEST
class Migrations(unittest.TestCase):
 def test_preserve_existing_records(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'db.sqlite'; init(p)
   with closing(sqlite3.connect(p)) as c, c:
    c.execute("UPDATE patients SET full_name='Preserved' WHERE patient_code='DEMO-001'")
    c.execute('PRAGMA user_version=0')
   init(p); init(p)
   with closing(sqlite3.connect(p)) as c, c:
    self.assertEqual(c.execute('PRAGMA user_version').fetchone()[0],LATEST)
    self.assertEqual(c.execute('SELECT full_name FROM patients').fetchone()[0],'Preserved')
    self.assertEqual(c.execute('PRAGMA integrity_check').fetchone()[0],'ok')
