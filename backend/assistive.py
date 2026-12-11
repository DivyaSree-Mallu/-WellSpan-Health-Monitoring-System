"""Session-scoped demonstration assistance queue; no external dispatch."""
KINDS={'sos':'Emergency assistance','water':'Water','food':'Food','medication':'Medication assistance','position':'Repositioning','mobility':'Mobility assistance','caregiver':'Caregiver assistance','restroom':'Restroom','rest':'Rest','other':'Other help'}
def route(method,path,d,connect,stamp):
    pid=int(d['patient_id'])
    with connect() as c:
        if not c.execute('SELECT id FROM patients WHERE id=?',(pid,)).fetchone(): raise ValueError('Unknown patient')
        if path=='/api/assistive' and method=='POST':
            kind=d['kind']
            if kind not in KINDS: raise ValueError('Unknown assistance type')
            note=str(d.get('note','')).strip()
            if len(note)>300: raise ValueError('Request details exceed 300 characters')
            c.execute('INSERT INTO assistance_requests(patient_id,kind,created_at,note) VALUES(?,?,?,?)',(pid,kind,stamp(),note))
            if kind=='sos':
                c.execute('INSERT INTO safety_alerts(patient_id,category,severity,message,created_at) VALUES(?,?,?,?,?)',(pid,'assistive_sos','WARNING','Urgent internal assistance demo request; no external notification.',stamp()))
        elif path=='/api/assistive/status' and method=='POST':
            target=d['status']; previous={'ACKNOWLEDGED':'PENDING','RESOLVED':'ACKNOWLEDGED'}.get(target)
            if not previous: raise ValueError('Invalid status')
            if not c.execute('UPDATE assistance_requests SET status=?,updated_at=? WHERE id=? AND patient_id=? AND status=?',(target,stamp(),int(d['id']),pid,previous)).rowcount: raise ValueError('Request not found or status changed')
        elif path!='/api/assistive' or method!='GET': raise ValueError('Unknown assistance endpoint')
        return [dict(r) for r in c.execute('SELECT id,kind,status,created_at,updated_at,note FROM assistance_requests WHERE patient_id=? ORDER BY id DESC LIMIT 100',(pid,))]
