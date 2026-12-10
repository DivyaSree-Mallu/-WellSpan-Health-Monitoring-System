"""Patient-scoped demonstration PDF export."""
from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

def patient_report(connection, patient_id):
    patient = connection.execute('SELECT patient_code, full_name FROM patients WHERE id=?',(patient_id,)).fetchone()
    if patient is None:
        raise ValueError('Unknown patient')
    output = BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph('WellSpan | Patient monitoring report', styles['Title']), Paragraph('Synthetic demonstration only. Not for clinical use.',styles['Normal']), Spacer(1,12), Paragraph(escape(str(patient['patient_code'])+' | '+str(patient['full_name'])),styles['Heading2'])]
    for title, sql in [('Recent vital readings','SELECT recorded_at, heart_rate, spo2, temperature FROM patient_vitals WHERE patient_id=? ORDER BY id DESC LIMIT 20'),('Recent mobility readings','SELECT recorded_at, predicted_activity FROM mobility_readings WHERE patient_id=? ORDER BY id DESC LIMIT 20'),('Recent safety alerts','SELECT created_at, message, status FROM safety_alerts WHERE patient_id=? ORDER BY id DESC LIMIT 20')]:
        story.append(Paragraph(title,styles['Heading2']))
        rows=connection.execute(sql,(patient_id,)).fetchall()
        for row in rows:
            story.append(Paragraph(escape(' | '.join(str(v) for v in row)),styles['Normal']))
        if not rows: story.append(Paragraph('No recorded readings.',styles['Normal']))
    SimpleDocTemplate(output,pagesize=A4).build(story)
    return output.getvalue()
