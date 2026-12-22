"""Render stored investigation records without invoking detectors or generation."""
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from backend.generative_ai.explanation import NAMES, digest, facts_from, evidence_notes

NAVY = '#132840'
TEAL = '#00776C'
SLATE = '#42566D'
WIDTH, HEIGHT = A4


def label(value):
    return value.replace('_', ' ').capitalize()


def verified(record):
    case, report, text = record['case'], record['report'], record['explanation']
    facts, records = facts_from(report)
    checks = report['integrity']
    decision = report['decision']
    if not (
        all(item['case_id'] == case['case_id'] for item in record.values())
        and case['sha256'] == checks['expected_sha256'] == records['E01']['sha256']
        and case['filename'] == records['E01']['filename']
        and digest(record['evidence']) == checks['evidence_sha256']
        and digest(record['agents']) in checks['investigation_sha256']
        and text['assessment_sha256'] == report['assessment_sha256']
        and text['classification'] == decision['classification'] == case['classification']
        and text['synthetic_speech_risk'] == decision['synthetic_speech_risk'] == case['risk']
        and text['generation']['mode'] == case['generation']
        and text['evidence'] == evidence_notes(report, records, facts)
    ):
        raise ValueError('Inconsistent saved records')
    return records


def render_report(record):
    records = verified(record)
    case, report, text = record['case'], record['report'], record['explanation']
    agents = record['agents']
    key = case['case_id']
    stream = BytesIO()
    doc = SimpleDocTemplate(stream, pagesize=A4, leftMargin=40, rightMargin=40,
                            topMargin=64, bottomMargin=57, title='Voice forensic report | '+key,
                            author='VoxTrace')
    story = []

    def frame(c, doc):
        c.setFillColor(HexColor(NAVY))
        c.rect(0, HEIGHT-43, WIDTH, 43, fill=1, stroke=0)
        c.setFillColor(HexColor('#61E2CA'))
        c.setFont('Helvetica-Bold', 14)
        c.drawString(46, HEIGHT-27, 'VoxTrace')
        c.setFillColorRGB(1, 1, 1)
        c.setFont('Helvetica', 9)
        c.drawRightString(WIDTH-46, HEIGHT-26, 'VOICE FORENSICS    /    RESEARCH USE')
        c.setStrokeColor(HexColor('#D4DFEB'))
        c.line(46, 44, WIDTH-46, 44)
        c.setFillColor(HexColor(SLATE))
        c.drawString(46, 28, 'Case   '+key)
        c.drawRightString(WIDTH-46, 28, f'Private record     /     {doc.page}')

    def line(value, size=10, color=SLATE, font='Helvetica', before=0, after=5, keep=False):
        style = ParagraphStyle('text', fontName=font, fontSize=size, leading=size*1.35,
                               textColor=HexColor(color), spaceBefore=before,
                               spaceAfter=after, keepWithNext=keep)
        # Preserve unsupported filename characters as explicit Unicode escapes.
        safe = str(value).encode('cp1252', 'backslashreplace').decode('cp1252')
        story.append(Paragraph(escape(safe), style))

    def heading(value):
        line(value, 13, NAVY, 'Helvetica-Bold', 9, 6, True)

    def table(rows, widths):
        t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT', spaceAfter=8)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor(NAVY)),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#EFF5F8'), HexColor('#FAFBFC')]),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('TEXTCOLOR', (0, 1), (-1, -1), HexColor(NAVY)),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(t)

    source = records['E01']
    line('Forensic assessment', 23, NAVY, 'Helvetica-Bold')
    line(source['filename'], 11, TEAL, 'Helvetica-Bold')
    line(f"{source['duration_seconds']:.3f} s   /   {source['sample_rate']} Hz   /   "
         f"{source['channels']} channel(s)   /   Assessed {report['generated_at'][:19].replace('T',' ')} UTC")
    decision = report['decision']
    table([['Classification', 'Synthetic speech risk', 'Decision status'],
           [label(case['classification']), label(case['risk']), label(decision['status'])]],
          [190, 165, 148])
    line(text['summary'], 12, NAVY, 'Helvetica-Bold')
    line(text['risk_explanation'])
    line(text['technical'])
    if 'E11' in records:
        if 'E12' in records:
            full = records['E12']
            if 'environment' in full:
                env=full['environment']
                heading('Automatic selection (Phase 17)')
                line(f"Selected {env['method']} analysis based on {env['reason'].replace('_',' ')}. "
                     f"Playback score {100*env['playback_score']:.1f}/100. This is a channel estimate only.")
            heading('Narrowband call model (E12)' if 'call' in full else 'Full-recording fusion (E12)')
            line(f"Experimental synthetic score {100*full['score']:.1f}/100 at a cutoff of 50. "
                 f"Analyzed {len(full['windows'])} Dhwani and {len(records['E07']['segments'])} AASIST windows.")
            if 'phase16' in full:
                item=full['phase16']
                line(f"Phase 16 physical playback mode used {len(item['windows'])} speech windows. "
                     "The score combines XGBoost and logistic regression trained on ReplayDF. "
                     "AASIST and Dhwani are reference detectors. Human review required.")
            if 'phase15' in full:
                item=full['phase15']
                line(f"Phase 15 revision {item['config'].get('revision',1)} combines acoustic, speech dynamics and AASIST scores. "
                     f"Phase 13 reference score {100*item['reference_score']:.1f}/100. "
                     "Playback training used simulated rooms. Review required.")
            if 'room' in full:
                room = full['room']
                line(f"Phase 14 used {room['branch'].replace('_',' ')}. Original score {100*room['base_score']:.1f}/100. "
                     f"Playback-trained detector {100*room['score']:.1f}/100. Simulated channels only. Review required.")
        heading('Reference detector comparison')
        rows = [['Ref', 'Detector', 'Raw score', 'Threshold', 'Synthetic est.', 'Prediction']]
        for ref, name in NAMES.items():
            m = records[ref]
            rows.append([ref, name, f"{m['raw_score']:.5f}", f"{m['raw_threshold']:.5f}",
                         f"{m['synthetic_probability']:.2%}", label(m['prediction'])])
        table(rows, [40, 125, 77, 77, 91, 93])
        line('Each detector compares its raw score with its own threshold. Estimates are experimental.', 9)
        fusion = records['E11']
        method = fusion['selected']
        chosen = fusion['methods'][method]
        line(f"E10   /   {records['E10']['synthetic_votes']} of 4 voted synthetic.     "
             f"E11   /   {label(method)} fusion predicted {chosen['prediction']} "
             f"({chosen['synthetic_probability']:.2%} synthetic).", 10, TEAL, 'Helvetica-Bold')
    else:
        heading('Audio quality review')
        line('Detection and fusion were skipped. No model estimates are available.')
    heading('Investigation trace')
    table([['Agent', 'Action', 'Result']] + [
        [label(step['agent']), ', '.join(map(label, step['tools'])), label(step['status'])]
        for step in agents['trace']], [170, 190, 143])
    mode = text['generation']
    origin = 'Ollama / '+mode['model']['name'] if mode['mode']=='ollama' else 'Template fallback'
    line(f"Policy   {agents['policy']}     /     Explanation   {origin}", 9)
    line('The explanation summarizes the assessment. It contributes no detector vote.', 9)

    story.append(PageBreak())
    line('Evidence and provenance', 21, NAVY, 'Helvetica-Bold')
    heading('Findings')
    for note in text['evidence']:
        line('  /  '.join(note['refs']), 8, TEAL, 'Helvetica-Bold', 2, 1, True)
        line(note['text'])
    heading('Record integrity')
    integrity = report['integrity']
    line('Source check at assessment   '+label(integrity['source_check']))
    for name, value in [('Recording', case['sha256']), ('Evidence', integrity['evidence_sha256']),
                        ('Investigation', digest(agents)), ('Assessment', report['assessment_sha256'])]:
        line(name+' SHA-256', 8, TEAL, 'Helvetica-Bold', 0, 1, True)
        line(value, 9, NAVY, 'Courier')
    heading('Interpretation limits')
    for item in report['limitations']:
        line('-  '+item, 9, after=2)
    line('Hashes identify the saved inputs and assessment. This PDF is unsigned.', 9, TEAL, before=6)
    doc.build(story, onFirstPage=frame, onLaterPages=frame)
    return stream.getvalue()

