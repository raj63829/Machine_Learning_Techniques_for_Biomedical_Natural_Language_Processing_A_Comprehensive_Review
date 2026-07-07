import threading
from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse, HttpResponse
from django.contrib import messages
from django.conf import settings
from django.views.decorators.http import require_POST
from django.core.paginator import Paginator
from django.contrib.auth import login as auth_login, logout as auth_logout, authenticate
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User

from .models import Patient, ClinicalRecord, PredictionRecord, ModelTrainingResult
from . import ml_engine as ml


DATASET_PATH = settings.DATASET_PATH
MODELS_DIR   = settings.ML_MODELS_PATH

_train_lock   = threading.Lock()
_train_status = {'running': False, 'done': False, 'error': None}


# ─── helpers ──────────────────────────────────────────────────────────────────

def _get_metrics():
    if ml.is_trained(MODELS_DIR):
        return ml.load_metrics(MODELS_DIR)
    return None, []


# ─── views ────────────────────────────────────────────────────────────────────

def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        u = request.POST.get('username')
        p = request.POST.get('password')
        p_conf = request.POST.get('password_confirm')
        email = request.POST.get('email', '')

        if not u or not p:
            messages.error(request, 'Username and password are required.')
        elif p != p_conf:
            messages.error(request, 'Passwords do not match.')
        elif User.objects.filter(username=u).exists():
            messages.error(request, 'Username already taken.')
        else:
            user = User.objects.create_user(username=u, email=email, password=p)
            auth_login(request, user)
            messages.success(request, f'Welcome, {u}! Registration successful.')
            return redirect('dashboard')
    return render(request, 'core/register.html')


def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        u = request.POST.get('username')
        p = request.POST.get('password')
        user = authenticate(request, username=u, password=p)
        if user is not None:
            auth_login(request, user)
            messages.success(request, f'Logged in as {u}.')
            return redirect('dashboard')
        else:
            messages.error(request, 'Invalid username or password.')
    return render(request, 'core/login.html')


def logout_view(request):
    auth_logout(request)
    messages.info(request, 'You have been logged out.')
    return redirect('login')


@login_required(login_url='login')
def dashboard(request):
    metrics, classes = _get_metrics()
    stats = ml.get_dataset_stats(DATASET_PATH)
    # Add disease percentages to stats to avoid using Django template math filters
    stats['disease_percentages'] = {
        d: round((count / stats['total_records']) * 100, 1)
        for d, count in stats['disease_counts'].items()
    }
    recent_preds = PredictionRecord.objects.all()[:5]
    trained = ml.is_trained(MODELS_DIR)

    ctx = {
        'stats':        stats,
        'trained':      trained,
        'recent_preds': recent_preds,
        'metrics':      metrics,
        'train_status': _train_status,
    }
    return render(request, 'core/dashboard.html', ctx)


@login_required(login_url='login')
def train_models(request):
    if request.method == 'POST':
        if not _train_status['running']:
            _train_status.update({'running': True, 'done': False, 'error': None})

            def _run():
                try:
                    results, classes = ml.train_all_models(DATASET_PATH, MODELS_DIR)
                    # persist to DB
                    ModelTrainingResult.objects.all().delete()
                    for name, m in results.items():
                        ModelTrainingResult.objects.create(
                            model_name=name,
                            accuracy=m['accuracy'],
                            precision=m['precision'],
                            recall=m['recall'],
                            f1_score=m['f1'],
                            training_samples=m['train_size'],
                            test_samples=m['test_size'],
                        )
                    _train_status.update({'running': False, 'done': True})
                except Exception as e:
                    _train_status.update({'running': False, 'done': False, 'error': str(e)})

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            messages.info(request, 'Training started. Refresh in ~60 seconds.')
        return redirect('train_models')

    metrics, classes = _get_metrics()
    db_results = ModelTrainingResult.objects.all()
    ctx = {
        'metrics':      metrics,
        'classes':      list(classes),
        'db_results':   db_results,
        'train_status': _train_status,
        'trained':      ml.is_trained(MODELS_DIR),
    }
    return render(request, 'core/train_models.html', ctx)


@login_required(login_url='login')
def train_status_api(request):
    return JsonResponse(_train_status)


@login_required(login_url='login')
def model_comparison(request):
    metrics, classes = _get_metrics()
    if not metrics:
        messages.warning(request, 'Please train models first.')
        return redirect('train_models')

    chart_bar  = ml.chart_metrics_comparison(metrics)
    chart_line = ml.chart_metrics_line(metrics)

    ctx = {
        'metrics':    metrics,
        'classes':    list(classes),
        'chart_bar':  chart_bar,
        'chart_line': chart_line,
    }
    return render(request, 'core/model_comparison.html', ctx)


@login_required(login_url='login')
def model_detail(request, model_name):
    metrics, classes = _get_metrics()
    if not metrics or model_name not in metrics:
        messages.error(request, 'Model not found or not trained yet.')
        return redirect('train_models')

    chart_cm = ml.chart_confusion_matrix(metrics, model_name, classes)
    m = metrics[model_name]

    # Parse classification report string into structured rows
    import re
    report_rows = []
    report_str = m.get('report', '')
    for line in report_str.split('\n'):
        line = line.strip()
        if not line:
            continue
        parts = re.split(r'\s{2,}', line)
        if len(parts) == 5:
            name = parts[0]
            if name.lower() not in ['precision', 'class', 'accuracy', 'macro avg', 'weighted avg']:
                report_rows.append({
                    'name':      name,
                    'precision': parts[1],
                    'recall':    parts[2],
                    'f1':        parts[3],
                    'support':   parts[4],
                })

    ctx = {
        'model_name': model_name,
        'metrics':    m,
        'chart_cm':   chart_cm,
        'classes':    list(classes),
        'all_metrics': metrics,
        'report_rows': report_rows,
    }
    return render(request, 'core/model_detail.html', ctx)


@login_required(login_url='login')
def data_visualization(request):
    chart_bar     = ml.chart_disease_distribution(DATASET_PATH)
    chart_pie     = ml.chart_pie_disease(DATASET_PATH)
    chart_age     = ml.chart_age_distribution(DATASET_PATH)
    chart_numeric = ml.chart_numeric_stats(DATASET_PATH)
    stats         = ml.get_dataset_stats(DATASET_PATH)

    ctx = {
        'chart_bar':     chart_bar,
        'chart_pie':     chart_pie,
        'chart_age':     chart_age,
        'chart_numeric': chart_numeric,
        'stats':         stats,
    }
    return render(request, 'core/data_visualization.html', ctx)


@login_required(login_url='login')
def predict_disease(request):
    if request.method == 'POST':
        if not ml.is_trained(MODELS_DIR):
            messages.error(request, 'No trained model found. Please train first.')
            return redirect('predict_disease')

        form_data = {
            'age':            request.POST.get('age'),
            'gender':         request.POST.get('gender'),
            'symptoms_text':  request.POST.get('symptoms_text'),
            'blood_pressure': request.POST.get('blood_pressure'),
            'glucose':        request.POST.get('glucose'),
            'cholesterol':    request.POST.get('cholesterol'),
            'smoking':        request.POST.get('smoking'),
        }
        model_name = request.POST.get('model_name', 'Random Forest')
        patient_id = request.POST.get('patient_id')

        try:
            disease, confidence, all_probs = ml.predict(form_data, MODELS_DIR, model_name)

            # Link to patient if selected
            patient_obj = None
            if patient_id:
                patient_obj = Patient.objects.filter(patient_id=patient_id).first()

            # save prediction
            pred_record = PredictionRecord.objects.create(
                patient=patient_obj,
                age=int(form_data['age']),
                gender=form_data['gender'],
                symptoms_text=form_data['symptoms_text'],
                blood_pressure=int(form_data['blood_pressure']),
                glucose=int(form_data['glucose']),
                cholesterol=int(form_data['cholesterol']),
                smoking=form_data['smoking'],
                predicted_disease=disease,
                confidence_score=confidence,
                model_used=model_name,
            )

            ctx = {
                'result':     True,
                'disease':    disease,
                'confidence': confidence,
                'all_probs':  all_probs,
                'form_data':  form_data,
                'model_name': model_name,
                'prediction_id': pred_record.id,
            }
            return render(request, 'core/predict.html', ctx)

        except Exception as e:
            messages.error(request, f'Prediction error: {e}')

    metrics, _ = _get_metrics()
    model_names = list(metrics.keys()) if metrics else ['Random Forest']
    patients_list = Patient.objects.all().order_by('patient_id')
    return render(request, 'core/predict.html', {
        'result':      False,
        'model_names': model_names,
        'patients':    patients_list,
        'trained':     ml.is_trained(MODELS_DIR),
    })


@login_required(login_url='login')
def prediction_history(request):
    qs = PredictionRecord.objects.all()
    paginator = Paginator(qs, 15)
    page = paginator.get_page(request.GET.get('page'))
    return render(request, 'core/prediction_history.html', {'page_obj': page})


# ─── Patient Management CRUD ──────────────────────────────────────────────────

@login_required(login_url='login')
def patients(request):
    q = request.GET.get('q', '').strip()
    if q:
        from django.db.models import Q
        qs = Patient.objects.filter(
            Q(patient_id__icontains=q) |
            Q(disease__icontains=q) |
            Q(medication__icontains=q)
        )
    else:
        qs = Patient.objects.all()

    paginator = Paginator(qs, 20)
    page = paginator.get_page(request.GET.get('page'))
    return render(request, 'core/patients.html', {'page_obj': page, 'q': q})


@login_required(login_url='login')
def add_patient(request):
    if request.method == 'POST':
        p_id = request.POST.get('patient_id')
        age = request.POST.get('age')
        gender = request.POST.get('gender')
        disease = request.POST.get('disease')
        medication = request.POST.get('medication', '')
        smoking = request.POST.get('smoking')

        bp = request.POST.get('blood_pressure')
        glucose = request.POST.get('glucose')
        chol = request.POST.get('cholesterol')
        symptoms = request.POST.get('symptoms_text')
        diagnosis = request.POST.get('diagnosis_text', '')

        if not p_id or not age or not gender or not disease or not bp or not glucose or not chol or not symptoms:
            messages.error(request, 'All demographic and core clinical fields are required.')
        elif Patient.objects.filter(patient_id=p_id).exists():
            messages.error(request, f'Patient with ID {p_id} already exists.')
        else:
            patient = Patient.objects.create(
                patient_id=p_id,
                age=int(age),
                gender=gender,
                disease=disease,
                medication=medication,
                smoking=smoking
            )
            # Create corresponding clinical record
            ClinicalRecord.objects.create(
                patient=patient,
                symptoms_text=symptoms,
                diagnosis_text=diagnosis,
                blood_pressure=int(bp),
                glucose=int(glucose),
                cholesterol=int(chol),
            )
            messages.success(request, f'Patient {p_id} added successfully.')
            return redirect('patients')

    return render(request, 'core/add_patient.html')


@login_required(login_url='login')
def update_patient(request, pk):
    patient = get_object_or_404(Patient, pk=pk)
    latest_record = patient.clinical_records.first()

    if request.method == 'POST':
        patient.age = int(request.POST.get('age'))
        patient.gender = request.POST.get('gender')
        patient.disease = request.POST.get('disease')
        patient.medication = request.POST.get('medication', '')
        patient.smoking = request.POST.get('smoking')
        patient.save()

        bp = request.POST.get('blood_pressure')
        glucose = request.POST.get('glucose')
        chol = request.POST.get('cholesterol')
        symptoms = request.POST.get('symptoms_text')
        diagnosis = request.POST.get('diagnosis_text', '')

        ClinicalRecord.objects.create(
            patient=patient,
            symptoms_text=symptoms,
            diagnosis_text=diagnosis,
            blood_pressure=int(bp),
            glucose=int(glucose),
            cholesterol=int(chol)
        )

        messages.success(request, f'Patient {patient.patient_id} updated successfully.')
        return redirect('patient_detail', pk=patient.pk)

    ctx = {
        'patient': patient,
        'record': latest_record,
    }
    return render(request, 'core/update_patient.html', ctx)


@login_required(login_url='login')
def delete_patient(request, pk):
    patient = get_object_or_404(Patient, pk=pk)
    p_id = patient.patient_id
    patient.delete()
    messages.success(request, f'Patient {p_id} deleted successfully.')
    return redirect('patients')


@login_required(login_url='login')
def patient_detail(request, pk):
    patient = get_object_or_404(Patient, pk=pk)
    records = patient.clinical_records.all()
    predictions = patient.predictions.all()

    if request.method == 'POST':
        bp = request.POST.get('blood_pressure')
        glucose = request.POST.get('glucose')
        chol = request.POST.get('cholesterol')
        symptoms = request.POST.get('symptoms_text')
        diagnosis = request.POST.get('diagnosis_text', '')

        ClinicalRecord.objects.create(
            patient=patient,
            symptoms_text=symptoms,
            diagnosis_text=diagnosis,
            blood_pressure=int(bp),
            glucose=int(glucose),
            cholesterol=int(chol)
        )
        messages.success(request, 'Clinical record uploaded successfully.')
        return redirect('patient_detail', pk=patient.pk)

    ctx = {
        'patient': patient,
        'records': records,
        'predictions': predictions,
    }
    return render(request, 'core/patient_detail.html', ctx)


# ─── SpaCy NLP Processing ────────────────────────────────────────────────────

_nlp = None
def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
        if "entity_ruler" not in _nlp.pipe_names:
            ruler = _nlp.add_pipe("entity_ruler", before="ner")
            patterns = [
                {"label": "SYMPTOM", "pattern": [{"LOWER": "fatigue"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "chest"}, {"LOWER": "pain"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "shortness"}, {"LOWER": "of"}, {"LOWER": "breath"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "headache"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "dizziness"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "frequent"}, {"LOWER": "urination"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "excessive"}, {"LOWER": "thirst"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "persistent"}, {"LOWER": "cough"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "weight"}, {"LOWER": "loss"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "swelling"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "nausea"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "weakness"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "speech"}, {"LOWER": "difficulty"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "difficulty"}, {"LOWER": "speaking"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "blurred"}, {"LOWER": "vision"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "diabetes"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "heart"}, {"LOWER": "disease"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "hypertension"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "stroke"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "kidney"}, {"LOWER": "disease"}]},
                {"label": "DISEASE", "pattern": [{"LOWER": "lung"}, {"LOWER": "cancer"}]},
            ]
            ruler.add_patterns(patterns)
    return _nlp


def _highlight_entities(text):
    nlp = _get_nlp()
    doc = nlp(text)

    ents = sorted(doc.ents, key=lambda e: e.start_char)
    html = []
    last_idx = 0

    for ent in ents:
        html.append(text[last_idx:ent.start_char])
        badge_cls = "badge-blue" if ent.label_ == "DISEASE" else "badge-yellow"
        html.append(f'<strong class="badge {badge_cls}" style="font-size:12.5px; margin: 0 2px;">{ent.text} <small style="opacity:0.75; font-size:9px;">[{ent.label_}]</small></strong>')
        last_idx = ent.end_char

    html.append(text[last_idx:])
    highlighted_text = "".join(html)

    symptoms = list(set([ent.text.lower() for ent in doc.ents if ent.label_ == "SYMPTOM"]))
    diseases = list(set([ent.text.title() for ent in doc.ents if ent.label_ == "DISEASE"]))

    return highlighted_text, symptoms, diseases


@login_required(login_url='login')
def nlp_analysis(request):
    text = ""
    highlighted = ""
    symptoms = []
    diseases = []

    if request.method == 'POST':
        text = request.POST.get('notes', '')
        if text.strip():
            highlighted, symptoms, diseases = _highlight_entities(text)

    return render(request, 'core/nlp_analysis.html', {
        'text': text,
        'highlighted': highlighted,
        'symptoms': symptoms,
        'diseases': diseases,
    })


# ─── PDF Report Generation ────────────────────────────────────────────────────

@login_required(login_url='login')
def download_prediction_pdf(request, pk):
    pred = get_object_or_404(PredictionRecord, pk=pk)
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="Prediction_Report_{pred.id}.pdf"'

    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    doc = SimpleDocTemplate(response, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()

    primary_color = colors.HexColor("#0F2027")
    secondary_color = colors.HexColor("#203A43")
    accent_color = colors.HexColor("#00C9A7")
    text_dark = colors.HexColor("#2C3E50")

    title_style = ParagraphStyle(
        'ReportTitle', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=20, textColor=primary_color, spaceAfter=15
    )
    section_style = ParagraphStyle(
        'ReportSection', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=13, textColor=secondary_color, spaceBefore=12, spaceAfter=8
    )
    body_style = ParagraphStyle(
        'ReportBody', parent=styles['Normal'], fontName='Helvetica', fontSize=10, textColor=text_dark, leading=14
    )

    story = []

    story.append(Paragraph("🧬 BioMed NLP - Clinical Prediction Report", title_style))
    story.append(Paragraph(f"Generated on: {pred.prediction_date.strftime('%B %d, %Y at %I:%M %p')}", body_style))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Patient Clinical Information", section_style))
    data = [
        [Paragraph("<b>Property</b>", body_style), Paragraph("<b>Value</b>", body_style)],
        [Paragraph("Patient ID", body_style), Paragraph(f"{pred.patient.patient_id if pred.patient else 'Walk-in / Guest'}", body_style)],
        [Paragraph("Age / Gender", body_style), Paragraph(f"{pred.age} years / {pred.gender}", body_style)],
        [Paragraph("Smoking Status", body_style), Paragraph(f"{pred.smoking}", body_style)],
        [Paragraph("Blood Pressure", body_style), Paragraph(f"{pred.blood_pressure} mmHg", body_style)],
        [Paragraph("Glucose Level", body_style), Paragraph(f"{pred.glucose} mg/dL", body_style)],
        [Paragraph("Cholesterol Level", body_style), Paragraph(f"{pred.cholesterol} mg/dL", body_style)],
    ]
    t = Table(data, colWidths=[180, 320])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#F2F4F4")),
        ('TEXTCOLOR', (0,0), (-1,0), primary_color),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F9F9F9")]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Symptom Description", section_style))
    story.append(Paragraph(pred.symptoms_text, body_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Model Prediction Results", section_style))
    pred_data = [
        [Paragraph("<b>Predicted Disease</b>", body_style), Paragraph(f"<b>{pred.predicted_disease}</b>", ParagraphStyle('P', parent=body_style, textColor=colors.HexColor("#E74C3C"), fontName='Helvetica-Bold', fontSize=12))],
        [Paragraph("Confidence Score", body_style), Paragraph(f"{pred.confidence_score}%", body_style)],
        [Paragraph("Classifier Model", body_style), Paragraph(pred.model_used, body_style)],
    ]
    t2 = Table(pred_data, colWidths=[180, 320])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#FDEDEC")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#F1948A")),
    ]))
    story.append(t2)
    story.append(Spacer(1, 15))

    story.append(Paragraph("Clinical Guidance & Recommendations", section_style))
    guidance = "Consult a specialist for proper diagnosis and treatment."
    d = pred.predicted_disease
    if d == "Diabetes":
        guidance = "First-line medication typically includes Metformin. Monitor glucose daily and consult an endocrinologist."
    elif d == "Heart Disease":
        guidance = "Typical medications include Aspirin, Statins, or Beta-blockers. Schedule a cardiology follow-up immediately."
    elif d == "Hypertension":
        guidance = "Lifestyle modifications + ACE inhibitors or ARBs as prescribed. Monitor blood pressure twice daily."
    elif d == "Stroke":
        guidance = "EMERGENCY. Anticoagulants or antiplatelets may be prescribed. Requires immediate neurological checkup."
    elif d == "Kidney Disease":
        guidance = "Manage blood pressure with ACE inhibitors. Check kidney function (eGFR, serum creatinine) regularly."
    elif d == "Lung Cancer":
        guidance = "Oncology referral is mandatory. Chest CT scan, biopsy, and personalized therapy planning required."

    story.append(Paragraph(guidance, body_style))
    story.append(Spacer(1, 25))

    story.append(Paragraph("<i>Disclaimer: This document is an automated prediction report based on machine learning. It is intended for educational and research support purposes only, not as a replacement for professional clinical diagnosis.</i>", ParagraphStyle('D', parent=body_style, fontSize=8, textColor=colors.HexColor("#7F8C8D"))))

    doc.build(story)
    return response


@login_required(login_url='login')
def download_patient_pdf(request, pk):
    patient = get_object_or_404(Patient, pk=pk)
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="Patient_History_{patient.patient_id}.pdf"'

    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    doc = SimpleDocTemplate(response, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()

    primary_color = colors.HexColor("#0F2027")
    secondary_color = colors.HexColor("#203A43")
    text_dark = colors.HexColor("#2C3E50")

    title_style = ParagraphStyle(
        'ReportTitle', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=20, textColor=primary_color, spaceAfter=15
    )
    section_style = ParagraphStyle(
        'ReportSection', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=13, textColor=secondary_color, spaceBefore=12, spaceAfter=8
    )
    body_style = ParagraphStyle(
        'ReportBody', parent=styles['Normal'], fontName='Helvetica', fontSize=10, textColor=text_dark, leading=14
    )

    story = []

    story.append(Paragraph(f"🧬 BioMed NLP - Patient History Report", title_style))
    story.append(Paragraph(f"Patient ID: <b>{patient.patient_id}</b>", ParagraphStyle('P_ID', parent=body_style, fontSize=11)))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Patient Demographics", section_style))
    demo_data = [
        [Paragraph("Age", body_style), Paragraph(str(patient.age), body_style)],
        [Paragraph("Gender", body_style), Paragraph(patient.gender, body_style)],
        [Paragraph("Smoking Status", body_style), Paragraph(patient.smoking, body_style)],
        [Paragraph("Diagnosed Disease", body_style), Paragraph(f"<b>{patient.disease}</b>", body_style)],
        [Paragraph("Active Medications", body_style), Paragraph(patient.medication or "None", body_style)],
    ]
    t = Table(demo_data, colWidths=[180, 320])
    t.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.white, colors.HexColor("#F9F9F9")]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
    ]))
    story.append(t)
    story.append(Spacer(1, 15))

    story.append(Paragraph("Clinical Records History", section_style))
    records = patient.clinical_records.all()
    if records.exists():
        for idx, r in enumerate(records):
            story.append(Paragraph(f"<b>Record #{idx+1} — Date: {r.created_at.strftime('%Y-%m-%d')}</b>", ParagraphStyle('R_Header', parent=body_style, fontName='Helvetica-Bold', fontSize=11, spaceBefore=8)))

            r_data = [
                [Paragraph("Blood Pressure", body_style), Paragraph(f"{r.blood_pressure} mmHg", body_style)],
                [Paragraph("Glucose / Cholesterol", body_style), Paragraph(f"{r.glucose} mg/dL / {r.cholesterol} mg/dL", body_style)],
                [Paragraph("Lab Result Score", body_style), Paragraph(f"{r.lab_result or 'N/A'}", body_style)],
                [Paragraph("Symptoms Text", body_style), Paragraph(r.symptoms_text, body_style)],
                [Paragraph("Diagnosis Text", body_style), Paragraph(r.diagnosis_text or "No notes", body_style)],
            ]
            rt = Table(r_data, colWidths=[150, 350])
            rt.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#ECF0F1")),
            ]))
            story.append(rt)
            story.append(Spacer(1, 10))
    else:
        story.append(Paragraph("No clinical notes uploaded yet.", body_style))

    story.append(Spacer(1, 20))
    story.append(Paragraph("<i>Disclaimer: Educational/Research report based on historical clinical dataset.</i>", ParagraphStyle('Disclaimer', parent=body_style, fontSize=8, textColor=colors.HexColor("#95A5A6"))))

    doc.build(story)
    return response

