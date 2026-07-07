from django.db import models


class Patient(models.Model):
    GENDER_CHOICES = [('Male', 'Male'), ('Female', 'Female')]
    SMOKING_CHOICES = [('Yes', 'Yes'), ('No', 'No')]

    patient_id = models.CharField(max_length=20, unique=True)
    age = models.IntegerField()
    gender = models.CharField(max_length=10, choices=GENDER_CHOICES)
    disease = models.CharField(max_length=100)
    medication = models.CharField(max_length=200, blank=True)
    smoking = models.CharField(max_length=5, choices=SMOKING_CHOICES)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.patient_id} - {self.disease}"

    class Meta:
        ordering = ['-created_at']


class ClinicalRecord(models.Model):
    patient = models.ForeignKey(Patient, on_delete=models.CASCADE, related_name='clinical_records')
    symptoms_text = models.TextField()
    diagnosis_text = models.TextField(blank=True)
    lab_result = models.FloatField(null=True, blank=True)
    blood_pressure = models.IntegerField()
    glucose = models.IntegerField()
    cholesterol = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Record for {self.patient.patient_id} - {self.created_at.strftime('%Y-%m-%d')}"

    class Meta:
        ordering = ['-created_at']


class PredictionRecord(models.Model):
    patient = models.ForeignKey(Patient, on_delete=models.SET_NULL, null=True, blank=True, related_name='predictions')
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    symptoms_text = models.TextField()
    blood_pressure = models.IntegerField()
    glucose = models.IntegerField()
    cholesterol = models.IntegerField()
    smoking = models.CharField(max_length=5)
    predicted_disease = models.CharField(max_length=100)
    confidence_score = models.FloatField()
    model_used = models.CharField(max_length=50)
    prediction_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction: {self.predicted_disease} ({self.confidence_score:.1f}%)"

    class Meta:
        ordering = ['-prediction_date']


class ModelTrainingResult(models.Model):
    model_name = models.CharField(max_length=50)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    trained_at = models.DateTimeField(auto_now_add=True)
    training_samples = models.IntegerField(default=0)
    test_samples = models.IntegerField(default=0)

    def __str__(self):
        return f"{self.model_name} - Acc: {self.accuracy:.3f}"

    class Meta:
        ordering = ['-trained_at']

