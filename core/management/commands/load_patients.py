"""
Management command: python manage.py load_patients
Imports the first 1000 rows from the EHR CSV into the Patient table.
"""
import pandas as pd
from django.core.management.base import BaseCommand
from django.conf import settings
from core.models import Patient, ClinicalRecord


class Command(BaseCommand):
    help = 'Load patient records from the EHR CSV dataset'

    def add_arguments(self, parser):
        parser.add_argument('--limit', type=int, default=1000,
                            help='Number of rows to import (default 1000)')

    def handle(self, *args, **options):
        limit = options['limit']
        path  = settings.DATASET_PATH

        self.stdout.write(f'Loading {limit} records from {path} …')
        df = pd.read_csv(path, nrows=limit)

        created = 0
        for _, row in df.iterrows():
            patient, new = Patient.objects.get_or_create(
                patient_id=str(row['patient_id']),
                defaults={
                    'age':                 int(row['age']),
                    'gender':              str(row['gender']),
                    'disease':             str(row['disease']),
                    'medication':          str(row.get('medication', '')),
                    'smoking':             str(row['smoking']),
                }
            )
            
            # Populate corresponding clinical record
            ClinicalRecord.objects.get_or_create(
                patient=patient,
                symptoms_text=str(row.get('symptoms_text', '')),
                defaults={
                    'diagnosis_text':      str(row.get('diagnosis_text', '')),
                    'lab_result':          float(row['lab_result']) if pd.notna(row.get('lab_result')) else None,
                    'blood_pressure':      int(row['blood_pressure']),
                    'glucose':             int(row['glucose']),
                    'cholesterol':         int(row['cholesterol']),
                }
            )
            if new:
                created += 1

        self.stdout.write(self.style.SUCCESS(f'Imported {created} new patient records.'))

