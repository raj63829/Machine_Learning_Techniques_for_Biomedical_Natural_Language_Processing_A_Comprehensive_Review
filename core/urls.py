from django.urls import path
from . import views

urlpatterns = [
    path('',                            views.dashboard,            name='dashboard'),
    path('login/',                      views.login_view,           name='login'),
    path('register/',                   views.register_view,        name='register'),
    path('logout/',                     views.logout_view,          name='logout'),
    
    path('train/',                      views.train_models,         name='train_models'),
    path('api/train-status/',           views.train_status_api,     name='train_status_api'),
    path('compare/',                    views.model_comparison,     name='model_comparison'),
    path('model/<str:model_name>/',     views.model_detail,         name='model_detail'),
    path('visualize/',                  views.data_visualization,   name='data_visualization'),
    path('predict/',                    views.predict_disease,      name='predict_disease'),
    path('predict/pdf/<int:pk>/',       views.download_prediction_pdf, name='download_prediction_pdf'),
    path('history/',                    views.prediction_history,   name='prediction_history'),
    
    path('patients/',                   views.patients,             name='patients'),
    path('patients/add/',               views.add_patient,          name='add_patient'),
    path('patients/<int:pk>/',          views.patient_detail,       name='patient_detail'),
    path('patients/<int:pk>/update/',   views.update_patient,       name='update_patient'),
    path('patients/<int:pk>/delete/',   views.delete_patient,       name='delete_patient'),
    path('patients/pdf/<int:pk>/',      views.download_patient_pdf, name='download_patient_pdf'),
    
    path('nlp/',                        views.nlp_analysis,         name='nlp_analysis'),
]
