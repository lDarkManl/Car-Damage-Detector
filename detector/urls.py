from django.urls import path
from . import views

urlpatterns = [

    path(
        '',
        views.index,
        name='index'
    ),

    path(
        'predict/',
        views.predict,
        name='predict'
    ),


    path(
        "history/",
        views.history,
        name="history"
    ),

    path(
        "analysis/<int:prediction_id>/",
        views.analysis,
        name="analysis"
    ),

]