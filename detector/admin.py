from django.contrib import admin
from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):

    list_display = (
        "id",
        "created_at",
        "detections_count",
        "inference_time"
    )

    ordering = (
        "-created_at",
    )