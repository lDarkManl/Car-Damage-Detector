from django.db import models


class Prediction(models.Model):

    image = models.ImageField(
        upload_to="uploads/"
    )

    result_image = models.ImageField(
        upload_to="results/"
    )

    created_at = models.DateTimeField(
        auto_now_add=True
    )

    inference_time = models.FloatField()

    detections_count = models.IntegerField()

    class_statistics = models.JSONField(
        default=dict
    )

    def __str__(self):

        return f"Prediction #{self.id}"