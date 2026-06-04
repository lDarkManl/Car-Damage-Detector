from django.shortcuts import render
from django.shortcuts import get_object_or_404

from django.conf import settings

from ultralytics import YOLO

from PIL import Image

from collections import Counter

from .models import Prediction

import os
import uuid
import time
import cv2


MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "models",
    "best.pt"
)

model = YOLO(MODEL_PATH)


def index(request):

    return render(
        request,
        "index.html"
    )


def predict(request):

    if request.method != "POST":

        return render(
            request,
            "index.html"
        )

    if "image" not in request.FILES:

        return render(
            request,
            "index.html",
            {
                "error": "Изображение не выбрано"
            }
        )

    image_file = request.FILES["image"]

    allowed_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    ]

    extension = os.path.splitext(
        image_file.name
    )[1].lower()

    if extension not in allowed_extensions:

        return render(
            request,
            "index.html",
            {
                "error":
                "Поддерживаются только изображения"
            }
        )

    filename = f"{uuid.uuid4()}{extension}"

    upload_path = os.path.join(
        settings.MEDIA_ROOT,
        "uploads",
        filename
    )

    with open(upload_path, "wb+") as destination:

        for chunk in image_file.chunks():

            destination.write(chunk)

    start_time = time.time()

    try:

        results = model(upload_path)

    except Exception as e:

        return render(
            request,
            "index.html",
            {
                "error":
                f"Ошибка обработки изображения: {e}"
            }
        )

    inference_time = round(
        time.time() - start_time,
        3
    )

    plotted = results[0].plot()

    plotted = cv2.cvtColor(
        plotted,
        cv2.COLOR_BGR2RGB
    )

    result_filename = f"result_{filename}"

    result_path = os.path.join(
        settings.MEDIA_ROOT,
        "results",
        result_filename
    )

    Image.fromarray(
        plotted
    ).save(
        result_path
    )

    detections = []

    class_counter = Counter()

    for box in results[0].boxes:

        class_id = int(
            box.cls[0]
        )

        class_name = results[0].names[
            class_id
        ]

        confidence = round(
            float(box.conf[0]) * 100,
            2
        )

        detections.append({

            "class_name":
            class_name,

            "confidence":
            confidence

        })

        class_counter[class_name] += 1

    prediction = Prediction.objects.create(

        image=f"uploads/{filename}",

        result_image=f"results/{result_filename}",

        inference_time=inference_time,

        detections_count=len(
            detections
        ),

        class_statistics=dict(
            class_counter
        )

    )

    context = {

        "original_image":
        f"/media/uploads/{filename}",

        "result_image":
        f"/media/results/{result_filename}",

        "detections":
        detections,

        "inference_time":
        inference_time,

        "class_statistics":
        dict(class_counter),

        "prediction_id":
        prediction.id

    }

    return render(
        request,
        "result.html",
        context
    )


def history(request):

    predictions = Prediction.objects.all().order_by(
        "-created_at"
    )

    return render(
        request,
        "history.html",
        {
            "predictions":
            predictions
        }
    )


def analysis(
        request,
        prediction_id
):

    prediction = get_object_or_404(
        Prediction,
        id=prediction_id
    )

    return render(
        request,
        "analysis.html",
        {
            "prediction":
            prediction
        }
    )