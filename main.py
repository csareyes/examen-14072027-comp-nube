import io
import os
from typing import Any

from flask import Flask, jsonify, render_template_string, request
from google.cloud import vision
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG"}

ANALYSIS_MODE = os.environ.get("ANALYSIS_MODE", "objects").strip().lower()
VARIANT_ID = os.environ.get("VARIANT_ID", "C").strip().upper()

MODE_CONFIG = {
    "labels": {
        "title": "Detección de etiquetas",
        "instruction": "Seleccione una fotografía clara con uno o varios elementos reconocibles.",
    },
    "ocr": {
        "title": "Reconocimiento de texto",
        "instruction": "Seleccione una imagen JPG o PNG que contenga texto legible.",
    },
    "objects": {
        "title": "Localización de objetos",
        "instruction": "Seleccione una fotografía con varios objetos visibles.",
    },
}

if ANALYSIS_MODE not in MODE_CONFIG:
    raise RuntimeError(
        "ANALYSIS_MODE no válido. Use labels, ocr u objects."
    )

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES

PAGE = r"""
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Unidad 4 - {{ config.title }}</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 900px; margin: 36px auto; padding: 0 18px; color: #202124; }
    h1 { margin-bottom: 6px; }
    .meta { color: #5f6368; margin-top: 0; }
    .box { border: 1px solid #dadce0; border-radius: 10px; padding: 18px; margin-top: 18px; }
    .error { background: #fce8e6; border-color: #f28b82; }
    .ok { background: #e6f4ea; border-color: #81c995; }
    button { padding: 10px 18px; cursor: pointer; margin-top: 12px; }
    input[type=file] { display: block; margin-top: 12px; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; }
    th, td { border-bottom: 1px solid #dadce0; padding: 9px; text-align: left; vertical-align: top; }
    pre { white-space: pre-wrap; word-break: break-word; background: #f8f9fa; padding: 12px; border-radius: 8px; }
    code { background: #f1f3f4; padding: 2px 5px; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>{{ config.title }}</h1>
  <p class="meta">Examen práctico del segundo parcial · Variante {{ variant_id }} · Modo <code>{{ mode }}</code></p>

  <div class="box">
    <p>{{ config.instruction }}</p>
    <form method="post" enctype="multipart/form-data">
      <label for="image"><strong>Imagen de prueba</strong></label>
      <input id="image" name="image" type="file" accept="image/jpeg,image/png" required>
      <button type="submit">Procesar imagen</button>
    </form>
  </div>

  {% if error %}
    <div class="box error"><strong>Error:</strong> {{ error }}</div>
  {% endif %}

  {% if result %}
    <div class="box ok">
      <strong>Solicitud procesada correctamente.</strong>
      <p>{{ result.summary }}</p>
    </div>

    {% if result.text %}
      <div class="box">
        <h2>Texto detectado</h2>
        <pre>{{ result.text }}</pre>
      </div>
    {% endif %}

    {% if result.rows %}
      <div class="box">
        <h2>Resultado</h2>
        <table>
          <thead>
            <tr>
              {% for header in result.headers %}<th>{{ header }}</th>{% endfor %}
            </tr>
          </thead>
          <tbody>
            {% for row in result.rows %}
              <tr>{% for value in row %}<td>{{ value }}</td>{% endfor %}</tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    {% endif %}
  {% endif %}

  <p>Verificación técnica: <code>/health</code></p>
</body>
</html>
"""


def validate_image(content: bytes) -> None:
    if not content:
        raise ValueError("No se recibió una imagen.")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("La imagen supera el límite de 5 MB.")

    try:
        with PILImage.open(io.BytesIO(content)) as image:
            image.verify()
            detected_format = (image.format or "").upper()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("El archivo no es una imagen válida.") from exc

    if detected_format not in ALLOWED_FORMATS:
        raise ValueError("Solo se permiten imágenes JPG o PNG.")


def check_api_error(response: Any) -> None:
    message = getattr(getattr(response, "error", None), "message", "")
    if message:
        raise RuntimeError(message)


def analyze_labels(client: vision.ImageAnnotatorClient, image: vision.Image) -> dict[str, Any]:
    response = client.label_detection(image=image)
    check_api_error(response)

    rows = [
        [annotation.description, f"{annotation.score * 100:.2f} %"]
        for annotation in response.label_annotations[:10]
    ]
    if not rows:
        raise RuntimeError("Vision API no devolvió etiquetas para la imagen.")

    return {
        "summary": f"Vision API devolvió {len(rows)} etiquetas.",
        "headers": ["Etiqueta", "Confianza"],
        "rows": rows,
        "text": None,
    }


def analyze_ocr(client: vision.ImageAnnotatorClient, image: vision.Image) -> dict[str, Any]:
    response = client.text_detection(image=image)
    check_api_error(response)

    annotations = response.text_annotations
    full_text = annotations[0].description.strip() if annotations else ""
    if not full_text:
        raise RuntimeError("Vision API no detectó texto legible en la imagen.")

    line_count = len([line for line in full_text.splitlines() if line.strip()])
    return {
        "summary": f"Vision API detectó texto distribuido en {line_count} línea(s).",
        "headers": [],
        "rows": [],
        "text": full_text,
    }


def format_vertices(vertices: Any) -> str:
    points = []
    for vertex in vertices:
        x = float(getattr(vertex, "x", 0.0))
        y = float(getattr(vertex, "y", 0.0))
        points.append(f"({x:.2f}, {y:.2f})")
    return " ".join(points)


def analyze_objects(client: vision.ImageAnnotatorClient, image: vision.Image) -> dict[str, Any]:
    response = client.object_localization(image=image)
    check_api_error(response)

    rows = [
        [
            annotation.name,
            f"{annotation.score * 100:.2f} %",
            format_vertices(annotation.bounding_poly.normalized_vertices),
        ]
        for annotation in response.localized_object_annotations[:10]
    ]
    if not rows:
        raise RuntimeError("Vision API no localizó objetos en la imagen.")

    return {
        "summary": f"Vision API localizó {len(rows)} objeto(s).",
        "headers": ["Objeto", "Confianza", "Coordenadas normalizadas"],
        "rows": rows,
        "text": None,
    }


def analyze_image(content: bytes) -> dict[str, Any]:
    validate_image(content)
    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=content)

    analyzers = {
        "labels": analyze_labels,
        "ocr": analyze_ocr,
        "objects": analyze_objects,
    }
    return analyzers[ANALYSIS_MODE](client, image)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            error = "Seleccione una imagen JPG o PNG."
        else:
            try:
                content = uploaded.read(MAX_IMAGE_BYTES + 1)
                result = analyze_image(content)
            except Exception as exc:  # Visible para el diagnóstico académico.
                error = str(exc)

    return render_template_string(
        PAGE,
        config=MODE_CONFIG[ANALYSIS_MODE],
        mode=ANALYSIS_MODE,
        variant_id=VARIANT_ID,
        result=result,
        error=error,
    )


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        service="vision-u4",
        variant=VARIANT_ID,
        mode=ANALYSIS_MODE,
    )


@app.errorhandler(413)
def image_too_large(_error: Exception):
    return render_template_string(
        PAGE,
        config=MODE_CONFIG[ANALYSIS_MODE],
        mode=ANALYSIS_MODE,
        variant_id=VARIANT_ID,
        result=None,
        error="La imagen supera el límite de 5 MB.",
    ), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
