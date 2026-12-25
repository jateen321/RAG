FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-hin \
        tesseract-ocr-san \
        wamerican \
    && rm -rf /var/lib/apt/lists/* \
    # text_quality.py needs this list to recognise real English. Without it,
    # every English PDF page goes to OCR, so stop the build if it is missing.
    && test "$(wc -l < /usr/share/dict/words)" -gt 50000

WORKDIR /app
COPY requirements.txt ./
# chromadb depends on the Kubernetes client (~119 MB) for its clustered server
# mode; embedded PersistentClient never imports it. Uninstall in the SAME layer:
# removing it in a later RUN would only hide the files, not shrink the image.
# Keep onnxruntime: pymupdf requires it too.
RUN pip install --upgrade pip && pip install -r requirements.txt \
    && pip uninstall -y --root-user-action=ignore kubernetes
COPY . .

EXPOSE 8000
# Only Caddy can reach this port (it is not published), and Caddy overwrites
# X-Forwarded-For, so trusting it gives each guest their own rate-limit bucket.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--forwarded-allow-ips", "*"]
