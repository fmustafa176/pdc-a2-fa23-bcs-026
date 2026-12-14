FROM python:3.11-slim

WORKDIR /srv
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu

# metrics.json, model.pt and classes.txt are packaged into the image so that
# /accuracy always describes the model being served.
COPY app/ ./app/
COPY app/metrics.json app/model.pt app/classes.txt ./app/

WORKDIR /srv/app
EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "1", "--timeout", "120", "main:app"]
