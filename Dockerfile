FROM python:3.10-slim

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app.py app.py
COPY src/ src/
COPY .streamlit/ .streamlit/
COPY models/model.pkl models/model.pkl
COPY models/selected_features.pkl models/selected_features.pkl
COPY data/reference/drift_reference.csv data/reference/drift_reference.csv
COPY reports/ reports/

RUN mkdir -p logs && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["sh", "-c", "python -m streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
