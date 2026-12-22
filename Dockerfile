FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    onnxruntime==1.20.1 \
    numpy==1.26.4 \
    scikit-learn==1.5.2 \
    pillow==13.0.0 \
    fastapi==0.168.3 \
    uvicorn==0.58.0 \
    psutil==7.2.2

COPY bench.py serve.py ./

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
