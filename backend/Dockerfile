FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./requirements.txt
COPY AGNI_PURVA/requirements.txt ./requirements-purva.txt
COPY AGNI_NETRA/requirements.txt ./requirements-netra.txt
RUN pip install --no-cache-dir -r requirements.txt -r requirements-purva.txt -r requirements-netra.txt

COPY . .
ENV AGNI_MODE=all
ENV AGNI_PORT=8004
EXPOSE 8004
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8004"]
