FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.3.5
COPY evaluation/tasks/off_by_one/test_oracle.py /oracle/test_oracle.py
RUN chmod -R a-w /oracle
USER 1000:1000
WORKDIR /workspace
