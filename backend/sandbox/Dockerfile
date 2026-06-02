FROM python:3.10-slim

# Install necessary libraries for data processing
RUN pip install --no-cache-dir \
    pandas \
    numpy \
    matplotlib \
    seaborn \
    scikit-learn \
    scipy \
    joblib

WORKDIR /sessions

# No CMD needed as this is just a base for isolated execution if needed
