# Dockerfile

#FROM python:3.10-slim
FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime


# Upgrade pip
RUN pip install --upgrade pip

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libopenblas-dev \
    libomp-dev \
    python3-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app/

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and data
COPY src/ ./src
COPY data/ ./data

# Specify output directories
RUN mkdir -p /app/outputs


# Default command
CMD ["python", "src/main.py"]


