FROM python:3.11-slim

WORKDIR /app

# Copy requirement locks and resolve pipeline components
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy RL schema implementations and execution tester 
COPY . .

# Expose required hackathon networking port
EXPOSE 7860

# FastAPI mounts the uvicorn hook 
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
