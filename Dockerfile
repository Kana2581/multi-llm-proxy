FROM python:3.12-slim

WORKDIR /app

RUN pip install uv --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple

COPY *.py ./
COPY adapters/ ./adapters/
COPY converters/ ./converters/
COPY config.yaml .

EXPOSE 9099

CMD ["python", "main.py"]
