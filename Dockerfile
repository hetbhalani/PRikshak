FROM python:3.11-slim

WORKDIR /app

# Install Docker CLI so the Fixer Agent can spawn locked-down sibling sandbox containers.
RUN apt-get update && apt-get install -y --no-install-recommends docker-cli && rm -rf /var/lib/apt/lists/* && docker --version

RUN pip install --no-cache-dir --upgrade pip

COPY pyproject.toml ./
COPY app ./app

RUN pip install --no-cache-dir .

COPY start.sh ./start.sh
RUN sed -i 's/\r$//' ./start.sh && chmod +x ./start.sh

EXPOSE 8000

CMD ["./start.sh"]
