FROM node:22-slim AS frontend-build
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY --from=frontend-build /web/dist ./frontend/dist
EXPOSE 8000
CMD ["uvicorn","ecorag.api:app","--host","0.0.0.0","--port","8000"]
