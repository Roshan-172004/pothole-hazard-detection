# Spam Email Detection - Docker Deployment Guide

## Quick Start with Docker

### Prerequisites
- Docker installed
- Docker Compose installed (optional)

### Option 1: Using Docker Compose (Recommended)

```bash
# Build and run the container
docker-compose up --build

# API will be available at http://localhost:5000

# View logs
docker-compose logs -f

# Stop the service
docker-compose down
```

### Option 2: Using Docker CLI

```bash
# Build the image
docker build -t spam-detection-api:latest .

# Run the container
docker run -p 5000:5000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/logs:/app/logs \
  spam-detection-api:latest

# API will be available at http://localhost:5000
```

## Deployment Environments

### Development
```bash
docker-compose -f docker-compose.yml up
```

### Production
```bash
# With environment variables
docker run -d \
  -p 5000:5000 \
  -e DEBUG=False \
  -e WORKERS=8 \
  -e TIMEOUT=60 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/logs:/app/logs \
  --restart unless-stopped \
  spam-detection-api:latest
```

## API Endpoints

### 1. Health Check
```bash
curl http://localhost:5000/api/v1/health
```

### 2. Single Email Prediction
```bash
curl -X POST http://localhost:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "email": "Click here for free money!",
    "model": "random_forest"
  }'
```

### 3. Batch Prediction
```bash
curl -X POST http://localhost:5000/api/v1/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "emails": [
      "Email 1",
      "Email 2"
    ],
    "model": "random_forest"
  }'
```

### 4. Get Available Models
```bash
curl http://localhost:5000/api/v1/models
```

### 5. System Information
```bash
curl http://localhost:5000/api/v1/system-info
```

## Docker Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| API_HOST | 0.0.0.0 | API host address |
| API_PORT | 5000 | API port |
| DEBUG | False | Debug mode |
| WORKERS | 4 | Number of worker processes |
| TIMEOUT | 60 | Request timeout in seconds |

## Volumes

- `/app/models` - Trained models directory
- `/app/results` - Results and metrics
- `/app/logs` - Application logs

## Performance Tuning

### Increase Workers for High Load
```bash
docker run -p 5000:5000 \
  -e WORKERS=8 \
  spam-detection-api:latest
```

### Increase Timeout for Large Emails
```bash
docker run -p 5000:5000 \
  -e TIMEOUT=120 \
  spam-detection-api:latest
```

## Troubleshooting

### Model Not Found Error
```bash
# Train models first
docker run -v $(pwd):/app spam-detection-api:latest \
  python main.py --train --data data/raw/emails.csv
```

### View Container Logs
```bash
docker logs <container-id>
docker logs -f <container-id>  # Follow logs
```

### Access Container Shell
```bash
docker exec -it <container-id> /bin/bash
```

## Kubernetes Deployment

### Create Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: spam-detection-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: spam-detection
  template:
    metadata:
      labels:
        app: spam-detection
    spec:
      containers:
      - name: api
        image: spam-detection-api:latest
        ports:
        - containerPort: 5000
        env:
        - name: WORKERS
          value: "4"
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /api/v1/health
            port: 5000
          initialDelaySeconds: 10
          periodSeconds: 30
```

## Cloud Deployment

### AWS EC2
```bash
# SSH into instance
ssh -i key.pem ubuntu@instance-ip

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Clone and deploy
git clone <repo-url>
cd spam_detection
docker-compose up -d
```

### Google Cloud Run
```bash
# Build and push
gcloud builds submit --tag gcr.io/PROJECT-ID/spam-detection

# Deploy
gcloud run deploy spam-detection \
  --image gcr.io/PROJECT-ID/spam-detection \
  --platform managed
```

### Azure Container Instances
```bash
# Create resource group
az group create --name spam-detection --location eastus

# Deploy
az container create \
  --resource-group spam-detection \
  --name spam-detection-api \
  --image spam-detection-api:latest \
  --ports 5000
```

## Monitoring

### Docker Stats
```bash
docker stats spam-detection-api
```

### View Logs
```bash
docker-compose logs -f api
```

### Health Check
```bash
curl -s http://localhost:5000/api/v1/health | jq
```

## Cleanup

```bash
# Stop and remove containers
docker-compose down

# Remove images
docker rmi spam-detection-api:latest

# Clean up volumes
docker volume prune
```

## Next Steps

1. Train models in the container
2. Set up monitoring and logging
3. Configure auto-scaling
4. Set up CI/CD pipeline
5. Configure reverse proxy (Nginx)
6. Set up SSL/TLS certificates
