import os
import time
import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, HTTPException, BackgroundTasks, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn
from threading import Thread

# ----------------------------
# Logging Configuration
# ----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("training_api")


# ----------------------------
# Data Models
# ----------------------------
class TrainRequest(BaseModel):
    """Request model for starting a training job"""
    model_name: str = Field(..., example="llama-7b")
    dataset_path: str = Field(..., example="./datasets/train")
    epochs: int = Field(10, ge=1, le=100)
    batch_size: int = Field(4, ge=1, le=32)
    learning_rate: float = Field(2e-4, ge=1e-6, le=1e-2)
    lora_rank: int = Field(8, ge=4, le=64)


class JobStatus(BaseModel):
    """Status model for training jobs"""
    job_id: str
    status: str  # pending, running, completed, failed
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    parameters: Dict[str, Any]
    logs: List[str] = []
    metrics: Optional[Dict[str, float]] = None  # Final metrics if completed


# ----------------------------
# In-Memory Job Storage (Simplified)
# ----------------------------
class JobManager:
    def __init__(self):
        self.jobs: Dict[str, JobStatus] = {}
        self.running_jobs: Dict[str, Thread] = {}

    def create_job(self, params: TrainRequest) -> str:
        """Create a new job and return its ID"""
        job_id = str(uuid.uuid4())
        job = JobStatus(
            job_id=job_id,
            status="pending",
            parameters=params.dict()
        )
        self.jobs[job_id] = job
        logger.info(f"Created new job: {job_id} with parameters: {params.dict()}")
        return job_id

    def get_job(self, job_id: str) -> JobStatus:
        """Get job details by ID"""
        if job_id not in self.jobs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job {job_id} not found"
            )
        return self.jobs[job_id]

    def list_jobs(self) -> List[JobStatus]:
        """List all jobs"""
        return list(self.jobs.values())

    def update_job_status(self, job_id: str, status: str, log_message: Optional[str] = None,
                          metrics: Optional[Dict] = None):
        """Update job status and optionally add a log message"""
        if job_id not in self.jobs:
            return

        job = self.jobs[job_id]
        job.status = status

        if status == "running" and job.started_at is None:
            job.started_at = datetime.now()

        if status in ["completed", "failed"]:
            job.completed_at = datetime.now()

        if log_message:
            job.logs.append(f"[{datetime.now().isoformat()}] {log_message}")

        if metrics:
            job.metrics = metrics

        logger.info(f"Job {job_id} status updated to: {status}")

    def stop_job(self, job_id: str) -> bool:
        """Stop a running job"""
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        if job.status != "running":
            return False

        # In a real implementation, you'd terminate the actual training process
        if job_id in self.running_jobs:
            # This is a simplification - thread termination in Python is not straightforward
            logger.warning(f"Stopping job {job_id} (simulated)")
            self.running_jobs.pop(job_id)

        self.update_job_status(job_id, "failed", "Job stopped by user")
        return True


# ----------------------------
# Training Simulation (Background Task)
# ----------------------------
def simulate_training(job_id: str, params: TrainRequest, job_manager: JobManager):
    """Simulate a training process (replace with actual training logic)"""
    try:
        job_manager.update_job_status(job_id, "running", "Training started")

        # Simulate training steps
        for epoch in range(params.epochs):
            # Log progress
            job_manager.update_job_status(
                job_id,
                "running",
                f"Epoch {epoch + 1}/{params.epochs} completed. Loss: {0.5 - (epoch * 0.05):.4f}"
            )

            # Simulate training time (1-3 seconds per epoch)
            time.sleep(2)

            # Check if job was stopped
            if job_manager.get_job(job_id).status != "running":
                return

        # Simulate final metrics
        final_metrics = {
            "train_loss": 0.25,
            "val_loss": 0.30,
            "accuracy": 0.85
        }

        job_manager.update_job_status(
            job_id,
            "completed",
            "Training finished successfully",
            final_metrics
        )

    except Exception as e:
        job_manager.update_job_status(
            job_id,
            "failed",
            f"Training error: {str(e)}"
        )
        logger.error(f"Job {job_id} failed: {str(e)}")


# ----------------------------
# API Setup
# ----------------------------
app = FastAPI(title="Training Management API", version="1.0")
job_manager = JobManager()
start_time = datetime.now()


# ----------------------------
# Custom Exception Handlers
# ----------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.detail} (Status code: {exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "An unexpected error occurred"}
    )


# ----------------------------
# Health Check Endpoints
# ----------------------------
@app.get("/health", tags=["System"])
async def health_check():
    """Basic health check endpoint"""
    uptime = datetime.now() - start_time
    active_jobs = sum(1 for job in job_manager.jobs.values() if job.status == "running")

    return {
        "status": "healthy",
        "service": "training-api",
        "version": "1.0",
        "uptime": str(uptime),
        "active_jobs": active_jobs,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health/detailed", tags=["System"])
async def detailed_health_check():
    """Detailed health check with resource information"""
    # In a real implementation, add actual resource metrics
    return {
        **health_check().dict(),
        "resources": {
            "cpu_usage": "65%",  # Simulated
            "memory_usage": "4.2GB/16GB",  # Simulated
            "gpu_available": True,  # Simulated
            "gpu_usage": "30%"  # Simulated
        }
    }


# ----------------------------
# Training Management Endpoints
# ----------------------------
@app.post("/train", tags=["Training"], response_model=JobStatus, status_code=status.HTTP_201_CREATED)
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """Start a new training job with specified parameters"""
    # Create job
    job_id = job_manager.create_job(request)

    # Start training in background
    thread = Thread(
        target=simulate_training,
        args=(job_id, request, job_manager),
        daemon=True
    )
    thread.start()
    job_manager.running_jobs[job_id] = thread

    # Return initial job status
    return job_manager.get_job(job_id)


@app.get("/train/{job_id}", tags=["Training"], response_model=JobStatus)
async def get_training_status(job_id: str):
    """Get status of a specific training job"""
    return job_manager.get_job(job_id)


@app.get("/train", tags=["Training"], response_model=List[JobStatus])
async def list_training_jobs(status_filter: Optional[str] = None):
    """List all training jobs, optionally filtered by status"""
    all_jobs = job_manager.list_jobs()

    if status_filter:
        return [job for job in all_jobs if job.status == status_filter]
    return all_jobs


@app.delete("/train/{job_id}", tags=["Training"])
async def stop_training_job(job_id: str):
    """Stop a running training job"""
    success = job_manager.stop_job(job_id)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not stop job {job_id}. Either it doesn't exist or isn't running."
        )

    return {"message": f"Job {job_id} stopped successfully", "job_id": job_id}


# ----------------------------
# Run Server
# ----------------------------
if __name__ == "__main__":
    logger.info("Starting Training Management API")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
