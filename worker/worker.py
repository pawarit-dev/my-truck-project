import os
import json
import time
import io
import logging
import numpy as np
import cv2
import redis
from minio import Minio
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1. Configuration & Database Setup
# -----------------------------------------------------------------------------
class Config:
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    DB_URI = os.getenv("DB_URI", "postgresql://admin:password@localhost:5432/analytics_db")
    MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    RAW_BUCKET = "raw-frames"
    PROCESSED_BUCKET = "processed-images"
    MODEL_URI = os.getenv("MODEL_URI", "models/yolov8n.pt") # หรือ path จาก MLflow

# Database Model
Base = declarative_base()

class DetectionLog(Base):
    __tablename__ = 'detections'
    id = Column(Integer, primary_key=True)
    camera_id = Column(String(50))
    timestamp = Column(DateTime, default=datetime.utcnow)
    object_class = Column(String(50))
    confidence = Column(Float)
    image_path = Column(Text) # Path ใน MinIO

# Init DB Engine
engine = create_engine(Config.DB_URI)
Session = sessionmaker(bind=engine)

# สร้าง Table ถ้ายังไม่มี (ใน Production ควรใช้ Alembic Migration)
Base.metadata.create_all(engine)

# -----------------------------------------------------------------------------
# 2. AI Model Handler (Load Once, Use Many)
# -----------------------------------------------------------------------------
class AIModel:
    def __init__(self):
        logger.info("Loading AI Model...")
        # TODO: โหลด Model ของจริงตรงนี้
        # ตัวอย่าง: self.model = YOLO(Config.MODEL_URI)
        # หรือโหลดจาก MLflow: self.model = mlflow.pyfunc.load_model(...)
        self.model = None
        time.sleep(2) # จำลองเวลาโหลด
        logger.info("AI Model Loaded Successfully.")

    def predict(self, frame):
        """
        Input: cv2 frame (numpy array)
        Output: list of detections [{'class': 'person', 'conf': 0.95, 'box': [...]}]
        """
        # TODO: ใส่ Code Inference จริงๆ
        # results = self.model(frame)

        # Mock ผลลัพธ์เพื่อทดสอบระบบ
        mock_results = [
            {"class": "person", "conf": 0.88, "box": [100, 100, 200, 300]}
        ]
        return mock_results

# -----------------------------------------------------------------------------
# 3. Worker Logic
# -----------------------------------------------------------------------------
class ProcessingWorker:
    def __init__(self):
        # Redis
        self.redis = redis.Redis(host=Config.REDIS_HOST, port=6379, db=0, decode_responses=True)

        # MinIO
        self.minio = Minio(
            Config.MINIO_ENDPOINT,
            access_key=Config.MINIO_ACCESS,
            secret_key=Config.MINIO_SECRET,
            secure=False
        )

        # AI Model
        self.ai = AIModel()

    def download_batch(self, object_name):
        """ดึงไฟล์ .npy จาก MinIO"""
        try:
            response = self.minio.get_object(Config.RAW_BUCKET, object_name)
            data = io.BytesIO(response.read())
            response.close()
            response.release_conn()

            # Load numpy array
            batch_array = np.load(data)
            return batch_array
        except Exception as e:
            logger.error(f"Failed to download {object_name}: {e}")
            return None

    def upload_result_image(self, frame, filename):
        """อัปโหลดภาพที่วาด Box แล้วขึ้น MinIO"""
        try:
            # Convert cv2 -> jpg bytes
            is_success, buffer = cv2.imencode(".jpg", frame)
            if not is_success: return None

            data_bytes = io.BytesIO(buffer)

            self.minio.put_object(
                Config.PROCESSED_BUCKET,
                filename,
                data_bytes,
                length=len(buffer),
                content_type="image/jpeg"
            )
            return filename # Return path
        except Exception as e:
            logger.error(f"Failed to upload image {filename}: {e}")
            return None

    def save_to_db(self, detection_data):
        """บันทึกลง Postgres"""
        session = Session()
        try:
            log = DetectionLog(**detection_data)
            session.add(log)
            session.commit()
        except Exception as e:
            logger.error(f"DB Error: {e}")
            session.rollback()
        finally:
            session.close()

    def process_task(self, task_json):
        """Main Processing Loop"""
        try:
            task = json.loads(task_json)
            camera_id = task['camera_id']
            object_name = task['object_name'] # path ของ .npy

            logger.info(f"Processing task: {object_name}")

            # 1. Download Batch
            frames = self.download_batch(object_name)
            if frames is None: return

            # 2. Iterate Frames (Batch Inference)
            # หมายเหตุ: ถ้า Model รองรับ Batch Inference (เช่นรับ Array 30 รูปทีเดียว) ให้แก้ตรงนี้จะเร็วกว่า
            for i, frame in enumerate(frames):

                # Inference
                detections = self.ai.predict(frame)

                # ถ้าเจอบางอย่าง ค่อยบันทึก
                if detections:
                    # วาดกล่อง (Visualisation)
                    for det in detections:
                        x1, y1, x2, y2 = det['box']
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # 3. Save Image & DB
                        # ตั้งชื่อไฟล์ผลลัพธ์
                        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        result_filename = f"{camera_id}/{timestamp_str}.jpg"

                        # Upload Image
                        self.upload_result_image(frame, result_filename)

                        # Save DB
                        self.save_to_db({
                            "camera_id": camera_id,
                            "timestamp": datetime.now(),
                            "object_class": det['class'],
                            "confidence": det['conf'],
                            "image_path": result_filename
                        })

            logger.info(f"Task finished: {object_name}")

            # 4. (Optional) ลบไฟล์ Raw ทิ้งทันทีถ้าไม่ใช้แล้ว
            # self.minio.remove_object(Config.RAW_BUCKET, object_name)

        except Exception as e:
            logger.error(f"Critical error processing task: {e}")

    def run(self):
        logger.info("Worker started. Waiting for tasks...")
        while True:
            # Blocking Pop: รอจนกว่าจะมีงานเข้ามาที่ Queue 'ingestion_queue'
            # timeout=0 หมายถึงรอตลอดกาล
            queue_name, task_json = self.redis.blpop("ingestion_queue", timeout=0)

            if task_json:
                self.process_task(task_json)

# -----------------------------------------------------------------------------
# 4. Entry Point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    worker = ProcessingWorker()
    worker.run()
