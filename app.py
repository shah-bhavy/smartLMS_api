"""
Smart LMS Face Recognition API Service
FastAPI application for face enrollment and attendance processing
Deployed on Hugging Face Spaces
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import face_recognition
import numpy as np
from PIL import Image
import io
import json
import requests
import base64
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Smart LMS Face Recognition API",
    description="AI-powered facial recognition service for attendance tracking",
    version="1.0.0"
)

# CORS middleware - Allow requests from your PHP server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# REQUEST/RESPONSE MODELS
# ============================================================

class EnrollRequest(BaseModel):
    student_id: int
    unique_id: str
    image_base64: str
    confidence_threshold: Optional[float] = 60.0
    
class EnrollResponse(BaseModel):
    success: bool
    message: str
    student_id: int
    unique_id: str
    face_encoding: Optional[str] = None
    encoding_dimension: Optional[int] = None
    error: Optional[str] = None

class ProcessAttendanceRequest(BaseModel):
    quickmeet_room_id: str
    session_id: int
    facial_database: List[dict]  # [{student_id, unique_id, face_encoding}, ...]
    quickmeet_api_url: str = "https://quickmeet-app-j7a2.onrender.com"
    min_face_detection_rate: Optional[float] = 50.0
    min_confidence: Optional[float] = 60.0
    partial_threshold: Optional[float] = 40.0

class AttendanceResult(BaseModel):
    student_id: int
    student_unique_id: str
    total_snapshots: int
    snapshots_with_face: int
    verified_snapshots: int
    face_detection_percentage: float
    average_confidence: float
    attendance_status: str  # 'present', 'partial', 'absent'
    processing_time: float

class ProcessAttendanceResponse(BaseModel):
    success: bool
    message: str
    session_id: int
    quickmeet_room_id: str
    total_participants: int
    processing_time: float
    results: List[AttendanceResult]
    summary: dict
    error: Optional[str] = None

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def decode_base64_image(base64_string: str) -> np.ndarray:
    """Convert base64 string to numpy array image"""
    try:
        # Remove data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        image_bytes = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    except Exception as e:
        logger.error(f"Error decoding base64 image: {e}")
        raise ValueError(f"Invalid base64 image: {str(e)}")

def extract_face_encoding(image: np.ndarray) -> np.ndarray:
    """Extract 128-dimension face encoding from image"""
    try:
        # Detect faces
        face_locations = face_recognition.face_locations(image)
        
        if len(face_locations) == 0:
            raise ValueError("No face detected in image")
        
        if len(face_locations) > 1:
            raise ValueError(f"Multiple faces detected ({len(face_locations)}). Please use image with single person.")
        
        # Extract face encoding
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if len(face_encodings) == 0:
            raise ValueError("Failed to extract face encoding")
        
        return face_encodings[0]
    
    except Exception as e:
        logger.error(f"Error extracting face encoding: {e}")
        raise

def compare_faces(known_encoding: np.ndarray, unknown_encoding: np.ndarray) -> float:
    """
    Compare two face encodings and return confidence percentage
    Returns: 0-100 (higher = better match)
    """
    try:
        # Calculate face distance (lower = better match)
        distance = face_recognition.face_distance([known_encoding], unknown_encoding)[0]
        
        # Convert distance to confidence percentage
        # Distance ranges from 0 (perfect match) to 1+ (no match)
        confidence = (1 - distance) * 100
        
        return max(0.0, min(100.0, confidence))
    
    except Exception as e:
        logger.error(f"Error comparing faces: {e}")
        return 0.0

def fetch_quickmeet_screenshots(room_id: str, api_url: str) -> List[dict]:
    """Fetch screenshots from QuickMeet API"""
    try:
        endpoint = f"{api_url}/api/ai/screenshots/{room_id}"
        logger.info(f"Fetching screenshots from: {endpoint}")
        
        response = requests.get(endpoint, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if not data.get('success'):
            raise ValueError(f"QuickMeet API error: {data.get('message', 'Unknown error')}")
        
        screenshots = data.get('data', [])
        logger.info(f"Fetched {len(screenshots)} screenshots")
        
        return screenshots
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching screenshots: {e}")
        raise ValueError(f"Failed to fetch screenshots from QuickMeet: {str(e)}")

def download_and_process_image(image_url: str) -> np.ndarray:
    """Download image from URL and convert to numpy array"""
    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        image = Image.open(io.BytesIO(response.content))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    
    except Exception as e:
        logger.error(f"Error downloading image {image_url}: {e}")
        raise

# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "Smart LMS Face Recognition API",
        "status": "healthy",
        "version": "1.0.0",
        "endpoints": {
            "enroll": "/enroll - POST - Enroll student face",
            "process_attendance": "/process - POST - Process attendance from screenshots",
            "health": "/health - GET - Service health check"
        }
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "face_recognition_version": face_recognition.__version__,
        "dependencies": {
            "face_recognition": "ok",
            "PIL": "ok",
            "numpy": "ok",
            "requests": "ok"
        }
    }

@app.post("/enroll", response_model=EnrollResponse)
async def enroll_face(request: EnrollRequest):
    """
    Enroll student face from base64-encoded image
    
    Args:
        student_id: Student database ID
        unique_id: Student unique identifier (e.g., SLMS-2025-000001)
        image_base64: Base64-encoded image data
        confidence_threshold: Minimum confidence for face matching (default: 60%)
    
    Returns:
        EnrollResponse with face encoding as JSON string
    """
    start_time = datetime.now()
    
    try:
        logger.info(f"Processing enrollment for student {request.student_id} ({request.unique_id})")
        
        # Decode image
        image = decode_base64_image(request.image_base64)
        logger.info(f"Image decoded: shape={image.shape}")
        
        # Extract face encoding
        face_encoding = extract_face_encoding(image)
        logger.info(f"Face encoding extracted: dimension={len(face_encoding)}")
        
        # Convert to JSON string for storage
        encoding_json = json.dumps(face_encoding.tolist())
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return EnrollResponse(
            success=True,
            message=f"Face enrolled successfully in {processing_time:.2f} seconds",
            student_id=request.student_id,
            unique_id=request.unique_id,
            face_encoding=encoding_json,
            encoding_dimension=len(face_encoding)
        )
    
    except ValueError as e:
        logger.error(f"Validation error during enrollment: {e}")
        return EnrollResponse(
            success=False,
            message="Face enrollment failed",
            student_id=request.student_id,
            unique_id=request.unique_id,
            error=str(e)
        )
    
    except Exception as e:
        logger.error(f"Unexpected error during enrollment: {e}", exc_info=True)
        return EnrollResponse(
            success=False,
            message="Internal server error",
            student_id=request.student_id,
            unique_id=request.unique_id,
            error=str(e)
        )

@app.post("/process", response_model=ProcessAttendanceResponse)
async def process_attendance(request: ProcessAttendanceRequest):
    """
    Process attendance from QuickMeet screenshots
    
    Args:
        quickmeet_room_id: QuickMeet room identifier
        session_id: Lecture session ID
        facial_database: List of enrolled students with face encodings
        quickmeet_api_url: QuickMeet API base URL
        min_face_detection_rate: Minimum face detection percentage (default: 50%)
        min_confidence: Minimum confidence for face matching (default: 60%)
        partial_threshold: Threshold for partial attendance (default: 40%)
    
    Returns:
        ProcessAttendanceResponse with detailed results for each student
    """
    start_time = datetime.now()
    
    try:
        logger.info(f"Processing attendance for room {request.quickmeet_room_id}, session {request.session_id}")
        logger.info(f"Facial database size: {len(request.facial_database)} students")
        
        # Build facial database
        enrolled_students = {}
        for student in request.facial_database:
            try:
                encoding_array = np.array(json.loads(student['face_encoding']))
                enrolled_students[student['unique_id']] = {
                    'student_id': student['student_id'],
                    'unique_id': student['unique_id'],
                    'encoding': encoding_array
                }
            except Exception as e:
                logger.error(f"Error loading encoding for {student['unique_id']}: {e}")
        
        logger.info(f"Loaded {len(enrolled_students)} valid face encodings")
        
        # Fetch screenshots from QuickMeet
        screenshots = fetch_quickmeet_screenshots(request.quickmeet_room_id, request.quickmeet_api_url)
        
        if len(screenshots) == 0:
            raise ValueError("No screenshots found for this room")
        
        # Group screenshots by student
        student_snapshots = {}
        for snapshot in screenshots:
            username = snapshot.get('username', '')
            if username in enrolled_students:
                if username not in student_snapshots:
                    student_snapshots[username] = []
                student_snapshots[username].append(snapshot)
        
        logger.info(f"Found {len(student_snapshots)} participants with snapshots")
        
        # Process each student
        results = []
        
        for unique_id, snapshots in student_snapshots.items():
            student_start = datetime.now()
            
            student_info = enrolled_students[unique_id]
            logger.info(f"Processing student: {unique_id} ({len(snapshots)} snapshots)")
            
            total_snapshots = len(snapshots)
            snapshots_with_face = 0
            verified_snapshots = 0
            confidence_scores = []
            
            # Process each snapshot
            for i, snapshot in enumerate(snapshots):
                try:
                    image_url = snapshot.get('image_path')
                    if not image_url:
                        continue
                    
                    # Download and process image
                    image = download_and_process_image(image_url)
                    
                    # Detect faces
                    face_locations = face_recognition.face_locations(image)
                    
                    if len(face_locations) > 0:
                        snapshots_with_face += 1
                        
                        # Extract face encoding
                        face_encodings = face_recognition.face_encodings(image, face_locations)
                        
                        if len(face_encodings) > 0:
                            # Compare with enrolled face
                            confidence = compare_faces(student_info['encoding'], face_encodings[0])
                            confidence_scores.append(confidence)
                            
                            if confidence >= request.min_confidence:
                                verified_snapshots += 1
                            
                            logger.debug(f"[{i+1}/{total_snapshots}] Confidence: {confidence:.2f}%")
                
                except Exception as e:
                    logger.error(f"Error processing snapshot {i+1}: {e}")
                    continue
            
            # Calculate metrics
            face_detection_percentage = (snapshots_with_face / total_snapshots * 100) if total_snapshots > 0 else 0
            average_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
            verification_rate = (verified_snapshots / total_snapshots * 100) if total_snapshots > 0 else 0
            
            # Determine attendance status
            if face_detection_percentage < request.min_face_detection_rate:
                status = 'absent'
            elif verification_rate >= 70 and average_confidence >= request.min_confidence:
                status = 'present'
            elif verification_rate >= request.partial_threshold:
                status = 'partial'
            else:
                status = 'absent'
            
            student_processing_time = (datetime.now() - student_start).total_seconds()
            
            result = AttendanceResult(
                student_id=student_info['student_id'],
                student_unique_id=unique_id,
                total_snapshots=total_snapshots,
                snapshots_with_face=snapshots_with_face,
                verified_snapshots=verified_snapshots,
                face_detection_percentage=round(face_detection_percentage, 2),
                average_confidence=round(average_confidence, 2),
                attendance_status=status,
                processing_time=round(student_processing_time, 2)
            )
            
            results.append(result)
            
            logger.info(f"Student {unique_id}: {status.upper()} "
                       f"(Detection: {face_detection_percentage:.1f}%, "
                       f"Confidence: {average_confidence:.1f}%)")
        
        # Calculate summary
        summary = {
            'total': len(results),
            'present': sum(1 for r in results if r.attendance_status == 'present'),
            'partial': sum(1 for r in results if r.attendance_status == 'partial'),
            'absent': sum(1 for r in results if r.attendance_status == 'absent')
        }
        
        total_processing_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Processing complete: {summary} in {total_processing_time:.2f}s")
        
        return ProcessAttendanceResponse(
            success=True,
            message=f"Attendance processed successfully for {len(results)} students",
            session_id=request.session_id,
            quickmeet_room_id=request.quickmeet_room_id,
            total_participants=len(results),
            processing_time=round(total_processing_time, 2),
            results=results,
            summary=summary
        )
    
    except ValueError as e:
        logger.error(f"Validation error during processing: {e}")
        return ProcessAttendanceResponse(
            success=False,
            message="Attendance processing failed",
            session_id=request.session_id,
            quickmeet_room_id=request.quickmeet_room_id,
            total_participants=0,
            processing_time=0,
            results=[],
            summary={},
            error=str(e)
        )
    
    except Exception as e:
        logger.error(f"Unexpected error during processing: {e}", exc_info=True)
        return ProcessAttendanceResponse(
            success=False,
            message="Internal server error",
            session_id=request.session_id,
            quickmeet_room_id=request.quickmeet_room_id,
            total_participants=0,
            processing_time=0,
            results=[],
            summary={},
            error=str(e)
        )

# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
