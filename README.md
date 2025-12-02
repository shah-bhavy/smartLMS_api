---
title: Smart LMS Face Recognition API
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
license: mit
---

# Smart LMS Face Recognition API

AI-powered facial recognition service for automated attendance tracking in Smart LMS.

## Features

- 🎯 **Face Enrollment**: Extract and store 128-dimension face encodings
- 📊 **Attendance Processing**: Automated face detection and verification
- 🔒 **Secure**: API-based communication with CORS support
- ⚡ **Fast**: Optimized image processing pipeline
- 🌐 **RESTful API**: Easy integration with any backend

## API Endpoints

### Health Check
```
GET /
GET /health
```

### Face Enrollment
```
POST /enroll
Content-Type: application/json

{
  "student_id": 1,
  "unique_id": "SLMS-2025-000001",
  "image_base64": "data:image/jpeg;base64,...",
  "confidence_threshold": 60.0
}
```

### Process Attendance
```
POST /process
Content-Type: application/json

{
  "quickmeet_room_id": "SLMS-20251202-A1B2C3D4",
  "session_id": 123,
  "facial_database": [...],
  "quickmeet_api_url": "https://quickmeet-app-j7a2.onrender.com",
  "min_face_detection_rate": 50.0,
  "min_confidence": 60.0,
  "partial_threshold": 40.0
}
```

## Technology Stack

- **FastAPI**: Modern Python web framework
- **face_recognition**: dlib-based face recognition library
- **OpenCV**: Computer vision operations
- **Pillow**: Image processing
- **NumPy**: Numerical computations

## Integration

This service is designed to work with:
- **Smart LMS**: PHP-based learning management system
- **QuickMeet**: Video conferencing platform with screenshot capture

## Deployment

Deployed on Hugging Face Spaces with Docker SDK for optimal performance and dependency management.

## License

MIT License - See LICENSE file for details.
