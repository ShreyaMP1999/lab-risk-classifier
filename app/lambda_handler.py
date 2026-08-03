"""
AWS Lambda entry point. Wraps the FastAPI app with Mangum so the same
codebase runs unchanged both locally (via uvicorn) and inside Lambda
(via API Gateway or a Lambda Function URL).
"""

from mangum import Mangum

from app.main import app

handler = Mangum(app)
