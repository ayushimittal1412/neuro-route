$pip = "e:\SPECTRO\neuro-route\backend\venv\Scripts\pip.exe"
Write-Host "=== Installing core deps ==="
& $pip install fastapi "uvicorn[standard]" pydantic pydantic-settings python-multipart sqlalchemy alembic aiosqlite python-dotenv structlog tenacity aiofiles "passlib[bcrypt]" "python-jose[cryptography]" slowapi email-validator httpx
Write-Host "=== CORE DONE exit=$LASTEXITCODE ==="

Write-Host "=== Installing ML deps ==="
& $pip install scikit-learn numpy pandas
Write-Host "=== ML DONE exit=$LASTEXITCODE ==="

Write-Host "=== Installing doc processing ==="
& $pip install pypdf python-docx markdown
Write-Host "=== DOCS DONE exit=$LASTEXITCODE ==="

Write-Host "=== Installing AI deps ==="
& $pip install google-generativeai langchain langchain-community langchain-google-genai langgraph
Write-Host "=== AI DONE exit=$LASTEXITCODE ==="

Write-Host "=== Installing vector/embedding deps ==="
& $pip install sentence-transformers faiss-cpu
Write-Host "=== VECTOR DONE exit=$LASTEXITCODE ==="

Write-Host "=== Installing test deps ==="
& $pip install pytest pytest-asyncio pytest-cov
Write-Host "=== TEST DONE exit=$LASTEXITCODE ==="

Write-Host "=== ALL DONE ==="
