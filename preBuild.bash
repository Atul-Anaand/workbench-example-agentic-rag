#!/bin/bash
# This file contains bash commands that will be executed at the beginning of the container build process.
# Note: This file may be removed if you don't need to use it

pip install --upgrade pip

# Write pip config so pip installs use the Tsinghua mirror.
mkdir -p "$HOME/.config/pip"
cat > "$HOME/.config/pip/pip.conf" << 'PIPCONF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
timeout = 120
retries = 15
resume-retries = 30

[install]
constraint = /home/workbench/.config/pip/constraints.txt
PIPCONF

# Every Python package the build pulls in, at the versions tested on 2026-12-13. To upgrade one, change it here
# (and in requirements.txt), then rebuild.
cat > "$HOME/.config/pip/constraints.txt" << 'PINS'
accelerate==1.15.0
aiofiles==23.2.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiohttp-retry==2.9.1
aiosignal==1.4.0
annotated-doc==0.0.5
annotated-types==0.8.0
arabic-reshaper==3.0.1
asgiref==3.12.1
async-timeout==4.0.3
av==17.1.0
backoff==2.2.1
bcrypt==5.0.0
beautifulsoup4==4.12.2
build==1.6.1
cachebox==5.2.3
certifi==2026.10.23
cffi==2.1.1
chardet==7.7.0
chroma-hnswlib==0.7.6
chromadb==0.5.23
click==8.5.0
cloudpickle==3.1.2
coloredlogs==15.0.1
contourpy==1.3.2
cryptography==50.0.2
cssselect2==0.10.1
ctranslate2==4.8.4
cycler==0.12.1
dataclass-wizard==0.22.2
dataclasses-json==0.6.7
deepdiff==9.1.0
distro==1.9.0
duckdb==1.5.6
durationpy==0.11
effdet==0.4.1
emoji==2.16.0
et_xmlfile==2.0.0
fastapi==0.112.4
faster-whisper==1.2.1
ffmpy==1.0.0
filelock==4.1.0
filetype==1.2.0
flatbuffers==25.12.19
fonttools==4.65.0
frozenlist==1.8.0
fsspec==2026.9.0
google-api-core==2.43.2
google-auth==2.62.0
google-cloud-vision==3.16.0
googleapis-common-protos==1.76.0
gradio==4.44.1
gradio_client==1.3.0
greenlet==3.5.6
grpcio==1.85.1
grpcio-status==1.85.1
html5lib==1.1
httptools==0.9.0
httpx-sse==0.4.3
huggingface-hub==0.29.3
humanfriendly==10.0
importlib_resources==6.5.2
iniconfig==2.3.1
jiter==0.18.0
joblib==1.6.0
jsonpatch==1.38
jsonpath-python==1.1.6
jsonpointer==3.6
kiwisolver==1.5.1
kubernetes==37.0.1
langchain==0.3.15
langchain-chroma==0.2.0
langchain-community==0.3.15
langchain-core==0.3.86
langchain-nvidia-ai-endpoints==0.3.7
langchain-openai==0.3.2
langchain-text-splitters==0.3.11
langdetect==1.0.9
langgraph==0.2.67
langgraph-checkpoint==2.1.2
langgraph-sdk==0.1.74
langsmith==0.3.45
lxml==5.2.2
Markdown==3.10.3
markdown-it-py==4.2.0
MarkupSafe==2.1.5
marshmallow==3.26.2
matplotlib==3.10.9
mdurl==0.1.2
ml_dtypes==0.5.4
mmh3==5.3.1
mpmath==1.3.0
multidict==7.1.0
mypy_extensions==1.1.0
networkx==3.4.2
nltk==3.8.1
numpy==1.26.4
nvidia-cublas-cu12==12.9.3.13
nvidia-cuda-nvrtc-cu12==12.9.86
oauthlib==4.0.1
omegaconf==2.4.0
onnx==1.23.2
onnxruntime==1.18.0
openai==1.109.1
opencv-python==4.11.0.86
openpyxl==3.1.5
opentelemetry-api==1.45.2
opentelemetry-exporter-otlp-common==0.66b2
opentelemetry-exporter-otlp-proto-common==1.45.2
opentelemetry-exporter-otlp-proto-grpc==1.45.2
opentelemetry-instrumentation==0.66b2
opentelemetry-instrumentation-asgi==0.66b2
opentelemetry-instrumentation-fastapi==0.66b2
opentelemetry-proto==1.45.2
opentelemetry-sdk==1.45.2
opentelemetry-semantic-conventions==0.66b2
opentelemetry-util-http==0.66b2
orderly-set==5.5.0
orjson==3.13.0
ormsgpack==1.12.2
pandas==2.3.3
pdf2image==1.17.0
pdfminer.six==20260107
pi_heif==0.22.0
pikepdf==10.13.0.post1
pillow==10.4.0
pluggy==1.7.0
posthog==7.81.1
propcache==0.5.4
proto-plus==1.29.0
protobuf==7.36.2
pyasn1==0.6.5
pyasn1_modules==0.4.2
pycocotools==2.0.11
pydantic==2.14.2
pydantic_core==2.50.2
pydantic-settings==2.15.0
pydub==0.25.1
pyparsing==3.3.3
pypdf==6.21.4
pypdfium2==5.14.0
PyPika==0.51.1
pyproject_hooks==1.3.3
pytest==9.2.0
python-calamine==0.8.3
python-docx==1.2.0
python-dotenv==1.2.4
python-iso639==2026.7.23
python-magic==0.4.27
python-multipart==0.0.32
python-oxmsg==0.0.2
python-pptx==1.0.2
pytz==2026.6
PyYAML==6.0.3
RapidFuzz==3.14.5
regex==2026.9.29
reportlab==5.1.0
requests==2.34.2
requests-oauthlib==2.0.0
requests-toolbelt==1.0.0
rich==15.0.0
ruff==0.17.3
safetensors==0.8.0
scipy==1.15.3
seaborn==0.13.2
semantic-version==2.10.0
setuptools==78.1.0
shellingham==1.5.4
SQLAlchemy==2.0.55
starlette==0.38.6
svglib==1.5.1
sympy==1.14.0
tabulate==0.10.0
tavily-python==0.3.5
tenacity==9.2.1
tesseract==0.1.3
tiktoken==0.14.0
timm==1.0.30
tokenizers==0.20.3
tomlkit==0.12.0
torch==2.14.1+cpu
torchvision==0.29.2
tqdm==4.70.1
transformers==4.46.3
typer==0.27.3
typing_extensions==4.16.0
typing-inspect==0.9.0
typing-inspection==0.4.4
tzdata==2026.6
unstructured==0.16.17
unstructured-client==0.25.9
unstructured_inference==1.1.1
unstructured.pytesseract==0.3.15
urllib3==2.8.0
uuid_utils==0.19.0
uvicorn==0.50.1
uvloop==0.23.0
watchfiles==1.3.0
websockets==12.0
wrapt==2.5.2
xhtml2pdf==0.2.28
xlrd==2.0.2
xlsxwriter==3.3.1
yarl==1.25.1
zstandard==0.23.0
PINS

# ENTERPRISE OPTIMIZATION: Force CPU-only PyTorch 
# This prevents pip from downloading 3.5GB of unnecessary nvidia-cuda packages
# because inference is handled by Ollama on the host.
pip install --user torch --index-url https://download.pytorch.org/whl/cpu
