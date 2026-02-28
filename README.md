EdgeCase – AI Authenticity Verifier

EdgeCase is a modular, heuristic-based AI authenticity detection system designed to analyze both textual and visual content. The system provides probabilistic scoring with explainable risk indicators rather than black-box outputs.

🚀 Features

Text authenticity analysis

AI-generated image detection

AI-modified / deepfake heuristic signals

Probability and confidence scoring

Explainable risk tags

Lightweight and offline-compatible

Modular REST API architecture

🧠 System Architecture
Frontend

HTML5, CSS3, JavaScript

Collects user input

Sends REST API requests

Displays probability, confidence, and explanations

Backend

Python + Flask

/analyze-text endpoint

/analyze-image endpoint

Heuristic-based statistical and forensic analysis

Weighted feature aggregation model

📊 Text Detection Logic

The text engine evaluates:

Sentence length variance (burstiness)

Lexical diversity

Repetition frequency

Structural smoothness

Punctuation density

These features are normalized and combined using weighted scoring to estimate AI involvement probability.

🖼 Image Detection Logic

The image engine performs lightweight digital forensics by analyzing:

EXIF metadata presence and consistency

Resolution patterns (square dimensions, power-of-2 sizes)

RGB entropy distribution

Histogram uniformity

Edge density patterns

Local gradient irregularities

The system aggregates these signals into a normalized AI probability score.

🏆 Unique Selling Points

Explainable scoring model

Multi-modal verification (text + images)

Lightweight and fast (<1 second processing)

No external API dependency

Privacy-focused local processing

Modular and extensible architecture

⚙️ Installation & Local Setup
1️⃣ Clone Repository
git clone https://github.com/adityapandey19/Edgecase-ai.git
cd Edgecase-ai
2️⃣ Backend Setup
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py

Backend runs on:

http://127.0.0.1:8000
3️⃣ Frontend

Open index.html or use the frontend folder.

📈 Future Scope

CNN-based image classifiers

LLM perplexity scoring for text

Ensemble detection models

Confidence calibration curves

Cloud-based scalable deployment

📄 License

Academic / Hackathon Project
