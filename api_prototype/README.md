# Road Risk Intelligence API Prototype

This folder contains a standalone API prototype demonstrating **FastAPI**, **Pydantic v2**, and **Uvicorn** for the Road Risk Intelligence project.

---

## 📁 Folder Structure

```
api_prototype/
├── schemas.py       # Pydantic data schemas, enums, & validation rules
├── main.py          # FastAPI application routes & Uvicorn entry point
├── test_client.py   # Test script demonstrating valid and invalid requests
└── README.md        # Documentation and running instructions
```

---

## 🚀 How to Run

### 1. Start the Uvicorn Server
From the root project directory:

```bash
uvicorn api_prototype.main:app --reload --port 8000
```
*(or run `python -m api_prototype.main`)*

---

## 🌐 Interactive Swagger Documentation
Open your browser and navigate to:
* **Interactive Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc View:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 🧪 Run Automated Verification Tests
In a separate terminal window while the server is running:

```bash
python api_prototype/test_client.py
```
