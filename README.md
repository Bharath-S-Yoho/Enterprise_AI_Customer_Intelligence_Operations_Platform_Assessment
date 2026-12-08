Enterprise AI Customer Intelligence & Operations Platform

1. Project Overview

The Enterprise AI Customer Intelligence & Operations Platform is a Python-based application designed to bring customer analytics, machine learning, document analysis, knowledge retrieval, and AI-assisted business operations into one system.

The project uses FastAPI to provide API endpoints for accessing different modules and testing their functionality through Swagger UI.

2. Key Modules

Data Engineering

Data loading and preprocessing

Data cleaning and transformation

Customer data analysis

Data visualization

Machine Learning

Customer churn prediction

Revenue prediction

Customer segmentation

Saved machine learning models

NLP and Deep Learning

Support ticket classification

Text processing using TF-IDF

PyTorch-based neural network implementation

DistilBERT model artifacts

Document Analysis

Text-based document analysis

Candidate information extraction

Skills and experience identification

Structured JSON responses

Retrieval-Augmented Generation (RAG)

Document loading and processing

Text chunking and retrieval

Search using TF-IDF and BM25-style scoring

Retrieved document snippets

AI Agent and Human Approval

Tool registry and execution workflow

Agent action management

Human approval and rejection workflow

Audit logging and usage tracking

3. Technology Stack

Python

FastAPI

Scikit-learn

PyTorch

Pandas

NumPy

Matplotlib

Hugging Face Transformers

TF-IDF

SQLite

Pydantic

Pytest

HTML, CSS and JavaScript

4. Project Structure

Enterprise_AI_Customer_Intelligence/
│
├── api/
├── artifacts/
├── data/
├── documents/
├── modules/
├── outputs/
├── scripts/
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
├── run_all.py
└── README.md

5. Installation and Setup

Step 1: Clone the Repository

git clone https://github.com/Bharath-S-Yoho/Enterprise_AI_Customer_Intelligence_Operations_Platform_Assessment.git

Step 2: Navigate to the Project Folder

cd Enterprise_AI_Customer_Intelligence_Operations_Platform_Assessment

Step 3: Create a Virtual Environment

python -m venv .venv

Activate the environment on Windows:

.venv\Scripts\activate

Step 4: Install Dependencies

pip install -r requirements.txt

Step 5: Configure Environment

Use .env.example as the configuration reference and create a local .env file if required.

Keep API keys and other credentials out of GitHub.

6. Running the Application

Start the FastAPI application:

uvicorn api.main:app --reload

Open the following URL in your browser:

Swagger API Documentation

http://127.0.0.1:8000/docs

Application Base URL

http://127.0.0.1:8000

7. API Testing

The application provides API endpoints for:

Health checks

Customer churn prediction

Support ticket classification

Document analysis

Knowledge search

Chat and streaming responses

Agent execution

Human approval workflows

API requests and responses can be inspected through Swagger UI.

8. Automated Testing

Run the project test suite:

pytest -q

Previously verified test result:

21 tests passed

7 warnings

The warnings include a Scikit-learn model version mismatch that should be resolved before the final demonstration.

9. Current Implementation Status

The project contains working implementations of several core modules, including the FastAPI application, machine learning demonstrations, local document retrieval, agent workflows and automated tests.

Some advanced assessment requirements still need additional implementation and validation, including:

External database and vector database integrations

LLM-backed document analysis

Complete machine learning model comparisons

DistilBERT benchmark evaluation

RAGAS faithfulness evaluation

Mixed-format document validation

Final GitHub feature-branch and pull-request verification

These items should be considered separately from the currently implemented features.

10. Project Objective

The objective of this project is to develop practical skills in Python programming, data engineering, machine learning, deep learning, NLP, retrieval-augmented generation, API development, and AI agent workflows.

