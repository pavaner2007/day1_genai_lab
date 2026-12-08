# Day 1 GenAI Lab: Streaming Assistant & Structured Document Analyzer

A modular Python CLI application built with `google-genai`, `pydantic`, and `python-dotenv` covering:

- **Mode 1 (`chat`) — Multi-Turn Streaming Assistant**: Maintains conversation history across turns, streams model responses token-by-token, and logs token usage (`prompt`, `output`, `thoughts`, `total`) after every turn.
- **Mode 2 (`analyze`) — Schema-Validated JSON Analyzer**: Accepts raw text, a file, or stdin and extracts a strictly Pydantic-validated JSON payload (`summary`, `tags`, `priority`, `action_items`).

## Project Structure

```text
day1_genai_lab/
├── .env                    # Local API key and model config (gitignored)
├── .env.example            # Template for environment variables
├── main.py                 # CLI entrypoint (chat, analyze, or interactive menu)
├── requirements.txt        # Python dependencies
├── sample_docs/
│   └── sample_incident.txt # Sample document for Mode 2 testing
├── src/
│   ├── analyzer.py         # Mode 2: Schema-validated JSON analyzer
│   ├── assistant.py        # Mode 1: Multi-turn streaming assistant
│   ├── config.py           # Environment loading, logging, and GenAI client factory
│   └── schemas.py          # Pydantic models (DocumentAnalysis, ActionItem, TokenUsage)
└── tests/
    ├── test_analyzer.py
    └── test_assistant.py
```

## Setup

1. Activate the virtual environment:
   - **Windows (PowerShell)**: `.\venv\Scripts\Activate.ps1`
   - **Linux/Mac**: `source venv/bin/activate`
2. Add your API key to `.env`:
   ```env
   GEMINI_API_KEY=your_actual_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

## Usage

### Interactive Mode Selector
```bash
python main.py
```

### Mode 1: Multi-Turn Streaming Assistant
```bash
python main.py chat
```
In-chat commands: `/history`, `/usage`, `/reset`, `/help`, `/exit`.

### Mode 2: Schema-Validated JSON Analyzer
Analyze a file:
```bash
python main.py analyze --file sample_docs/sample_incident.txt
```

Analyze inline text and save output:
```bash
python main.py analyze --text "Server CPU hit 98%. Restart workers today." --output analysis.json
```

## Running Tests
```bash
pytest -v
```
