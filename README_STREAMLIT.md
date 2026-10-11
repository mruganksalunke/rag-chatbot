# PennCNB Knowledge Assistant - Streamlit Team UI

This package adds a thin Streamlit presentation layer on top of the existing PennCNB assistant. It does **not** change the v7.6 reasoning, retrieval, routing, evidence-assessment, or verification logic.

## Files to add

Copy these into the repository root:

```text
app.py
.streamlit/config.toml
```

`requirements.streamlit.txt` lists the Python packages Streamlit needs. If the repository already has `requirements.txt`, add `streamlit` to the existing file and keep the existing project dependencies. If there is no project requirements file yet, you can use this file as the starting point:

```bash
cp requirements.streamlit.txt requirements.txt
```

## Local test

From the repository root and with the existing virtual environment active:

```bash
pip install streamlit
streamlit run app.py
```

The app will use `OPENAI_API_KEY` from the existing local `.env` file.

## What the UI preserves

Each browser session gets its own `SessionState`, so conversational follow-ups continue to use the existing PennCNB context resolver. Clicking **New conversation** creates a new backend session and clears the visible chat transcript.

The optional debug panel shows only operational metadata useful for testing:

- route
- resolved question
- result test names
- evidence item count
- evidence refinement status
- verifier outcome
- runtime

It does not expose model chain-of-thought.

## Retrieval artifacts required in deployment

The current search layer loads these files at application startup:

```text
processed_chunks.json
embeddings.npy
```

They therefore need to exist in the deployed repository/environment. The source PDFs themselves are not required at runtime for answering questions if the processed retrieval artifacts already exist.

If `processed_chunks.json` and `embeddings.npy` are currently ignored by Git, add them once with:

```bash
git add -f processed_chunks.json embeddings.npy
```

Once Git tracks them, later changes produced by the ingestion pipeline can be committed normally even if the ignore rule remains.

The structured catalog also needs to remain available at its existing path:

```text
structured_data/explore_tests_catalog.json
```

## Streamlit Community Cloud deployment

1. Push the Streamlit files and required retrieval artifacts to the private GitHub repository.
2. In Streamlit Community Cloud, create a new app from that repository.
3. Select the branch you want testers to use.
4. Set the main file path to:

```text
app.py
```

5. In the app's secrets configuration, add:

```toml
OPENAI_API_KEY = "your-key-here"
```

Do not commit `.env` or the API key to GitHub.

6. Keep the app private and grant access only to the intended testers.

## Suggested deployment workflow

```text
local development
    -> python ingest.py
    -> run evaluation suites
    -> commit approved code + retrieval artifacts
    -> git push
    -> Streamlit redeploys
    -> team tests the new build
```

## Important boundary

This interface is intended for PennCNB documentation/reference testing. It should not be used for participant-level data or other sensitive research records.
