    # Document classifier API

**Live demo:** [open the monitoring page](https://doc-classifier-api-gj69hmuqezckfnbynlbrbs.streamlit.app/)

    This is the legal document classifier from [legal-doc-classifier](https://github.com/shadleforte-creator/legal-doc-classifier), put behind a small web API, with a page that shows how the service is doing once it has been running for a while.

    The model reads a document and says whether it is a contract, an NDA, an invoice, a court filing or something else. The Streamlit app in the other repo is for trying it by hand. This one is for the part that comes after: what happens when other programs start sending it documents all day.

    ## What it looks like

![Monitoring page with everything normal](docs/monitor-clear.png)

![Monitoring page after unfamiliar documents, with a warning](docs/monitor-warning.png)

    ## What it does

    - `POST /classify` takes text and returns the document type, a confidence score, the probability for each type, and the parties, dates and amounts it found.
    - `GET /health` says whether the service is up and which classes it knows.
- `GET /stats` and `GET /alerts` summarise the request log.
- Every request is logged with its label, confidence, size and response time. The document text is never stored.
- A monitoring page reads that log, lets you send a document to the API, and warns when recent traffic looks different from what came before.

## How the warnings work

The check compares the last 30 requests with everything earlier. It raises a warning when:

- average confidence drops by 10 points or more
- the share of documents ending up as Other rises by 15 points or more
- the 95th percentile response time goes over 500 ms

It waits until there are 60 requests so there is something to compare against. The numbers are at the top of `drift.py` if you want to change them.

## Run it

You need Python 3.13. From the project folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

Start the API:

```
uvicorn service:app --port 8000
```

Open http://127.0.0.1:8000/docs to try it in the browser, or send a request yourself:

```
curl -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" -d "{\"text\": \"This Non-Disclosure Agreement is made between Acme Ltd and Blue Harbor Inc...\"}"
```

In a second terminal, open the monitoring page:

```
streamlit run dashboard.py
```

The page has two boxes at the top. One sends a single document, either one of the samples or text you paste. The other sends a batch of 1 to 200 documents, either normal ones or unfamiliar ones like recipes and match reports. Send about 40 normal ones and then 60 unfamiliar ones and the warning card appears.

If the API is not running, the page starts its own copy inside itself, so the dashboard also works on its own (that is how the hosted version runs). When the API is running, the page uses that one and shows its log.

If you would rather send traffic from the terminal, `simulate.py` does the same thing:

```
python simulate.py --n 80
python simulate.py --n 60 --drift
```

## Optional settings

| Setting | What it does |
| --- | --- |
| `API_KEY` | When set, requests need a matching `x-api-key` header. Leave it empty for local use. |
| `DOC_API_URL` | Where the monitoring page finds the API. Defaults to `http://127.0.0.1:8000`. |
| `DOC_API_DB` | Where the request log is kept. Defaults to `requests.db` in the project folder. |

## Docker

```
docker build -t doc-classifier-api .
docker run -p 8000:8000 -v docdata:/data doc-classifier-api
```

## Tests

```
python -m pytest -q tests
```

The tests train a tiny model on a few made-up documents, so they run in under a second and do not need the real model.

## Files

| File | What it is |
| --- | --- |
| `service.py` | The FastAPI app |
| `logstore.py` | The request log, kept in SQLite |
| `drift.py` | The checks behind the warnings |
| `dashboard.py`, `dash.css` | The monitoring page, with boxes to send test documents |
| `simulate.py` | Sends test traffic to the API from the terminal |
| `samples/` | Example documents used by the send boxes |
| `classifier.py`, `extractor.py` | The model code and the party, date and amount finder, from the classifier repo |
| `models/` | The trained model |
| `tests/` | Tests for the API, the log and the checks |

## Notes

The model is the one trained on real contracts, NDAs, invoices and court opinions, so it is only as good as that data. It is meant for public or made-up documents, which is also why the service never keeps the text it is sent.
