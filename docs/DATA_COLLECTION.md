# Data collection: scraping the training set

There was no training file in Review Heist. **The scraped reviews are the training set**: everything the models learned from was collected by our scraper from the challenge archive. Coverage of that archive was 70% of the challenge score, measured by unique review IDs. At least 85% was required before any test submission counted.

## Result

| | |
|---|---|
| Output file | `harvest.csv`, columns `review_id, place, sentiment, review_text` |
| Used for the selected model | 4,224 reviews out of 4,449 (**94.9%**), 4,176 distinct texts |
| Final upload | about **99%** of the archive |
| Labels | positive 60.9% · negative 28.1% · neutral 11.0% (star-rating derived) |
| Languages | French ~63%, English, Arabic, Darija (Arabic script and Latin "Arabizi"), code-switching |

Coverage over time: 85% (qualified) → 90.7% → 94.9% → ~99%.

## How the archive works

We read the site's own front-end code rather than guessing endpoints, and reproduced exactly the calls the browser makes:

1. `POST /api/session/login`
2. `GET /api/archive/bootstrap`: returns the current page of review cards and a `flowToken`.
3. `POST /api/archive/reveal {reviewToken, flowToken}`: returns one review, scrambled.
4. `POST /api/archive/page {cursor, flowToken}`: returns the next page of cards.

## Defences and how we handled them

| Defence | Handling |
|---|---|
| **Chained tokens.** Every response carries the next `flowToken`, and a used token is rejected. | A request is never retried after an unclear failure. The scraper re-syncs the flow from `/bootstrap` instead. |
| **Scrambled text.** The review comes as "pieces" mixed with decoy pieces. | We ported the page's decoder to Python: an FNV-1a hash of the flow token, then a modular inverse with H = 65521 and J = 30011. A piece is real if its decoded position is below the decoded span. The real pieces, sorted and joined with single spaces, reproduce the displayed text exactly. |
| **Honeypot.** `/api/archive/export` ("premium export"). | Never called. We sent no probing requests beyond what the UI does. |
| **Rate limiting.** `429 Access paused. Wait Ns.` | A fixed start-to-start gap with jitter (12 s was safe early on) and a new connection for every request. On network drops or sleep, the scraper re-syncs and backs off for up to 5 min. In the final stage the server allowed **one reveal per ~120 s**, so the gap was set with `HEIST_GAP=125`. We also fixed a bug where the pause logic could lower a long gap. |

## Data hygiene

- `raw.jsonl` keeps every successful API response. It is the source of truth and is never edited.
- `harvest.csv` is rebuilt from `raw.jsonl`:
  - deduplicated by review ID only;
  - review text exactly as decoded (no cleaning at this stage);
  - UTF-8 without BOM.
- A format checker runs before every upload. It checks the BOM, size, row count and header, the quoting of commas and quotes, and that the text matches the snapshot.
- Credentials are read from the environment variables `HEIST_EMAIL` and `HEIST_PASSWORD`, and are never written to code or files.

## From scraped data to training data

Cleaning for modelling is done later, in `src/common.py`:
- NFKC normalisation, removal of invisible characters, whitespace collapse;
- exact duplicates merged with the majority label (ties dropped), which leaves 4,170 rows;
- 16 strong label contradictions removed from the training folds only.

See `docs/REPORT.md` for the details.

> The scraped data used for the final model is in `data/harvest.csv`. The scraper source code is not included in this repository.
