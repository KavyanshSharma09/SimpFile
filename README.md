# SimpFile

SimpFile is a local file manager that keeps uploaded files together, records when they were added, and helps you find them again by filename, note, upload date, or searchable content. It has a browser-based interface and an optional desktop window. Gemini can add descriptions and help rank lookup results, while file storage and the full-text search index remain on your device.

## Features

- Upload one or more files, add an optional note, and view upload progress.
- Browse and sort the library by upload date, filename, or file size.
- Filter files by extension and upload-date range.
- Search from memory using details from a filename, note, or locally indexed text.
- Extract and index text from supported documents for local full-text search.
- Optionally create searchable document or image descriptions with Gemini.
- Download files or select and delete files from the library.
- Run the web interface in a browser or open it in a native desktop window.

## Requirements

- Python 3.10 or newer.
- `pip`.
- A Gemini API key is optional. Without one, uploads and local search still work; AI-generated descriptions and Gemini-assisted ranking are unavailable.
- To run the desktop window, the `pywebview` dependency is installed with the project requirements. Some Linux desktop environments may require additional system packages for their webview runtime.

## Install

From the project directory, create and activate a virtual environment, then install the dependencies.

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, you can invoke the environment's Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

### macOS or Linux

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configure Gemini (optional)

Create a `.env` file in the project root and add your Gemini API key:

```dotenv
GEMINI_API_KEY=replace-with-your-key
```

The current defaults are `gemini-2.5-flash-lite` for the primary model and `gemini-3.1-flash-lite` for the fallback model. You can override them in `.env`:

```dotenv
GEMINI_MODEL=gemini-2.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite
```

Keep `.env` private and never commit API keys. Restart SimpFile after changing environment settings. Gemini availability, quotas, model access, and network response times are controlled by the provider; if a lookup call fails, SimpFile can return local matches with a warning.

## Run the application

### Browser interface

Start the local web server from the project directory:

```shell
python run.py
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser. The development server uses automatic reload. Press `Ctrl+C` in the terminal to stop it.

### Desktop window

Start the desktop launcher instead:

```shell
python desktop.py
```

This opens the same interface in a `pywebview` window and starts a local server on an available loopback port. The browser and desktop launchers use the same project storage directory; do not run both against the same storage at the same time if you are changing the library.

## Use SimpFile

1. Select **Upload files**, choose one or more files, and optionally enter a note that will help you find them later. The upload dialog shows byte-based progress.
2. Browse **All files** or **Recent**. Use the file-type selector, upload-date range, and sort selector to narrow or organize the list. The date filter uses the time SimpFile received the upload, not the source file's original creation date.
3. Use **Find from memory** to describe a file or a detail you remember, such as `tax receipt from last week`. Optional extension and date filters also constrain lookup.
4. Choose **Back to all files** to leave search results and return to the normal library view.
5. Use the row actions to download a file, or select files and choose **Delete selected** to remove them from the library.

Search depends on evidence available to SimpFile: filenames, notes, extracted text, and saved descriptions. Local full-text search continues to work without Gemini, but it cannot search text that was not extracted. A no-match result can therefore mean that the date or extension filter excluded the file, the file has no searchable text, or the remembered detail does not match available metadata or content.

## File support and search behavior

SimpFile accepts uploads regardless of extension and stores the original file. Indexing and AI description support are narrower:

| File type | Stored and downloadable | Local text indexing | Gemini upload description |
| --- | --- | --- | --- |
| PDF | Yes | Yes, for selectable PDF text | Yes, when readable text and a Gemini key are available |
| DOCX | Yes | Yes | Yes, when readable text and a Gemini key are available |
| TXT, Markdown (`.md`), CSV | Yes | Yes | Yes, when readable text and a Gemini key are available |
| PNG, JPG/JPEG, GIF, HEIC/HEIF, WebP | Yes | Not from pixels | Yes, with a Gemini key and a file no larger than 15 MB |
| Other extensions, including XLS/XLSX | Yes | No, unless support is added | No, unless support is added |

Additional notes:

- Scanned or image-only PDFs do not have selectable text, and OCR is not currently included. They may be searchable by filename or note, but PDF pages are not automatically treated as uploaded image files.
- Images are described during upload when Gemini is configured and the extension is supported. Image formats such as BMP and TIFF can be stored, but are not in the current Gemini image-description format list.
- Excel workbooks (`.xls` and `.xlsx`) can be uploaded and downloaded, but spreadsheet content is not extracted or searched. CSV files are supported as text.
- Text extraction is capped at 1,000,000 characters per file. Gemini document descriptions use at most the first 12,000 extracted characters; image descriptions are limited to supported images up to 15 MB.
- Existing files are not automatically reprocessed just by restarting the app. Re-upload a file if you want to generate a new Gemini description after enabling Gemini.

## Privacy and data handling

By default, the server listens only on `127.0.0.1`, so the app is intended for use on the same device. The project does not provide user authentication; do not expose the server to a network or the public internet without adding appropriate access controls.

Original uploads, the JSON file log, and the SQLite full-text index are stored locally. If Gemini is configured:

- During upload, extracted document text (up to 12,000 characters) or supported image data (up to 15 MB) may be sent to Google Gemini to create a saved description.
- During AI lookup, the query and a compact file log can be sent to Gemini. The log may contain filenames, extensions, upload timestamps, notes, saved descriptions, and local candidate IDs; it is bounded to at most 50 file records, with notes and descriptions truncated.
- The full original documents are not sent as attachments during lookup. The original files remain in local storage, but information included in a description or file log is still sent to the configured model provider.

Do not configure Gemini for sensitive documents unless you are comfortable with the data described above being processed by the provider. You can omit the Gemini key to use local storage and search without Gemini calls.

## Local data and backups

By default, SimpFile creates and uses the following under the project root:

```text
storage/
├── uploads/       Original uploaded files
├── log.json       File metadata, notes, timestamps, and saved descriptions
└── rag.sqlite3    SQLite full-text search index
```

Set `STORAGE_DIR` in the environment or `.env` to use a different storage directory. Back up the entire storage directory to preserve the library and its search data. Stop SimpFile before copying it. Treat backups and `log.json` as private, and do not commit personal uploads or local storage data to source control.

## HTTP API

The API is served by the same local application. FastAPI's interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) while `python run.py` is running.

| Method and path | Purpose |
| --- | --- |
| `GET /` | Serve the web interface. |
| `POST /upload` | Upload one file as multipart form data; accepts an optional `note`. Returns a file record. |
| `GET /files` | List files; supports `sort_by` (`uploaded_at`, `filename`, or `size_bytes`), `order` (`asc` or `desc`), `ext`, `date_from`, and `date_to`. |
| `GET /files/{file_id}` | Get one file's metadata. |
| `GET /files/{file_id}/download` | Download the original file. |
| `DELETE /files` | Delete files by JSON body containing `file_ids`. |
| `POST /lookup` | Search with a JSON body containing required `query` and optional `ext`, `date_from`, and `date_to`. |

Dates use the `YYYY-MM-DD` format. Example requests:

The following examples use POSIX shell line continuations. In Windows PowerShell, call `curl.exe` (rather than the `curl` alias) and put each request on one line or use PowerShell backticks for line continuation.

```shell
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@./receipt.pdf" \
  -F "note=Lunch receipt from the client visit"

curl "http://127.0.0.1:8000/files?sort_by=uploaded_at&order=desc&ext=pdf&date_from=2026-01-01"

curl -X POST http://127.0.0.1:8000/lookup \
  -H "Content-Type: application/json" \
  -d '{"query":"receipt from the client visit","ext":"pdf"}'

curl -X DELETE http://127.0.0.1:8000/files \
  -H "Content-Type: application/json" \
  -d '{"file_ids":[1,2]}'
```

The lookup response contains `matches` with each file record and its reason, plus an optional `warning` when AI lookup is unavailable. Invalid date ranges or query parameters return a validation error; missing file IDs return a not-found response.

## Development and tests

Install the runtime requirements as above, then install the test runner:

```shell
python -m pip install pytest
python -m pytest -q
```

To check the browser JavaScript syntax when Node.js is installed:

```shell
node --check app/static/app.js
```

The test suite uses isolated temporary storage and mocked Gemini responses; it does not require a live Gemini API key.

## Troubleshooting

- **The page does not load:** Confirm that the server is running and open `http://127.0.0.1:8000/`. If port 8000 is already in use, stop the other process or run the desktop launcher, which selects an available local port.
- **Gemini is unavailable or times out:** Check the API key, model access, quota, and network. Restart after changing `.env`. Local matches may still be returned with a warning.
- **A file uploads but its contents are not found:** Check its `index_status` in the file record. Confirm the extension is supported, and remember that scanned PDFs, Excel workbooks, and unsupported formats do not have searchable extracted text.
- **An image is not found by what it shows:** Gemini must be configured at upload time, the image extension must be supported, and the image must be no larger than 15 MB. Re-upload older images after configuring Gemini to create descriptions.
- **The desktop window will not start:** Confirm that `pywebview` installed successfully. On Linux, install the system webview dependencies required by your desktop environment.

## Project layout

```text
app/                 FastAPI application, lookup, storage, and search services
  static/            Browser UI (HTML, CSS, and JavaScript)
  services/          Text extraction, local indexing, and search
tests/               API and lookup regression tests
run.py               Browser/web-server entry point
desktop.py           Native desktop-window entry point
requirements.txt     Python runtime dependencies
storage/             Runtime file storage and indexes (created on first run)
```