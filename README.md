# epuber

A Node.js / TypeScript CLI tool that digitizes folders of document page images using AI vision OCR (via [OpenRouter](https://openrouter.ai/)) and compiles the transcribed text into a styled `.epub` e-book (EPUB 3).

## How It Works

1. **Image Discovery & Natural Sorting**: Scans the input folder for `.jpg`, `.jpeg`, `.png`, and `.webp` files and sorts them in natural numeric order (e.g., `page_2.jpg` before `page_10.jpg`).
2. **Preprocessing**: Each image is auto-rotated using EXIF metadata (images without valid EXIF orientation tags should already be upright), flattened onto a white background, resized to a maximum width of 2000px (without upscaling), compressed as JPEG (quality 85), and encoded as a Base64 Data URI via `sharp`. When `-s, --split-spreads` is enabled, landscape images (`width > height`) are split vertically down the middle into separate left and right pages, while portrait images (`width <= height`) are kept intact.
3. **AI Vision OCR**: Sends each page to OpenRouter's Chat Completions API (defaulting to `google/gemini-2.5-flash` at `temperature: 0.2`) with a structured OCR prompt that:
   - Supports single-page images, two-page open-book spreads (transcribing the entire left page top-to-bottom before the right page), or a mix of both in the same folder.
   - Preserves semantic Markdown (headings, paragraphs, bold/italic, lists, blockquotes, and tables).
   - Strips page numbers, running headers, and decorative footers.
   - Rejoins hyphenated words split across line breaks.
   - Returns an empty string for blank pages.
4. **Caching & Retries**: Transcribed Markdown for each page is cached under `.cache/<sanitized-title>/<filename>.md`. Interrupted or partially failed runs can be re-run to reuse cached pages and retry only the remaining ones. Transient network errors, 429 rate limits, and 5xx responses are retried with exponential backoff and jitter (honoring `Retry-After` headers).
5. **EPUB Assembly**: Combines non-empty Markdown pages, splits them into chapters at top-level `# ` headings (falling back to a single chapter if none are present), converts Markdown to HTML with `marked` (GFM enabled), applies book typography CSS, and writes `<sanitized-title>.epub` using `epub-gen-memory`.

## Prerequisites

- **Node.js** (v18+ recommended; uses ES modules and `node:fs/promises`)
- An **OpenRouter API key**

## Setup

1. Install dependencies:

   ```bash
   npm install
   ```

2. Create a `.env` file from `.env.example` and add your OpenRouter API key:

   ```bash
   cp .env.example .env
   ```

   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   OPENROUTER_MODEL=google/gemini-2.5-flash
   ```

   - `OPENROUTER_API_KEY` is required whenever there are uncached images to process.
   - `OPENROUTER_MODEL` is optional and defaults to `google/gemini-2.5-flash`.

## Usage

Run the CLI with `npm start --` (or `npm run dev --`):

```bash
npm start -- -i ./paginas -o ./salida -t "My Book Title" -a "Author Name"
```

### CLI Options

| Flag | Description | Required | Default |
| --- | --- | --- | --- |
| `-i, --input <carpeta>` | Input directory containing images (`.jpg`, `.jpeg`, `.png`, `.webp`) | Yes | — |
| `-o, --output <carpeta>` | Output directory where the `.epub` file will be saved | Yes | — |
| `-t, --title <título>` | Book/document title (also used for the output filename and cache folder) | Yes | — |
| `-a, --author <autor>` | Book/document author | No | — |
| `-m, --model <modelo>` | OpenRouter model ID (overrides `OPENROUTER_MODEL`) | No | `google/gemini-2.5-flash` |
| `-c, --concurrency <número>` | Maximum number of images processed in parallel | No | `3` |
| `-f, --force` | Ignore existing `.cache` and re-process all images | No | `false` |
| `-s, --split-spreads` | Split landscape (`width > height`) open-book photos into left and right pages before OCR | No | `false` |

### Image Layout & Orientation

- **Single-page, two-page spreads, or mixed**: By default, the OCR prompt handles single-page photos, two-page open-book spreads (reading left page then right page), or folders containing a mix of both.
- **Orientation matters**: Automatic rotation relies on EXIF metadata. If your images lack valid EXIF orientation tags, make sure they are upright before running `epuber`.
- **Using `--split-spreads`**: Enable `-s, --split-spreads` when your two-page spreads are landscape (`width > height`) and you want each half sent to OCR separately. Portrait images (`width <= height`) are not split, making mixed folders work cleanly as long as single pages are portrait and spreads are landscape. Avoid `--split-spreads` if you have landscape single-page photos, as they will be cut in half.

### Available Scripts

- `npm start` / `npm run dev` — Run the CLI via `tsx src/index.ts`.
- `npm run typecheck` — Run TypeScript type checking (`tsc --noEmit`).

## Project Structure

```text
epuber/
├── src/
│   ├── index.ts   # CLI entry point (commander), option parsing, and batch orchestration
│   ├── ocr.ts     # Image preprocessing (sharp), OpenRouter client, retries, and caching
│   ├── epub.ts    # Chapter splitting, Markdown-to-HTML (marked), CSS, and EPUB generation
│   └── utils.ts   # Natural sorting, filename sanitization, filesystem & validation helpers
├── .env.example   # Environment variable template
├── package.json
└── tsconfig.json
```
