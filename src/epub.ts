import { writeFile } from "node:fs/promises";
import path from "node:path";
import epubModule, { type Chapter, type Options } from "epub-gen-memory";
import { Marked, type Tokens } from "marked";
import { ensureDir, sanitizeFilename } from "./utils.js";

export const DEFAULT_EPUB_CSS = `
body {
  font-family: Georgia, "Times New Roman", Times, serif;
  font-size: 1em;
  line-height: 1.65;
  color: #1f2328;
  margin: 4% 5%;
  text-align: left;
}

h1, h2, h3, h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #111827;
  line-height: 1.25;
  margin-top: 1.5em;
  margin-bottom: 0.6em;
  page-break-after: avoid;
  break-after: avoid;
}

h1 {
  font-size: 1.7em;
  border-bottom: 1px solid #d0d7de;
  padding-bottom: 0.3em;
  margin-top: 0.4em;
}

h2 {
  font-size: 1.35em;
}

h3 {
  font-size: 1.15em;
}

p {
  margin: 0 0 0.9em 0;
  orphans: 2;
  widows: 2;
}

ul, ol {
  margin: 0.6em 0 1em 1.4em;
  padding-left: 0.4em;
}

li {
  margin-bottom: 0.35em;
}

blockquote {
  margin: 1em 0;
  padding: 0.6em 1em;
  border-left: 3px solid #6b7280;
  background-color: #f6f8fa;
  color: #374151;
  font-style: italic;
}

blockquote p:last-child {
  margin-bottom: 0;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 1.2em 0;
  font-size: 0.92em;
  page-break-inside: avoid;
  break-inside: avoid;
}

th, td {
  border: 1px solid #cbd5e1;
  padding: 0.45em 0.65em;
  text-align: left;
  vertical-align: top;
}

th {
  background-color: #f1f5f9;
  font-weight: bold;
}

code {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  font-size: 0.88em;
  background-color: #f3f4f6;
  padding: 0.1em 0.3em;
  border-radius: 3px;
}

pre {
  background-color: #f6f8fa;
  border: 1px solid #e5e7eb;
  padding: 0.8em;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}

pre code {
  background-color: transparent;
  padding: 0;
}

hr {
  border: 0;
  border-top: 1px solid #d1d5db;
  margin: 1.5em 0;
}
`.trim();

export interface MarkdownChapter {
  title: string;
  markdown: string;
}

export interface GenerateEpubOptions {
  markdownPages: string[];
  title: string;
  author?: string;
  outputDir: string;
}

export interface GenerateEpubResult {
  outputPath: string;
  chapterCount: number;
}

type EpubGeneratorFn = (
  optionsOrTitle: Options | string,
  content: Chapter[],
  ...args: (boolean | number)[]
) => Promise<Buffer>;

const epubGenerator: EpubGeneratorFn =
  typeof epubModule === "function"
    ? epubModule
    : (epubModule as unknown as { default: EpubGeneratorFn }).default;

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const markdownParser = new Marked({
  gfm: true,
  breaks: false,
  renderer: {
    image({ text }: Tokens.Image): string {
      const alt = text.trim();
      return alt ? `<em>[Imagen: ${escapeHtml(alt)}]</em>` : "";
    },
  },
});

function stripInlineMarkdown(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/(^|\W)__(.+?)__(?=\W|$)/g, "$1$2")
    .replace(/\*(.+?)\*/g, "$1")
    .replace(/(^|\W)_(.+?)_(?=\W|$)/g, "$1$2")
    .replace(/`(.+?)`/g, "$1")
    .trim();
}

/**
 * Splits a combined Markdown document into chapters at top-level `# ` headings,
 * ignoring `#` lines inside fenced code blocks. Falls back to a single chapter
 * with `fallbackTitle` when no H1 headings are found.
 */
export function splitMarkdownIntoChapters(
  combinedMarkdown: string,
  fallbackTitle: string,
): MarkdownChapter[] {
  const lines = combinedMarkdown.split(/\r?\n/);
  const chapters: MarkdownChapter[] = [];

  let currentTitle: string | null = null;
  let currentLines: string[] = [];
  let inFence: { char: "`" | "~"; length: number } | null = null;

  const flushCurrent = () => {
    const content = currentLines.join("\n").trim();
    if (!content) {
      return;
    }
    chapters.push({
      title: currentTitle ?? fallbackTitle,
      markdown: content,
    });
  };

  for (const line of lines) {
    const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      const char = marker[0] as "`" | "~";
      const length = marker.length;

      if (!inFence) {
        inFence = { char, length };
      } else if (inFence.char === char && length >= inFence.length) {
        inFence = null;
      }

      currentLines.push(line);
      continue;
    }

    if (!inFence) {
      const h1Match = line.match(/^#\s+(.+?)(?:\s+#+)?\s*$/);
      if (h1Match) {
        flushCurrent();
        currentTitle = stripInlineMarkdown(h1Match[1]) || fallbackTitle;
        currentLines = [line];
        continue;
      }
    }

    currentLines.push(line);
  }

  flushCurrent();

  if (chapters.length === 0) {
    return [
      {
        title: fallbackTitle,
        markdown: combinedMarkdown.trim(),
      },
    ];
  }

  return chapters;
}

/**
 * Converts Markdown pages into HTML chapters and writes the resulting `.epub` file.
 */
export async function generateEpub({
  markdownPages,
  title,
  author,
  outputDir,
}: GenerateEpubOptions): Promise<GenerateEpubResult> {
  const combinedMarkdown = markdownPages
    .map((page) => page.trim())
    .filter((page) => page.length > 0)
    .join("\n\n");

  const markdownChapters = splitMarkdownIntoChapters(combinedMarkdown, title);

  const htmlChapters: Chapter[] = await Promise.all(
    markdownChapters.map(async (chapter) => {
      const html = await markdownParser.parse(chapter.markdown);
      return {
        title: chapter.title,
        content: html.trim().length > 0 ? html : "<p></p>",
      };
    }),
  );

  await ensureDir(outputDir);

  const options: Options = {
    title,
    css: DEFAULT_EPUB_CSS,
    version: 3,
    lang: "es",
    prependChapterTitles: false,
    ignoreFailedDownloads: true,
    retryTimes: 1,
    fetchTimeout: 5000,
    ...(author && author.trim() ? { author: author.trim() } : {}),
  };

  const buffer = await epubGenerator(options, htmlChapters);
  const outputFilename = `${sanitizeFilename(title)}.epub`;
  const outputPath = path.join(outputDir, outputFilename);

  await writeFile(outputPath, buffer);

  return {
    outputPath,
    chapterCount: htmlChapters.length,
  };
}
