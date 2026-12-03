import { readFile, writeFile } from "node:fs/promises";
import OpenAI from "openai";
import pLimit from "p-limit";
import sharp from "sharp";
import {
  ensureDir,
  fileExists,
  formatErrorMessage,
  getCacheFilePath,
  type ImageFile,
  sleep,
} from "./utils.js";

export const OCR_SYSTEM_PROMPT = [
  "Eres un especialista en digitalización y transcripción OCR de documentos.",
  "Transcribe fielmente todo el texto visible de la imagen en formato Markdown limpio, conservando el idioma original del documento.",
  "Reglas estrictas:",
  "1. Conserva la estructura semántica: títulos (#, ##, ###), párrafos, negritas (**texto**), cursivas (*texto*), listas ordenadas y no ordenadas, citas (>) y tablas en formato Markdown.",
  "2. Elimina números de página, encabezados repetitivos de página (running headers) y pies de página decorativos o irrelevantes.",
  "3. Une palabras divididas por guiones al final de línea para reconstruir las palabras completas.",
  "4. No inventes, resumas ni corrijas el contenido más allá de unir palabras partidas por salto de línea.",
  "5. Devuelve ÚNICAMENTE el contenido en Markdown: sin saludos, sin explicaciones, sin comentarios adicionales y sin bloques de código como ```markdown o ```.",
  "6. Si la página está completamente en blanco o no contiene texto legible, devuelve una cadena vacía.",
].join("\n");

const RETRYABLE_NETWORK_CODES = new Set([
  "ECONNRESET",
  "ETIMEDOUT",
  "ENOTFOUND",
  "EAI_AGAIN",
  "ECONNREFUSED",
  "EPIPE",
  "UND_ERR_CONNECT_TIMEOUT",
  "UND_ERR_SOCKET",
]);

const REQUEST_TIMEOUT_MS = 120_000;
const MAX_RETRY_AFTER_MS = 60_000;

export class OpenRouterResponseError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "OpenRouterResponseError";
    this.status = status;
  }
}

interface OpenRouterErrorEnvelope {
  error?: {
    code?: number | string;
    message?: string;
  };
}

export interface ExtractMarkdownOptions {
  client: OpenAI;
  model: string;
  imagePath: string;
  maxAttempts?: number;
}

export interface ProcessBatchOptions {
  images: ImageFile[];
  cacheDir: string;
  concurrency: number;
  force: boolean;
  model: string;
  apiKey?: string;
}

export type ImageProcessResult =
  | {
      image: ImageFile;
      cachePath: string;
      markdown: string;
      fromCache: boolean;
      success: true;
    }
  | {
      image: ImageFile;
      cachePath: string;
      success: false;
      error: string;
    };

export type ImageProcessSuccess = Extract<ImageProcessResult, { success: true }>;
export type ImageProcessFailure = Extract<ImageProcessResult, { success: false }>;

export interface BatchProcessSummary {
  results: ImageProcessResult[];
  succeeded: ImageProcessSuccess[];
  failed: ImageProcessFailure[];
}

/**
 * Preprocesses an image: EXIF auto-rotation, white background flattening for transparency,
 * resize up to 2000px width, JPEG compression (quality 85), and Base64 Data URI encoding.
 */
export async function preprocessImageToDataUri(imagePath: string): Promise<string> {
  const buffer = await sharp(imagePath)
    .rotate()
    .flatten({ background: "#ffffff" })
    .resize({ width: 2000, withoutEnlargement: true })
    .jpeg({ quality: 85 })
    .toBuffer();

  return `data:image/jpeg;base64,${buffer.toString("base64")}`;
}

/**
 * Normalizes model output and strips an outer wrapping markdown code fence
 * only when the fence wraps the entire response without closing early.
 */
export function cleanMarkdownOutput(raw: string): string {
  const cleaned = raw.trim();
  const lines = cleaned.split(/\r?\n/);

  if (lines.length < 2) {
    return cleaned;
  }

  const openMatch = lines[0].match(/^(`{3,}|~{3,})(?:markdown|md)?\s*$/i);
  if (!openMatch) {
    return cleaned;
  }

  const fenceChar = openMatch[1][0];
  const fenceLen = openMatch[1].length;
  const closeRegex = new RegExp(`^${fenceChar}{${fenceLen},}\\s*$`);

  if (!closeRegex.test(lines[lines.length - 1])) {
    return cleaned;
  }

  const innerLines = lines.slice(1, -1);
  let nestedFence: { char: string; len: number } | null = null;

  for (const line of innerLines) {
    const match = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
    if (!match) {
      continue;
    }

    const ch = match[1][0];
    const len = match[1].length;
    const rest = match[2].trim();

    if (!nestedFence) {
      if (ch === fenceChar && len >= fenceLen && rest === "") {
        return cleaned;
      }
      nestedFence = { char: ch, len };
    } else if (ch === nestedFence.char && len >= nestedFence.len && rest === "") {
      nestedFence = null;
    }
  }

  return innerLines.join("\n").trim();
}

/**
 * Creates an OpenAI SDK client configured for OpenRouter.
 * SDK automatic retries are disabled so our explicit exponential backoff loop controls attempts.
 */
export function createOpenRouterClient(apiKey: string): OpenAI {
  return new OpenAI({
    apiKey,
    baseURL: "https://openrouter.ai/api/v1",
    maxRetries: 0,
    timeout: REQUEST_TIMEOUT_MS,
    defaultHeaders: {
      "HTTP-Referer": "https://github.com/epuber",
      "X-Title": "epuber",
    },
  });
}

function getErrorStatus(error: unknown): number | undefined {
  if (typeof error === "object" && error !== null && "status" in error) {
    const status = (error as { status?: unknown }).status;
    if (typeof status === "number") {
      return status;
    }
  }
  return undefined;
}

function getRetryAfterMs(error: unknown): number | undefined {
  if (typeof error !== "object" || error === null || !("headers" in error)) {
    return undefined;
  }

  const headers = (error as { headers?: unknown }).headers;
  if (!headers || typeof headers !== "object") {
    return undefined;
  }

  let rawRetryAfter: string | null | undefined;
  if (
    "get" in headers &&
    typeof (headers as { get?: unknown }).get === "function"
  ) {
    rawRetryAfter = (headers as { get(name: string): string | null }).get(
      "retry-after",
    );
  } else {
    const record = headers as Record<string, unknown>;
    const val = record["retry-after"] ?? record["Retry-After"];
    if (typeof val === "string") {
      rawRetryAfter = val;
    }
  }

  if (!rawRetryAfter) {
    return undefined;
  }

  const seconds = Number(rawRetryAfter);
  if (Number.isFinite(seconds) && seconds > 0) {
    return Math.ceil(seconds * 1000);
  }

  const parsedDate = Date.parse(rawRetryAfter);
  if (!Number.isNaN(parsedDate)) {
    const delta = parsedDate - Date.now();
    return delta > 0 ? delta : undefined;
  }

  return undefined;
}

function isRetryableError(error: unknown): boolean {
  const status = getErrorStatus(error);
  if (status === 429 || (status !== undefined && status >= 500)) {
    return true;
  }

  if (
    error instanceof OpenAI.APIConnectionError ||
    error instanceof OpenAI.APIConnectionTimeoutError
  ) {
    return true;
  }

  if (typeof error === "object" && error !== null) {
    const errObj = error as {
      code?: unknown;
      cause?: { code?: unknown };
      message?: unknown;
    };
    const code =
      typeof errObj.code === "string"
        ? errObj.code
        : typeof errObj.cause?.code === "string"
          ? errObj.cause.code
          : undefined;

    if (code && RETRYABLE_NETWORK_CODES.has(code)) {
      return true;
    }

    if (typeof errObj.message === "string") {
      const msg = errObj.message.toLowerCase();
      if (
        msg.includes("fetch failed") ||
        msg.includes("network") ||
        msg.includes("timeout") ||
        msg.includes("socket") ||
        msg.includes("rate limit")
      ) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Sends a single preprocessed image to OpenRouter and returns cleaned Markdown,
 * retrying transient network or 429/5xx errors with exponential backoff.
 */
export async function extractMarkdownFromImage({
  client,
  model,
  imagePath,
  maxAttempts = 3,
}: ExtractMarkdownOptions): Promise<string> {
  const dataUri = await preprocessImageToDataUri(imagePath);

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const response = await client.chat.completions.create({
        model,
        temperature: 0,
        messages: [
          {
            role: "system",
            content: OCR_SYSTEM_PROMPT,
          },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "Transcribe esta imagen a Markdown siguiendo estrictamente las instrucciones.",
              },
              {
                type: "image_url",
                image_url: { url: dataUri },
              },
            ],
          },
        ],
      });

      const embeddedError = (response as unknown as OpenRouterErrorEnvelope)
        .error;
      if (embeddedError) {
        const numericCode =
          typeof embeddedError.code === "number"
            ? embeddedError.code
            : typeof embeddedError.code === "string" &&
                /^\d+$/.test(embeddedError.code)
              ? Number.parseInt(embeddedError.code, 10)
              : undefined;
        throw new OpenRouterResponseError(
          embeddedError.message || "Error devuelto por el proveedor en OpenRouter.",
          numericCode,
        );
      }

      const message = response.choices?.[0]?.message;
      if (message?.refusal) {
        throw new Error(`El modelo rechazó la transcripción: ${message.refusal}`);
      }

      const content = message?.content;
      if (typeof content !== "string") {
        throw new Error(
          "La respuesta del modelo no contiene texto válido en choices[0].message.content.",
        );
      }

      return cleanMarkdownOutput(content);
    } catch (error) {
      if (attempt < maxAttempts && isRetryableError(error)) {
        const baseDelay = 1000 * 2 ** (attempt - 1);
        const jitter = Math.floor(Math.random() * 250);
        const retryAfterMs = getRetryAfterMs(error);
        const cappedRetryAfter =
          retryAfterMs !== undefined
            ? Math.min(retryAfterMs, MAX_RETRY_AFTER_MS)
            : 0;
        const delayMs = Math.max(baseDelay + jitter, cappedRetryAfter);

        console.warn(
          `  ↻ Reintento ${attempt}/${maxAttempts - 1} en ${delayMs}ms (${formatErrorMessage(error)})`,
        );
        await sleep(delayMs);
        continue;
      }
      throw error;
    }
  }

  throw new Error("Se agotaron los intentos de transcripción.");
}

/**
 * Processes a list of images with concurrency control and per-image Markdown caching.
 */
export async function processImagesBatch({
  images,
  cacheDir,
  concurrency,
  force,
  model,
  apiKey,
}: ProcessBatchOptions): Promise<BatchProcessSummary> {
  await ensureDir(cacheDir);

  const cacheChecks = await Promise.all(
    images.map(async (image) => {
      const cachePath = getCacheFilePath(cacheDir, image.filename);
      const cached = !force && (await fileExists(cachePath));
      return { image, cachePath, cached };
    }),
  );

  const needsOcr = cacheChecks.some((item) => !item.cached);
  if (needsOcr && (!apiKey || !apiKey.trim())) {
    throw new Error(
      "Falta OPENROUTER_API_KEY. Configúrala en tu archivo .env o como variable de entorno.",
    );
  }

  const client = needsOcr ? createOpenRouterClient(apiKey!.trim()) : null;
  const limit = pLimit(concurrency);
  const total = cacheChecks.length;

  const results = await Promise.all(
    cacheChecks.map((item, index) =>
      limit(async (): Promise<ImageProcessResult> => {
        const label = `[${index + 1}/${total}]`;

        try {
          if (item.cached) {
            console.log(`${label} Usando caché: ${item.image.filename}`);
            const markdown = await readFile(item.cachePath, "utf8");
            return {
              image: item.image,
              cachePath: item.cachePath,
              markdown,
              fromCache: true,
              success: true,
            };
          }

          console.log(`${label} Procesando ${item.image.filename}...`);
          const markdown = await extractMarkdownFromImage({
            client: client!,
            model,
            imagePath: item.image.fullPath,
          });

          await writeFile(item.cachePath, markdown, "utf8");

          return {
            image: item.image,
            cachePath: item.cachePath,
            markdown,
            fromCache: false,
            success: true,
          };
        } catch (error) {
          const message = formatErrorMessage(error);
          console.error(`${label} Error en ${item.image.filename}: ${message}`);
          return {
            image: item.image,
            cachePath: item.cachePath,
            success: false,
            error: message,
          };
        }
      }),
    ),
  );

  const succeeded = results.filter(
    (result): result is ImageProcessSuccess => result.success,
  );
  const failed = results.filter(
    (result): result is ImageProcessFailure => !result.success,
  );

  return { results, succeeded, failed };
}
