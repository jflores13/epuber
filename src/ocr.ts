import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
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
  "Eres un especialista en digitalización y transcripción OCR de documentos y libros.",
  "Transcribe fielmente todo el texto visible de la imagen en formato Markdown limpio, conservando el idioma original del documento.",
  "Reglas estrictas:",
  "1. Si la foto muestra un libro abierto con dos páginas (izquierda y derecha), transcribe SIEMPRE toda la página izquierda completa de arriba a abajo primero y luego toda la página derecha completa de arriba a abajo. Nunca inviertas el orden de las páginas.",
  "2. Conserva la estructura semántica: títulos (#, ##, ###), párrafos continuos, negritas (**texto**), cursivas (*texto*), listas ordenadas y no ordenadas, citas (>) y tablas en formato Markdown. Si un título aparece en varias líneas, únelo en una sola línea `# TÍTULO` con un espacio, sin insertar `<br>` ni etiquetas HTML.",
  "3. Elimina números de página, encabezados repetitivos de página (nombre del autor o título del capítulo/cuento en la cornisa) y pies de página decorativos en AMBAS páginas (izquierda y derecha).",
  "4. No insertes separadores `---` ni saltos artificiales entre la página izquierda y la derecha ni dentro de un mismo párrafo.",
  "5. Une palabras divididas por guiones al final de línea y reconstruye los párrafos completos sin cortes de línea artificiales.",
  "6. No inventes, resumas ni corrijas el contenido más allá de unir palabras partidas y párrafos continuos.",
  "7. Devuelve ÚNICAMENTE el contenido en Markdown: sin saludos, sin explicaciones, sin comentarios adicionales y sin bloques de código como ```markdown o ```.",
  "8. Si la página está completamente en blanco o no contiene texto legible, devuelve una cadena vacía.",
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

export const OCR_MAX_TOKENS = 3000;
export const OCR_MAX_TOKENS_WITH_REASONING = 5000;
export const OCR_TEMPERATURE = 0.2;
export const OCR_FREQUENCY_PENALTY = 0.2;
export const DEFAULT_FALLBACK_MODEL = "google/gemini-3.5-flash-lite";

export class OpenRouterResponseError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "OpenRouterResponseError";
    this.status = status;
  }
}

export class OcrValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "OcrValidationError";
  }
}

interface OpenRouterErrorEnvelope {
  error?: {
    code?: number | string;
    message?: string;
  };
}

interface OpenRouterChatCompletionParams
  extends OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming {
  reasoning?: {
    enabled?: boolean;
    effort?: "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
    exclude?: boolean;
  };
}

export interface ExtractMarkdownOptions {
  client: OpenAI;
  model: string;
  fallbackModel?: string;
  reasoning?: boolean;
  maxTokens?: number;
  splitSpreads?: boolean;
  imagePath: string;
  maxAttempts?: number;
}

export interface ProcessBatchOptions {
  images: ImageFile[];
  cacheDir: string;
  concurrency: number;
  force: boolean;
  model: string;
  fallbackModel?: string;
  reasoning?: boolean;
  maxTokens?: number;
  splitSpreads?: boolean;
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
 * Preprocesses an image into one Data URI, or two Data URIs (left page then right page)
 * when `splitSpreads` is enabled and the rotated image is landscape (`width > height`).
 */
export async function preprocessImageToDataUris(
  imagePath: string,
  splitSpreads = false,
): Promise<string[]> {
  if (!splitSpreads) {
    return [await preprocessImageToDataUri(imagePath)];
  }

  const { data, info } = await sharp(imagePath)
    .rotate()
    .flatten({ background: "#ffffff" })
    .raw()
    .toBuffer({ resolveWithObject: true });

  const rawOptions = {
    raw: {
      width: info.width,
      height: info.height,
      channels: info.channels,
    },
  } as const;

  if (info.width <= info.height) {
    const buffer = await sharp(data, rawOptions)
      .resize({ width: 2000, withoutEnlargement: true })
      .jpeg({ quality: 85 })
      .toBuffer();
    return [`data:image/jpeg;base64,${buffer.toString("base64")}`];
  }

  const leftWidth = Math.floor(info.width / 2);
  const rightWidth = info.width - leftWidth;

  const [leftBuffer, rightBuffer] = await Promise.all([
    sharp(data, rawOptions)
      .extract({ left: 0, top: 0, width: leftWidth, height: info.height })
      .resize({ width: 2000, withoutEnlargement: true })
      .jpeg({ quality: 85 })
      .toBuffer(),
    sharp(data, rawOptions)
      .extract({
        left: leftWidth,
        top: 0,
        width: rightWidth,
        height: info.height,
      })
      .resize({ width: 2000, withoutEnlargement: true })
      .jpeg({ quality: 85 })
      .toBuffer(),
  ]);

  return [
    `data:image/jpeg;base64,${leftBuffer.toString("base64")}`,
    `data:image/jpeg;base64,${rightBuffer.toString("base64")}`,
  ];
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
  if (error instanceof OcrValidationError) {
    return false;
  }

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

const SEPARATOR_ONLY_LINE_REGEX = /^[|\s:\-=_*#`]+$/;
const INLINE_REPETITION_REGEX = /([\p{L}\p{N}][^\r\n|]{5,120}?)(?:\s*\1){4,}/u;
const WORD_REPETITION_REGEX = /\b([\p{L}\p{N}]{2,})\b(?:[,\s]+\1\b){5,}/iu;

/**
 * Detects repetitive text loops (repeated lines, inline blocks, or words)
 * in OCR Markdown output. Returns a description if detected, or null if valid.
 */
export function detectRepetitionLoop(markdown: string): string | null {
  if (!markdown.trim()) {
    return null;
  }

  const lines = markdown.split(/\r?\n/);
  let prevLine = "";
  let consecutiveCount = 0;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed || SEPARATOR_ONLY_LINE_REGEX.test(trimmed)) {
      prevLine = "";
      consecutiveCount = 0;
      continue;
    }

    const normalized = trimmed.replace(/\s+/g, " ");
    if (normalized.length < 6) {
      prevLine = "";
      consecutiveCount = 0;
      continue;
    }

    if (normalized === prevLine) {
      consecutiveCount += 1;
      if (consecutiveCount >= 5) {
        return "línea repetida 5 o más veces seguidas";
      }
    } else {
      prevLine = normalized;
      consecutiveCount = 1;
    }
  }

  if (INLINE_REPETITION_REGEX.test(markdown)) {
    return "bloque de texto repetido 5 o más veces seguidas";
  }

  if (WORD_REPETITION_REGEX.test(markdown)) {
    return "palabra repetida 6 o más veces seguidas";
  }

  return null;
}

/**
 * Validates OCR output before caching: rejects truncated (`finish_reason: "length"`)
 * or repetitive loop responses by throwing OcrValidationError.
 */
export function validateOcrOutput(
  markdown: string,
  finishReason: string | null | undefined,
): void {
  if (finishReason === "length") {
    throw new OcrValidationError(
      'la respuesta alcanzó el límite max_tokens (finish_reason: "length")',
    );
  }

  const repetitionReason = detectRepetitionLoop(markdown);
  if (repetitionReason) {
    throw new OcrValidationError(
      `posible bucle de repetición detectado (${repetitionReason})`,
    );
  }
}

interface RequestModelMarkdownOptions {
  client: OpenAI;
  model: string;
  dataUri: string;
  reasoning: boolean;
  maxTokens: number;
  maxAttempts: number;
}

async function requestModelMarkdown({
  client,
  model,
  dataUri,
  reasoning,
  maxTokens,
  maxAttempts,
}: RequestModelMarkdownOptions): Promise<string> {
  const requestBody: OpenRouterChatCompletionParams = {
    model,
    max_tokens: maxTokens,
    temperature: OCR_TEMPERATURE,
    frequency_penalty: OCR_FREQUENCY_PENALTY,
    reasoning: reasoning ? { effort: "low" } : { enabled: false },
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
  };

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const response = await client.chat.completions.create(
        requestBody as OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming,
      );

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

      const choice = response.choices?.[0];
      const message = choice?.message;
      if (message?.refusal) {
        throw new Error(`El modelo rechazó la transcripción: ${message.refusal}`);
      }

      const content = message?.content;
      if (typeof content !== "string") {
        throw new Error(
          "La respuesta del modelo no contiene texto válido en choices[0].message.content.",
        );
      }

      const cleaned = cleanMarkdownOutput(content);
      validateOcrOutput(cleaned, choice?.finish_reason);
      return cleaned;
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
 * Sends a single preprocessed image to OpenRouter and returns validated Markdown,
 * retrying transient network/429/5xx errors with exponential backoff and falling back
 * to an alternate model if output validation detects truncation or repetition loops.
 */
export async function extractMarkdownFromImage({
  client,
  model,
  fallbackModel,
  reasoning = false,
  maxTokens,
  splitSpreads = false,
  imagePath,
  maxAttempts = 3,
}: ExtractMarkdownOptions): Promise<string> {
  const dataUris = await preprocessImageToDataUris(imagePath, splitSpreads);
  const resolvedMaxTokens =
    maxTokens ?? (reasoning ? OCR_MAX_TOKENS_WITH_REASONING : OCR_MAX_TOKENS);
  const trimmedFallback = fallbackModel?.trim();
  const pageParts: string[] = [];

  for (let partIndex = 0; partIndex < dataUris.length; partIndex++) {
    const dataUri = dataUris[partIndex];
    const partLabel =
      dataUris.length > 1
        ? ` (${partIndex === 0 ? "página izquierda" : "página derecha"})`
        : "";

    let markdownPart: string;
    try {
      markdownPart = await requestModelMarkdown({
        client,
        model,
        dataUri,
        reasoning,
        maxTokens: resolvedMaxTokens,
        maxAttempts,
      });
    } catch (error) {
      if (
        error instanceof OcrValidationError &&
        trimmedFallback &&
        trimmedFallback !== model
      ) {
        console.warn(
          `  ⚠ Validación fallida en ${path.basename(imagePath)}${partLabel} con ${model} (${error.message}). Reintentando con fallback: ${trimmedFallback}...`,
        );
        markdownPart = await requestModelMarkdown({
          client,
          model: trimmedFallback,
          dataUri,
          reasoning,
          maxTokens: resolvedMaxTokens,
          maxAttempts,
        });
      } else {
        throw error;
      }
    }

    if (markdownPart.trim()) {
      pageParts.push(markdownPart.trim());
    }
  }

  return pageParts.join("\n\n");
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
  fallbackModel,
  reasoning = false,
  maxTokens,
  splitSpreads = false,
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
            fallbackModel,
            reasoning,
            maxTokens,
            splitSpreads,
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
