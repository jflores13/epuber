import { access, mkdir, readdir, stat } from "node:fs/promises";
import path from "node:path";

export const SUPPORTED_IMAGE_EXTENSIONS = new Set([
  ".jpg",
  ".jpeg",
  ".png",
  ".webp",
]);

export interface ImageFile {
  filename: string;
  fullPath: string;
}

const naturalCollator = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

/**
 * Normalizes and sanitizes a string for safe file or directory naming.
 */
export function sanitizeFilename(input: string): string {
  const normalized = input
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");

  return normalized || "documento";
}

/**
 * Compares two strings using natural numeric ordering (e.g. pag_2 before pag_10).
 */
export function naturalCompare(a: string, b: string): number {
  const result = naturalCollator.compare(a, b);
  if (result !== 0) {
    return result;
  }
  return a.localeCompare(b);
}

/**
 * Reads an input directory and returns supported image files in natural order.
 */
export async function listSortedImages(inputDir: string): Promise<ImageFile[]> {
  let stats;
  try {
    stats = await stat(inputDir);
  } catch {
    throw new Error(`La carpeta de entrada no existe o no es accesible: ${inputDir}`);
  }

  if (!stats.isDirectory()) {
    throw new Error(`La ruta de entrada no es una carpeta: ${inputDir}`);
  }

  const entries = await readdir(inputDir, { withFileTypes: true });
  const candidates = await Promise.all(
    entries.map(async (entry): Promise<ImageFile | null> => {
      const ext = path.extname(entry.name).toLowerCase();
      if (!SUPPORTED_IMAGE_EXTENSIONS.has(ext)) {
        return null;
      }

      const fullPath = path.join(inputDir, entry.name);
      if (entry.isFile()) {
        return { filename: entry.name, fullPath };
      }

      if (entry.isSymbolicLink()) {
        try {
          const targetStat = await stat(fullPath);
          if (targetStat.isFile()) {
            return { filename: entry.name, fullPath };
          }
        } catch {
          return null;
        }
      }

      return null;
    }),
  );

  const images = candidates
    .filter((item): item is ImageFile => item !== null)
    .sort((a, b) => naturalCompare(a.filename, b.filename));

  return images;
}

/**
 * Computes the cache directory path for a given document title.
 */
export function getCacheDir(documentTitle: string, baseDir?: string): string {
  return path.resolve(
    baseDir ?? process.cwd(),
    ".cache",
    sanitizeFilename(documentTitle),
  );
}

/**
 * Computes the cached Markdown file path for an image filename.
 */
export function getCacheFilePath(cacheDir: string, imageFilename: string): string {
  return path.join(cacheDir, `${imageFilename}.md`);
}

/**
 * Ensures a directory exists, creating parent directories if needed.
 */
export async function ensureDir(dirPath: string): Promise<void> {
  await mkdir(dirPath, { recursive: true });
}

/**
 * Validates that the output path is not an existing non-directory file and creates it if needed.
 */
export async function validateOutputDir(outputDir: string): Promise<void> {
  try {
    const existing = await stat(outputDir);
    if (!existing.isDirectory()) {
      throw new Error(
        `La ruta de salida ya existe y no es una carpeta: ${outputDir}`,
      );
    }
  } catch (error) {
    const code = (error as { code?: unknown })?.code;
    if (code !== "ENOENT") {
      throw error;
    }
  }

  await ensureDir(outputDir);
}

/**
 * Checks whether a file exists and is accessible.
 */
export async function fileExists(filePath: string): Promise<boolean> {
  try {
    await access(filePath);
    return true;
  } catch {
    return false;
  }
}

/**
 * Waits for the specified number of milliseconds.
 */
export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Parses a strictly positive integer from a CLI option value.
 */
export function parsePositiveInt(value: string, optionName: string): number {
  if (!/^\d+$/.test(value.trim())) {
    throw new Error(
      `El valor de ${optionName} debe ser un número entero positivo (recibido: "${value}").`,
    );
  }
  const parsed = Number.parseInt(value.trim(), 10);
  if (parsed < 1) {
    throw new Error(
      `El valor de ${optionName} debe ser mayor o igual a 1 (recibido: "${value}").`,
    );
  }
  return parsed;
}

/**
 * Parses a boolean environment variable, returning defaultValue if unset or empty.
 */
export function parseBooleanEnv(
  value: string | undefined,
  defaultValue: boolean,
  name: string,
): boolean {
  if (value === undefined || value.trim() === "") {
    return defaultValue;
  }

  const normalized = value.trim().toLowerCase();
  if (normalized === "true" || normalized === "1" || normalized === "yes" || normalized === "on") {
    return true;
  }
  if (normalized === "false" || normalized === "0" || normalized === "no" || normalized === "off") {
    return false;
  }

  throw new Error(
    `El valor de ${name} debe ser booleano (true/false, recibido: "${value}").`,
  );
}

/**
 * Extracts a clean, human-readable message from an unknown error value.
 */
export function formatErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    const maybeStatus = (error as { status?: unknown }).status;
    if (typeof maybeStatus === "number") {
      return `[HTTP ${maybeStatus}] ${error.message}`;
    }
    return error.message;
  }
  if (typeof error === "string") {
    return error;
  }
  return "Error desconocido";
}
