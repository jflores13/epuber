import "dotenv/config";
import path from "node:path";
import { Command } from "commander";
import { generateEpub } from "./epub.js";
import {
  DEFAULT_FALLBACK_MODEL,
  OCR_MAX_TOKENS,
  OCR_MAX_TOKENS_WITH_REASONING,
  processImagesBatch,
} from "./ocr.js";
import {
  formatErrorMessage,
  getCacheDir,
  listSortedImages,
  parseBooleanEnv,
  parsePositiveInt,
  validateOutputDir,
} from "./utils.js";

const DEFAULT_MODEL = "google/gemini-2.5-flash";

interface CliOptions {
  input: string;
  output: string;
  title: string;
  author?: string;
  model?: string;
  fallbackModel?: string;
  concurrency: string;
  force: boolean;
  splitSpreads: boolean;
}

async function main(): Promise<void> {
  const program = new Command();

  program
    .name("epuber")
    .description(
      "Digitaliza carpetas de imágenes de documentos mediante OCR con IA y genera un archivo .epub bien formateado",
    )
    .requiredOption(
      "-i, --input <carpeta>",
      "Carpeta de entrada con las imágenes (.jpg, .jpeg, .png, .webp)",
    )
    .requiredOption(
      "-o, --output <carpeta>",
      "Carpeta de salida donde se guardará el archivo .epub",
    )
    .requiredOption("-t, --title <título>", "Título del libro/documento")
    .option("-a, --author <autor>", "Autor del libro/documento (opcional)")
    .option(
      "-m, --model <modelo>",
      `Modelo de OpenRouter a utilizar (sobrescribe OPENROUTER_MODEL; default: ${DEFAULT_MODEL})`,
    )
    .option(
      "--fallback-model <modelo>",
      `Modelo alternativo si se detecta bucle o truncado (sobrescribe OPENROUTER_FALLBACK_MODEL; default: ${DEFAULT_FALLBACK_MODEL})`,
    )
    .option(
      "-c, --concurrency <número>",
      "Cantidad máxima de imágenes procesadas en paralelo",
      "3",
    )
    .option(
      "-f, --force",
      "Ignora la caché existente y vuelve a procesar todas las imágenes",
      false,
    )
    .option(
      "-s, --split-spreads",
      "Recorta automáticamente fotos horizontales de libro abierto en página izquierda y derecha antes del OCR",
      false,
    );

  program.parse(process.argv);
  const opts = program.opts<CliOptions>();

  const inputDir = path.resolve(opts.input);
  const outputDir = path.resolve(opts.output);
  const title = opts.title.trim();

  if (!title) {
    throw new Error("El argumento --title no puede estar vacío.");
  }

  const concurrency = parsePositiveInt(opts.concurrency, "--concurrency");
  const model =
    opts.model?.trim() ||
    process.env.OPENROUTER_MODEL?.trim() ||
    DEFAULT_MODEL;
  const fallbackModel =
    opts.fallbackModel?.trim() ||
    process.env.OPENROUTER_FALLBACK_MODEL?.trim() ||
    DEFAULT_FALLBACK_MODEL;
  const reasoning = parseBooleanEnv(
    process.env.OPENROUTER_REASONING,
    false,
    "OPENROUTER_REASONING",
  );
  const rawMaxTokens = process.env.OPENROUTER_MAX_TOKENS?.trim();
  const maxTokens = rawMaxTokens
    ? parsePositiveInt(rawMaxTokens, "OPENROUTER_MAX_TOKENS")
    : reasoning
      ? OCR_MAX_TOKENS_WITH_REASONING
      : OCR_MAX_TOKENS;
  const cacheDir = getCacheDir(title);

  const images = await listSortedImages(inputDir);
  if (images.length === 0) {
    throw new Error(
      `No se encontraron imágenes soportadas (.jpg, .jpeg, .png, .webp) en: ${inputDir}`,
    );
  }

  await validateOutputDir(outputDir);

  console.log(`Título:       ${title}`);
  if (opts.author?.trim()) {
    console.log(`Autor:        ${opts.author.trim()}`);
  }
  console.log(`Imágenes:     ${images.length} encontradas`);
  console.log(`Modelo:       ${model}`);
  console.log(`Fallback:     ${fallbackModel}`);
  console.log(
    `Razonamiento: ${reasoning ? "habilitado (effort: low)" : "deshabilitado"}`,
  );
  console.log(`Max tokens:   ${maxTokens}`);
  console.log(`Concurrencia: ${concurrency}`);
  if (opts.splitSpreads) {
    console.log("Doble página: recorte izq/der activado");
  }
  console.log(`Caché:        ${cacheDir}${opts.force ? " (ignorada con --force)" : ""}`);
  console.log("");

  const { succeeded, failed } = await processImagesBatch({
    images,
    cacheDir,
    concurrency,
    force: opts.force,
    model,
    fallbackModel,
    reasoning,
    maxTokens,
    splitSpreads: opts.splitSpreads,
    apiKey: process.env.OPENROUTER_API_KEY,
  });

  if (succeeded.length === 0) {
    console.error("\nNo se pudo procesar ninguna imagen. Resumen de errores:");
    for (const item of failed) {
      console.error(`  - ${item.image.filename}: ${item.error}`);
    }
    process.exitCode = 1;
    return;
  }

  console.log("\nEnsamblando archivo EPUB...");
  const { outputPath, chapterCount } = await generateEpub({
    markdownPages: succeeded.map((item) => item.markdown),
    pageFilenames: succeeded.map((item) => item.image.filename),
    title,
    author: opts.author,
    outputDir,
  });

  const cachedCount = succeeded.filter((item) => item.fromCache).length;
  const processedCount = succeeded.length - cachedCount;

  console.log("\nResumen final:");
  console.log(`  EPUB generado: ${outputPath}`);
  console.log(`  Capítulos:     ${chapterCount}`);
  console.log(
    `  Páginas:       ${succeeded.length}/${images.length} completadas (${processedCount} OCR, ${cachedCount} caché, ${failed.length} fallidas)`,
  );

  if (failed.length > 0) {
    console.error("\nImágenes fallidas:");
    for (const item of failed) {
      console.error(`  - ${item.image.filename}: ${item.error}`);
    }
    console.error(
      "\nPuedes volver a ejecutar el mismo comando para reutilizar las páginas en caché y reintentar únicamente las fallidas.",
    );
    process.exitCode = 1;
  }
}

main().catch((error: unknown) => {
  console.error(`\nError: ${formatErrorMessage(error)}`);
  process.exitCode = 1;
});
