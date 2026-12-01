export interface AdapterLogger {
  warn(obj: Record<string, unknown>, msg?: string): void;
}

export interface RetryHttpOptions {
  source: string;
  maxRetries?: number;
  initialDelayMs?: number;
  maxDelayMs?: number;
  backoffFactor?: number;
  timeoutMs?: number;
  acceptHeader?: string;
  fetchFn?: typeof globalThis.fetch;
  sleepFn?: (ms: number) => Promise<void>;
  logger?: AdapterLogger;
}

const DEFAULT_RETRY_OPTIONS = {
  maxRetries: 3,
  initialDelayMs: 1000,
  maxDelayMs: 15_000,
  backoffFactor: 2,
  timeoutMs: 15_000,
};

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

function parseRetryAfterMs(headerValue: string | null, maxDelayMs: number): number | null {
  if (!headerValue) {
    return null;
  }
  const seconds = Number(headerValue);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(seconds * 1000, maxDelayMs);
  }
  const retryDate = Date.parse(headerValue);
  if (!Number.isNaN(retryDate)) {
    const delta = retryDate - Date.now();
    if (delta > 0) {
      return Math.min(delta, maxDelayMs);
    }
  }
  return null;
}

class NonRetryableHttpError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'NonRetryableHttpError';
    this.status = status;
  }
}

/**
 * Fetches JSON from a URL with timeout and exponential backoff retry on transient
 * network, timeout, 408, 429, and 5xx failures. Returns null on HTTP 204 or empty body.
 */
export async function fetchJsonWithRetry<T>(
  url: string,
  options: RetryHttpOptions,
): Promise<T | null> {
  const maxRetries = options.maxRetries ?? DEFAULT_RETRY_OPTIONS.maxRetries;
  const initialDelayMs = options.initialDelayMs ?? DEFAULT_RETRY_OPTIONS.initialDelayMs;
  const maxDelayMs = options.maxDelayMs ?? DEFAULT_RETRY_OPTIONS.maxDelayMs;
  const backoffFactor = options.backoffFactor ?? DEFAULT_RETRY_OPTIONS.backoffFactor;
  const timeoutMs = options.timeoutMs ?? DEFAULT_RETRY_OPTIONS.timeoutMs;
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  const sleepFn = options.sleepFn ?? defaultSleep;
  const acceptHeader = options.acceptHeader ?? 'application/geo+json, application/json';

  let lastError: unknown;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const controller = new AbortController();
    const timeoutHandle = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await fetchFn(url, {
        headers: {
          Accept: acceptHeader,
          'User-Agent': 'disaster-globe/0.2.0',
        },
        signal: controller.signal,
      });

      if (response.status === 204) {
        return null;
      }

      if (!response.ok) {
        const message = `${options.source.toUpperCase()} feed request failed with HTTP ${response.status} ${response.statusText}`;

        if (!isRetryableStatus(response.status)) {
          throw new NonRetryableHttpError(message, response.status);
        }

        if (attempt === maxRetries) {
          throw new Error(message);
        }

        const retryAfter = parseRetryAfterMs(response.headers.get('retry-after'), maxDelayMs);
        const backoffDelay = Math.min(
          initialDelayMs * Math.pow(backoffFactor, attempt),
          maxDelayMs,
        );
        const delayMs = retryAfter ?? backoffDelay;

        options.logger?.warn(
          {
            source: options.source,
            attempt: attempt + 1,
            maxRetries,
            status: response.status,
            delayMs,
          },
          `Retrying ${options.source} feed fetch after HTTP error`,
        );

        await sleepFn(delayMs);
        continue;
      }

      const rawText = await response.text();
      if (!rawText.trim()) {
        return null;
      }

      return JSON.parse(rawText) as T;
    } catch (err) {
      lastError = err;

      if (err instanceof NonRetryableHttpError || attempt === maxRetries) {
        throw err;
      }

      const baseDelay = Math.min(
        initialDelayMs * Math.pow(backoffFactor, attempt),
        maxDelayMs,
      );
      const jitter = Math.round(baseDelay * 0.2 * Math.random());
      const delayMs = Math.min(baseDelay + jitter, maxDelayMs);

      options.logger?.warn(
        {
          source: options.source,
          attempt: attempt + 1,
          maxRetries,
          delayMs,
          err: err instanceof Error ? err.message : String(err),
        },
        `Retrying ${options.source} feed fetch after error`,
      );

      await sleepFn(delayMs);
    } finally {
      clearTimeout(timeoutHandle);
    }
  }

  throw lastError instanceof Error ? lastError : new Error(`${options.source} feed fetch failed`);
}

export function normalizeLongitude(lng: number): number {
  if (lng >= -180 && lng <= 180) {
    return lng;
  }
  const wrapped = ((((lng + 180) % 360) + 360) % 360) - 180;
  return wrapped === -180 && lng > 0 ? 180 : wrapped;
}

export function normalizePointCoordinates(
  rawLng: unknown,
  rawLat: unknown,
): [number, number] | null {
  if (
    typeof rawLng !== 'number' ||
    typeof rawLat !== 'number' ||
    !Number.isFinite(rawLng) ||
    !Number.isFinite(rawLat) ||
    rawLat < -90 ||
    rawLat > 90
  ) {
    return null;
  }
  return [normalizeLongitude(rawLng), rawLat];
}

export function classifyCycloneCategory(windKnots?: number): string | undefined {
  if (typeof windKnots !== 'number' || !Number.isFinite(windKnots) || windKnots < 0) {
    return undefined;
  }
  if (windKnots < 34) return 'Tropical Depression';
  if (windKnots < 64) return 'Tropical Storm';
  if (windKnots < 83) return 'Category 1';
  if (windKnots < 96) return 'Category 2';
  if (windKnots < 113) return 'Category 3';
  if (windKnots < 137) return 'Category 4';
  return 'Category 5';
}
