import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { maskSecretsInText } from '../config.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');

export const DEFAULT_WEATHER_PIPELINE_INTERVAL_MS = 6 * 60 * 60 * 1000;

export interface WeatherSchedulerLogger {
  info(obj: Record<string, unknown>, msg?: string): void;
  warn(obj: Record<string, unknown>, msg?: string): void;
  error(obj: Record<string, unknown>, msg?: string): void;
}

export interface WeatherSchedulerOptions {
  enabled: boolean;
  intervalMs?: number;
  pythonExecutable?: string;
  runOnStartup?: boolean;
  logger: WeatherSchedulerLogger;
}

export interface WeatherPipelineScheduler {
  start(): void;
  stop(): void;
  triggerOnce(): Promise<number | null>;
}

/**
 * Optional 6-hour Node scheduler hook that invokes `python -m pipeline.run`.
 * Guarded against overlapping executions and redacts any credentials in logs.
 */
export function createWeatherPipelineScheduler(
  options: WeatherSchedulerOptions,
): WeatherPipelineScheduler {
  const intervalMs = options.intervalMs ?? DEFAULT_WEATHER_PIPELINE_INTERVAL_MS;
  const pythonExecutable = options.pythonExecutable ?? 'python';
  const { logger } = options;

  let timer: NodeJS.Timeout | null = null;
  let inFlight = false;

  async function triggerOnce(): Promise<number | null> {
    if (inFlight) {
      logger.warn({}, 'Skipping weather pipeline run because previous run is still active');
      return null;
    }

    inFlight = true;
    const startedAt = Date.now();
    logger.info(
      { pythonExecutable },
      'Starting scheduled multi-model weather pipeline (GFS, IFS, AIFS + verification)',
    );

    return new Promise<number | null>((resolve) => {
      const child = spawn(pythonExecutable, ['-m', 'pipeline.run'], {
        cwd: REPO_ROOT,
        stdio: ['ignore', 'pipe', 'pipe'],
      });

      let stderrTail = '';
      child.stderr.on('data', (chunk: Buffer) => {
        const text = maskSecretsInText(chunk.toString('utf8'));
        stderrTail = (stderrTail + text).slice(-2000);
      });

      child.on('error', (err) => {
        inFlight = false;
        logger.error(
          { err: maskSecretsInText(err.message), durationMs: Date.now() - startedAt },
          'Failed to spawn weather pipeline process',
        );
        resolve(null);
      });

      child.on('close', (code) => {
        inFlight = false;
        const durationMs = Date.now() - startedAt;
        if (code === 0) {
          logger.info({ code, durationMs }, 'Scheduled NOAA GFS weather pipeline completed');
        } else {
          logger.error(
            { code, durationMs, stderr: stderrTail.trim() },
            'Scheduled NOAA GFS weather pipeline exited with non-zero status',
          );
        }
        resolve(code);
      });
    });
  }

  return {
    start(): void {
      if (!options.enabled || timer) {
        return;
      }

      if (options.runOnStartup) {
        void triggerOnce();
      }

      timer = setInterval(() => {
        void triggerOnce();
      }, intervalMs);

      logger.info(
        { intervalHours: Math.round((intervalMs / 3_600_000) * 10) / 10 },
        'Weather pipeline scheduler started',
      );
    },

    stop(): void {
      if (timer) {
        clearInterval(timer);
        timer = null;
        logger.info({}, 'Weather pipeline scheduler stopped');
      }
    },

    triggerOnce,
  };
}
