#!/usr/bin/env node
/**
 * Cross-platform dev helper (`npm run dev`): starts the Fastify API server
 * and Vite web dev server together and forwards SIGINT/SIGTERM cleanly.
 */
import { spawn } from 'node:child_process';

const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
const children = [
  spawn(npmCmd, ['run', 'dev:server'], { stdio: 'inherit', shell: process.platform === 'win32' }),
  spawn(npmCmd, ['run', 'dev:web'], { stdio: 'inherit', shell: process.platform === 'win32' }),
];

let exiting = false;
function shutdown(code = 0) {
  if (exiting) return;
  exiting = true;
  for (const child of children) {
    if (!child.killed) {
      child.kill('SIGTERM');
    }
  }
  process.exit(code);
}

for (const child of children) {
  child.on('exit', (code) => {
    if (!exiting) {
      shutdown(code ?? 0);
    }
  });
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));
