import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

// ── Request interceptor ──────────────────────────────────────────────────────
api.interceptors.request.use(
  (config) => {
    // Could add auth tokens here in future
    return config;
  },
  (error) => Promise.reject(error)
);

// ── Response interceptor (normalised error messages) ─────────────────────────
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const message =
      error?.response?.data?.detail ||
      error?.response?.data?.message ||
      error?.message ||
      'Unknown network error';
    return Promise.reject(new Error(message));
  }
);

// ── Retry wrapper (up to 2 retries on network errors) ────────────────────────
async function withRetry(fn, retries = 2, delayMs = 500) {
  try {
    return await fn();
  } catch (err) {
    if (retries > 0 && !err?.response) {
      await new Promise((r) => setTimeout(r, delayMs));
      return withRetry(fn, retries - 1, delayMs * 2);
    }
    throw err;
  }
}

// ── Health check ─────────────────────────────────────────────────────────────
export const healthCheck = () =>
  withRetry(() => api.get('/health').then((r) => r.data));

// ── Model status ──────────────────────────────────────────────────────────────
export const getModelStatus = () =>
  withRetry(() => api.get('/model/status').then((r) => r.data));

// ── Sign → Text (video upload) ────────────────────────────────────────────────
export const signToTextUpload = (videoFile, onUploadProgress) => {
  const formData = new FormData();
  formData.append('file', videoFile);
  return withRetry(() =>
    api
      .post('/sign-to-text', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress,
        timeout: 60000,
      })
      .then((r) => r.data)
  );
};

// ── Text → Sign ───────────────────────────────────────────────────────────────
export const textToSign = (text) =>
  withRetry(() => api.post('/text-to-sign', { text }).then((r) => r.data));

// ── Glossary ──────────────────────────────────────────────────────────────────
export const getGlossary = () =>
  withRetry(() => api.get('/glossary').then((r) => r.data));

export default api;
