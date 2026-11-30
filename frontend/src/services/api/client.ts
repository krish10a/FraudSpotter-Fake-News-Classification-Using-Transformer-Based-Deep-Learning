import type {
  BatchPredictionRequest,
  BatchPredictionResponse,
  ExplanationMethod,
  ExplanationRequest,
  ExplanationResponse,
  GlobalExplanationResponse,
  HealthResponse,
  ModelInfoResponse,
  ModelsListResponse,
  MultiModelComparisonResponse,
  PredictionRequest,
  PredictionResponse,
} from '@/types/api';

const DEFAULT_BASE_URL = 'http://127.0.0.1:8000';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_BASE_URL
).replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  details?: unknown;

  constructor(message: string, status = 0, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;

  try {
    response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      `Cannot reach FraudSpotter API at ${API_BASE_URL}. Ensure FastAPI is running on port 8000.`,
      0,
    );
  }

  if (!response.ok) {
    let payload: { message?: string; detail?: string } | null = null;
    try {
      payload = await response.json();
    } catch {
      // ignore non-json error body
    }
    const msg =
      payload?.message ||
      payload?.detail ||
      `Request failed with status ${response.status}`;
    throw new ApiError(msg, response.status, payload);
  }

  return (await response.json()) as T;
}

export const fraudSpotterApi = {
  getHealth: (signal?: AbortSignal) =>
    requestJson<HealthResponse>('/health', { method: 'GET', signal }),

  getModelInfo: (signal?: AbortSignal) =>
    requestJson<ModelInfoResponse>('/model/info', { method: 'GET', signal }),

  listModels: (signal?: AbortSignal) =>
    requestJson<ModelsListResponse>('/models', { method: 'GET', signal }),

  predict: (payload: PredictionRequest, signal?: AbortSignal) =>
    requestJson<PredictionResponse>('/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  predictCompare: (payload: PredictionRequest, signal?: AbortSignal) =>
    requestJson<MultiModelComparisonResponse>('/predict/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  predictBatch: (payload: BatchPredictionRequest, signal?: AbortSignal) =>
    requestJson<BatchPredictionResponse>('/predict/batch', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  explain: (
    method: ExplanationMethod,
    payload: ExplanationRequest,
    signal?: AbortSignal,
  ) =>
    requestJson<ExplanationResponse>(`/explain/${method}`, {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  explainGlobal: (modelKey: string, topK = 20, signal?: AbortSignal) =>
    requestJson<GlobalExplanationResponse>(
      `/explain/global/${modelKey}?top_k=${topK}`,
      { method: 'GET', signal },
    ),
};
