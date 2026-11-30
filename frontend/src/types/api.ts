export type DecisionCategory = 'LIKELY_REAL' | 'NEEDS_REVIEW' | 'LIKELY_FAKE';

export type ModelKey =
  | 'onnx_int8'
  | 'onnx_fp32'
  | 'pytorch_fp32'
  | 'linear_svm'
  | 'logistic_word_char'
  | 'naive_bayes';

export type ExplanationMethod = 'integrated_gradients' | 'lime' | 'both' | 'classical_weights';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  selected_runtime: string;
  model_name: string;
  version: string;
  distilbert_checkpoint_status: string;
  available_models: string[];
}

export interface ModelInfoResponse {
  model_architecture: string;
  sequence_length: number;
  label_mapping: Record<number, string>;
  calibration_method: string;
  temperature: number;
  decision_threshold: number;
  review_margin: number;
  runtime_backend: string;
  runtime_precision: string;
  model_size_mb: number;
  decision_policy_description: string;
}

export interface RegistryModelItem {
  key: string;
  display_name: string;
  family: string;
  available: boolean;
  runtime?: string;
  precision?: string;
  macro_f1?: number;
  accuracy?: number;
}

export interface ModelsListResponse {
  default_model: string;
  distilbert_health: {
    status: string;
    message?: string;
  };
  models: RegistryModelItem[];
}

export interface PredictionRequest {
  title: string;
  body: string;
  model_id?: ModelKey;
}

export interface PredictionResponse {
  predicted_label: number;
  predicted_class: 'REAL' | 'FAKE';
  decision: DecisionCategory;
  fake_probability: number;
  real_probability: number;
  threshold: number;
  model_name: string;
  runtime: string;
  precision: string;
  sequence_length: number;
  inference_latency_ms: number;
  model_key?: string | null;
  checkpoint_warning?: string | null;
  disclaimer: string;
}

export interface ModelCompareItem {
  model_key: string;
  display_name: string;
  family: string;
  predicted_label: number;
  predicted_class: 'REAL' | 'FAKE';
  decision: DecisionCategory;
  fake_probability: number;
  real_probability: number;
  inference_latency_ms: number;
  checkpoint_status: string;
}

export interface MultiModelComparisonResponse {
  models: ModelCompareItem[];
  consensus_class: string;
  fake_votes: number;
  real_votes: number;
  total_models: number;
  trained_consensus_class: string;
  distilbert_checkpoint_warning?: string | null;
}

export interface BatchArticleItem {
  id?: string | null;
  title: string;
  body: string;
}

export interface BatchPredictionRequest {
  articles: BatchArticleItem[];
}

export interface BatchItemResult {
  id?: string | null;
  predicted_label: number;
  predicted_class: 'REAL' | 'FAKE';
  decision: DecisionCategory;
  fake_probability: number;
  real_probability: number;
  threshold: number;
  inference_latency_ms: number;
}

export interface BatchPredictionResponse {
  total_articles: number;
  successful_predictions: number;
  batch_latency_ms: number;
  results: BatchItemResult[];
}

export interface ExplanationRequest {
  title: string;
  body: string;
  top_k?: number;
  model_id?: ModelKey;
  n_steps?: number;
}

export interface TokenAttribution {
  token: string;
  attribution: number;
  influence_direction: string;
}

export interface ExplanationResponse {
  explanation_method: string;
  model_key: string;
  predicted_class: 'REAL' | 'FAKE';
  decision: DecisionCategory;
  fake_probability: number;
  real_probability: number;
  headline_attributions: TokenAttribution[];
  body_attributions: TokenAttribution[];
  top_fake_pushing_tokens: TokenAttribution[];
  top_real_pushing_tokens: TokenAttribution[];
  lime_headline_attributions?: TokenAttribution[] | null;
  lime_body_attributions?: TokenAttribution[] | null;
  n_steps?: number | null;
  explanation_latency_ms: number;
  checkpoint_warning?: string | null;
  html_visualization?: string | null;
}

export interface GlobalFeatureItem {
  token: string;
  weight: number;
}

export interface GlobalExplanationResponse {
  model_key: string;
  top_fake_features: GlobalFeatureItem[];
  top_real_features: GlobalFeatureItem[];
}

export interface ArticleContext {
  title: string;
  body: string;
  modelId: ModelKey;
  prediction?: PredictionResponse | null;
}
