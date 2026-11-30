import { createContext, useContext, useState, type ReactNode } from 'react';
import type {
  ExplanationMethod,
  ExplanationResponse,
  ModelKey,
  MultiModelComparisonResponse,
  PredictionResponse,
} from '@/types/api';

interface WorkspaceState {
  title: string;
  body: string;
  modelId: ModelKey;
  prediction: PredictionResponse | null;
  comparison: MultiModelComparisonResponse | null;
  explanation: ExplanationResponse | null;
  explainMethod: ExplanationMethod;
  nSteps: number;
  setTitle: (v: string) => void;
  setBody: (v: string) => void;
  setModelId: (m: ModelKey) => void;
  setPrediction: (p: PredictionResponse | null) => void;
  setComparison: (c: MultiModelComparisonResponse | null) => void;
  setExplanation: (e: ExplanationResponse | null) => void;
  setExplainMethod: (m: ExplanationMethod) => void;
  setNSteps: (n: number) => void;
  resetArticle: () => void;
}

const WorkspaceContext = createContext<WorkspaceState | null>(null);

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [title, setTitle] = useState('');
  const [body, setBody] = useState('');
  const [modelId, setModelId] = useState<ModelKey>('onnx_int8');
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [comparison, setComparison] = useState<MultiModelComparisonResponse | null>(null);
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null);
  const [explainMethod, setExplainMethod] = useState<ExplanationMethod>('integrated_gradients');
  const [nSteps, setNSteps] = useState<number>(24);

  const resetArticle = () => {
    setTitle('');
    setBody('');
    setPrediction(null);
    setComparison(null);
    setExplanation(null);
  };

  return (
    <WorkspaceContext.Provider
      value={{
        title,
        body,
        modelId,
        prediction,
        comparison,
        explanation,
        explainMethod,
        nSteps,
        setTitle,
        setBody,
        setModelId,
        setPrediction,
        setComparison,
        setExplanation,
        setExplainMethod,
        setNSteps,
        resetArticle,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) {
    throw new Error('useWorkspace must be used inside WorkspaceProvider');
  }
  return ctx;
}
