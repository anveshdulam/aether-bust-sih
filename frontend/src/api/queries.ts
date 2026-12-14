import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import axios from 'axios';
import { apiClient } from './client';
import {
  ForecastRunSummary,
  ConfidenceMapResponse,
  BustProbabilityRequest,
  BustProbabilityResponse,
  AttributionResponse,
  HealthResponse,
  LeadTime,
  VarCode
} from './types';

export const useRuns = () => {
  return useQuery({
    queryKey: ['runs'],
    queryFn: async () => {
      const res = await apiClient.get<{ items: ForecastRunSummary[] }>('/forecast-runs');
      return res.data.items;
    },
    refetchInterval: 60_000,
  });
};

export interface SyncLatestGfsResponse {
  run_id: string;
  init_time: string;
  status: 'synced' | 'already_current';
  mean_confidence: number;
  detections: number | null;
}

export const useSyncLatestGfs = () => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async () => {
      const res = await apiClient.post<SyncLatestGfsResponse>('/forecast-runs/sync-latest');
      return res.data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['runs'] });
    },
  });
};

export const useConfidenceMap = (runId: string | null, leadTime: LeadTime) => {
  return useQuery({
    queryKey: ['confidence-map', runId, leadTime],
    queryFn: async () => {
      const res = await apiClient.get<ConfidenceMapResponse>(`/confidence-map`, {
        params: { run_id: runId, lead_time: leadTime }
      });
      return res.data;
    },
    enabled: !!runId
  });
};

export const useErrorMap = (runId: string | null, variable: string | null, layerType: string | null, leadTime: LeadTime) => {
  return useQuery({
    queryKey: ['error-map', runId, variable, layerType, leadTime],
    queryFn: async () => {
      const res = await apiClient.get<any>(`/error-map`, {
        params: { run_id: runId, variable: variable, layer_type: layerType, lead_time: leadTime }
      });
      return res.data;
    },
    enabled: !!runId && !!variable && !!layerType
  });
};

export const useBustProbability = (request: BustProbabilityRequest | null) => {
  return useQuery({
    queryKey: ['bust-probability', request],
    queryFn: async () => {
      const res = await apiClient.post<BustProbabilityResponse>('/bust-probability', request);
      return res.data;
    },
    enabled: !!request && !!request.run_id
  });
};

export const useAttribution = (runId: string | null, variable: VarCode, leadTime: LeadTime, lat: number, lon: number, enabled: boolean) => {
  return useQuery({
    queryKey: ['attribution', runId, variable, leadTime, lat, lon],
    queryFn: async () => {
      const res = await apiClient.get<AttributionResponse>('/attribution', {
        params: { run_id: runId, variable, lead_time: leadTime, lat, lon }
      });
      return res.data;
    },
    enabled: !!runId && enabled
  });
};

export const useHealth = () => {
  return useQuery({
    queryKey: ['health'],
    queryFn: async () => {
      // Health is mounted at root, not /api/v1
      const t0 = performance.now();
      const res = await axios.get<HealthResponse>('/health');
      const latency_ms = Math.max(1, Math.round(performance.now() - t0));
      return { ...res.data, latency_ms };
    },
    refetchInterval: 30000
  });
};

export const useBustDetections = (runId: string | null, leadTime: LeadTime) => {
  return useQuery({
    queryKey: ['bust-detections', runId, leadTime],
    queryFn: async () => {
      // It returns Page[BustDetection], so we extract items
      const res = await apiClient.get<{ items: any[] }>('/bust-detections', { params: { run_id: runId, lead_time: leadTime } });
      return res.data.items;
    },
    enabled: !!runId
  });
};

export const useBaselines = (variable?: string) => {
  return useQuery({
    queryKey: ['baselines', variable],
    queryFn: async () => {
      const res = await apiClient.get<{ items: any[] }>('/baselines', { params: { variable } });
      return res.data.items;
    }
  });
};

export const useTelemetry = () => {
  return useQuery({
    queryKey: ['telemetry'],
    queryFn: async () => {
      const res = await apiClient.get<{ items: any[] }>('/telemetry', { params: { limit: 10 } });
      return res.data.items;
    },
    refetchInterval: 15000 // Poll every 15s per TRD
  });
};

export interface RunMetricsResponse {
  run_id: string;
  variable: VarCode;
  calibrated: boolean;
  confidence_curve: {
    lead_time: number;
    confidence: number;
    mean_p_bust: number;
    flagged_cells: number;
  }[];
  benchmark: {
    source: string;
    test_cycles: number;
    pr_auc: number;
    auroc: number;
    brier: number;
    bss: number;
  } | null;
}

export const useRunMetrics = (runId: string | null, variable: VarCode) => {
  return useQuery({
    queryKey: ['run-metrics', runId, variable],
    queryFn: async () => {
      const res = await apiClient.get<RunMetricsResponse>('/telemetry/run-metrics', {
        params: { run_id: runId, variable }
      });
      return res.data;
    },
    enabled: !!runId
  });
};

export interface DistrictSummaryItem {
  id: string;
  district: string;
  state: string;
  basin: string;
  lat: number;
  lon: number;
  n_cells: number;
  peak_p_bust: number;
  mean_p_bust: number;
  mean_confidence: number;
  mean_expected_error: number;
  fri_code: string;
  fri_label: string;
  fri_color: string;
  guidance: string;
}

export const useDistrictSummary = (runId: string | null, variable: VarCode, leadTime: LeadTime) => {
  return useQuery({
    queryKey: ['district-summary', runId, variable, leadTime],
    queryFn: async () => {
      const res = await apiClient.get<{ items: DistrictSummaryItem[]; total: number }>('/district-summary', {
        params: { run_id: runId, variable, lead_time: leadTime, limit: 12 }
      });
      return res.data.items;
    },
    enabled: !!runId
  });
};

export const useReliabilitySummary = (runId: string | null, variable: VarCode, leadTime: LeadTime) => {
  return useQuery({
    queryKey: ['reliability-summary', runId, variable, leadTime],
    queryFn: async () => {
      const res = await apiClient.get<any>('/reliability-summary', {
        params: { run_id: runId, variable, lead_time: leadTime }
      });
      return res.data;
    },
    enabled: !!runId
  });
};
