import { NEU } from './scene/mechanics.js';

// Same value as TAU_GATE in src/factory_api.py (checked by tests/test_factory_api.py).
export const TAU_GATE = .97;
const TIMEOUT_MS = 12000;

const base = (captureId) => ({ captureId, predictedClass: null, confidence: null, isOod: false, latency: null, heatmap: null, secondOpinion: null });

export function referenceResult(captureId) {
  return { ...base(captureId), source: 'reference', disposition: 'pass' };
}

// CLIP's answer when S2 hesitates. It advises the operator and never sorts a plate.
function readOpinion(opinion) {
  const { predictedClass, confidence } = opinion ?? {};
  return NEU.includes(predictedClass) && confidence >= 0 && confidence <= 1 ? { predictedClass, confidence } : null;
}

export function storedResult(sample, captureId) {
  return { ...base(captureId), source: 'stored', predictedClass: sample.pred_code, confidence: sample.confidence,
    disposition: sample.disposition, isOod: sample.is_ood, heatmap: sample.heatmap, secondOpinion: readOpinion(sample.second_opinion) };
}

export function validateResult(data, captureId) {
  if (!data || data.captureId !== captureId) throw new Error('Identifiant de capture incorrect');
  const { predictedClass = null, disposition, confidence = null } = data;
  if (predictedClass !== null && !NEU.includes(predictedClass)) throw new Error('Classe inconnue');
  // The model has no defect-free class, so it can never let a plate pass by itself.
  if (!['reject', 'review'].includes(disposition)) throw new Error('Décision attendue : reject ou review');
  if (confidence !== null && (!Number.isFinite(confidence) || confidence < 0 || confidence > 1)) throw new Error('Confiance hors de [0, 1]');
  let heatmap = null;
  const h = data.heatmap;
  if (h && Number.isInteger(h.width) && Number.isInteger(h.height) && h.width > 0 && h.height > 0 && h.width <= 64 && h.height <= 64 &&
      Array.isArray(h.values) && h.values.length === h.width * h.height && h.values.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)) {
    heatmap = { width: h.width, height: h.height, values: h.values, method: String(h.method || 'Attribution').slice(0, 28) };
  }
  return { ...base(captureId), source: 'http', predictedClass, disposition, confidence, heatmap,
    isOod: data.isOod === true, latency: Number.isFinite(data.latencyMs) ? data.latencyMs : null,
    secondOpinion: readOpinion(data.secondOpinion) };
}

export class ModelBridge {
  constructor(endpoint = '') {
    this.endpoint = endpoint;
    this.status = endpoint ? 'waiting' : 'stored';
    this.pending = new Set();
  }

  get mode() {
    return { waiting: 'Modèle S2 : en attente', live: 'Modèle S2 : en direct',
      stored: 'Résultats pré-calculés', error: 'Modèle S2 : erreur' }[this.status];
  }

  cancel() {
    for (const ctrl of this.pending) ctrl.abort(new Error('Simulation réinitialisée'));
    this.pending.clear();
  }

  async inspect(payload, sample) {
    const { captureId } = payload;
    if (sample.gt_code === 'OK') return referenceResult(captureId);
    if (!this.endpoint) return storedResult(sample, captureId);

    const ctrl = new AbortController();
    this.pending.add(ctrl);
    const timer = setTimeout(() => ctrl.abort(new Error('Le modèle ne répond pas')), TIMEOUT_MS);
    try {
      let response = null;
      try {
        response = await fetch(this.endpoint, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
          signal: ctrl.signal, cache: 'no-store', credentials: 'omit', redirect: 'error',
        });
      } catch (error) {
        if (ctrl.signal.aborted) throw ctrl.signal.reason;
      }
      // No server, or a server without /predict: show the stored decision and say so.
      if (!response || [404, 405, 501].includes(response.status)) {
        this.status = 'stored';
        return storedResult(sample, captureId);
      }
      if (!response.ok) throw new Error(`Le modèle a répondu HTTP ${response.status}`);
      const result = validateResult(await response.json(), captureId);
      this.status = 'live';
      return result;
    } catch (error) {
      // The server is there but the answer is unusable: the operator decides.
      this.status = 'error';
      return { ...base(captureId), source: 'error', disposition: 'review',
        message: String(error?.message || 'Modèle indisponible').slice(0, 160) };
    } finally {
      clearTimeout(timer);
      this.pending.delete(ctrl);
    }
  }
}
