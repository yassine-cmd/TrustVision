import { ModelBridge, TAU_GATE } from './bridge.js';
import { BAYS, CLASSES, G, LINE_PITCH } from './scene/mechanics.js';
import { Viewer } from './scene/viewer.js';

const $ = (id) => document.getElementById(id);
const digits = (value, n = 2) => String(value).padStart(n, '0');
const number = new Intl.NumberFormat('fr-FR');
const buttons = Array.from(document.querySelectorAll('.view-button'));
const viewCopy = {
  overview: ['Cellule de Contrôle & Tri Multi-Baies', 'Contrôle optique surfacique haute cadence et aiguillage pneumatique'],
  infeed: ['Alimentation par ventouses', 'Portique bi-axe et chaînes porte-câbles articulées'],
  optics: ['Optique linéaire', 'Caméra linéaire simulée, axe vertical et éclairage rasant sombre'],
  sensors: ['Détection & codeur', 'Barrage photoélectrique et roue codeuse d\'incrément'],
  reject: ['Tri pneumatique', 'Arrêt indexé, vérin guidé et aiguillage par gravité'],
  bay1: ['Baie 1 : Ébavurage & Polissage', 'Poste d\'éjection pour rayures et incrustations'],
  bay2: ['Baie 2 : Alerte Usure Cylindres', 'Poste d\'éjection pour piqûres et calamine'],
  bay3: ['Baie 3 : Rebut Refusion Four', 'Poste d\'éjection pour faïençage et inclusions'],
  terminal: ['Pupitre opérateur', 'Poste de supervision avec télémétrie en direct et Grad-CAM'],
  top: ['Vue d\'implantation', 'Plan d\'ensemble du convoyeur et des voies de sortie'],
  outfeed: ['Évacuation', 'Train de rouleaux libres et zone de réception'],
};

const tauText = `${(TAU_GATE * 100).toFixed(2)}%`;

function describe(result) {
  if (result.source === 'reference') return 'Plaque témoin, non évaluée';
  if (result.source === 'error') return 'Modèle indisponible';
  if (result.isOod) return 'Image hors distribution';
  return CLASSES[result.predictedClass] ?? 'Classe inconnue';
}

const formatConfidence = (value) => (Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : 'N/A');

function clipOpinion({ secondOpinion }) {
  return secondOpinion ? `${CLASSES[secondOpinion.predictedClass]} (${formatConfidence(secondOpinion.confidence)})` : '';
}

const clipDisagrees = ({ secondOpinion, predictedClass }) => Boolean(secondOpinion) && secondOpinion.predictedClass !== predictedClass;

function reviewReason(result) {
  if (result.source === 'error') return result.message;
  if (result.isOod) return 'Image hors distribution';
  if (!Number.isFinite(result.confidence)) return `Confiance indisponible (< seuil ${tauText})`;
  return `Confiance ${formatConfidence(result.confidence)} < seuil ${tauText}`;
}

const labelCheck = (result, plate) => (result.predictedClass === plate.code ? 'étiquette identique' : `étiquette réelle : ${CLASSES[plate.code]}`);

function details(result, plate) {
  if (result.source === 'reference') return 'Plaque unie générée : NEU-CLS ne contient pas d\'acier sain';
  if (result.source === 'error') return result.message;
  if (result.followedClip) return `Avis de CLIP suivi par l'opérateur · ${labelCheck(result, plate)}`;
  const parts = [result.source === 'http' ? 'Modèle S2' : 'Résultat pré-calculé', `confiance ${formatConfidence(result.confidence)}`];
  if (result.latency !== null) parts.push(`${Math.round(result.latency)} ms`);
  parts.push(labelCheck(result, plate));
  return parts.join(' · ');
}

// What happened to the plate, including the operator's choice after a review.
function outcome(plate) {
  if (plate.route === 'review') return ['review', 'CONTRÔLE'];
  if (plate.route === 'pass') return ['pass', plate.result.source === 'reference' ? 'TÉMOIN' : 'VALIDÉE'];
  return ['reject', `BAIE ${plate.targetBay.slice(-1)}`];
}

const text = (id, value) => { const el = $(id); if (el && el.textContent !== value) el.textContent = value; };

function paintCameraView(viewer) {
  const canvas = $('scanDisplay');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  const m = viewer.machine;
  const rev = m.review;
  const targetPlate = rev || m.scan?.plate;
  const cap = rev ? rev.capture : m.scan;
  const plateCanvas = rev ? (rev.canvas || rev.capture?.canvas || viewer.raster.canvas) : viewer.raster.canvas;
  const res = targetPlate?.result;

  ctx.fillStyle = '#131a1d'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#7588851d'; ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 14; x < w; x += 28) { ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, h); }
  for (let y = 6; y < h; y += 28) { ctx.moveTo(0, y + .5); ctx.lineTo(w, y + .5); }
  ctx.stroke();

  const rect = { x: 88, y: 16, w: 304, h: 286 };
  if (!cap && !targetPlate) {
    ctx.strokeStyle = '#a2bab261'; ctx.setLineDash([3, 5]);
    ctx.strokeRect(rect.x, rect.y, rect.w, rect.h); ctx.setLineDash([]);
    ctx.fillStyle = '#a7bab4'; ctx.font = '13px monospace'; ctx.textAlign = 'center';
    ctx.fillText('EN ATTENTE DU SIGNAL CODEUR', w / 2, h / 2 + 4); ctx.textAlign = 'start';
  } else {
    const { x, y, w: rw, h: rh } = rect;
    ctx.drawImage(plateCanvas, x, y, rw, rh);
    ctx.strokeStyle = rev ? '#ffd166' : '#b6c6c36b';
    ctx.lineWidth = rev ? 2 : 1;
    ctx.strokeRect(x + .5, y + .5, rw, rh);
    ctx.lineWidth = 1;
    const heatmap = res?.heatmap;
    if (heatmap) {
      const dx = rw / heatmap.width, dy = rh / heatmap.height;
      for (let j = 0; j < heatmap.height; j++) {
        for (let i = 0; i < heatmap.width; i++) {
          const v = heatmap.values[j * heatmap.width + i];
          if (v <= .16) continue;
          ctx.fillStyle = `rgba(245,${Math.round(191 - v * 125)},60,${v * .48})`;
          ctx.fillRect(x + i * dx, y + j * dy, dx + .3, dy + .3);
        }
      }
    }
    if (!rev && cap && !cap.complete) {
      const line = Math.round(y + cap.f * rh);
      ctx.fillStyle = '#e6c2912a'; ctx.fillRect(x, line - 3, rw, 7);
      ctx.fillStyle = '#f4c890'; ctx.fillRect(x, line, rw, 1);
    }
    if (rev) {
      ctx.fillStyle = 'rgba(255, 209, 102, 0.20)';
      ctx.fillRect(x, y, rw, 22);
      ctx.fillStyle = '#ffd166';
      ctx.font = 'bold 11px monospace';
      ctx.fillText(`ARRÊT CONTRÔLE : TÔLE #${digits(rev.id, 3)}`, x + 8, y + 15);
    }
  }
  ctx.fillStyle = '#a3b4b4'; ctx.font = '10px monospace';
  for (let tick = 0; tick <= 4; tick++) {
    const line = 24 + tick * 66;
    ctx.fillRect(67, line, 9, 1); ctx.fillRect(404, line, 9, 1);
    ctx.fillText(String(tick * 170).padStart(3, '0'), 39, line + 3);
  }
  ctx.fillText('MM', 47, 302);
}

function paintHmiScreen(viewer) {
  let canvas = $('hmiDisplay');
  if (!canvas) {
    canvas = document.createElement('canvas');
    canvas.id = 'hmiDisplay';
    canvas.width = 640;
    canvas.height = 384;
  }
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  const m = viewer.machine;
  const rev = m.review;
  const targetPlate = rev || m.scan?.plate;
  const cap = rev ? rev.capture : m.scan;
  const plateCanvas = rev ? (rev.canvas || rev.capture?.canvas || viewer.raster.canvas) : viewer.raster.canvas;
  const res = targetPlate?.result;

  // 1. Monitor Chassis Background & Technical Grid
  ctx.fillStyle = '#0e1417'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#1b282d'; ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 16; x < w; x += 32) { ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, h); }
  for (let y = 12; y < h; y += 32) { ctx.moveTo(0, y + .5); ctx.lineTo(w, y + .5); }
  ctx.stroke();

  // 2. Top Industrial Status Bar
  ctx.fillStyle = '#141d21'; ctx.fillRect(0, 0, w, 28);
  ctx.strokeStyle = '#27383f'; ctx.strokeRect(0, 0, w, 28);
  ctx.fillStyle = rev ? '#ffd166' : '#64e3a1';
  ctx.beginPath(); ctx.arc(14, 14, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#9fb6b0'; ctx.font = 'bold 12px monospace'; ctx.textAlign = 'left';
  ctx.fillText(rev ? `ARRÊT CONTRÔLE OPÉRATEUR | TÔLE #${digits(rev.id, 3)}` : 'CAM-01 (SCAN LINÉAIRE SIMULÉ)', 26, 18);
  ctx.textAlign = 'right'; ctx.fillStyle = '#7a9690';
  ctx.fillText(`Réseau Conv S2 · Seuil = ${tauText}`, w - 14, 18);
  ctx.textAlign = 'left';

  // 3. Camera Frame ROI (X: 42, Y: 38, W: 300, H: 300)
  const rect = { x: 42, y: 38, w: 300, h: 300 };
  const { x, y, w: rw, h: rh } = rect;

  if (!cap && !targetPlate) {
    ctx.strokeStyle = '#415b54'; ctx.setLineDash([4, 6]);
    ctx.strokeRect(x, y, rw, rh); ctx.setLineDash([]);
    ctx.fillStyle = '#67867e'; ctx.font = '14px monospace'; ctx.textAlign = 'center';
    ctx.fillText('EN ATTENTE DU SIGNAL CODEUR', x + rw / 2, y + rh / 2);
    ctx.font = '11px monospace'; ctx.fillStyle = '#4a635d';
    ctx.fillText('Cellule de présence armée', x + rw / 2, y + rh / 2 + 22);
    ctx.textAlign = 'left';
  } else {
    // Draw real line-scan camera image
    ctx.drawImage(plateCanvas, x, y, rw, rh);
    ctx.strokeStyle = rev ? '#ffd166' : '#4e6d67';
    ctx.lineWidth = rev ? 2 : 1;
    ctx.strokeRect(x + .5, y + .5, rw, rh);
    ctx.lineWidth = 1;

    // Live Grad-CAM Attribution Heatmap Overlay
    const heatmap = res?.heatmap;
    if (heatmap) {
      const dx = rw / heatmap.width, dy = rh / heatmap.height;
      for (let j = 0; j < heatmap.height; j++) {
        for (let i = 0; i < heatmap.width; i++) {
          const v = heatmap.values[j * heatmap.width + i];
          if (v <= .18) continue;
          ctx.fillStyle = `rgba(255, ${Math.round(185 - v * 110)}, 45, ${v * .55})`;
          ctx.fillRect(x + i * dx, y + j * dy, dx + .4, dy + .4);
        }
      }
    }

    // Laser scanline tracking (only if live scanning and not held for review)
    if (!rev && cap && !cap.complete) {
      const line = Math.round(y + cap.f * rh);
      ctx.fillStyle = '#ffbb4433'; ctx.fillRect(x, line - 4, rw, 9);
      ctx.fillStyle = '#ffd166'; ctx.fillRect(x, line, rw, 2);
      ctx.fillStyle = '#ffe28a'; ctx.font = '10px monospace';
      ctx.fillText(`BALAYAGE ${(cap.f * 100).toFixed(0)}%`, x + 8, Math.max(y + 14, line - 8));
    }

    if (rev) {
      ctx.fillStyle = 'rgba(255, 209, 102, 0.20)';
      ctx.fillRect(x, y, rw, 22);
      ctx.fillStyle = '#ffd166';
      ctx.font = 'bold 11px monospace';
      ctx.fillText(`ARRÊT CONTRÔLE : TÔLE #${digits(rev.id, 3)}`, x + 8, y + 15);
    }

    // Corner HUD Brackets
    const brColor = rev ? '#ffd166' : res?.disposition === 'pass' ? '#52e396' : res?.disposition === 'reject' ? '#ff635c' : '#ffd166';
    ctx.strokeStyle = brColor; ctx.lineWidth = 2.5;
    const len = 14;
    ctx.beginPath();
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    ctx.moveTo(x + rw - len, y); ctx.lineTo(x + rw, y); ctx.lineTo(x + rw, y + len);
    ctx.moveTo(x, y + rh - len); ctx.lineTo(x, y + rh); ctx.lineTo(x + len, y + rh);
    ctx.moveTo(x + rw - len, y + rh); ctx.lineTo(x + rw, y + rh); ctx.lineTo(x + rw, y + rh - len);
    ctx.stroke(); ctx.lineWidth = 1;
  }

  // Millimeter Ruler on Left Edge
  ctx.fillStyle = '#55726c'; ctx.font = '10px monospace';
  for (let tick = 0; tick <= 4; tick++) {
    const ly = y + tick * (rh / 4);
    ctx.fillRect(28, ly, 10, 1);
    ctx.fillText(String(tick * 170).padStart(3, '0'), 2, ly + 4);
  }
  ctx.fillText('MM', 6, y + rh + 14);

  // 4. Right Production Telemetry Card (X: 356, Y: 38, W: 268, H: 300)
  const tx = 356, ty = 38, tw = 268, th = 300;
  ctx.fillStyle = '#131c20'; ctx.fillRect(tx, ty, tw, th);
  ctx.strokeStyle = '#23343a'; ctx.strokeRect(tx + .5, ty + .5, tw, th);

  // Telemetry: Header
  ctx.fillStyle = '#6f8b85'; ctx.font = 'bold 10px monospace';
  const opinion = rev ? clipOpinion(rev.result) : '';
  ctx.fillText(opinion ? 'LE CNN HÉSITE' : rev ? 'TÉLÉMÉTRIE POSTE DE CONTRÔLE' : 'CLASSIFICATION DES DÉFAUTS', tx + 12, ty + 18);

  // Telemetry: Class & Diagnosis
  const isPass = res?.disposition === 'pass';
  const isReject = res?.disposition === 'reject';

  ctx.font = 'bold 15px sans-serif';
  if (!res) {
    ctx.fillStyle = '#7a9690';
    ctx.fillText(cap ? 'Analyse...' : 'En attente', tx + 12, ty + 42);
  } else {
    ctx.fillStyle = isPass ? '#52e396' : res.disposition === 'review' ? '#ffd166' : '#ff6b64';
    ctx.fillText(describe(res).toUpperCase(), tx + 12, ty + 42, tw - 24);
  }

  const targetId = rev ? rev.id : (cap ? cap.plate.id : null);
  ctx.fillStyle = '#75908a'; ctx.font = '10px monospace';
  ctx.fillText(`Cible : Tôle #${targetId !== null ? digits(targetId, 3) : '---'}${rev ? ' [ARRÊT]' : ''}`, tx + 12, ty + 58);

  // Divider
  ctx.strokeStyle = '#223238'; ctx.beginPath(); ctx.moveTo(tx + 12, ty + 68); ctx.lineTo(tx + tw - 12, ty + 68); ctx.stroke();

  // Telemetry: Calibrated Confidence
  ctx.fillStyle = '#83a09a'; ctx.font = 'bold 10px monospace';
  ctx.fillText('INDICE DE CONFIANCE CALIBRÉ', tx + 12, ty + 84);

  const conf = res?.confidence ?? 0;
  const judged = Boolean(res) && res.confidence !== null;
  ctx.fillStyle = conf >= TAU_GATE ? '#52e396' : '#ffd166';
  ctx.font = 'bold 18px monospace';
  ctx.fillText(judged ? `${(conf * 100).toFixed(2)}%` : '--.--%', tx + 12, ty + 106);

  // Meter bar
  ctx.fillStyle = '#1c292f'; ctx.fillRect(tx + 12, ty + 114, tw - 24, 6);
  ctx.fillStyle = conf >= TAU_GATE ? '#52e396' : '#ffd166';
  ctx.fillRect(tx + 12, ty + 114, Math.max(0, Math.min(tw - 24, (tw - 24) * conf)), 6);
  ctx.fillStyle = '#5d7872'; ctx.font = '9px monospace';
  ctx.fillText(`Tri automatique à partir de ${tauText}`, tx + 12, ty + 132);

  // Telemetry: Inference Latency
  ctx.fillStyle = '#83a09a'; ctx.font = 'bold 10px monospace';
  ctx.fillText('LATENCE D\'INFÉRENCE', tx + 12, ty + 152);
  const lat = res?.latency ?? null;
  ctx.fillStyle = '#e5ece9'; ctx.font = 'bold 14px monospace';
  ctx.fillText(lat === null ? '-- ms' : `${Math.round(lat)} ms`, tx + 12, ty + 172);
  ctx.fillStyle = lat === null ? '#ffd166' : '#52e396'; ctx.font = '9px monospace';
  if (judged) ctx.fillText(lat === null ? 'Résultat pré-calculé' : 'Mesurée sur le serveur', tx + 78, ty + 172);

  // Telemetry: Defect Attribution
  ctx.fillStyle = '#83a09a'; ctx.font = 'bold 10px monospace';
  ctx.fillText(opinion ? 'DEUXIÈME AVIS : CLIP' : 'CARTE D\'ATTRIBUTION (XAI)', tx + 12, ty + 194);
  ctx.fillStyle = '#ffd166'; ctx.font = '11px monospace';
  ctx.fillText(opinion || (res?.heatmap?.method ?? 'Aucune'), tx + 12, ty + 210, tw - 24);

  // Routing Annunciator Banner
  const by = ty + 224, bw = tw - 24, bh = 54;
  if (rev) {
    ctx.fillStyle = '#2f2715'; ctx.fillRect(tx + 12, by, bw, bh);
    ctx.strokeStyle = '#7c662f'; ctx.strokeRect(tx + 12, by, bw, bh);
    ctx.fillStyle = '#ffd166'; ctx.font = 'bold 12px monospace';
    ctx.fillText('■ VALIDATION OPÉRATEUR', tx + 20, by + 22);
    ctx.fillStyle = '#dfd3a6'; ctx.font = '10px monospace';
    ctx.fillText(clipDisagrees(rev.result) ? '[A] Valider / [R] CNN / [C] CLIP' : 'Action requise : [A] Valider / [R] Éjecter', tx + 20, by + 40);
  } else if (!res) {
    ctx.fillStyle = '#1a2428'; ctx.fillRect(tx + 12, by, bw, bh);
    ctx.strokeStyle = '#28383f'; ctx.strokeRect(tx + 12, by, bw, bh);
    ctx.fillStyle = '#67867e'; ctx.font = 'bold 11px monospace'; ctx.textAlign = 'center';
    ctx.fillText('EN ATTENTE DÉFILEMENT', tx + tw / 2, by + 32); ctx.textAlign = 'left';
  } else if (isPass) {
    ctx.fillStyle = '#122c21'; ctx.fillRect(tx + 12, by, bw, bh);
    ctx.strokeStyle = '#2d6d4f'; ctx.strokeRect(tx + 12, by, bw, bh);
    ctx.fillStyle = '#52e396'; ctx.font = 'bold 12px monospace';
    ctx.fillText(res.source === 'reference' ? '● PLAQUE TÉMOIN' : '● VALIDÉE', tx + 20, by + 22);
    ctx.fillStyle = '#a6dfc4'; ctx.font = '10px monospace';
    ctx.fillText('Évacuation en bout de ligne', tx + 20, by + 40);
  } else if (isReject) {
    ctx.fillStyle = '#2f1515'; ctx.fillRect(tx + 12, by, bw, bh);
    ctx.strokeStyle = '#7c2f2f'; ctx.strokeRect(tx + 12, by, bw, bh);
    ctx.fillStyle = '#ff6b64'; ctx.font = 'bold 12px monospace';
    ctx.fillText(`▲ DÉFAUT : BAIE ${targetPlate.targetBay?.slice(-1) ?? 3}`, tx + 20, by + 22);
    ctx.fillStyle = '#dfa6a6'; ctx.font = '10px monospace';
    ctx.fillText(BAYS[targetPlate.targetBay ?? 'bay3'].name.split(' : ')[1], tx + 20, by + 40);
  }

  // 5. Bottom Telemetry Bar
  ctx.fillStyle = '#4e6b65'; ctx.font = '10px monospace';
  ctx.fillText(`CODEUR: ${G.encoderPpr} imp/tr | DIV: ÷${G.pulseDivider} | CHAMP: ${(G.fov * 1000).toFixed(0)}mm | ANGLE: 26° RASANT`, 16, h - 10);
}

function paintMonitor(viewer) {
  paintCameraView(viewer);
  paintHmiScreen(viewer);
}

export function mount() {
  const served = location.protocol.startsWith('http');
  const bridge = new ModelBridge(served ? `${location.origin}/predict` : '');
  const listeners = new AbortController();
  const { signal } = listeners;
  let lastDecisionKey = '', lastLogSignature = '', lastCaptureSignature = '', lastUpdate = -Infinity;

  function onView(name) {
    const [title, subtitle] = viewCopy[name];
    text('cellTitle', title); text('viewText', subtitle);
    buttons.forEach((btn) => btn.setAttribute('aria-pressed', String(btn.dataset.view === name)));
  }

  function onFrame(viewer, force = false) {
    if (!force && performance.now() - lastUpdate < 80) return;
    lastUpdate = performance.now();
    const m = viewer.machine;
    const cap = m.scan;
    const mode = $('modeIndicator');
    mode.classList.toggle('external', bridge.status === 'live');
    if (mode.lastElementChild.textContent !== bridge.mode) mode.lastElementChild.textContent = bridge.mode;
    text('playStatus', viewer.playing ? 'En service' : 'En pause');
    $('play').setAttribute('aria-label', viewer.playing ? 'Suspendre l\'animation' : 'Reprendre l\'animation');
    $('playIcon').setAttribute('href', viewer.playing ? '#i-pause' : '#i-play');
    const seconds = digits(Math.floor(m.time % 60));
    text('simTime', `${digits(Math.floor(m.time / 60))}:${seconds}.${Math.floor((m.time % 1) * 10)}`);
    text('encoderCount', number.format(m.count));
    const stateStr = m.note || (!m.moving ? 'Lot terminé' : m.speed > .01 ? 'Convoyage' : 'Prêt');
    text('lineState', stateStr.toUpperCase());
    $('lineState').classList.toggle('hold', Boolean(m.note));
    const activePlate = m.review || cap?.plate;
    text('scanStatus', m.review ? 'ARRÊT CONTRÔLE' : (cap ? (cap.complete ? cap.plate.result ? 'INSPECTÉ' : 'EN COURS' : 'BALAYAGE') : m.eye ? 'DÉTECTION' : 'ARMÉ'));
    $('scanStatus').classList.toggle('scanning', Boolean(!m.review && cap && !cap.complete));
    $('scanStatus').classList.toggle('hold', Boolean(m.review));
    text('scanFrame', activePlate ? `TÔLE #${digits(activePlate.id, 3)}` : 'AUCUNE TÔLE');
    text('scanProgress', m.review ? 'LIGNE ARRÊTÉE' : (cap ? `${number.format(cap.lines)} LIGNES${cap.plate.result?.heatmap ? ' / XAI' : ''}` : 'ROI 224 × 224'));
    $('scanProgress').title = cap?.plate.result?.heatmap?.method || `Résolution codeur ${(LINE_PITCH * 1000).toFixed(3)} mm / ligne`;
    const sig = `${viewer.machine.runId}:${m.review ? `rev-${m.review.id}` : (cap ? `${cap.id}/${viewer.raster.rows}/${cap.plate.result?.source ?? ''}` : 'none')}`;
    const changed = sig !== lastCaptureSignature;
    if (force || changed) {
      lastCaptureSignature = sig;
      paintMonitor(viewer);
      // Only on a real change: a paused frame is always forced, so marking it dirty would redraw forever.
      if (changed) viewer.markHmiDirty();
    }

    text('passCount', digits(m.output.pass.length));
    text('countRework', digits(m.output.rework.length));
    text('countTooling', digits(m.output.tooling.length));
    text('rejectCount', digits(m.output.scrap.length));
    text('totalCaptures', digits(m.log.length));
    const hasReview = Boolean(m.review);
    if ($('reviewActions')) $('reviewActions').hidden = !hasReview;
    const disagreement = hasReview && clipDisagrees(m.review.result);
    if ($('routeReject')) {
      $('routeReject').hidden = !hasReview;
      if (hasReview) $('routeReject').textContent = disagreement ? 'Suivre le CNN (R)' : `Éjecter la tôle #${digits(m.review.id, 3)} (R)`;
    }
    if ($('routeClip')) $('routeClip').hidden = !disagreement;
    if ($('routePass')) {
      $('routePass').hidden = !hasReview;
      if (hasReview) $('routePass').textContent = `Valider la tôle #${digits(m.review.id, 3)} (A)`;
    }
    const latest = m.review ?? m.log[0]?.item;
    const decisionKey = latest ? `${m.runId}:${latest.id}:${latest.route}:${hasReview}` : 'empty';
    if (force || decisionKey !== lastDecisionKey) {
      lastDecisionKey = decisionKey;
      const [kind, label] = latest ? outcome(latest) : ['', 'EN ATTENTE'];
      text('resultId', latest ? `DÉCISION / #${digits(latest.id, 3)}` : 'DERNIÈRE DÉCISION');
      text('resultBadge', label);
      $('resultBadge').className = `result-badge ${kind}`;
      const opinion = hasReview ? clipOpinion(latest.result) : '';
      text('resultTitle', !latest ? 'En attente du premier passage' : `${opinion ? 'Le CNN hésite : ' : ''}${describe(latest.result)}`);
      $('clipOpinion').hidden = !opinion;
      text('clipClass', opinion);
      text('clipAgreement', disagreement ? 'CLIP n\'est pas d\'accord avec le CNN : à vous de choisir.' : 'CLIP est d\'accord avec le CNN.');
      text('resultSource', !latest ? 'La première tôle arrive sous la caméra.'
        : hasReview ? reviewReason(latest.result) : details(latest.result, latest));
    }

    const logSig = m.log.slice(0, 5).map(({ item }) => `${item.id}:${item.route}`).join('|');
    if (force || logSig !== lastLogSignature) {
      lastLogSignature = logSig;
      if (m.log.length === 0) {
        const item = document.createElement('li'); item.className = 'empty-event'; item.textContent = 'Les contrôles terminés s\'afficheront ici.';
        $('eventList').replaceChildren(item);
      } else {
        const rows = m.log.slice(0, 5).map(({ item }) => {
          const li = document.createElement('li'), id = document.createElement('span'), name = document.createElement('span'), badge = document.createElement('span'), [kind, label] = outcome(item);
          id.className = 'event-num'; id.textContent = `#${digits(item.id, 3)}`;
          name.className = 'event-title'; name.textContent = describe(item.result);
          badge.className = `event-disposition ${kind}`; badge.textContent = label;
          li.append(id, name, badge); return li;
        });
        $('eventList').replaceChildren(...rows);
      }
    }
  }

  let viewer;
  const loadFailed = (message) => {
    $('boot').className = 'boot error'; $('boot').hidden = false;
    text('bootMessage', message);
  };
  try {
    viewer = new Viewer($('viewport'), document.querySelectorAll('[data-mark]'), bridge, onFrame, onView);
  } catch (error) {
    loadFailed('La scène 3D nécessite un navigateur compatible WebGL 2 avec accélération matérielle active.');
    console.error('Initialisation du visualiseur 3D échouée', error);
    return;
  }
  $('viewport').addEventListener('viewercontextlost', () => loadFailed('Contexte WebGL perdu. Rechargez la page pour réinitialiser la cellule.'), { signal });
  requestAnimationFrame(() => { $('boot').classList.add('ready'); setTimeout(() => { if (!$('boot').classList.contains('error')) $('boot').hidden = true; }, 420); });

  const refresh = () => onFrame(viewer, true);
  document.querySelectorAll('[data-view]').forEach((el) => el.addEventListener('click', () => viewer.changeView(el.dataset.view), { signal }));
  $('play').addEventListener('click', () => { viewer.togglePlay(); refresh(); }, { signal });
  $('step').addEventListener('click', () => viewer.step(), { signal });
  $('reset').addEventListener('click', () => { viewer.reset(); text('stockNote', 'Échantillons réels du jeu d\'essai NEU-CLS.'); }, { signal });
  $('routeReject')?.addEventListener('click', () => { viewer.machine.routeToReject(); refresh(); }, { signal });
  $('routeClip')?.addEventListener('click', () => { viewer.machine.followClip(); refresh(); }, { signal });
  $('routePass')?.addEventListener('click', () => { viewer.machine.routeToPass(); refresh(); }, { signal });
  const speed = $('speed');
  function setSpeed() {
    const v = Number(speed.value);
    viewer.machine.targetSpeed = v;
    $('speedValue').firstChild.textContent = `${v.toFixed(2)} `;
    speed.style.setProperty('--fill', `${(v - Number(speed.min)) / (Number(speed.max) - Number(speed.min)) * 100}%`);
  }
  speed.addEventListener('input', setSpeed, { signal });
  setSpeed();
  const updateProjectionUI = () => {
    const isPersp = viewer.projection === 'perspective';
    const btn = $('toggleProjection');
    if (btn) {
      btn.setAttribute('aria-pressed', String(isPersp));
      btn.title = isPersp ? 'Vue : Perspective 3D (Touche P pour vue axonométrique CAD)' : 'Vue : Axonométrique CAD (Touche P pour perspective 3D)';
    }
  };
  $('toggleLabels').addEventListener('click', (e) => { viewer.labels = !viewer.labels; e.currentTarget.setAttribute('aria-pressed', String(viewer.labels)); viewer.invalidate(); }, { signal });
  $('toggleProjection')?.addEventListener('click', () => {
    viewer.toggleProjection();
    updateProjectionUI();
    refresh();
  }, { signal });
  $('toggleRoutes').addEventListener('change', (e) => { viewer.cell.showRoutes(e.target.checked); $('routesLegend').hidden = !e.target.checked; viewer.invalidate(); }, { signal });
  $('toggleOptics').addEventListener('change', (e) => { viewer.diagrams = e.target.checked; viewer.invalidate(); }, { signal });
  $('enqueue').addEventListener('click', () => {
    const code = $('sampleClass').value;
    text('stockNote', viewer.machine.queue(code) ? `Prochaine tôle modifiée : ${CLASSES[code]}.` : 'Aucune tôle disponible. Réinitialiser le lot pour recharger le stock.');
    viewer.invalidate();
  }, { signal });

  const tabs = [$('scanTab'), $('machineTab')];
  const selectTab = (active) => tabs.forEach((tab) => {
    const selected = active === tab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    $(tab.getAttribute('aria-controls')).hidden = !selected;
  });
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => selectTab(tab), { signal });
    tab.addEventListener('keydown', (e) => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
      const next = tabs[e.key === 'Home' ? 0 : e.key === 'End' ? 1 : 1 - i];
      e.preventDefault(); selectTab(next); next.focus();
    }, { signal });
  });

  const stage = $('stage');
  const updateFullscreen = () => $('fullscreen').setAttribute('aria-pressed', String(document.fullscreenElement === stage || stage.classList.contains('expanded')));
  $('fullscreen').addEventListener('click', async () => {
    try {
      if (document.fullscreenElement === stage) await document.exitFullscreen();
      else if (stage.classList.contains('expanded') || !stage.requestFullscreen || !document.fullscreenEnabled) stage.classList.toggle('expanded');
      else await stage.requestFullscreen();
    } catch { stage.classList.toggle('expanded'); }
    updateFullscreen();
  }, { signal });
  document.addEventListener('fullscreenchange', updateFullscreen, { signal });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && stage.classList.contains('expanded')) { stage.classList.remove('expanded'); updateFullscreen(); }
    if (e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || e.target.closest?.('input,select,textarea,[contenteditable]')) return;
    if (e.code === 'Space' && !e.target.closest?.('button')) { e.preventDefault(); viewer.togglePlay(); refresh(); }
    if (e.key === '.') viewer.step();
    if (e.key.toLowerCase() === 'p') { viewer.toggleProjection(); updateProjectionUI(); refresh(); }
    if (viewer.machine.review) {
      const key = e.key.toLowerCase();
      if (key === 'c' && clipDisagrees(viewer.machine.review.result)) { viewer.machine.followClip(); refresh(); }
      else if (key === 'r') { viewer.machine.routeToReject(); refresh(); }
      else if (key === 'a') { viewer.machine.routeToPass(); refresh(); }
    }
    if (/^[1-9]$/.test(e.key)) viewer.changeView(buttons[Number(e.key) - 1].dataset.view);
  }, { signal });

  const dispose = () => {
    listeners.abort();
    viewer.dispose();
    delete window.TrustVision;
  };
  // A page kept in memory for the Back button must stay alive.
  window.addEventListener('pagehide', (event) => { if (!event.persisted) dispose(); }, { signal });

  window.TrustVision = {
    get bridge() { return bridge; },
    dispose,
    queueSample(code) { const queued = viewer.machine.queue(code); viewer.invalidate(); return queued; },
    routeToPass() { const ok = viewer.machine.routeToPass(); refresh(); return ok; },
    routeToReject() { const ok = viewer.machine.routeToReject(); refresh(); return ok; },
    setProjection(mode) { const p = viewer.setProjection(mode); updateProjectionUI(); return p; },
    toggleProjection() { const p = viewer.toggleProjection(); updateProjectionUI(); return p; },
    setCamera(pos, target) {
      viewer.camera.position.set(...pos);
      viewer.orbit.target.set(...target);
      viewer.orbit.update();
      viewer.invalidate();
    },
    get viewer() { return viewer; },
    state() {
      const { machine: m } = viewer;
      return { runId: m.runId, time: m.time, speed: m.speed, encoderCount: m.count, phase: m.note, view: viewer.view,
        loaderPhase: m.head.phase, pusherPhase: m.actuator.phase, stroke: m.actuator.stroke,
        captures: m.log.length, lastResult: m.lastResult && structuredClone(m.lastResult),
        passed: m.output.pass.length, rejected: m.output.reject.length };
    },
  };
  return dispose;
}
