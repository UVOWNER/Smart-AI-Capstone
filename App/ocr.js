import Tesseract from 'tesseract.js';
import { ai } from './ai.js';
let vision = null;
async function getVision() {
  if (vision !== null) return vision;
  try { const { ImageAnnotatorClient } = await import('@google-cloud/vision'); vision = new ImageAnnotatorClient(); }
  catch { vision = false; }
  return vision;
}
export async function ocrImage(buf) {
  const t = await Tesseract.recognize(buf, 'eng');
  let text = t.data.text, conf = t.data.confidence, engine = 'tesseract';
  const min = +process.env.OCR_MIN_CONF || 75;
  if (conf < min && process.env.GOOGLE_APPLICATION_CREDENTIALS) {
    try {
      const v = await getVision();
      if (v) { const [res] = await v.documentTextDetection({ image: { content: buf } });
        const vt = res.fullTextAnnotation?.text; if (vt) { text = vt; engine = 'google-vision'; } }
    } catch (e) { console.warn('Vision failed:', e.message); }
  }
  return { text: text.trim(), conf: Math.round(conf), engine };
}
export async function cleanText(raw) {
  if (!raw) return raw;
  try {
    return await ai('You fix OCR errors only: broken words, wrong characters, spacing, line breaks inside sentences. Never add, remove or summarize content. Keep the language. Return only the corrected text.',
      [{ role: 'user', content: raw }], null, 4000);
  } catch (e) { console.warn('AI clean failed:', e.message); return raw; }
}

import { execFile } from 'child_process';
import { promisify } from 'util';
import fs from 'fs'; import os from 'os'; import path from 'path';
// Scanned PDFs: needs poppler-utils (pdftoppm) installed on the server
export async function scanPdf(buf) {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'pdf-')); fs.writeFileSync(d + '/in.pdf', buf);
  try {
    await promisify(execFile)('pdftoppm', ['-r', '150', '-png', '-l', '10', d + '/in.pdf', d + '/p']);
    const out = [];
    for (const f of fs.readdirSync(d).filter(x => x.endsWith('.png')).sort()) out.push((await ocrImage(fs.readFileSync(d + '/' + f))).text);
    return out.join('\n\n');
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
}

import pdf from 'pdf-parse';
export async function extractText(f) {
  if (f.mimetype === 'application/pdf') { const t = (await pdf(f.buffer)).text.trim(); return t || scanPdf(f.buffer); }
  if (f.mimetype.startsWith('text/')) return f.buffer.toString('utf8');
  return (await ocrImage(f.buffer)).text;
}
