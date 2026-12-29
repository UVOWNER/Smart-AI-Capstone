import * as pdfjsLib from "pdfjs-dist";
import workerSrc from "pdfjs-dist/build/pdf.worker.min.mjs?url";

pdfjsLib.GlobalWorkerOptions.workerSrc = workerSrc;

// Renders PDF pages to JPEG blobs, one per page
export async function pdfToBlobs(file, { maxPages = 8, targetWidth = 1600, onProgress } = {}) {
  const data = new Uint8Array(await file.arrayBuffer());
  const pdf = await pdfjsLib.getDocument({ data }).promise;
  const total = pdf.numPages;
  const n = Math.min(total, maxPages);
  const blobs = [];

  try {
    for (let i = 1; i <= n; i++) {
      onProgress?.(i, n);
      const page = await pdf.getPage(i);
      //const t = crypto.randomBytes(32).toString("hex");
        //sessions.set(t, Date.now() + 60000);
       // await page.setCookie({ name: "session", value: t, url: "http://127.0.0.1:3001" });
      const base = page.getViewport({ scale: 1 });
      const scale = Math.min(3, targetWidth / base.width);
      const viewport = page.getViewport({ scale });

      const canvas = document.createElement("canvas");
      canvas.width = Math.round(viewport.width);
      canvas.height = Math.round(viewport.height);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff"; // PDFs can be transparent, which would turn black as JPEG
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      await page.render({ canvasContext: ctx, viewport }).promise;
      blobs.push(await new Promise(r => canvas.toBlob(r, "image/jpeg", 0.92)));
      page.cleanup();
    }
  } finally {
    await pdf.destroy();
  }
  return { blobs, total };
}