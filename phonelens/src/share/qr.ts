import qrcode from 'qrcode-generator';

/** A QR code as an inline SVG (one path, crisp at any size, with the quiet zone readers need). */
export function qrSvg(text: string, label = 'QR code'): string {
  const qr = qrcode(0, 'M');
  qr.addData(text);
  qr.make();
  const n = qr.getModuleCount();
  const q = 3; // quiet zone, in modules
  let d = '';
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      if (!qr.isDark(r, c)) continue;
      let run = 1; // merge horizontal runs into one rectangle
      while (c + run < n && qr.isDark(r, c + run)) run++;
      d += `M${c + q} ${r + q}h${run}v1h-${run}z`;
      c += run - 1;
    }
  const s = n + 2 * q;
  return `<svg viewBox="0 0 ${s} ${s}" shape-rendering="crispEdges" role="img" aria-label="${label}"><rect width="${s}" height="${s}" fill="#fff"/><path d="${d}" fill="#2a2342"/></svg>`;
}
