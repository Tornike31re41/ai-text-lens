// Splits text into sentences, keeping the exact original characters so the
// side panel can show the text back with each sentence highlighted.

const MIN_WORDS = 4; // fragments shorter than this ("Hi.", "1.") are merged into a neighbour

export function countWords(text) {
  const m = text.trim().match(/\S+/g);
  return m ? m.length : 0;
}

/**
 * Returns [{ text, start, end }] covering the whole input, in order.
 * `text` includes trailing whitespace, so joining all parts gives the input back.
 */
export function splitSentences(text) {
  const parts = [];
  if (typeof Intl !== "undefined" && Intl.Segmenter) {
    const seg = new Intl.Segmenter("en", { granularity: "sentence" });
    for (const s of seg.segment(text)) parts.push({ text: s.segment, start: s.index, end: s.index + s.segment.length });
  } else {
    const re = /[^.!?\n]+(?:[.!?]+|\n+|$)\s*/g;
    let m;
    while ((m = re.exec(text)) && m[0]) parts.push({ text: m[0], start: m.index, end: m.index + m[0].length });
  }

  // Line breaks also end a sentence (headings, list items).
  const lines = [];
  for (const p of parts) {
    let offset = 0;
    for (const piece of p.text.split(/(?<=\n)/)) {
      lines.push({ text: piece, start: p.start + offset, end: p.start + offset + piece.length });
      offset += piece.length;
    }
  }

  const merged = [];
  for (const p of lines) {
    const prev = merged[merged.length - 1];
    if (prev && (countWords(p.text) < MIN_WORDS || countWords(prev.text) < MIN_WORDS) && !/\n\s*$/.test(prev.text)) {
      prev.text += p.text;
      prev.end = p.end;
    } else {
      merged.push({ ...p });
    }
  }
  return merged;
}

/** Share of letters that are basic Latin: a rough "is this English-like?" check. */
export function latinShare(text) {
  const letters = text.match(/\p{L}/gu) || [];
  if (!letters.length) return 1;
  const latin = letters.filter((c) => /[A-Za-z]/.test(c)).length;
  return latin / letters.length;
}
