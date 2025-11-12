export function normalizeText(s: string): string {
  return s.trim().toLowerCase();
}

export function simpleTokenize(text: string): string[] {
  // split on non-alphanumeric, keep emojis/pairs? for now keep only a-z0-9 tokens
  return text
    .split(/[^a-z0-9]+/i)
    .map((t) => t.toLowerCase().trim())
    .filter(Boolean);
}

export function makeNgrams(tokens: string[], ngramRange: [number, number] = [1, 1]): string[] {
  const [minN, maxN] = ngramRange;
  const out: string[] = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      out.push(tokens.slice(i, i + n).join('_'));
    }
  }
  return out;
}
