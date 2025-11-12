import _ from 'lodash';

export type PreprocessOptions = {
  lowercase?: boolean; // lowercase text
  replaceUrls?: boolean; // replace URLs with <URL>
  replaceEmails?: boolean; // replace email addresses with <EMAIL>
  replaceNumbers?: boolean; // replace number sequences with <NUM>
  collapsePunct?: boolean; // collapse repeated punctuation (e.g., "!!!" -> "!")
  stripPunct?: boolean; // remove punctuation around tokens
  removeStopwords?: boolean; // whether to filter stopwords
  stopwords?: Set<string>; // custom stopwords
  minTokenLen?: number; // drop tokens shorter than this
  ngramRange?: [number, number]; // build unigrams/bigrams etc.
};

export const defaultOptions: PreprocessOptions = {
  lowercase: true,
  replaceUrls: true,
  replaceEmails: true,
  replaceNumbers: true,
  collapsePunct: true,
  stripPunct: false,
  removeStopwords: false,
  stopwords: defaultStopwords(),
  minTokenLen: 1,
  ngramRange: [1, 2],
};

export function defaultStopwords(): Set<string> {
  const arr = [
    'the',
    'a',
    'an',
    'and',
    'or',
    'in',
    'on',
    'at',
    'for',
    'to',
    'is',
    'it',
    'of',
    'i',
    'you',
    'we',
    'he',
    'she',
    'they',
    'that',
  ];
  return new Set(arr);
}

export function preprocessText(
  raw: string,
  opts: PreprocessOptions = {}
): { normalized: string; tokens: string[] } {
  const o: PreprocessOptions = { ...defaultOptions, ...opts };
  let s = raw;

  // 1. normalize whitespace
  s = s.replace(/\r\n/g, '\n').replace(/\s+/g, ' ').trim();

  // 2. optionally replace URLs with token <URL>
  if (o.replaceUrls) {
    // crude URL regex is fine for tokenization: matches http(s) or www.
    s = s.replace(/https?:\/\/\S+|www\.\S+/gi, ' <URL> ');
  }

  // 3. replace emails
  if (o.replaceEmails) {
    s = s.replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, ' <EMAIL> ');
  }

  // 4. replace numbers sequences with <NUM>
  if (o.replaceNumbers) {
    s = s.replace(/\b\d+([.,]\d+)*\b/g, ' <NUM> ');
  }

  // 5. collapse repeated punctuation (e.g., !!! -> !)
  if (o.collapsePunct) {
    s = s.replace(/([!?.,;:])\1+/g, '$1');
  }

  // 6. lowercase
  if (o.lowercase) s = s.toLowerCase();

  // 7. basic tokenization: split on spaces and punctuation. Keep <URL>, <EMAIL>, <NUM> as tokens.
  // We'll extract tokens that are alphanumeric and tokens that are <WORD> placeholders.
  const rawTokens = s
    .split(/[\s]+/)
    .map((t) => t.trim())
    .filter(Boolean);

  // Clean tokens: remove leading/trailing punctuation if configured
  const cleanedTokens = rawTokens
    .map((tok) => {
      if (o.stripPunct) {
        return tok.replace(/^[^a-z0-9<>_]+|[^a-z0-9<>_]+$/gi, '');
      }
      return tok;
    })
    .filter(Boolean);

  // 8. optionally remove stopwords and tokens shorter than min length
  const filtered = cleanedTokens.filter((tok) => {
    if (tok.length < (o.minTokenLen || 1)) return false;
    if (o.removeStopwords && o.stopwords && o.stopwords.has(tok)) return false;
    return true;
  });

  // 9. optionally produce ngrams (unigrams+bigrams for report/feature experiments)
  // Make ngrams from alphanumeric tokens only; preserve placeholders like <URL>
  const alnumTokens = filtered.map((t) => t);
  const ngramRange = o.ngramRange || [1, 1];
  const ngrams: string[] = [];
  for (let n = ngramRange[0]; n <= ngramRange[1]; n++) {
    for (let i = 0; i + n <= alnumTokens.length; i++) {
      ngrams.push(alnumTokens.slice(i, i + n).join('_'));
    }
  }

  const normalized = s;
  return { normalized, tokens: ngrams };
}
