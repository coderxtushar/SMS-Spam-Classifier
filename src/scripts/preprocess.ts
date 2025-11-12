import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { preprocessText, PreprocessOptions } from '../features/preprocessor';

// paths
const IN = path.join(__dirname, '..', '..', 'data', 'sms_spam.csv');
const OUT = path.join(__dirname, '..', '..', 'data', 'processed.csv');

async function main() {
  try {
    const csvRaw = (await fs.readFile(IN, 'utf8')).toString();
    // try parse with header, fallback to TSV-like with no header
    let records: any[] = [];
    try {
      // be more tolerant to malformed quoting and extra columns
      records = parse(csvRaw, {
        columns: true,
        skip_empty_lines: true,
        relax_quotes: true,
        relax_column_count: true,
        trim: true,
      });
    } catch (err) {
      // fallback: robust line-based parse — split on first comma (label,text)
      const lines = csvRaw.split(/\r?\n/);
      // detect and drop header if present
      if (lines.length && /^\s*label\s*(,|$)/i.test(lines[0])) lines.shift();
      const parsed: any[] = [];
      for (const ln of lines) {
        if (!ln || /^\s*$/.test(ln)) continue;
        // remove trailing commas that are not part of the text
        const line = ln.replace(/,+\s*$/, '');
        const idx = line.indexOf(',');
        if (idx === -1) {
          // no comma found, skip
          continue;
        }
        const label = line.slice(0, idx).trim();
        let text = line.slice(idx + 1).trim();
        // strip surrounding quotes if present and unescape double-quotes
        if (text.startsWith('"') && text.endsWith('"')) {
          text = text.slice(1, -1).replace(/""/g, '"');
        }
        // Sometimes the CSV contains extra columns after the main text separated by commas
        // If there are leftover columns (e.g. commas at end), try to join them back
        // (handled above by trimming trailing commas). Push parsed record.
        parsed.push({ label, text });
      }
      records = parsed;
    }

    if (!Array.isArray(records) || records.length === 0) {
      console.error('No records parsed. Check data/sms_spam.csv');
      process.exit(1);
    }

    // choose options (experiment later in CV/training)
    const opts: PreprocessOptions = {
      lowercase: true,
      replaceUrls: true,
      replaceEmails: true,
      replaceNumbers: true,
      collapsePunct: true,
      stripPunct: false,
      removeStopwords: false,
      ngramRange: [1, 2],
      minTokenLen: 1,
    };

    // produce output rows: label, original_text, normalized_text, tokens_joined
    const outRows = [];
    outRows.push(['label', 'text', 'normalized', 'tokens'].join(','));

    for (const r of records) {
      const label = (r.label || r.Label || r.LABEL || '').toString().trim();
      const text = (r.text || r.Text || r.TEXT || r[1] || r[0] || '').toString();
      const { normalized, tokens } = preprocessText(text, opts);
      // escape quotes and commas in original text for CSV safety
      const safeText = `"${text.replace(/"/g, '""')}"`;
      const safeNorm = `"${normalized.replace(/"/g, '""')}"`;
      const safeTokens = `"${tokens.join(' ').replace(/"/g, '""')}"`;
      outRows.push([label, safeText, safeNorm, safeTokens].join(','));
    }

    await fs.writeFile(OUT, outRows.join('\n'), 'utf8');
    console.log('Wrote processed data to', OUT);
    console.log('Rows:', outRows.length - 1);
  } catch (err) {
    console.error('Preprocess failed:', err);
    process.exit(1);
  }
}

main();
