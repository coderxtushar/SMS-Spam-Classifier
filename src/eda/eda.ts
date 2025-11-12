import fs from 'fs/promises';
import path from 'path';
import { parse } from 'csv-parse/sync';
import { simpleTokenize, makeNgrams } from '../features/tokenizer';
import _ from 'lodash';

type Row = { label: string; text: string };

const DATA_PATH = path.join(__dirname, '..', '..', 'data', 'sms_spam.csv');
const OUT_PATH = path.join(__dirname, '..', '..', 'eda', 'report.json');

function percentile(arr: number[], p: number) {
  if (arr.length === 0) return 0;
  const sorted = arr.slice().sort((a, b) => a - b);
  const idx = (p / 100) * (sorted.length - 1);
  if (Number.isInteger(idx)) return sorted[idx];
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const weight = idx - lo;
  return sorted[lo] * (1 - weight) + sorted[hi] * weight;
}

async function main() {
  try {
    const input = (await fs.readFile(DATA_PATH, 'utf8')).toString();

    // Auto-detect delimiter: prefer comma, but handle tab files with header or no header
    // Use csv-parse/sync to parse. We expect header 'label,text' but be tolerant.
    let records: Row[] = [];
    try {
      // Use tolerant options: many rows in this dataset have inconsistent quoting
      // and extra trailing commas. `relax_quotes` and `relax_column_count` help
      // csv-parse accept those rows instead of throwing INVALID_OPENING_QUOTE.
      const parsed = parse(input, {
        columns: true,
        skip_empty_lines: true,
        trim: true,
        relax_quotes: true,
        relax_column_count: true,
      }) as any[];
      records = parsed.map((r) => ({
        label: (r.label || r.Label || r.LABEL || r[0]).toString().trim(),
        text: (r.text || r.Text || r.TEXT || r[1]).toString().trim(),
      }));
    } catch (err) {
      // If parsing still fails, attempt a robust fallback:
      // 1) try CSV with relaxed options but no header
      // 2) as a last resort, do a line-based cleaning: remove trailing commas and
      //    collapse repeated commas, then parse again.
      try {
        const parsed2 = parse(input, {
          columns: false,
          skip_empty_lines: true,
          trim: true,
          relax_quotes: true,
          relax_column_count: true,
        }) as any[];
        records = parsed2.map((r) => ({
          label: r[0].toString().trim(),
          text: r[1] ? r[1].toString().trim() : '',
        }));
      } catch (err2) {
        // last resort: pre-clean lines to remove trailing commas and stray empty cols
        const cleaned = input
          .split(/\r?\n/)
          .map((l) => l.replace(/,+\s*$/g, '')) // remove trailing commas
          .map((l) => l.replace(/,+/g, ',')) // collapse repeated commas
          .join('\n');
        const parsed3 = parse(cleaned, {
          columns: true,
          skip_empty_lines: true,
          trim: true,
          relax_quotes: true,
          relax_column_count: true,
        }) as any[];
        records = parsed3.map((r) => ({
          label: (r.label || r.Label || r.LABEL || r[0]).toString().trim(),
          text: (r.text || r.Text || r.TEXT || r[1]).toString().trim(),
        }));
      }
    }

    // Basic stats
    const N = records.length;
    const counts = _.countBy(records, (r) => r.label.toLowerCase());
    const numSpam = counts.spam || 0;
    const numHam = counts.ham || 0;

    // message lengths
    const lengthsChars = records.map((r) => r.text.length);
    const tokensList = records.map((r) => simpleTokenize(r.text));
    const lengthsTokens = tokensList.map((ts) => ts.length);

    // Top tokens overall and per class
    const globalFreq = new Map<string, number>();
    const classFreq = { spam: new Map<string, number>(), ham: new Map<string, number>() };

    const ngramRange: [number, number] = [1, 2]; // we'll compute unigrams + bigrams for insight
    for (let i = 0; i < records.length; i++) {
      const r = records[i];
      const label = r.label.toLowerCase() === 'spam' ? 'spam' : 'ham';
      const tokens = makeNgrams(tokensList[i], ngramRange);
      const seen = new Set<string>();
      for (const t of tokens) {
        globalFreq.set(t, (globalFreq.get(t) || 0) + 1);
        if (!seen.has(t)) {
          // doc frequency-ish
          const map = label === 'spam' ? classFreq.spam : classFreq.ham;
          map.set(t, (map.get(t) || 0) + 1);
          seen.add(t);
        }
      }
    }

    function topN(map: Map<string, number>, n = 20) {
      return Array.from(map.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, n)
        .map(([token, count]) => ({ token, count }));
    }

    const report = {
      dataset: path.basename(DATA_PATH),
      total_rows: N,
      counts: { spam: numSpam, ham: numHam },
      class_balance: { spam: numSpam / N || 0, ham: numHam / N || 0 },
      avg_len_chars: _.mean(lengthsChars) || 0,
      median_len_chars: percentile(lengthsChars, 50),
      avg_len_tokens: _.mean(lengthsTokens) || 0,
      median_len_tokens: percentile(lengthsTokens, 50),
      length_percentiles_chars: {
        p10: percentile(lengthsChars, 10),
        p25: percentile(lengthsChars, 25),
        p50: percentile(lengthsChars, 50),
        p75: percentile(lengthsChars, 75),
        p90: percentile(lengthsChars, 90),
      },
      top_tokens_overall: topN(globalFreq, 20),
      top_tokens_spam: topN(classFreq.spam, 20),
      top_tokens_ham: topN(classFreq.ham, 20),
      note: 'We do not store or print any raw messages; tokens are aggregated counts only.',
    };

    // Ensure output dir exists
    await fs.mkdir(path.dirname(OUT_PATH), { recursive: true });
    await fs.writeFile(OUT_PATH, JSON.stringify(report, null, 2), 'utf8');

    console.log('EDA complete. Wrote', OUT_PATH);
    console.log('Summary:');
    console.log(`  total_rows: ${report.total_rows}`);
    console.log(`  spam: ${report.counts.spam}  ham: ${report.counts.ham}`);
    console.log(
      `  avg_len_chars: ${report.avg_len_chars.toFixed(1)}  avg_len_tokens: ${report.avg_len_tokens.toFixed(2)}`
    );
    console.log(`  top token overall: ${report.top_tokens_overall[0]?.token ?? 'n/a'}`);
  } catch (err) {
    console.error('Failed to run EDA:', err);
    process.exit(1);
  }
}

main();
