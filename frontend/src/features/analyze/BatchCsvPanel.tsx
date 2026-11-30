import { useMemo, useRef, useState, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { useMutation } from '@tanstack/react-query';
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from '@tanstack/react-table';
import { motion } from 'motion/react';
import { AlertCircle, FileSpreadsheet, Loader2, Play, Upload } from 'lucide-react';
import { fraudSpotterApi, ApiError } from '@/services/api/client';
import { DEMO_BATCH_SAMPLE_CSV } from '@/data/authoritative-metrics';
import { useWorkspace } from '@/app/ArticleContext';
import { AFTER_HOURS_EASE, TactileButton } from '@/components/animation/MotionPrimitives';
import type { BatchArticleItem, BatchItemResult, DecisionCategory } from '@/types/api';

interface ParsedCsvRow extends BatchArticleItem {
  rowNum: number;
}

interface BatchTableRow {
  rowNum: number;
  title: string;
  body: string;
  decision: DecisionCategory;
  fakeProbability: number;
  reviewStatus: string;
  latencyMs: number;
}

function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

function parseCsvText(raw: string): ParsedCsvRow[] {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one article row.');
  }

  const headers = parseCsvLine(lines[0]).map((h) => h.toLowerCase());
  const titleIdx = headers.findIndex((h) => h === 'title' || h === 'headline');
  const bodyIdx = headers.findIndex(
    (h) => h === 'text' || h === 'body' || h === 'article',
  );
  const idIdx = headers.findIndex((h) => h === 'id');

  if (titleIdx === -1 && bodyIdx === -1) {
    throw new Error('CSV must contain a "title" (or "headline") or "text" (or "body") column.');
  }

  const rows: ParsedCsvRow[] = [];
  for (let i = 1; i < lines.length && rows.length < 50; i++) {
    const cols = parseCsvLine(lines[i]);
    const title = titleIdx >= 0 ? (cols[titleIdx] ?? '') : '';
    const body = bodyIdx >= 0 ? (cols[bodyIdx] ?? '') : '';
    const id = idIdx >= 0 ? cols[idIdx] : String(i).padStart(2, '0');
    if (title || body) {
      rows.push({ rowNum: i, id, title, body });
    }
  }

  if (rows.length === 0) {
    throw new Error('No valid non-empty article rows found in CSV.');
  }
  return rows;
}

const columnHelper = createColumnHelper<BatchTableRow>();

export function BatchCsvPanel() {
  const navigate = useNavigate();
  const { setTitle, setBody, setPrediction, setExplanation } = useWorkspace();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [fileName, setFileName] = useState<string>('editorial_queue_sample.csv');
  const [fileSizeLabel, setFileSizeLabel] = useState<string>('Sample ready');
  const [parsedRows, setParsedRows] = useState<ParsedCsvRow[]>(() =>
    parseCsvText(DEMO_BATCH_SAMPLE_CSV),
  );
  const [parseError, setParseError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const batchMutation = useMutation({
    mutationFn: (articles: BatchArticleItem[]) =>
      fraudSpotterApi.predictBatch({ articles }),
  });

  const handleFile = async (file: File) => {
    setParseError(null);
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setParseError('Please upload a valid .csv file.');
      return;
    }
    try {
      const content = await file.text();
      const rows = parseCsvText(content);
      setParsedRows(rows);
      setFileName(file.name);
      setFileSizeLabel(`${(file.size / 1024).toFixed(1)} KB`);
      batchMutation.reset();
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
    }
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void handleFile(file);
  };

  const tableRows: BatchTableRow[] = useMemo(() => {
    if (!batchMutation.data) return [];
    return batchMutation.data.results.map((res: BatchItemResult, idx: number) => {
      const src = parsedRows[idx];
      const reviewStatus =
        res.decision === 'NEEDS_REVIEW'
          ? 'Editorial review required'
          : res.decision === 'LIKELY_REAL'
            ? 'Below 0.45 threshold'
            : 'Flagged for verification';
      return {
        rowNum: idx + 1,
        title: src?.title || `(Untitled row ${idx + 1})`,
        body: src?.body || '',
        decision: res.decision,
        fakeProbability: res.fake_probability,
        reviewStatus,
        latencyMs: res.inference_latency_ms,
      };
    });
  }, [batchMutation.data, parsedRows]);

  const counts = useMemo(() => {
    return tableRows.reduce(
      (acc, r) => {
        acc[r.decision] += 1;
        return acc;
      },
      { LIKELY_REAL: 0, NEEDS_REVIEW: 0, LIKELY_FAKE: 0 },
    );
  }, [tableRows]);

  const columns = useMemo(
    () => [
      columnHelper.accessor('rowNum', {
        header: '#',
        cell: (info) => (
          <span className="font-mono text-[11px] text-dust-grey tabular-nums">
            {String(info.getValue()).padStart(2, '0')}
          </span>
        ),
      }),
      columnHelper.accessor('title', {
        header: 'Article Headline',
        cell: (info) => (
          <span className="font-body text-[14px] text-warm-white line-clamp-1">
            {info.getValue()}
          </span>
        ),
      }),
      columnHelper.accessor('decision', {
        header: 'Category',
        cell: (info) => {
          const d = info.getValue();
          const style =
            d === 'LIKELY_REAL'
              ? 'bg-likely-real-bg text-likely-real'
              : d === 'LIKELY_FAKE'
                ? 'bg-likely-fake-bg text-likely-fake'
                : 'bg-needs-review-bg text-needs-review';
          return (
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-sm font-mono text-[11px] ${style}`}
            >
              {d}
            </span>
          );
        },
      }),
      columnHelper.accessor('fakeProbability', {
        header: () => <div className="text-right">P(FAKE)</div>,
        cell: (info) => {
          const val = info.getValue() * 100;
          const d = info.row.original.decision;
          const color =
            d === 'LIKELY_REAL'
              ? 'text-likely-real'
              : d === 'LIKELY_FAKE'
                ? 'text-likely-fake'
                : 'text-needs-review';
          return (
            <div className={`text-right font-mono text-[13px] tabular-nums ${color}`}>
              {val.toFixed(1)}%
            </div>
          );
        },
      }),
      columnHelper.accessor('reviewStatus', {
        header: 'Review Status',
        cell: (info) => (
          <span className="font-body text-[13px] text-dust-grey">{info.getValue()}</span>
        ),
      }),
      columnHelper.display({
        id: 'action',
        header: () => <div className="text-right">Action</div>,
        cell: (info) => (
          <div className="text-right">
            <button
              type="button"
              onClick={() => {
                setTitle(info.row.original.title);
                setBody(info.row.original.body);
                setPrediction(null);
                setExplanation(null);
                navigate('/explain');
              }}
              className="font-label text-[12px] text-signal-citron hover:underline focus-visible:outline-none"
            >
              Inspect
            </button>
          </div>
        ),
      }),
    ],
    [navigate, setBody, setExplanation, setPrediction, setTitle],
  );

  const table = useReactTable({
    data: tableRows,
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  return (
    <div className="flex flex-col gap-6 flex-1">
      {/* Compact Upload & File Status Bar */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center bg-graphite-surface border border-border-subtle rounded-md p-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          className={`lg:col-span-7 flex flex-wrap sm:flex-nowrap items-center gap-4 border border-dashed rounded px-5 py-4 transition-colors duration-150 ${
            isDragging
              ? 'border-signal-citron bg-elevated-graphite'
              : 'border-border-subtle bg-carbon-ink'
          }`}
        >
          <Upload className="w-5 h-5 text-signal-citron shrink-0" strokeWidth={1.5} />
          <div className="min-w-0 flex-1">
            <p className="font-body text-[14px] text-warm-white">
              Drop a CSV file or select from disk
            </p>
            <p className="font-body text-[13px] text-dust-grey">
              Required columns: <span className="font-mono text-[11px]">title</span>,{' '}
              <span className="font-mono text-[11px]">text</span> (max 50 records)
            </p>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center justify-center h-9 px-4 rounded bg-elevated-graphite text-warm-white border border-border-subtle font-label text-[12px] hover:bg-graphite-surface transition-colors"
          >
            Select CSV
          </button>
        </div>

        <div className="lg:col-span-5 flex items-center justify-between gap-4 lg:pl-2">
          <div className="flex flex-col gap-1 min-w-0">
            <div className="flex items-center gap-2">
              <FileSpreadsheet className="w-4 h-4 text-dust-grey shrink-0" />
              <span className="font-mono text-[12px] text-warm-white truncate">
                {fileName}
              </span>
            </div>
            <span className="font-mono text-[11px] text-dust-grey tabular-nums">
              {parsedRows.length} records · {fileSizeLabel}
              {batchMutation.data
                ? ` · Processed in ${batchMutation.data.batch_latency_ms.toFixed(0)} ms`
                : ''}
            </span>
          </div>

          <TactileButton
            type="button"
            disabled={batchMutation.isPending || parsedRows.length === 0}
            onClick={() =>
              batchMutation.mutate(
                parsedRows.map((r) => ({ id: r.id, title: r.title, body: r.body })),
              )
            }
            style={{ color: '#171A17' }}
            className="shrink-0 whitespace-nowrap inline-flex items-center justify-center gap-2 h-9 px-4 rounded bg-signal-citron text-on-signal-citron font-label text-[12px] font-medium hover:opacity-90 disabled:bg-elevated-graphite disabled:text-dust-grey disabled:cursor-not-allowed"
          >
            {batchMutation.isPending ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            <span>{batchMutation.isPending ? 'Running...' : 'Run batch'}</span>
          </TactileButton>
        </div>
      </section>

      {parseError && (
        <div className="flex items-center gap-2.5 px-4 py-3 rounded bg-likely-fake-bg border border-likely-fake/40 text-likely-fake text-[13px]">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{parseError}</span>
        </div>
      )}

      {batchMutation.isError && (
        <div className="flex items-center gap-2.5 px-4 py-3 rounded bg-likely-fake-bg border border-likely-fake/40 text-likely-fake text-[13px]">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>
            {batchMutation.error instanceof ApiError
              ? batchMutation.error.message
              : 'Batch prediction request failed.'}
          </span>
        </div>
      )}

      {/* Batch Results Table */}
      <section className="flex-1 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-label text-[11px] uppercase tracking-wider text-dust-grey">
            Batch Classification Results
          </span>
          {tableRows.length > 0 && (
            <span className="font-mono text-[11px] text-dust-grey tabular-nums">
              {counts.LIKELY_REAL} LIKELY_REAL · {counts.NEEDS_REVIEW} NEEDS_REVIEW ·{' '}
              {counts.LIKELY_FAKE} LIKELY_FAKE
            </span>
          )}
        </div>

        <div className="w-full overflow-x-auto border border-border-subtle rounded-md bg-graphite-surface">
          {tableRows.length === 0 ? (
            <div className="py-16 px-6 text-center flex flex-col items-center gap-2">
              <p className="font-body text-[14px] text-warm-white">
                {parsedRows.length} CSV records queued for inference
              </p>
              <p className="font-body text-[13px] text-dust-grey">
                Click <span className="text-signal-citron font-medium">Run batch</span> to
                classify all records through FastAPI <code className="font-mono">/predict/batch</code>.
              </p>
            </div>
          ) : (
            <table className="w-full text-left border-collapse">
              <thead>
                {table.getHeaderGroups().map((hg) => (
                  <tr key={hg.id} className="border-b border-border-subtle">
                    {hg.headers.map((header) => (
                      <th
                        key={header.id}
                        scope="col"
                        className="py-3 px-4 font-label text-[11px] uppercase tracking-wider text-dust-grey"
                      >
                        {header.isPlaceholder
                          ? null
                          : flexRender(
                              header.column.columnDef.header,
                              header.getContext(),
                            )}
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>
              <tbody className="divide-y divide-border-subtle">
                {table.getRowModel().rows.map((row, idx) => (
                  <motion.tr
                    key={row.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{
                      duration: 0.2,
                      delay: Math.min(idx * 0.03, 0.3),
                      ease: AFTER_HOURS_EASE,
                    }}
                    className="hover:bg-elevated-graphite transition-colors duration-150"
                  >
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id} className="py-3.5 px-4">
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
                  </motion.tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}
