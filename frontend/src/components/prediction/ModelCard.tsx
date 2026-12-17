import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { classMeta, pct } from '@/lib/classes'
import type { Evaluation, ScanTypeInfo } from '@/types/prediction'

interface ModelCardProps {
  evaluation: Evaluation | null
  note: string | null
  scan: ScanTypeInfo | null
}

/** Held-out test performance of the loaded checkpoint — the numbers behind "how far to trust this". */
export function ModelCard({ evaluation, note, scan }: ModelCardProps) {
  return (
    <section aria-label="Held-out performance" className="panel">
      <div className="flex items-center justify-between border-b border-rule px-4 py-2.5">
        <h2 className="label !text-ink">Held-out performance</h2>
        {evaluation && <span className="num text-[11px] text-graphite">{evaluation.n_samples.toLocaleString()} test images</span>}
      </div>
      <div className="p-4">
        {!evaluation ? (
          <p className="text-sm text-graphite">{note ?? 'No verified test metrics for this model.'}</p>
        ) : (
          <div className="space-y-4">
            <dl className="grid grid-cols-3 gap-2">
              {[
                ['Accuracy', evaluation.accuracy],
                ['Macro-F1', evaluation.f1_macro],
                ['ROC-AUC', evaluation.roc_auc_ovr_macro],
              ].map(([k, v]) => (
                <div key={k as string}>
                  <dt className="label">{k}</dt>
                  <dd className="num mt-0.5 text-lg font-medium">{v === null ? '—' : (v as number).toFixed(3)}</dd>
                </div>
              ))}
            </dl>

            <figure>
              <div className="h-36" role="img" aria-label={evaluation.per_class.map((c) => `${c.class_name}: correct when called ${pct(c.precision)}, found ${pct(c.recall)}`).join('; ')}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={evaluation.per_class.map((c, i) => ({ name: classMeta(c.class_name, i, scan).short, precision: c.precision, recall: c.recall }))}
                    margin={{ top: 4, right: 4, bottom: 0, left: -24 }}
                    barGap={2}
                  >
                    <XAxis
                      dataKey="name"
                      interval={0}
                      tick={{ fill: 'var(--graphite)', fontSize: evaluation.per_class.length > 4 ? 9 : 11 }}
                      axisLine={{ stroke: 'var(--rule)' }}
                      tickLine={false}
                    />
                    <YAxis domain={[0, 1]} ticks={[0, 0.5, 1]} tickFormatter={(v: number) => `${v * 100}%`} tick={{ fill: 'var(--graphite)', fontSize: 10, fontFamily: 'IBM Plex Mono' }} axisLine={false} tickLine={false} />
                    <Tooltip
                      cursor={{ fill: 'var(--secondary)' }}
                      formatter={(v, key) => [pct(Number(v), 1), key === 'precision' ? 'Correct when called' : 'Found']}
                      contentStyle={{ background: 'var(--popover)', border: '1px solid var(--rule)', borderRadius: 4, fontSize: 12 }}
                    />
                    <Bar dataKey="precision" fill="var(--ink)" radius={[2, 2, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="recall" fill="var(--chart-5)" radius={[2, 2, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <figcaption className="mt-1 flex gap-4 text-[11px] text-graphite">
                <span className="inline-flex items-center gap-1.5"><span className="size-2 bg-ink" />correct when called (precision)</span>
                <span className="inline-flex items-center gap-1.5"><span className="size-2 bg-chart-5" />found (recall)</span>
              </figcaption>
            </figure>

            <figure>
              <figcaption className="label mb-1.5">Confusion matrix · rows = truth</figcaption>
              <table className="num w-full text-xs">
                <thead>
                  <tr className="text-graphite">
                    <th scope="col" className="w-20 pb-1 text-left font-normal" />
                    {evaluation.per_class.map((c, i) => (
                      <th key={c.class_name} scope="col" className="pb-1 text-center font-normal">→ {classMeta(c.class_name, i, scan).short}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {evaluation.confusion_matrix.map((row, r) => {
                    const total = row.reduce((a, b) => a + b, 0) || 1
                    const rowMeta = classMeta(evaluation.per_class[r]?.class_name ?? '', r, scan)
                    return (
                      <tr key={r}>
                        <th scope="row" className="py-0.5 pr-2 text-left font-normal" style={{ color: rowMeta.color }}>{rowMeta.short}</th>
                        {row.map((n, c) => (
                          <td key={c} className="p-0.5">
                            <div
                              className="rounded-[2px] py-1.5 text-center"
                              style={{
                                backgroundColor: `color-mix(in oklab, ${r === c ? 'var(--ink)' : 'var(--tumor)'} ${Math.round((n / total) * 85)}%, var(--secondary))`,
                                color: n / total > 0.45 ? '#F8FAFB' : 'var(--ink)',
                              }}
                            >
                              {n}
                            </div>
                          </td>
                        ))}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </figure>

            <p className="text-[11px] leading-relaxed text-graphite">
              One training run on one split{scan?.key === 'kidney_ct' ? '. Repeating training with other seeds moved macro-F1 between 0.70 and 0.91' : ''}, so
              read these as rough.{scan?.note ? ` ${scan.note}` : ''}
            </p>
          </div>
        )}
      </div>
    </section>
  )
}
