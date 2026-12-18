import { useApi, type Json } from '../api'
import { ErrorBox, Loading, Note, Step } from '../ui'

function HBars({ rows, max, unit = '', digits = 2 }: { rows: { label: string; value: number; tone?: string }[]; max: number; unit?: string; digits?: number }) {
  return (
    <div className="hbars">
      {rows.map((r) => (
        <div key={r.label} className="hbar">
          <span className="hbar-label">{r.label}</span>
          <span className="hbar-track"><span className={`hbar-fill ${r.tone ?? ''}`} style={{ width: `${(r.value / max) * 100}%` }} /></span>
          <span className="hbar-value">{r.value.toFixed(digits)}{unit}</span>
        </div>
      ))}
    </div>
  )
}

function TuningScatter({ trials }: { trials: Json[] }) {
  const W = 560, H = 240, P = 36
  const lrs = trials.map((t) => Math.log10(Number(t['train.lr'])))
  const lo = Math.min(...lrs), hi = Math.max(...lrs)
  const x = (lr: number) => P + ((Math.log10(lr) - lo) / (hi - lo || 1)) * (W - 2 * P)
  const y = (s: number) => H - P - ((s - 0.15) / 0.16) * (H - 2 * P)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="scatter" role="img" aria-label="Validation accuracy of every tuning trial against learning rate">
      <line x1={P} y1={H - P} x2={W - P} y2={H - P} className="axis" />
      <line x1={P} y1={P} x2={P} y2={H - P} className="axis" />
      {[0.15, 0.2, 0.25, 0.3].map((v) => (
        <g key={v}><line x1={P} x2={W - P} y1={y(v)} y2={y(v)} className="grid" /><text x={P - 6} y={y(v) + 4} textAnchor="end">{(v * 100).toFixed(0)}%</text></g>
      ))}
      {[1e-4, 3e-4, 1e-3, 3e-3].filter((v) => Math.log10(v) >= lo - 0.01 && Math.log10(v) <= hi + 0.01).map((v) => (
        <text key={v} x={x(v)} y={H - P + 16} textAnchor="middle">{v.toExponential(0)}</text>
      ))}
      <text x={W / 2} y={H - 4} textAnchor="middle">learning rate (log scale)</text>
      {trials.filter((t) => t.status === 'ok').map((t, i) => (
        <circle key={i} cx={x(Number(t['train.lr']))} cy={y(Number(t.score))} r={5} className={t.method === 'grid' ? 'pt-grid' : 'pt-random'}>
          <title>{t.method} trial {t.trial_id}: {(Number(t.score) * 100).toFixed(1)}% (lr {t['train.lr']}, dropout {t['model.dropout']}, wd {t['train.weight_decay']})</title>
        </circle>
      ))}
    </svg>
  )
}

export default function Results() {
  const { data, loading, error } = useApi('/api/results')
  if (loading) return <Loading what="Loading saved results…" />
  if (error) return <ErrorBox error={error} />
  if (!data) return null
  const cls: Json[] = data.classification
  const tuning: Json[] = data.tuning.methods

  return (
    <div className="stack">
      <Step n="M1" title="Classification (test set, 5,794 images)" lead="Pretrained encoders beat the scratch CNN; EfficientNet-B0 is best and the smallest.">
        <HBars max={100} unit=" %" rows={[
          ...cls.map((r) => ({ label: r.model, value: r.top1, tone: r.model === 'EfficientNet-B0' ? 'accent' : '' })),
          { label: data.classification_reference.model, value: data.classification_reference.top1, tone: 'ref' },
        ]} />
        <table className="table">
          <thead><tr><th>Model</th><th>Type</th><th className="num">Top-1</th><th className="num">Top-5</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">Macro-F1</th><th className="num">Params</th></tr></thead>
          <tbody>{cls.map((r) => (
            <tr key={r.model}><td>{r.model}</td><td>{r.kind}</td><td className="num">{r.top1}</td><td className="num">{r.top5}</td><td className="num">{r.precision}</td><td className="num">{r.recall}</td><td className="num">{r.f1}</td><td className="num">{(r.params_total / 1e6).toFixed(1)} M</td></tr>
          ))}</tbody>
        </table>
        <h4>ResNet-50 trials (validation)</h4>
        <HBars max={100} unit=" %" rows={data.resnet_trials.map((r: Json) => ({ label: r.trial, value: r.val_acc }))} />
        <Note>Fine-tuning layer4 overfit the small training set; fixing BatchNorm statistics recovered most of the loss. The published B-CNN uses 448 px inputs and fine-tuning, so the comparison is descriptive, not controlled.</Note>
      </Step>

      <Step n="M1" title="Hyperparameter tuning: grid vs random search" lead="Scratch CNN, 18 trials × 15 epochs each, tuning learning rate, weight decay and dropout.">
        <table className="table">
          <thead><tr><th>Method</th><th className="num">Best val. accuracy</th><th className="num">Trials to best</th><th className="num">Total time</th><th>Best settings</th></tr></thead>
          <tbody>{tuning.map((m) => (
            <tr key={m.name}><td>{m.method}</td><td className="num">{(m.best_score * 100).toFixed(2)} %</td><td className="num">{m.trials_to_best}</td><td className="num">{m.total_time_min} min</td>
              <td className="small">lr {m.best_params['train.lr']}, dropout {m.best_params['model.dropout']}, wd {m.best_params['train.weight_decay']}</td></tr>
          ))}</tbody>
        </table>
        <TuningScatter trials={data.tuning_trials} />
        <p className="small muted legend"><span className="dot pt-grid" /> grid <span className="dot pt-random" /> random · hover a point for its settings</p>
      </Step>

      <Step n="M2" title="Colorization (test set, 5,790 color images)" lead="Our CUB-trained U-Nets against the published DDColor model, all scored with the same code.">
        <HBars max={26} unit=" dB" rows={data.colorization.map((r: Json) => ({ label: r.model, value: r.psnr, tone: r.kind === 'Ours' ? (r.model.startsWith('Eff') ? 'accent' : '') : 'ref' }))} />
        <table className="table">
          <thead><tr><th>Model</th><th>Source</th><th className="num">PSNR (dB) ↑</th><th className="num">SSIM ↑</th><th className="num">RGB MAE ↓</th></tr></thead>
          <tbody>{data.colorization.map((r: Json) => (
            <tr key={r.model}><td>{r.model}</td><td>{r.kind}</td><td className="num">{r.psnr}</td><td className="num">{r.ssim}</td><td className="num">{r.mae}</td></tr>
          ))}</tbody>
        </table>
      </Step>

      <Step n="M2" title="Captioning (test set, 5,794 images, 10 references each)" lead="Beam search width 3. The fixed-caption row shows how much of BLEU and ROUGE comes from the dataset's repetitive wording.">
        <HBars max={0.9} digits={3} rows={[
          ...data.captioning.map((r: Json) => ({ label: r.encoder === '-' ? 'Same caption for every image' : `${r.decoder}, ${r.encoder}`, value: Number(r.test_cider), tone: r.encoder === '-' ? 'ref' : r.model === 'caption_lstm_attention' ? 'accent' : '' })),
          ...data.captioning_benchmark.map((r: Json) => ({ label: r.model, value: r.cider, tone: 'ref' })),
        ]} />
        <p className="small muted">CIDEr-D</p>
        <table className="table">
          <thead><tr><th>Encoder</th><th>Decoder</th><th className="num">BLEU-1</th><th className="num">BLEU-4</th><th className="num">ROUGE-L</th><th className="num">CIDEr-D</th><th className="num">Different captions</th></tr></thead>
          <tbody>
            {data.captioning.map((r: Json) => (
              <tr key={r.model}><td>{r.encoder}</td><td>{r.decoder}</td><td className="num">{r.test_bleu1}</td><td className="num">{r.test_bleu4}</td><td className="num">{r.test_rouge_l}</td><td className="num">{r.test_cider}</td><td className="num">{r.distinct_captions}</td></tr>
            ))}
            {data.captioning_benchmark.map((r: Json) => (
              <tr key={r.model}><td colSpan={2}>{r.model}</td><td className="num">{r.bleu1}</td><td className="num">{r.bleu4}</td><td className="num">{r.rouge_l}</td><td className="num">{r.cider}</td><td className="num">{r.distinct_captions}</td></tr>
            ))}
          </tbody>
        </table>
        <Note>BLIP writes general captions (“a bird sitting on a branch”) instead of the CUB template, so overlap metrics score it low even though it is far more varied.</Note>
      </Step>
    </div>
  )
}
