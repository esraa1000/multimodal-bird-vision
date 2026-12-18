import { pct, pretty, useApi, type Sample } from '../api'
import { Chip, ErrorBox, Loading } from '../ui'

const STAGES = [
  { id: 'data', title: 'Data', text: 'CUB-200-2011: 11,788 photos, 200 species, 10 captions each. Cleaned, split 5,390 / 599 / 5,794.' },
  { id: 'classification', title: 'Encoder + classification', text: 'A CNN encoder turns the photo into feature maps. Scratch CNN vs ImageNet-pretrained ResNet-50 / EfficientNet-B0.' },
  { id: 'colorization', title: 'Colorization', text: 'The frozen encoder becomes the backbone of a U-Net that predicts color (Lab a, b) from lightness.' },
  { id: 'captioning', title: 'Captioning', text: 'The frozen encoder feeds a decoder (LSTM, LSTM + attention, Transformer) that writes a caption word by word.' },
]

export default function Overview({ sample, go }: { sample: Sample; go: (p: string) => void }) {
  const key = `${sample.split}/${sample.index}`
  const cls = useApi(`/api/classify/${key}`)
  const col = useApi(`/api/colorize/${key}`)
  const cap = useApi(`/api/caption/${key}?model=effnet_lstm_attention`)

  const best = cls.data?.models.find((m: { key: string }) => m.key === 'efficientnet') ?? cls.data?.models[0]
  const color = col.data?.models.find((m: { key: string }) => m.key === 'efficientnet') ?? col.data?.models[0]

  return (
    <div className="stack">
      <section className="flow">
        {STAGES.map((s, i) => (
          <button key={s.id} className="flow-box" onClick={() => go(s.id)}>
            <span className="flow-n">{i + 1}</span>
            <strong>{s.title}</strong>
            <span className="small muted">{s.text}</span>
          </button>
        ))}
      </section>

      <h2 className="section-title">This image through the whole pipeline</h2>
      <div className="cards3">
        <article className="card clickable" onClick={() => go('classification')}>
          <header><span className="eyebrow">Task 1 · Classification</span><h3>Which species?</h3></header>
          {cls.loading && <Loading what="Running 3 classifiers + Grad-CAM…" />}
          {cls.error && <ErrorBox error={cls.error} />}
          {best && (
            <>
              <img src={best.gradcam} alt="Grad-CAM" className="card-img" />
              <p className="big">{pretty(best.prediction.name)}</p>
              <p className="small">
                {best.label}: {pct(best.prediction.p)} confidence{' '}
                <Chip tone={best.correct ? 'good' : 'bad'}>{best.correct ? 'correct' : 'wrong'}</Chip>
              </p>
              <p className="small muted">Heat map: Grad-CAM, where the evidence for this species came from.</p>
            </>
          )}
        </article>

        <article className="card clickable" onClick={() => go('colorization')}>
          <header><span className="eyebrow">Task 2 · Colorization</span><h3>Gray in, color out</h3></header>
          {col.loading && <Loading what="Colorizing…" />}
          {col.error && <ErrorBox error={col.error} />}
          {color && (
            <>
              <div className="pair">
                <img src={col.data.lab.L} alt="grayscale input" />
                <img src={color.output} alt="colorized" />
              </div>
              <p className="small">{color.label}: PSNR {color.metrics.psnr} dB · SSIM {color.metrics.ssim}</p>
              <p className="small muted">Left: the only input (lightness). Right: the model's colors.</p>
            </>
          )}
        </article>

        <article className="card clickable" onClick={() => go('captioning')}>
          <header><span className="eyebrow">Task 3 · Captioning</span><h3>Describe the bird</h3></header>
          {cap.loading && <Loading what="Writing a caption…" />}
          {cap.error && <ErrorBox error={cap.error} />}
          {cap.data && (
            <>
              {cap.data.attention?.length > 0 && (
                <div className="mini-att">
                  {cap.data.attention.slice(0, 6).map((a: { word: string; image: string }, i: number) => (
                    <figure key={i}><img src={a.image} alt={a.word} /><figcaption>{a.word}</figcaption></figure>
                  ))}
                </div>
              )}
              <p className="quote">“{cap.data.beam.caption}”</p>
              <p className="small muted">Human: “{cap.data.references.cleaned[0]}”</p>
              <p className="small">CIDEr-D {cap.data.beam.scores.cider} · BLEU-4 {cap.data.beam.scores.bleu4}</p>
            </>
          )}
        </article>
      </div>
      <p className="note">The first request loads each model (a few seconds on a CPU). Click a card or a tab to see every intermediate step.</p>
    </div>
  )
}
