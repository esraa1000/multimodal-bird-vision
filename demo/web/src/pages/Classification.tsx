import { useState } from 'react'
import { pretty, useApi, type Json, type Sample } from '../api'
import { Bars, Chip, ErrorBox, Figure, Loading, Note, Step, Tabs } from '../ui'

export default function Classification({ sample }: { sample: Sample }) {
  const { data, loading, error } = useApi(`/api/classify/${sample.split}/${sample.index}`)
  const [modelKey, setModelKey] = useState('efficientnet')

  if (loading) return <Loading what="Running the three classifiers and Grad-CAM (first run loads the models)…" />
  if (error) return <ErrorBox error={error} />
  if (!data) return null
  const models: Json[] = data.models
  const m = models.find((x) => x.key === modelKey) ?? models[0]
  const truth = pretty(data.sample.species)

  return (
    <div className="stack">
      <Step n={1} title="Preprocessing" lead="The same geometry for every model at test time: no randomness, so results are repeatable.">
        <div className="row wrap">
          {data.steps.map((s: Json, i: number) => (
            <Figure key={i} src={s.image} caption={`${s.title} · ${s.size[0]}×${s.size[1]}`} sub={s.note} size={i === 2 ? 224 : 260} />
          ))}
        </div>
      </Step>

      <Step n={2} title="Normalization → input tensor" lead="Each color channel is shifted and scaled: x = (pixel − mean) / std. Blue = below the mean, red = above.">
        <div className="row wrap">
          {data.normalized.map((n: Json) => (
            <div key={n.normalize} className="panel">
              <h4>{n.normalize === 'imagenet' ? 'ImageNet statistics (pretrained models)' : 'Our training-set statistics (scratch CNN)'}</h4>
              <p className="small muted">mean {n.mean.join(', ')} · std {n.std.join(', ')} · tensor {n.shape.join('×')}</p>
              <div className="row">
                {['R', 'G', 'B'].map((c, i) => <Figure key={c} src={n.channels[i]} caption={c} size={120} />)}
              </div>
            </div>
          ))}
        </div>
      </Step>

      <Step n={3} title="Encoder: from pixels to features" lead="Each stage halves the resolution and adds channels: early stages respond to edges and colors, later ones to parts of the bird.">
        <Tabs value={m.key} onChange={setModelKey} options={models.map((x) => ({ value: x.key, label: x.label }))} />
        <p className="small muted">{m.detail} · {(m.params.total / 1e6).toFixed(2)} M parameters ({(m.params.encoder / 1e6).toFixed(2)} M encoder, {(m.params.head / 1e3).toFixed(0)} K head)</p>
        <div className="stages">
          {m.stages.map((s: Json, i: number) => (
            <div key={i} className="stage">
              <div className="stage-head"><strong>{s.name}</strong><span className="small muted">{s.shape[0]} channels · {s.shape[1]}×{s.shape[2]}</span></div>
              <Figure src={s.mean} caption="mean activation" size={120} pixelated />
              <div className="stage-ch">
                {s.channels.map((c: Json) => <img key={c.index} src={c.image} alt={`channel ${c.index}`} title={`channel ${c.index}`} className="pixelated" />)}
              </div>
              <span className="small muted">4 strongest channels</span>
            </div>
          ))}
        </div>
      </Step>

      <Step n={4} title="Pooling and classification head" lead={<>Global average pooling turns the final {m.stages.at(-1).shape[1]}×{m.stages.at(-1).shape[2]} map into one vector of {m.pooled.dim} numbers; the head maps it to 200 scores and softmax turns them into probabilities.</>}>
        <div className="vector">
          {m.pooled.preview.map((v: number, i: number) => (
            <span key={i} style={{ height: `${Math.min(100, Math.abs(v) * 40 + 4)}%` }} title={v.toFixed(3)} />
          ))}
        </div>
        <p className="small muted">First {m.pooled.preview.length} of {m.pooled.dim} pooled features ({m.label}).</p>
      </Step>

      <Step n={5} title="Predictions of all three models" lead={<>True species: <strong>{truth}</strong>.</>}>
        <div className="cards3">
          {models.map((x) => (
            <div key={x.key} className="card">
              <header className="row between">
                <h4>{x.label}</h4>
                <Chip tone={x.correct ? 'good' : 'bad'}>{x.correct ? 'correct' : 'wrong'}</Chip>
              </header>
              <Bars items={x.top5.map((t: Json) => ({ label: pretty(t.name), p: t.p }))} highlight={truth} />
              <p className="small muted">True species ranked #{x.true_rank} ({(x.true_p * 100).toFixed(1)} %) · test accuracy {x.test_top1} %</p>
            </div>
          ))}
        </div>
      </Step>

      <Step n={6} title="Grad-CAM: where did the evidence come from?" lead="Gradients of the predicted class score → one weight per channel of the final feature map → weighted sum → ReLU → upsampled to 224×224.">
        <div className="row wrap">
          {models.map((x) => (
            <div key={x.key} className="gc">
              <Figure src={x.gradcam} caption={x.label} sub={<>predicted {pretty(x.prediction.name)} · map {x.feature_map_size.join('×')}</>} size={240} />
            </div>
          ))}
        </div>
        <Note>The maps are coarse because the final feature map is only 7×7 (pretrained) or 14×14 (scratch) before upsampling. A focus on the background (a feeder, water) is a warning sign of shortcut learning.</Note>
      </Step>
    </div>
  )
}
