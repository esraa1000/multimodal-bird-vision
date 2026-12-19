import { useEffect, useState } from 'react'
import { useApi, type Json, type Sample } from '../api'
import { Bars, Chip, ErrorBox, Figure, Loading, Note, Step } from '../ui'

export default function Captioning({ sample, models }: { sample: Sample; models: Json }) {
  const keys = Object.keys(models)
  const [model, setModel] = useState(keys.includes('effnet_lstm_attention') ? 'effnet_lstm_attention' : keys[0])
  const { data, loading, error } = useApi(`/api/caption/${sample.split}/${sample.index}?model=${model}`)
  const [step, setStep] = useState(0)
  const [beamStep, setBeamStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [beamPlaying, setBeamPlaying] = useState(false)
  const [showAllRefs, setShowAllRefs] = useState(false)
  const [compare, setCompare] = useState(false)
  const cmp = useApi(compare ? `/api/caption-compare/${sample.split}/${sample.index}` : null)

  useEffect(() => { setStep(0); setBeamStep(0); setPlaying(false); setBeamPlaying(false) }, [data])
  useEffect(() => { setCompare(false) }, [sample.split, sample.index])
  useEffect(() => {
    if (!playing || !data) return
    const n = data.greedy.steps.length
    const id = window.setInterval(() => setStep((s) => {
      if (s + 1 >= n) { setPlaying(false); return s }
      return s + 1
    }), 900)
    return () => window.clearInterval(id)
  }, [playing, data])
  useEffect(() => {
    if (!beamPlaying || !data) return
    const n = data.beam.history.length
    const id = window.setInterval(() => setBeamStep((s) => {
      if (s + 1 >= n) { setBeamPlaying(false); return s }
      return s + 1
    }), 900)
    return () => window.clearInterval(id)
  }, [beamPlaying, data])

  const picker = (
    <div className="model-picker">
      <label className="small muted" htmlFor="cap-model">Model</label>
      <select id="cap-model" value={model} onChange={(e) => setModel(e.target.value)}>
        {keys.map((k) => <option key={k} value={k}>{models[k].label}</option>)}
      </select>
    </div>
  )

  if (loading) return <div className="stack">{picker}<Loading what="Encoding the image and decoding step by step…" /></div>
  if (error) return <div className="stack">{picker}<ErrorBox error={error} /></div>
  if (!data) return null

  const g = data.greedy.steps
  const cur = g[Math.min(step, g.length - 1)]
  const written = g.slice(0, step).map((s: Json) => s.chosen)
  const b = data.beam.history[Math.min(beamStep, data.beam.history.length - 1)]
  const refs: Json[] = data.references.tokenized
  const hasAtt = data.memory.has_attention

  return (
    <div className="stack">
      {picker}

      <Step n={1} title="Text preprocessing: captions → token ids" lead={<>The 10 human captions are cleaned (lowercase, no punctuation, typo fixes) and mapped to ids in a {data.references.vocab_size.toLocaleString()}-word vocabulary built from the training split only (words seen at least 3 times).</>}>
        <div className="refs">
          {refs.slice(0, showAllRefs ? 10 : 2).map((r: Json, i: number) => (
            <div key={i} className="ref">
              <p className="small muted">raw: “{data.references.raw[i]}”</p>
              <p className="small">clean: “{data.references.cleaned[i]}”</p>
              <div className="tokens">
                {r.words.map((w: string, j: number) => (
                  <span key={j} className={`tok${w.startsWith('<') ? ' special' : ''}${r.ids[j] === 3 ? ' unk' : ''}`}
                    title={r.ids[j] === 3 ? 'not in the vocabulary → <unk>' : undefined}>
                    {w}<sub>{r.ids[j] === 3 ? '3 <unk>' : r.ids[j]}</sub>
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
        <button className="btn ghost" onClick={() => setShowAllRefs(!showAllRefs)}>{showAllRefs ? 'Show fewer' : 'Show all 10 captions'}</button>
        <Note>Special tokens: &lt;pad&gt; = 0 (filler), &lt;sos&gt; = 1 (start), &lt;eos&gt; = 2 (end), &lt;unk&gt; = 3 (unknown word). Training uses teacher forcing: the input is &lt;sos&gt; + the true words, the target is the same sequence shifted by one word.</Note>
      </Step>

      <Step n={2} title="Frozen encoder → memory" lead={<>The encoder's final feature map is flattened into {data.memory.shape[0]} region vectors of {data.memory.shape[1]} numbers ({data.memory.grid[0]}×{data.memory.grid[1]} grid). The decoder only ever sees this memory, never the pixels.</>}>
        <div className="row wrap">
          <Figure src={data.steps[2].image} caption="input 224×224" size={200} />
          <span className="arrow">→</span>
          <Figure src={data.memory.grid_image} caption={`${data.memory.grid.join('×')} grid · vector length`} size={200} pixelated />
          <Figure src={data.memory.norms} caption="over the image" size={200} />
        </div>
        <Note>The encoder is frozen (requires_grad = False, kept in eval mode), so these features are identical every epoch; training computes them once and caches them on the GPU.</Note>
      </Step>

      <Step n={3} title="Decoding word by word (greedy)" lead={<>Decoder: <b>{models[model].decoder}</b>. At each step it reads the memory and the words so far, outputs a probability for all {data.references.vocab_size.toLocaleString()} words, and greedy decoding takes the most likely one.{hasAtt ? ' The attention map shows where it looked for this word.' : ''}</>}>
        <div className="player">
          <button className="btn" onClick={() => { if (step >= g.length - 1) setStep(0); setPlaying(!playing) }}>{playing ? '❚❚ Pause' : '▶ Play'}</button>
          <button className="btn ghost" disabled={step === 0} onClick={() => setStep(step - 1)}>‹</button>
          <input type="range" min={0} max={g.length - 1} value={step} onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)) }} aria-label="decoding step" />
          <button className="btn ghost" disabled={step >= g.length - 1} onClick={() => setStep(step + 1)}>›</button>
          <span className="small muted">step {step + 1} / {g.length}</span>
        </div>
        <div className="sentence">
          <span className="tok special">&lt;sos&gt;</span>
          {written.map((w: string, i: number) => <span key={i} className="tok" onClick={() => setStep(i + 1)}>{w}</span>)}
          <span className="tok next">{cur.chosen}</span>
        </div>
        <div className="row wrap top">
          {hasAtt ? (
            <Figure src={cur.attention} caption={<>attention while writing “<b>{cur.chosen}</b>”</>} sub="weights over the regions sum to 1" size={260} />
          ) : (
            <div className="panel narrow">
              <h4>No attention map</h4>
              <p className="small muted">
                {models[model].decoder === 'LSTM'
                  ? 'Show and Tell: the image only sets the LSTM’s starting state (mean of the memory), so there is no per-word attention.'
                  : 'The Transformer attends to the memory through cross-attention in every layer; its weights are not extracted in this demo. Choose an “LSTM with attention” model to see per-word maps.'}
              </p>
            </div>
          )}
          <div className="grow">
            <h4>Next-word probabilities after “{cur.input}”</h4>
            <Bars items={cur.top5.map((t: Json) => ({ label: t.word, p: t.p }))} highlight={cur.chosen} />
          </div>
        </div>
      </Step>

      <Step n={4} title="Beam search (width 3)" lead="Instead of committing to one word, keep the 3 best partial captions at every step. The final choice maximizes log p / length^0.7, so longer captions are not unfairly punished.">
        <div className="player">
          <button className="btn" onClick={() => { if (beamStep >= data.beam.history.length - 1) setBeamStep(0); setBeamPlaying(!beamPlaying) }}>{beamPlaying ? '❚❚ Pause' : '▶ Play'}</button>
          <button className="btn ghost" disabled={beamStep === 0} onClick={() => { setBeamPlaying(false); setBeamStep(beamStep - 1) }}>‹</button>
          <input type="range" min={0} max={data.beam.history.length - 1} value={beamStep} onChange={(e) => { setBeamPlaying(false); setBeamStep(Number(e.target.value)) }} aria-label="beam step" />
          <button className="btn ghost" disabled={beamStep >= data.beam.history.length - 1} onClick={() => { setBeamPlaying(false); setBeamStep(beamStep + 1) }}>›</button>
          <span className="small muted">step {beamStep + 1} / {data.beam.history.length}</span>
        </div>
        <table className="table">
          <thead><tr><th>Beam</th><th>Partial caption</th><th className="num">log p</th><th className="num">log p / len^0.7</th><th /></tr></thead>
          <tbody>
            {b.beams.map((x: Json, i: number) => (
              <tr key={i} className={beamStep === data.beam.history.length - 1 && i === data.beam.best ? 'best' : ''}>
                <td>{i + 1}</td><td>{x.text || <span className="muted">(empty)</span>}</td>
                <td className="num">{x.logp}</td><td className="num">{x.normalized}</td>
                <td>{x.finished ? <Chip tone="muted">finished</Chip> : null}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!data.beam.matches_cli && <p className="error small">Note: this trace differs from the command line beam search.</p>}
      </Step>

      <Step n={5} title="Final caption and scores" lead="Scored against this image's 10 references. CIDEr-D uses the n-gram frequencies of the whole split, so common phrases (“this bird has”) count little.">
        <div className="cards2">
          {[['Beam search (reported results)', data.beam], ['Greedy', data.greedy]].map(([title, r]: Json) => (
            <div key={title} className="card">
              <span className="eyebrow">{title}</span>
              <p className="quote">“{r.caption}”</p>
              <div className="scores">
                <span>BLEU-1 <b>{r.scores.bleu1}</b></span>
                <span>BLEU-4 <b>{r.scores.bleu4}</b></span>
                <span>ROUGE-L <b>{r.scores.rouge_l}</b></span>
                <span>CIDEr-D <b>{r.scores.cider}</b></span>
              </div>
            </div>
          ))}
        </div>
        {data.attention && (
          <>
            <h4>Attention for every word of the final caption</h4>
            <div className="att-grid">
              {data.attention.map((a: Json, i: number) => (
                <figure key={i}><img src={a.image} alt={a.word} /><figcaption>{a.word}</figcaption></figure>
              ))}
            </div>
          </>
        )}
      </Step>

      <Step n={6} title="All six models on this image" lead="Same image, every encoder–decoder pair, beam search width 3.">
        {!compare && <button className="btn" onClick={() => setCompare(true)}>Run all six models</button>}
        {cmp.loading && <Loading what="Captioning with six models…" />}
        {cmp.error && <ErrorBox error={cmp.error} />}
        {cmp.data && (
          <table className="table">
            <thead><tr><th>Encoder</th><th>Decoder</th><th>Caption</th><th className="num">BLEU-4</th><th className="num">CIDEr-D</th></tr></thead>
            <tbody>
              {cmp.data.rows.map((r: Json) => (
                <tr key={r.key} className={r.key === model ? 'best' : ''}>
                  <td>{r.encoder}</td><td>{r.decoder}</td><td>{r.caption}</td>
                  <td className="num">{r.scores.bleu4}</td><td className="num">{r.scores.cider}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Step>
    </div>
  )
}
