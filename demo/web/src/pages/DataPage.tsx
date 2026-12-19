import { useState } from 'react'
import { STATIC, imageUrl, useApi, type Json, type Sample } from '../api'
import { ErrorBox, Figure, Loading, Note, Step } from '../ui'

const FACTS = [
  ['Images', '11,788 (5,994 train + 5,794 test)'],
  ['Species', '200, about 30 training photos each'],
  ['Captions', '10 human descriptions per image'],
  ['Duplicates', '10 real pairs found with a perceptual hash; 5 training copies removed (no train–test leakage)'],
  ['Split', 'Stratified, seed 42: 5,390 train · 599 validation · 5,794 test'],
  ['Normalization', 'Scratch CNN: mean/std of our training set · pretrained models: ImageNet statistics'],
]

export default function DataPage({ sample, info, meta }: { sample: Sample; info: Json; meta: Json }) {
  const [seed, setSeed] = useState(0)
  const aug = useApi(`/api/augment/${sample.split}/${sample.index}${STATIC ? '' : `?r=${seed}`}`)

  return (
    <div className="stack">
      <Step n={1} title="The dataset" lead="CUB-200-2011 with captions (Hugging Face: Multimodal-Fatima/CUB_train and CUB_test). Findings from the EDA that shaped every later choice:">
        <dl className="facts">
          {FACTS.map(([k, v]) => (
            <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
          ))}
          <div><dt>In this demo</dt><dd>train {meta.splits.train.toLocaleString()} · validation {meta.splits.val.toLocaleString()} · test {meta.splits.test.toLocaleString()} images</dd></div>
        </dl>
      </Step>

      <Step n={2} title="One record" lead="Every record has a photo, a species label and one text field that holds ten captions separated by new lines.">
        <div className="row">
          <Figure src={imageUrl(sample, 400)} caption="image" size={320} />
          <div className="grow">
            <p className="small muted">description → split on new lines → 10 captions</p>
            <ol className="captions">
              {info?.captions?.map((c: string, i: number) => <li key={i}>{c}</li>)}
            </ol>
          </div>
        </div>
      </Step>

      <Step n={3} title="Training augmentation" lead="Applied to training images only, every time an image is loaded, so each epoch sees a different version.">
        {!STATIC && <div className="toolbar"><button className="btn ghost" onClick={() => setSeed(seed + 1)}>↻ New random samples</button></div>}
        {aug.loading && <Loading what="Augmenting…" />}
        {aug.error && <ErrorBox error={aug.error} />}
        {aug.data && (
          <div className="aug">
            {(['none', 'light', 'strong'] as const).map((level) => (
              <div key={level} className="aug-row">
                <div className="aug-label">
                  <strong>{level}</strong>
                  <span className="small muted">
                    {level === 'none' && 'resize 256 + centre crop 224 (validation and test)'}
                    {level === 'light' && 'random crop 50–100 % + horizontal flip'}
                    {level === 'strong' && 'crop 35–100 %, flip, rotation ±15°, brightness/contrast ±30 %, saturation ±20 %, random erasing'}
                  </span>
                </div>
                <div className="aug-imgs">
                  {aug.data.augment[level].map((src: string, i: number) => <img key={i} src={src} alt={`${level} ${i + 1}`} />)}
                </div>
              </div>
            ))}
          </div>
        )}
        <Note>No vertical flips (birds are never upside down) and no hue changes (color identifies species). Rotation corners and erased patches are filled with the dataset's mean color, so black areas cannot become a feature.</Note>
      </Step>
    </div>
  )
}
