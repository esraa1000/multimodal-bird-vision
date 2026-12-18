import { useApi, type Json, type Sample } from '../api'
import { ErrorBox, Figure, Loading, Note, Step } from '../ui'

export default function Colorization({ sample }: { sample: Sample }) {
  const { data, loading, error } = useApi(`/api/colorize/${sample.split}/${sample.index}`)
  if (loading) return <Loading what="Colorizing with both U-Nets…" />
  if (error) return <ErrorBox error={error} />
  if (!data) return null
  const models: Json[] = data.models

  return (
    <div className="stack">
      {data.sample.grayscale_original && (
        <div className="warn">This photo was black and white originally, so its “ground truth” has no color. The test set leaves these 4 images out.</div>
      )}

      <Step n={1} title="Build the training pair: RGB → Lab" lead="No labels are needed: convert the photo to Lab color space. L (lightness) is the input, a and b (the color) are the target.">
        <div className="row wrap">
          <Figure src={data.steps[2].image} caption="RGB crop 224×224" size={200} />
          <span className="arrow">→</span>
          <Figure src={data.lab.L} caption="L · lightness (input)" sub={`range ${data.lab.L_range.join(' to ')}`} size={200} />
          <Figure src={data.lab.a} caption="a · green ↔ red (target)" size={200} />
          <Figure src={data.lab.b} caption="b · blue ↔ yellow (target)" size={200} />
        </div>
        <Note>a and b are shown as color at a constant lightness. Values are scaled for the network: L/50 − 1, a/110 and b/110. Predicting only two channels, and leaving lightness untouched, means the output keeps every detail of the input.</Note>
      </Step>

      <Step n={2} title="Encoder (frozen, from Milestone 1)" lead="The gray image is repeated into 3 channels and normalized as the encoder expects; the encoder returns feature maps at several sizes.">
        <div className="cards2">
          {models.map((m) => (
            <div key={m.key} className="card">
              <h4>{m.label}</h4>
              <p className="small muted">{m.detail} · normalization: {m.normalize}</p>
              <div className="shapes">
                {m.encoder_maps.map((f: Json, i: number) => (
                  <span key={i} className={`shape${i === m.encoder_maps.length - 1 ? ' latent' : ''}`}>
                    {f.shape[0]}×{f.shape[1]}×{f.shape[2]}
                  </span>
                ))}
              </div>
              <p className="small muted">Larger maps become skip connections; the smallest (right) is the bottleneck.</p>
            </div>
          ))}
        </div>
      </Step>

      <Step n={3} title="U-Net decoder: upsample + skip connections → a, b" lead="Each decoder block upsamples, concatenates the encoder map of the same size (fine detail) and applies two conv–BN–ReLU layers. A final convolution outputs 2 channels, squashed by tanh.">
        <div className="cards2">
          {models.map((m) => (
            <div key={m.key} className="card">
              <h4>{m.label} · {m.decoder_blocks} decoder blocks</h4>
              <div className="row">
                <Figure src={m.pred_a} caption="predicted a" size={150} />
                <Figure src={m.pred_b} caption="predicted b" size={150} />
              </div>
              <p className="small muted">Mean chroma: {m.mean_chroma} (true photo: {data.true_mean_chroma})</p>
            </div>
          ))}
        </div>
        <Note>Training loss: L1 between predicted and true a, b, plus 0.02 × a perceptual loss (distance between SqueezeNet features of the two RGB images). L1 alone favors safe, washed-out colors; lower predicted chroma than the photo shows this.</Note>
      </Step>

      <Step n={4} title="Result: L + predicted a, b → RGB" lead="Join the original lightness with the predicted color, convert back to RGB and compare with the real photo.">
        <div className="row wrap">
          <Figure src={data.lab.L} caption="input" size={200} />
          {models.map((m) => (
            <Figure key={m.key} src={m.output} caption={m.label} size={200}
              sub={<>PSNR <b>{m.metrics.psnr} dB</b> · SSIM <b>{m.metrics.ssim}</b> · MAE <b>{m.metrics.mae}</b></>} />
          ))}
          <Figure src={data.lab.ground_truth} caption="ground truth" size={200} />
        </div>
        <div className="row wrap">
          {models.map((m) => (
            <Figure key={m.key} src={m.error} caption={`error · ${m.key === 'efficientnet' ? 'EfficientNet-B0' : 'Scratch CNN'}`} sub="brighter = larger RGB error" size={200} />
          ))}
        </div>
        <Note>PSNR = 10·log10(1/MSE): higher means closer pixels. SSIM compares local structure (0–1). MAE is the average absolute RGB error. All three reward the photo's exact colors, so a vivid but different color scores lower than a dull guess. Test-set means: EfficientNet 24.22 dB, scratch 23.71 dB, DDColor 22.72 dB.</Note>
      </Step>
    </div>
  )
}
