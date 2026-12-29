/* AeroVoiceAI AudioWorklet capture processor.
 * Runs off the main thread in AudioWorkletGlobalScope.
 * Converts mono Float32 input at the AudioContext's native sample rate
 * into anti-aliased 16 kHz mono PCM16 LE frames of exactly 320 samples (640 bytes / 20 ms).
 */

const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 320;
const FILTER_TAPS = 31;
const STATS_REPORT_FRAMES = 50; // ~1 second at 20 ms cadence
const SILENCE_RMS_THRESHOLD = 0.003;
const CLIP_THRESHOLD = 0.999;

function float32ToInt16(sample) {
  if (!Number.isFinite(sample)) return 0;
  const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;
  return clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
}

function designLowPassKernel(inputRate, targetRate, taps) {
  if (inputRate <= targetRate) {
    const identity = new Float32Array(1);
    identity[0] = 1;
    return identity;
  }
  const oddTaps = taps % 2 === 0 ? taps + 1 : taps;
  const kernel = new Float32Array(oddTaps);
  const center = (oddTaps - 1) / 2;
  const fc = (0.45 * targetRate) / inputRate;
  let sum = 0;
  for (let n = 0; n < oddTaps; n++) {
    const k = n - center;
    const sinc = k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
    const hamming = 0.54 - 0.46 * Math.cos((2 * Math.PI * n) / (oddTaps - 1));
    const value = sinc * hamming;
    kernel[n] = value;
    sum += value;
  }
  for (let n = 0; n < oddTaps; n++) {
    kernel[n] /= sum;
  }
  return kernel;
}

class AeroVoiceCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._inputRate = sampleRate;
    this._step = this._inputRate / TARGET_SAMPLE_RATE;
    this._kernel = designLowPassKernel(this._inputRate, TARGET_SAMPLE_RATE, FILTER_TAPS);
    this._history = new Float32Array(this._kernel.length);
    this._prevFiltered = 0;
    this._hasPrev = false;
    this._phase = 0;
    this._frame = new Int16Array(FRAME_SAMPLES);
    this._frameOffset = 0;
    this._muted = false;
    this._statsFrames = 0;
    this._statsSamples = 0;
    this._statsSumSq = 0;
    this._statsPeak = 0;
    this._statsClipped = 0;
    this._statsSilentFrames = 0;
    this._frameSumSq = 0;
    this._framePeak = 0;

    this.port.onmessage = (event) => {
      const data = event.data;
      if (!data || typeof data !== "object") return;
      if (data.type === "set_muted") {
        const nextMuted = Boolean(data.muted);
        if (nextMuted !== this._muted) {
          this._muted = nextMuted;
          // Clear partial buffers and filter state so muted audio is never replayed.
          this._reset();
        }
      } else if (data.type === "reset") {
        this._reset();
      }
    };

    this.port.postMessage({
      type: "ready",
      inputSampleRate: this._inputRate,
      outputSampleRate: TARGET_SAMPLE_RATE,
      frameSamples: FRAME_SAMPLES,
      filterTaps: this._kernel.length,
    });
  }

  _resetStats() {
    this._statsFrames = 0;
    this._statsSamples = 0;
    this._statsSumSq = 0;
    this._statsPeak = 0;
    this._statsClipped = 0;
    this._statsSilentFrames = 0;
    this._frameSumSq = 0;
    this._framePeak = 0;
  }

  _reset() {
    this._history.fill(0);
    this._prevFiltered = 0;
    this._hasPrev = false;
    this._phase = 0;
    this._frameOffset = 0;
    this._resetStats();
  }

  _pushSample(sample) {
    const safe = Number.isFinite(sample) ? sample : 0;
    const abs = safe < 0 ? -safe : safe;
    this._frameSumSq += safe * safe;
    if (abs > this._framePeak) this._framePeak = abs;
    if (abs >= CLIP_THRESHOLD) this._statsClipped++;

    this._frame[this._frameOffset++] = float32ToInt16(safe);
    if (this._frameOffset === FRAME_SAMPLES) {
      const frameRms = Math.sqrt(this._frameSumSq / FRAME_SAMPLES);
      this._statsFrames++;
      this._statsSamples += FRAME_SAMPLES;
      this._statsSumSq += this._frameSumSq;
      if (this._framePeak > this._statsPeak) this._statsPeak = this._framePeak;
      if (frameRms < SILENCE_RMS_THRESHOLD) this._statsSilentFrames++;
      this._frameSumSq = 0;
      this._framePeak = 0;

      const outgoing = this._frame;
      this._frame = new Int16Array(FRAME_SAMPLES);
      this._frameOffset = 0;
      this.port.postMessage(outgoing.buffer, [outgoing.buffer]);

      if (this._statsFrames >= STATS_REPORT_FRAMES) {
        const rms = Math.sqrt(this._statsSumSq / this._statsSamples);
        this.port.postMessage({
          type: "stats",
          inputSampleRate: this._inputRate,
          outputSampleRate: TARGET_SAMPLE_RATE,
          frameCount: this._statsFrames,
          sampleCount: this._statsSamples,
          rmsLevel: rms,
          peakLevel: this._statsPeak,
          clippedSamples: this._statsClipped,
          silentFrames: this._statsSilentFrames,
        });
        this._resetStats();
      }
    }
  }

  process(inputs, outputs) {
    // Keep output silent so microphone audio is never played back locally.
    const output = outputs[0];
    if (output) {
      for (let ch = 0; ch < output.length; ch++) {
        output[ch].fill(0);
      }
    }

    if (this._muted) return true;

    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channelData = input[0];
    if (!channelData || channelData.length === 0) return true;

    if (this._inputRate === TARGET_SAMPLE_RATE) {
      for (let i = 0; i < channelData.length; i++) {
        this._pushSample(channelData[i]);
      }
      return true;
    }

    const kernel = this._kernel;
    const kLen = kernel.length;
    const history = this._history;

    for (let i = 0; i < channelData.length; i++) {
      for (let j = kLen - 1; j > 0; j--) {
        history[j] = history[j - 1];
      }
      history[0] = channelData[i];

      let filtered = 0;
      for (let j = 0; j < kLen; j++) {
        filtered += history[j] * kernel[j];
      }

      if (!this._hasPrev) {
        this._prevFiltered = filtered;
        this._hasPrev = true;
      }

      while (this._phase < 1.0) {
        const frac = this._phase;
        this._pushSample(this._prevFiltered * (1.0 - frac) + filtered * frac);
        this._phase += this._step;
      }

      this._phase -= 1.0;
      this._prevFiltered = filtered;
    }

    return true;
  }
}

registerProcessor("aerovoice-capture-processor", AeroVoiceCaptureProcessor);
