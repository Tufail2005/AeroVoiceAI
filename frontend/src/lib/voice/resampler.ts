import { AUDIO_IN_SAMPLE_RATE, PCM_FRAME_SAMPLES } from "./protocol";

/** Clamp Float32 sample to [-1, 1] and convert to signed 16-bit PCM. */
export function float32ToInt16(sample: number): number {
  if (!Number.isFinite(sample)) return 0;
  const clamped = Math.max(-1, Math.min(1, sample));
  return clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
}

/** Build a normalized causal Hamming-windowed sinc low-pass FIR kernel. */
export function designLowPassKernel(
  inputSampleRate: number,
  targetSampleRate: number,
  taps = 31,
): Float32Array {
  if (inputSampleRate <= targetSampleRate) {
    const identity = new Float32Array(1);
    identity[0] = 1;
    return identity;
  }

  const oddTaps = taps % 2 === 0 ? taps + 1 : taps;
  const kernel = new Float32Array(oddTaps);
  const center = (oddTaps - 1) / 2;
  // Cutoff slightly below output Nyquist (0.45 * targetRate) to attenuate aliasing.
  const fc = (0.45 * targetSampleRate) / inputSampleRate;

  let sum = 0;
  for (let n = 0; n < oddTaps; n++) {
    const k = n - center;
    const sinc =
      k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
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

/**
 * Streaming anti-aliased mono resampler that accumulates exact 16 kHz PCM16 LE
 * frames (default: 320 samples / 640 bytes / 20 ms).
 * Preserves filter delay line and exact double-precision fractional phase across
 * arbitrary input chunk boundaries to prevent clicks and cumulative sample drift.
 */
export class StreamingPCMResampler {
  private readonly inputRate: number;
  private readonly outputRate: number;
  private readonly step: number;
  private readonly frameSamples: number;
  private readonly kernel: Float32Array;
  private readonly history: Float32Array;
  private readonly filteredPrev = { value: 0, initialized: false };
  private phase = 0;
  private frameBuffer: Int16Array;
  private frameOffset = 0;
  private totalInputSamples = 0;
  private totalOutputSamples = 0;

  constructor(
    inputSampleRate: number,
    outputSampleRate: number = AUDIO_IN_SAMPLE_RATE,
    frameSamples: number = PCM_FRAME_SAMPLES,
  ) {
    if (!(inputSampleRate > 0) || !(outputSampleRate > 0)) {
      throw new Error("Sample rates must be positive numbers.");
    }
    this.inputRate = inputSampleRate;
    this.outputRate = outputSampleRate;
    this.step = inputSampleRate / outputSampleRate;
    this.frameSamples = frameSamples;
    this.kernel = designLowPassKernel(inputSampleRate, outputSampleRate, 31);
    this.history = new Float32Array(this.kernel.length);
    this.frameBuffer = new Int16Array(frameSamples);
  }

  get inputSampleRate(): number {
    return this.inputRate;
  }

  get outputSampleRate(): number {
    return this.outputRate;
  }

  get emittedOutputSamples(): number {
    return this.totalOutputSamples;
  }

  get processedInputSamples(): number {
    return this.totalInputSamples;
  }

  /** Clear delay line, resampling phase, and partial PCM frame buffer. */
  reset(): void {
    this.history.fill(0);
    this.filteredPrev.value = 0;
    this.filteredPrev.initialized = false;
    this.phase = 0;
    this.frameOffset = 0;
  }

  /** Push a Float32 mono input chunk and emit any completed 640-byte PCM16 LE frames. */
  process(input: Float32Array, onFrame: (frame: Int16Array) => void): void {
    const len = input.length;
    if (len === 0) return;

    this.totalInputSamples += len;

    // Fast path when hardware AudioContext already runs at 16 kHz.
    if (this.inputRate === this.outputRate) {
      for (let i = 0; i < len; i++) {
        this.pushOutputSample(input[i], onFrame);
      }
      return;
    }

    const kernel = this.kernel;
    const kLen = kernel.length;
    const history = this.history;

    // Filter each incoming sample through the causal FIR kernel and emit interpolated outputs.
    for (let i = 0; i < len; i++) {
      // Shift delay line by 1 sample (31 taps is tiny and cache-friendly).
      for (let j = kLen - 1; j > 0; j--) {
        history[j] = history[j - 1];
      }
      history[0] = input[i];

      let filtered = 0;
      for (let j = 0; j < kLen; j++) {
        filtered += history[j] * kernel[j];
      }

      if (!this.filteredPrev.initialized) {
        this.filteredPrev.value = filtered;
        this.filteredPrev.initialized = true;
      }

      // Emit output samples whenever phase falls within [0, 1) of this input interval.
      while (this.phase < 1.0) {
        const frac = this.phase;
        const sample =
          this.filteredPrev.value * (1.0 - frac) + filtered * frac;
        this.pushOutputSample(sample, onFrame);
        this.phase += this.step;
      }

      this.phase -= 1.0;
      this.filteredPrev.value = filtered;
    }
  }

  private pushOutputSample(
    sample: number,
    onFrame: (frame: Int16Array) => void,
  ): void {
    this.frameBuffer[this.frameOffset++] = float32ToInt16(sample);
    this.totalOutputSamples++;

    if (this.frameOffset === this.frameSamples) {
      const completed = this.frameBuffer;
      this.frameBuffer = new Int16Array(this.frameSamples);
      this.frameOffset = 0;
      onFrame(completed);
    }
  }
}
