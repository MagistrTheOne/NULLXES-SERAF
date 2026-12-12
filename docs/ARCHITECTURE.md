# SERAF · Архитектура

IMPLEMENTATION · `architecture_approved: true`

По указанию MAGA продолжить работу выбран базовый вариант из [исследования](TEXT_TO_MUSIC.md). Архитектурная геометрия определена; качество, пригодность корпуса и память ещё не подтверждены запуском.

| Компонент | Геометрия |
| --- | --- |
| Stereo VAE | 48 kHz L/R; widths 48/96/192/384/576/768; strides 4/4/4/3/5; continuous 50 Hz × 64 |
| Text | UTF-8, 6 × 384, 6 heads, SwiGLU 1024, 512 positions |
| DiT | Flow matching, 16 × 768, 12 heads, SwiGLU 2048; 4 frames/position; local/global attention |
| Checkpoint | Один переносимый каталог safetensors + JSON |

Отдельный AR Composer, SCORE и multitrack Renderer не реализуются в текущей очереди. Только утверждённые WAV и описания, обучение с нуля. Стадия A: кодек; стадия B: зафиксированный кодек, текстовый энкодер и DiT.

## TODO-05

`seraf/codec.py`: энкодер и декодер, независимые физические границы записей в батче, явные длины, FP32 posterior, log-variance ограничена [-30,20] для численной устойчивости (инженерное решение, требует приёмки). Обучение использует выборку, eval — среднее. Служебные отсчёты и кадры имеют маски. Контекст длинных WAV и цикл обучения относятся к следующим задачам. Геометрия вошла в единственный YAML и model contract; несовместимые старые контракты не мигрируются молча.

Сборки, тесты, обучение и запуск кода не выполнялись.

## TODO-06

Context uses a conservative derived radius (53 latent frames per pass for this geometry), doubled for reconstruction. Origins are aligned to the global 960-sample grid; reads reuse the existing phase-aligned resampler. Only central samples or frames are stitched. Physical track boundaries retain codec padding. CodecWindowDataset exposes true context separately from the original masked center; no source files are modified. Numerical seam equivalence has not been measured.

## TODO-07

Native FP32 waveform, multiscale L/R and M/S spectral, complex spectral and KL losses; three native spectral discriminator branches with hinge and feature matching. Only fully supported FFT windows are used; scales shorter than a valid center are excluded. Initial loss weights and successful-update schedule in YAML are engineering defaults, not tuned values. Adversarial training requires at least 512 valid samples per participating window.

## TODO-08

Stage A uses deterministic epoch permutations, logical batches (including a smaller final batch), native AdamW, successful-step EMA and LR schedule, AMP/GradScaler, and non-reentrant activation recomputation. Codec and discriminator accumulate separately and update once per logical batch. Short centers below 512 samples use reconstruction only. Current microbatch is explicitly restricted to 1 on every GPU; this is a memory-first implementation, not a measured throughput optimum. Checkpoints are immutable new directories at completed logical batch boundaries; resume checks the split and training contract. Defaults (including 100k updates, EMA .999, warmup 1k) are not tuned.

## TODO-09

CLI codec train/reconstruct/freeze. Freeze explicitly selects EMA, hashes canonical named FP32 weights, computes weighted population mean/std on the entire current train partition using FP32 encoding, and publishes immutable codec_frozen state in the existing v2 envelope. Original resumable checkpoint is retained; frozen state is not resumable Stage A training state. No text synthesis before Stage B. Quality threshold is manual; no automatic certification.

## Stage B

UTF-8 Transformer 6×384 projects to 768; DiT 16×768 with 4-frame patches, alternating shifted local windows and every fourth global attention block. Rectified flow uses x(t)=(1-t)noise+t*data, target data-noise. CFG dropout .1; Euler 32 steps, guidance 3 defaults. Complete generator checkpoint contains live generator, frozen codec and statistics, generator EMA, optimizer/scheduler/scaler/RNG/position. Inference selects EMA and frozen codec only. No CLI additions; Python API is the delivery interface. Parameter count and memory remain estimates pending actual measurement.
