# SERAF-003 · Engineering Foundation

Статус на 11 декабря 2026 года. Ручная приёмка MAGA впереди.

`architecture_approved: false`

- Configuration и runtime определяют параметры запуска, доступные устройства, precision, политику SDPA и seed.
- Audio и data реализуют блочный анализ WAV, явный допуск, воспроизводимый split, lazy Dataset и collate.
- Checkpoint v1 сохраняет model/EMA, optimizer по именам параметров, scheduler/scaler, позицию обучения, конфиг и RNG. Запись в staging-каталог завершается checkpoint marker и атомарной публикацией. Повреждённые или неполные сохранения обнаруживаются по структуре и SHA-256.
- Текущее задание задаёт CLI info и data scan/validate/split/stats, две выборки train/validation и обязательный composition ID. Из локального ТЗ использованы совместимые требования к аудио, контролю допуска, оконным маскам и GradScaler.

## Ограничения

- Фактические CUDA kernels, зависимости, объём доступной VRAM и операции WAV ожидают ручной проверки на целевых машинах.
- Checkpoint рассчитан на single-process dense torch states. EMA представляется модулем. Для RNG NumPy сохраняется глобальное состояние legacy numpy.random, для CUDA — состояния инициализированного runtime. Внешние RNG generators принадлежат вызывающему коду. Побитовая идентичность между устройствами не гарантируется.
- Загрузка checkpoint держит CPU tensors и снимок текущих состояний для отката. Пиковая память зависит от размера модели и optimizer. Для возобновления CUDA RNG сохраняй видимый порядок GPU; для переноса с другой топологии передай `restore_rng=False`.
- Вручную подтверждай группы альтернативных версий, держи опубликованные split поколения и checkpoints неизменяемыми во время чтения. Пустые локальные каталоги не входят в Git.

Сборки, тесты, обучение и запуск кода не выполнялись.

## SERAF-004 · 12 декабря 2026

Текущий статус IMPLEMENTATION, architecture_approved: true (исторический статус SERAF-003 выше не актуален). TODO 05–09 реализованы в исходниках: VAE, bounded context, spectral losses, discriminator, Stage A training/resume, WAV reconstruction and frozen codec. Frozen codec uses weighted population statistics from all approved train tracks, FP32 posterior means, and SHA-256 of named weights; no optimizer in frozen artifact. Stage B not implemented. Manual acceptance remains outstanding.

## Stage B · implementation complete in source

TODO 10–16: full-track v2 dataset/cache, byte text encoder, full-track flow transformer, joint training/resume, EMA inference, contextual WAV export, Python API documentation. No new CLI per MAGA. Existing Stage A CLI remains. Schema v2 requires fresh inventory/split; frozen statistics must be recomputed after any split change. Training and inference have not been executed. No measured memory, sound quality or throughput results.
