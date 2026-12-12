# Технологический стек SERAF-003

Документация сверена 11 декабря 2026 года. Версии ниже задают кандидатов для ручной приёмки. Проверены наличие указанных PyTorch wheels для CPython 3.11, документированные API и параметры GPU. Фактические версии Python, драйвера и установленных библиотек на машинах MAGA предстоит проверить вручную через `nvidia-smi` и `python -m seraf info`.

| GPU и целевая ОС | Compute capability | Режимы SERAF | Кандидат wheel |
| --- | --- | --- | --- |
| RTX 2080 SUPER 8 GB, Windows 11 x64 | 7.5 | FP32, FP16 | PyTorch 2.9.1 cu128, cp311 win_amd64 |
| RTX PRO 6000 Blackwell 96 GB, Linux x86-64 | 12.0 | FP32, FP16, BF16 | PyTorch 2.15.0 cu134, cp311 manylinux_2_28 |
| NVIDIA H200 141 GB, Linux x86-64 | 9.0 | FP32, FP16, BF16 | PyTorch 2.15.0 cu134, cp311 manylinux_2_28 |
| NVIDIA B300 288 GB, Linux x86-64 | 10.3 | FP32, FP16, BF16 | PyTorch 2.15.0 cu134, cp311 manylinux_2_28 |
| CPU, Windows/Linux | — | FP32 | PyTorch 2.9.1 CPU |

- Compute capabilities сверены по спискам NVIDIA. SM 10.0 cubin совместим с SM 10.3 на уровне семейства архитектуры. В обсуждении PyTorch для B300 опубликованы наблюдения по cu134 и накладным расходам первого вызова отдельных kernels на cu130/cu132. Это наблюдения по указанным операциям, совместимость конкретного вычисления зависит от используемых библиотек. [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus) · [Turing GPU table](https://developer.nvidia.com/cuda/gpus/legacy) · [NVIDIA Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/archive/12.8.0/blackwell-compatibility-guide/index.html) · [PyTorch B300 issue](https://github.com/pytorch/pytorch/issues/202323)
- Для Windows cu128 ориентир полной совместимости CUDA 12.8 GA — драйвер 570.65 или новее с поддержкой RTX 2080 SUPER. Для Linux cu134 выбран R615 или новее с поддержкой конкретного GPU и glibc 2.28+. Runtime CUDA поставляется с wheel и его зависимостями. Для используемых API достаточно wheel и драйвера. [cu128 wheel index](https://download.pytorch.org/whl/cu128/torch/) · [cu134 wheel index](https://download.pytorch.org/whl/cu134/torch/) · [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) · [CUDA 13.4 release notes](https://docs.nvidia.com/cuda/archive/13.4.3/pdf/CUDA_Toolkit_Release_Notes.pdf)
- `torch.cuda` даёт device properties, видимую свободную VRAM через `mem_get_info` и targets wheel через `get_arch_list`. SERAF требует generic native SM совместимой версии и вызывает `is_bf16_supported(including_emulation=False)` на выбранном GPU. Проверка FP16 отражает аппаратную поддержку. Поддержка конкретного kernel зависит от backend и входов. SDPA выбирается PyTorch либо ограничивается math через `sdpa_kernel`. [CUDA API](https://docs.pytorch.org/docs/2.9/cuda.html) · [BF16 API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html) · [SDPA API](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html) · [AMP API](https://docs.pytorch.org/docs/2.9/amp.html)
- SoundFile 0.13.1 использует libsndfile и поддерживает seek/read с float32 и явным порядком каналов. SciPy 1.16.3 поддерживает Python 3.11 и NumPy 2.2.6. Для ресемплинга используются `firwin` и `resample_poly` с явным FIR. [SoundFile 0.13.1](https://github.com/bastibe/python-soundfile/releases/tag/0.13.1) · [SciPy signal implementation](https://github.com/scipy/scipy/blob/v1.16.3/scipy/signal/_signaltools.py) · [SciPy requirements](https://github.com/scipy/scipy/blob/v1.16.3/pyproject.toml) · [NumPy 2.2.6](https://github.com/numpy/numpy/releases/tag/v2.2.6)
- PyYAML 6.0.3 используется с SafeLoader и запретом повторных ключей. SafeTensors 0.7.0 хранит плотные contiguous tensors. Объекты Python, метаданные и связи параметров кодируются в ограниченный JSON-формат SERAF. [PyYAML documentation](https://github.com/yaml/pyyaml.org/blob/master/wiki/PyYAMLDocumentation.md) · [PyYAML 6.0.3](https://github.com/yaml/pyyaml/releases/tag/6.0.3) · [SafeTensors torch API](https://huggingface.co/docs/safetensors/api/torch) · [SafeTensors 0.7.0](https://github.com/safetensors/safetensors/releases/tag/v0.7.0)

Ручные команды установки приведены в [README](../README.md#среда). Установка и вычислительная проверка в рамках SERAF-003 не выполнялись.

## Исследование от 12 декабря 2026 года · обучение и генерация полного трека

Статус RESEARCH, `architecture_approved: false`. [Проектный расчёт SERAF для текста и музыки](TEXT_TO_MUSIC.md) охватывает один конфиг модели и один переносимый checkpoint. Выше сохранены исходные кандидаты SERAF-003. Ниже рассмотрен общий вариант среды для одиночных GPU. Окружение проекта не изменялось.

### Общая основа для x86-64

- Кандидат для CPython 3.11 x64 на Linux и Windows — PyTorch 2.15.0 с CUDA 13.2. Официальный [индекс cu132](https://download.pytorch.org/whl/cu132/torch/) содержит сборки `cp311` для `manylinux_2_28_x86_64` и `win_amd64`. Наличие wheel подтверждает доступность пакета. Фактические Python, glibc, драйвер, версия CUDA в torch и доступные GPU конкретного хоста не проверялись.
- В [матрице релиза v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/RELEASE.md#pytorch-cuda-support-matrix) для 13.2.1 перечислены SM 7.5, 8.0, 8.6, 9.0, 10.0, 12.0 на Linux x86 и Windows. [Анонс 2.15](https://pytorch.org/blog/pytorch-2-15-release-blog/) и [описание сборочной среды Linux](https://github.com/pytorch/pytorch/blob/v2.15.0/.ci/docker/common/install_cuda.sh) указывают 13.2.2. Поэтому покрытие конкретного wheel требует сверки через [get_arch_list](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.get_arch_list.html). Матрицу x86 нельзя переносить на ARM64.
- Для Linux x86-64 с указанным стеком ориентир **615.71.09 или новее с поддержкой конкретной GPU**. [CUDA 13.2 Update 2](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html) указывает 595.71.05, но [матрица cuDNN 9.26.0 для CUDA 13.x](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.0/reference/support-matrix.html) указывает более высокий порог 615.71.09. В [релизе драйвера R615](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-615-71-09/index.html) перечислены T4 и Blackwell. Нижняя граница R580 для совместимости внутри CUDA 13.x имеет [ограничения по PTX и новым возможностям](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). Для Windows в строке cuDNN стоит N/A. Существующий вариант Windows для RTX 2080 SUPER здесь не пересматривается. Системный Toolkit и версия runtime в wheel проверяются отдельно.

| Целевая карта целиком | SM | Номинальная память | Политика обучения и генерации |
|---|---|---|---|
| NVIDIA T4 | 7.5 | 16 ГБ | FP16 AMP, при обучении GradScaler |
| H200 | 9.0 | 141 ГБ | BF16 AMP при аппаратной поддержке |
| B200 | 10.0 | 180 ГБ | BF16 AMP при аппаратной поддержке |
| B300 | 10.3 | 288 ГБ | BF16 AMP, учесть особенности SM 10.3 |
| RTX PRO 6000 Blackwell | 12.0 | 96 ГБ | BF16 AMP при аппаратной поддержке |

[NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [Compute capability](https://developer.nvidia.com/cuda/gpus) · [Номиналы памяти и MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) · [Поддержка BF16 с Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) · [Проверка BF16 без эмуляции](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.is_bf16_supported.html)

Считать доступную память по видимому устройству, включая ограничения MIG и занятую VRAM. Указанные ГБ не равны свободным GiB. Общий cubin SM 10.0 применим к SM 10.3 по [правилу совместимости NVIDIA](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html). Специализированные цели с суффиксом `a` не дают такой гарантии. Есть [сообщение о задержке первого вызова на B300 с cu132](https://github.com/pytorch/pytorch/issues/202323). Оно касается конкретных операций, время генерации SERAF неизвестно.

### Источники расчёта

- Геометрия моделей и распределение вычислений взяты для сравнения из [MusicGen Stereo](https://huggingface.co/facebook/musicgen-stereo-small/blob/main/config.json), [Magenta RT](https://arxiv.org/abs/2508.04651), [ACE-Step 1.5](https://arxiv.org/abs/2602.00744), [Stable Audio 3](https://arxiv.org/abs/2605.17991), [StepAudio 3 Music](https://arxiv.org/abs/2609.16034) и [εar-VAE2](https://arxiv.org/abs/2608.19843). Привязка чисел к статьям и конфигам дана в [обзоре](TEXT_TO_MUSIC.md). Модели, токенизаторы, аудио и обученные параметры не загружались.
- Длинный контекст и формирование структуры — [Long-form music generation](https://arxiv.org/abs/2404.10301), [MusicLayout](https://arxiv.org/abs/2608.09035). Текстовый вход — [байтовое представление](https://arxiv.org/abs/2105.13626) и [структурированные описания музыки](https://arxiv.org/abs/2611.00685). Методы обучения — [Flow Matching](https://arxiv.org/abs/2210.02747) и [classifier-free guidance](https://arxiv.org/abs/2207.12598).
- Память и перенос состояния — [SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html), [перевычисление активаций](https://docs.pytorch.org/docs/2.15/checkpoint.html), [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html), [AMP](https://docs.pytorch.org/docs/2.15/amp.html), [накопление градиентов](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html), [GradScaler](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/amp/grad_scaler.py), [выборочное чтение SafeTensors](https://huggingface.co/docs/safetensors/index).

Источники проверены по опубликованным текстам 12 декабря 2026 года. Размеры модели и бюджеты SERAF в исследовании получены арифметически. Пик VRAM, скорость, перенос состояния, качество звука и совместимость установленных библиотек на целевых машинах не подтверждены.

## Дополнительная сверка 12 декабря 2026

Нативные API: [SDPA backend](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html), [checkpoint use_reentrant=False](https://docs.pytorch.org/docs/2.15/checkpoint.html), [SafeTensors](https://huggingface.co/docs/safetensors/en/index). [ACE-Step 1.5](https://huggingface.co/docs/diffusers/api/pipelines/ace_step) и [его VAE](https://huggingface.co/ACE-Music/ace-step-v1.5-1d-vae-stable-audio-format) — архитектурные референсы, не зависимости и не источник весов. Не вводить обязательный Diffusers, Transformers, FlashAttention или отдельные окружения. Наличие предустановленных библиотек зависит от образа; фактические версии не проверены. Никакой автоматической установки.

## Stage B implementation

Native torch SDPA, non-reentrant activation checkpointing, AdamW, AMP, safetensors; no new dependencies or pretrained artifacts. Text and DiT use FP32 master parameters and EMA; flow integration is FP32, codec decoding uses selected autocast. Full-track memory remains unmeasured; conservative query chunk 256 and microbatch 1. No guaranteed T4 fit or quality claim. Existing stable API references above remain applicable; installed versions are to be checked by MAGA.
