# NULLXES SERAF

NULLXES GROUP · MUSIC RESEARCH DIVISION · SERAF-003

Статус RESEARCH / ARCHITECTURE · `architecture_approved: false`

Инфраструктура для авторских WAV-миксов MAGA. Включает конфигурацию и диагностику CPU/CUDA, анализ и экспорт WAV, инвентаризацию, проверку допуска, групповой split, PyTorch Dataset и сохранение состояния обучения.

## Среда

В корне проекта вручную используй существующий Python 3.11.9 x64. Команды ниже устанавливают одну сборку PyTorch и общие зависимости. Для Linux используй Python 3.11 x86-64 и образ с драйвером из матрицы. [Версии, источники и требования GPU](docs/TECH_STACK.md)

```powershell
# Windows 11 / RTX 2080 SUPER
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# Общие зависимости Windows и Linux
python -m pip install numpy==2.2.6 scipy==1.16.3 soundfile==0.13.1 PyYAML==6.0.3 safetensors==0.7.0
```

Команда для Linux GPU приведена отдельно.

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
```

Для CPU без CUDA доступен индекс `https://download.pytorch.org/whl/cpu`.

## Запуск вручную

Положи утверждённый исходный материал в `data/raw/`. Первый scan даст SHA-256 и строки инвентаризации. Заполни `data/manifests/approvals.json` для конкретных файлов по [схеме допуска](docs/DATA_FORMAT.md), затем повтори scan. Для split нужны минимум две независимые утверждённые композиции.

```powershell
python -m seraf --help
python -m seraf info
python -m seraf data scan --config configs/seraf.yaml
python -m seraf data validate --config configs/seraf.yaml
python -m seraf data split --config configs/seraf.yaml
python -m seraf data stats --config configs/seraf.yaml
```

stdout содержит JSON, ошибки CLI идут в stderr с кодом 2. Scan инвентаризирует также отклонённые WAV. Validate сверяет сохранённые строки с повторным чтением источников и файла допуска, возвращает 2 при расхождении или отсутствии пригодного материала. Split повторно проверяет свежесть инвентаризации. Stats читает последнюю инвентаризацию с диска. После изменения файлов, допусков или настроек анализа выполни scan и split заново.

Один файл `configs/seraf.yaml` задаёт общий `seed`, секции `runtime` и `dataset`. Все команды читают его по умолчанию. `info` работает без исходных WAV. Пути заданы относительно каталога запуска. `--set` принимает полное имя поля или уникальное короткое имя. Повторное переопределение одного поля запрещено.

```powershell
python -m seraf info --set device=cpu --set precision=fp32
python -m seraf data split --config configs/seraf.yaml --set dataset.train_ratio=0.8
```

При переопределении seed или train_ratio для split загружай Dataset с теми же значениями. `configs/seraf.yaml` задаёт окна и шаг по 8 секунд, deterministic crop и drop хвоста. Это параметры подготовки данных.

## Python API

- `seraf.runtime` предоставляет `cuda_devices`, `select_runtime`, `seed_runtime` и `Runtime.attention_context()`. Политика math действует внутри контекста, auto использует диспетчеризацию PyTorch. `Runtime.autocast()` выбирает точность вычислений, `Runtime.grad_scaler()` создаёт GradScaler только для FP16. На T4 режим auto выбирает FP16, на Blackwell с аппаратной поддержкой BF16 — BF16. Явный запрос недоступного устройства или режима отклоняется.
- `seraf.audio.io` читает нативные фреймы и экспортирует WAV в отдельный output root. Вызывающий передаёт `raw_root`, `output_root` и subtype `FLOAT` или `PCM_24`. Экспорт создаёт новый файл; родительский каталог должен существовать.
- `AudioWindowDataset(config, "train", epoch=...)` и `collate_audio` из `seraf.data.dataset` предназначены для `DataLoader`. Для validation обычно выбирай deterministic crop. На Windows создавай DataLoader с workers внутри блока `if __name__ == "__main__"`. Новую эпоху передавай новому экземпляру Dataset до создания workers.
- `save_checkpoint` и `load_checkpoint` из `seraf.checkpoint.serialization` принимают модель, optimizer, model config и при наличии EMA, scheduler и GradScaler. Формат v2 поддерживает именованные оптимизаторы и расписания, стадию и контракт обучения. `TrainingPosition` содержит global step, epoch, индекс следующего логического батча и счётчики оптимизаторов. Для чтения весов без оптимизатора используй `load_weights` с именами подмодулей `model` или `ema`, стадией и контрактом модели. V1 доступен для полного восстановления прежнего состояния. При сохранении останови изменения состояния. При восстановлении сначала создай scheduler, затем загружай checkpoint. SHA-256 проверяет целостность. Храни checkpoint в доверенном локальном каталоге.

Передавай одинаковый тип устройства через `device=runtime.device` при сохранении и загрузке состояния одной GPU. Номер CUDA может меняться. Режим без `device` сохраняет прежнее поведение с RNG всех видимых GPU. При смене топологии можно явно выбрать `restore_rng=False`. Переход FP16 → BF16 отключает сохранённый scaler, обратный переход инициализирует новый. Смена режима сопровождается предупреждением. При продолжении FP16 сохраняется масштаб. Откат использует системную RAM. Побитовая идентичность не гарантируется.

[Архитектурные кандидаты](docs/ARCHITECTURE.md) · [Контракты данных и ограничения](docs/DATA_FORMAT.md) · [Статус реализации](docs/DEVELOPMENT_STATUS.md)

## Stage A · собственный Stereo VAE

После подтверждения WAV и публикации split (см. выше):

```powershell
python -m seraf codec train --batches 100 --checkpoint-root checkpoints --set runtime.device=cuda
python -m seraf codec train --batches 100 --checkpoint-root checkpoints --resume checkpoints/codec-000000000100 --set runtime.device=cuda
python -m seraf codec reconstruct --checkpoint checkpoints/codec-000000000200 --source data/raw/track.wav --output-root outputs --output outputs/reconstruction.wav
python -m seraf codec freeze --checkpoint checkpoints/codec-000000000200 --output checkpoints/codec-frozen
```

Команды одинаковы в Linux и PowerShell; подставить реальные пути и имя сохранённого состояния. Каталог outputs создать вручную перед экспортом. Checkpoints неизменяемые, freeze создаёт новый каталог того же формата с EMA-кодеком и статистикой, без optimizer. Исходный checkpoint обучения сохраняется для resume. Использовать freeze после ручной оценки качества; число батчей в примере не означает достаточное обучение. Text-to-music отклоняется до Stage B. Зависимости не устанавливаются автоматически.

## Stage B · Python API (без нового CLI)

Работать из корня репозитория в существующем Python 3.11+ окружении. После обновления manifest v2 заново создать inventory и split; заполнить утверждённые описания в approvals. Не переносить старые frozen checkpoints на изменённый состав train без повторного freeze. Пример ручного Python-сеанса после обучения и оценки Stage A:

```python
from pathlib import Path
from seraf.config import load_config
from seraf.runtime import cuda_devices, select_runtime
from seraf.train_generator import GeneratorTrainer
from seraf.inference import MusicInference

root = Path.cwd()
config = load_config(root / "configs/seraf.yaml", ["runtime.device=cuda"], root, require_raw=True)
runtime = select_runtime(config.runtime, cuda_devices())
trainer = GeneratorTrainer(config, runtime, root / "checkpoints/codec-frozen")
checkpoint = trainer.fit(root / "checkpoints", cache=root / "latent-cache", batches=100)
```

Возобновление в новом процессе: создать GeneratorTrainer с тем же YAML и путём к сохранённому generator checkpoint вместо codec-frozen; вызвать fit с новым количеством батчей. При переносе копировать весь каталог checkpoint, включая complete.json, а не только файл весов. Не держать объект обучения на GPU при генерации. В новом Python-сеансе, без исходного датасета:

```python
from pathlib import Path
from seraf.config import load_config
from seraf.runtime import cuda_devices, select_runtime
from seraf.inference import MusicInference

root = Path.cwd()
config = load_config(root / "configs/seraf.yaml", ["runtime.device=cuda"], root, require_raw=False)
runtime = select_runtime(config.runtime, cuda_devices())
engine = MusicInference(config, runtime, root / "checkpoints/generator-000000000100")
(root / "outputs").mkdir(exist_ok=True)
engine.generate("Instrumental acid techno, melodic synths, no vocals", 180, 2026,
                output=root / "outputs/seraf.wav", output_root=root / "outputs")
```

Пути, описание, длительность и число батчей — примеры, не метрики качества. 100 батчей не гарантируют пригодность генератора. Text-to-music использует только Stage B EMA, общий frozen codec и статистику из одного v2 checkpoint. Старый CLI info/data/codec сохранён; нового CLI нет. Существующий generate CLI остаётся явным отказом, использовать Python API.

Сборки, тесты, обучение и запуск кода не выполнялись.
