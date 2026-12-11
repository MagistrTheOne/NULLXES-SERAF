# SERAF · Архитектура

Статус RESEARCH / ARCHITECTURE

`architecture_approved: false`

SERAF-003 задаёт границы обработки данных. Исходный аудиоматериал утверждает MAGA. Допуск связан с SHA-256 файла, а выборки формируются по подтверждённым композициям до нарезки окон. Общий вход будущего Codec и Renderer — float32 stereo 48 kHz. Авторские WAV-миксы дают сигнал для кодирования и моделирования микса. Для supervised stem или SCORE-пайплайна требуются отдельно подтверждённые цели.

| Компонент | Статус | Кандидат |
| --- | --- | --- |
| Codec | CANDIDATE | Continuous Stereo VAE, варианты C25/C50/C100 для сравнения |
| Composer | CANDIDATE | Hierarchical Symbolic Composer с autoregressive генерацией |
| Renderer | CANDIDATE | Joint multitrack Flow Matching DiT Renderer |

### Вопросы для MAGA

- Rate и dimension латента, способ стереокодирования, receptive field и критерии качества Codec.
- Формат SCORE, источники разметки, vocabulary и уровни иерархии Composer.
- Conditioning и набор подтверждённых целей Renderer, режимы для mix и multitrack.
- Границы вариантов C25/C50/C100 и профилей NANO/BASE/PRO.
- Контроль rolling bass через SCORE constraints, conditioning и оценку результата.
- Критерии architecture freeze, воспроизводимость обучения, состав и лицензирование корпуса.
