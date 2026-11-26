"""Recalculate every score in the report from saved dev predictions."""
import json
from pathlib import Path

import pandas as pd


def render(artifacts, metrics_function, intents, slot_types):
    artifacts = Path(artifacts)
    quant = pd.read_csv(artifacts / "quantization.csv")
    trials = pd.read_csv(artifacts / "distillation.csv")
    metric_names = ["quality", "intent_accuracy", "slot_micro_f1", "frame_exact_match", "valid_json_rate"]
    dev_set = None

    def verify(name):
        nonlocal dev_set
        directory = artifacts / "eval" / name
        rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
        gold = [(r["id"], r["gold"]) for r in rows]
        if dev_set is None:
            dev_set = gold
        if gold != dev_set or len(rows) != 256:
            raise ValueError(f"{name}: другая выборка dev")
        computed = metrics_function([r["prediction"] for r in rows], [r["gold"] for r in rows], intents, slot_types)
        stored = json.loads((directory / "metrics.json").read_text())
        if any(abs(stored[k] - computed[k]) > 1e-8 for k in metric_names):
            raise ValueError(f"{name}: метрики не совпали с предсказаниями")
        return computed

    all_names = list(dict.fromkeys(["baseline", *quant.run, "teacher", *trials.run, "student_sft"]))
    metrics = {name: verify(name) for name in all_names}
    for data in (quant, trials):
        for _, r in data.iterrows():
            if any(abs(r[k]-metrics[r.run][k]) > 1e-8 for k in metric_names):
                raise ValueError(f"{r.run}: ошибка в CSV")
    def table(names):
        lines = ["| Запуск | Quality | Intent Accuracy | Slot Micro F1 | Frame Exact Match | Valid JSON Rate |",
                 "|---|---:|---:|---:|---:|---:|"]
        for n in names:
            lines.append("| " + " | ".join([n, *[f"{metrics[n][k]:.4f}" for k in metric_names]]) + " |")
        return "\n".join(lines)

    q = lambda n: metrics[n]["quality"]

    def quality_change(before, after):
        delta = q(after) - q(before)
        if round(delta, 4) == 0:
            return "осталась прежней"
        direction = "выросла" if delta > 0 else "снизилась"
        return f"{direction} на {abs(delta):.4f}"

    winner = trials.loc[trials["quality"].idxmax()]
    differences = [("Корпус калибровки", "gptq_mass", "gptq_wiki"),
                   ("Размер группы", "gptq_mass", "gptq_g64"),
                   ("Первый и последний блоки в BF16", "gptq_mass", "gptq_edges"),
                   ("Коэффициент сглаживания", "smooth_05", "smooth_08")]
    lines = ["# ДЗ 7. Квантизация и дистилляция", "",
             "По русской голосовой команде модель возвращает JSON с intent и slots. Все прогоны сделал на NVIDIA A100 с 80 ГБ памяти. Для оценки взял одни и те же 256 примеров MASSIVE dev с сидом 42. Quality считаю как среднее Intent Accuracy и Slot Micro F1. В F1 учитываю повторяющиеся слоты.", "",
             "## Квантизация Qwen3-1.7B", "", table(quant.run.tolist()), "",
             "Каждый раз начинал с исходной Qwen3-1.7B. Для GPTQ и AWQ взял симметричную 4-битную квантизацию весов с группами по 128. В `gptq_g64` уменьшил размер группы до 64, а в `gptq_edges` оставил первый и последний блоки в BF16. В SmoothQuant квантизовал веса и активации до 8 бит и проверил два значения `alpha`, 0,5 и 0,8.", "",
             "К каждому из 32 запросов MASSIVE train подобрал фрагмент WikiText train той же длины в токенах.", "",
             "| Что менял | Исходный запуск | С чем сравнивал | Разница в Quality |",
             "|---|---|---|---:|"]
    for label, a, b in differences:
        lines.append(f"| {label} | `{a}` | `{b}` | {q(b)-q(a):+.4f} |")
    best_quant = max((name for name in quant.run if name != "baseline"), key=q)
    _, a, b = max(differences, key=lambda pair: abs(q(pair[2])-q(pair[1])))
    lines.extend(["", f"Самая большая разница в Quality вышла между `{a}` и `{b}`. Смена корпуса почти не отразилась на Quality. Доля валидного JSON у GPTQ при этом упала с {metrics['gptq_mass']['valid_json_rate']:.1%} на MASSIVE до {metrics['gptq_wiki']['valid_json_rate']:.1%} на WikiText.", "",
                  f"При той же калибровке на MASSIVE Quality {quality_change('gptq_mass', 'awq_mass')} после перехода с GPTQ W4 на AWQ. Среди сжатых моделей по Quality впереди `{best_quant}`. Разница с исходной Qwen3-1.7B составила {abs(q(best_quant)-q('baseline')):.4f}.", "",
                  "## Дистилляция", "", table(["baseline", "teacher", "student_sft"]), "",
                  f"Qwen3-32B набрала на {q('teacher')-q('baseline'):.4f} больше исходной модели по Quality. Из 1024 ответов учителя на train, полученных жадным декодированием, {int(trials.examples.max())} прошли проверку схемы JSON и вошли в самую большую обучающую выборку.", "",
                  "Дообучал все веса исходной Qwen3-1.7B с AdamW, микробатчем 1 и накоплением градиента на восьми примерах. Loss считал только по токенам ответа учителя.", "",
                  table(trials.run.tolist()), "" ])
    for _,r in trials.iterrows():
        lines.append(f"- `{r.run}`. Скорость обучения {r.lr:g}, эпох {r.epochs}, примеров {r.examples}.")
    if "more_data" in metrics:
        lines.extend(["", f"При трёх эпохах и скорости обучения 0,00001 сравнил 512 и 1000 ответов учителя. На большей выборке было больше шагов оптимизатора, и Quality {quality_change('more_epochs', 'more_data')}."])
    lines.extend(["", f"При 0,00001 разница между одной и тремя эпохами составила {abs(q('more_epochs')-q('low_lr')):.4f}. За одну эпоху при повышении скорости обучения с 0,00001 до 0,00003 Quality {quality_change('low_lr', 'high_lr')}.", "",
                  f"По dev выбрал `{winner.run}`. После загрузки `student_sft` Quality {quality_change('baseline', 'student_sft')} относительно исходной модели. Ученик набрал {100*q('student_sft')/q('teacher'):.1f}% от Quality учителя при пороге 90%."])
    Path("report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
