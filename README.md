# Plan-and-Execute агент для фінансових розрахунків

## 1. Опис

Фінансовий асистент з архітектурою **Plan-and-Execute** у **LangGraph**. На відміну від ReAct у ДЗ1, агент спочатку складає повний план, потім виконує його по одному кроку і після кожного кроку вирішує, чи план ще актуальний.

LLM — OpenAI `gpt-4.1` через `langchain-openai` (`temperature=0`). Ключ читається з `.env` цього проєкту (`OPENAI_API_KEY`). Якщо ключ має префікс `sk-or-` або задано лише `OPENROUTER_API_KEY`, той самий клієнт іде на OpenRouter.

Домен той самий, що в ДЗ1: курси, конвертація, кредит, депозит. Курси — фіксований знімок `mock-fx-snapshot-2026-11-30`.

## 2. Архітектура

```
START → planner → executor ─┬─(transfer_funds)─→ hitl ──→ replanner
                            ├─(пауза демо)────→ pause ─→ replanner
                            └─(звичайний крок)────────→ replanner
                                                          │
                                              completed? ─┼─ ні → executor
                                                          └─ так → END
```

| Вузол | Що робить |
|---|---|
| `planner` | `with_structured_output(Plan)`: `goal` і `steps`. Кожен крок називає один tool. |
| `executor` | Один крок за ітерацію. Безпечний tool виконується одразу. `transfer_funds` лише записується в `pending_action`. |
| `hitl` | `interrupt()` з назвою tool і параметрами. Після resume: approve виконує збережені args, edit — нові, reject — не викликає tool. |
| `pause` | Окремий `interrupt()` після N-го кроку, щоб показати відновлення з файлу. |
| `replanner` | `with_structured_output(ReplanDecision)`: `continue`, `replan` або `finish`. `replan` замінює лише хвіст плану, уже зроблені кроки не повторюються. |

`interrupt()` стоїть в окремому вузлі, а не поруч із викликом LLM. Після resume вузол стартує спочатку; якби модель викликалась у тому самому вузлі, вона могла б запропонувати іншу дію.

Стан: `messages`, `goal`, `plan`, `current_step`, `results`, `completed`, `pending_action`, `replan_log`. Checkpointer — `SqliteSaver` на файл `agent_state.db` (не `:memory:`). Сесія — це `thread_id`.

## 3. Інструменти

Чотири tools з ДЗ1 у `tools.py`, з Pydantic-валідацією:

- `get_exchange_rate(base, target)`
- `convert_currency(amount, from_currency, to_currency)`
- `calculate_loan_payment(principal, annual_rate, years)`
- `calculate_compound_interest(...)`

Додатково:

- `search_knowledge(query)` — база знань, не для чисел;
- `transfer_funds(from_account, to_account, amount, currency)` — незворотний переказ, лише після підтвердження людини.

## 4. База знань

`knowledge.py` кладе 10 документів у ChromaDB (`PersistentClient`, каталог `chroma_db`, колекція `finance_knowledge`). Ембединги — `all-MiniLM-L6-v2`. Тексти навчальні, не витяг із закону. Теми: ліміт ФГВФО 600 000 грн у мирний час і повна гарантія під час воєнного стану, податок 18% + 5% на відсотки, ануїтет, капіталізація, реальна ставка, дострокове погашення, гривневий і доларовий вклад, mock-курси, поділ великого вкладу, ліміти валідації.

`search_knowledge` повертає топ-3. Модель викликає його сама, як звичайний tool.

## 5. Ризиковий tool і HITL

`transfer_funds` нічого не списує з банку: повертає JSON `status=transferred` і номер операції. Перед викликом граф зупиняється. Людина бачить tool і args.

- `approve` — виконати як є;
- `reject` — tool не викликається, у результаті «Відхилено оператором», далі план завершується;
- `edit` — виконати з новими args після тієї самої валідації.

Без checkpointer `interrupt()` не працює. Resume — це `Command(resume=...)` з тим самим `thread_id`.

## 6. Запуск

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # вписати OPENAI_API_KEY

pytest -q                       # tools, валідація переказу, логіка replan (без API)
python knowledge.py             # 10 документів і пробний пошук
python demo_persistence.py start    # перший процес: стоп після кроку 1
python demo_persistence.py resume   # другий процес: той самий thread_id
python demo_persistence.py threads  # session-a і session-b
python demo.py plan
python demo.py rag
python demo.py hitl
python repeat_runs.py              # 5 однакових прогонів → runs/stability_summary.json
```

Повний прогін записано в `demo_output.txt`. Стан усіх сесій лежить у `agent_state.db`.

## 7. Результати

Провайдер прогону: OpenAI `gpt-4.1`, ключ з `.env` цього проєкту.

**Persistence.** `thread_id=persist-001`. Після першого процесу в базі крок 1: курс EUR→UAH = 45.1087, `next=('pause',)`, `completed=False`. Новий процес прочитав той самий файл і продовжив з паузи: крок 2 конвертував 1000 EUR у 45 108.70 UAH, потім `finish`.

**Незалежні сесії.** `session-a`: 100 USD → 398 PLN. `session-b`: кредит 100 000 грн, 18%, 2 роки → платіж 4 992.41 грн. Плани і результати різні.

**Plan-and-Execute.**

- Простий запит: один крок `convert_currency`, 1500 USD = 1380 EUR, `finish`.
- Складний: 10 000 USD під 4% на 5 років дають 12 209.97 USD. Ті самі 10 000 USD спочатку стали 415 000 грн, депозит під 14% виріс до 832 328.06 грн, зворотна конвертація — 20 056.10 USD. Чотири `continue`/`finish`, без зайвого перепланування. Гривневий вклад номінально більший за цим курсом; податок і курсовий ризик калькулятор не враховує.
- Replan: 20 000 USD = 830 000 грн. Після `search_knowledge` ліміт 600 000 грн, і replanner замінив хвіст: депозит 600 000 грн → 792 592.26 грн і залишок 230 000 грн → 303 827.03 грн. Виконані кроки не перегравались.

**Agentic RAG.** Питання про ліміт ФГВФО і податок пішло в `search_knowledge` (двічі), без конвертації. Питання «скільки євро з 1500 доларів» пішло в `convert_currency` і не чіпало базу. Прямий пошук без LLM по ліміту гарантії першим документом повертає картку ФГВФО.

Другий пошук («оподаткування відсотків») не поставив окрему картку про 18% + 5% у топ-3: вище опинились капіталізація і реальна ставка. Модель усе одно зробила висновок про податок із фрагмента про реальну ставку, де податок згадано. Для маленької бази MiniLM плутає близькі фінансові тексти.

**HITL.**

- approve: interrupt показав `transfer_funds` 5000 UAH з UA123456 на UA654321. Після підтвердження статус `transferred`, reference `DC35CAF8`.
- reject: ті самі деталі для 20 000 UAH, відповідь «Відхилено оператором: Занадто велика сума…». Тіло `transfer_funds` не виконувалось, повторних переказів немає.
- edit: модель просила 5000 EUR, людина підставила 1500 EUR. Виконано саме 1500 EUR, reference `86C62D0B`. Replanner не доганяв початкові 5000.

**П'ять однакових прогонів** (`python repeat_runs.py`, `runs/stability_summary.json`). Кожен сценарій ішов 5 разів зі своїм `thread_id`. Перевірка дивиться на послідовність tools, ключові числа й те, чи був `replan` там, де він потрібен.

| Сценарій | Перевірка | Tools | Рішення replanner | Текст плану |
|---|---|---|---|---|
| plan-simple | 5/5 | 5/5 `convert_currency` | 5/5 `finish` | 5/5 |
| plan-complex | 5/5 | 5/5 та сама четвірка | 5/5 `continue ×3 → finish` | 5/5 |
| plan-replan | 5/5 | 5/5 | 5/5 `continue → replan → continue → finish` | 5/5 |
| rag-knowledge | 5/5 | 5/5 лише `search_knowledge` | 5/5 | 5/5 |
| rag-calc | 5/5 | 5/5 лише `convert_currency` | 5/5 `finish` | 5/5 |
| hitl-approve / reject / edit | 5/5 | 5/5 один `transfer_funds` | 5/5 `finish` | 5/5 |

Числа не розійшлись: 1380 EUR, депозити 12 209.97 USD і 20 056.10 USD, поділ 830 000 грн на 600 000 і 230 000. Відмова людини жодного разу не виконала переказ, edit завжди лишав 1500 EUR.

Перший замір розходився лише текстом кроку: інколи без аргументів у дужках і з різними плейсхолдерами суми (`<UAH сума>`, `<UAH_result>`). Після фіксації формату `tool_name(аргументи)` і єдиного токена `<попередній_результат>` повторні 5 прогонів збіглися повністю, включно з текстом плану. Невідома сума в складному порівнянні тепер скрізь `<попередній_результат>`, а виконавець як і раніше підставляє 415 000 грн з попереднього кроку.

## 8. Структура файлів

- `tools.py` — чотири фінансові tools з ДЗ1
- `llm.py` — клієнт OpenAI / OpenRouter
- `knowledge.py` — ChromaDB і `search_knowledge`
- `hitl.py` — `transfer_funds` і вузол підтвердження
- `plan_execute.py` — граф planner / executor / replanner, SqliteSaver
- `demo_persistence.py` — пауза, відновлення, два `thread_id`
- `demo.py` — плани, RAG і HITL
- `repeat_runs.py` — 5 повторів тих самих сценаріїв
- `runs/` — сирі прогони `repeat_1.txt`…`repeat_5.txt` і `stability_summary.json`
- `agent_state.db` — збережений стан
- `demo_output.txt` — вивід прогону
- `tests/` — pytest без виклику LLM
