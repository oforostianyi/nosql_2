# nosql_2: семантичний пошук за науковими статтями

Репозиторій для завдання 2 курсу NoSQL. Тут я будую пошук по наукових статтях arXiv, який знаходить статті за змістом, а не лише за збігом слів. Кожну статтю перетворюю на ембеддинг (набір із 768 чисел, що описує її зміст), зберігаю ці набори у векторній базі Pinecone і шукаю серед них найближчі до запиту. Далі порівнюю різні способи пошуку: з фільтрами, з розрізанням тексту на шматки і в поєднанні зі звичайним пошуком за словами.

## Структура

```text
.
├── .env                    # API-ключ Pinecone (не комітиться)
├── .env.example            # шаблон для .env
├── .gitignore
├── requirements.txt
├── data/
│   └── arxiv_subset.parquet
├── embeddings/
│   └── embeddings.npy
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   └── 06_hybrid_search.py
└── README.md
```

## Як запустити

### 1. Віртуальне оточення

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Залежності

```bash
pip install -r requirements.txt
```

### 3. Датасет

Для Kaggle потрібен файл `~/.kaggle/kaggle.json` (Account → Create New API Token).

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

Файл `arxiv-metadata-oai-snapshot.json` має лежати в корені репозиторію. Дані та ембеддинги не комітяться.

Якщо замість класичного `kaggle.json` у вас токен `~/.kaggle/access_token` (формат `KGAT_`), CLI версії 1.6.14 його не підтримує. Тоді завантажте напряму через API:

```bash
curl -L -H "Authorization: Bearer $(cat ~/.kaggle/access_token)" \
  -o arxiv.zip "https://www.kaggle.com/api/v1/datasets/download/Cornell-University/arxiv"
unzip arxiv.zip
```

### 4. Ключ Pinecone

Зареєструйтеся на pinecone.io, створіть API-ключ і запишіть його у `.env` (шаблон лежить у `.env.example`):

```bash
cp .env.example .env
```

```text
PINECONE_API_KEY=your-api-key-here
```

### 5. Порядок запуску

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

Скрипти запускаються послідовно: кожен наступний використовує результати попереднього.

Якщо GPU зайнятий іншими задачами, додайте `--device cpu`, наприклад:

```bash
python scripts/02_embed.py --device cpu
```

## Частина 1. Підготовка даних і вибір інструментів

### 1.1. Датасет

У повному датасеті arXiv понад 2,7 мільйона статей. Я взяв із нього 10 000. Перші рядки файлу містять статті 2007 року, тому якби я взяв просто перші 10 000 рядків, усі статті були б з одного року, і фільтри за роками нічого б не показали. Тому скрипт іде по всьому файлу і випадково відбирає статті з усіх років (у коді це називається reservoir sampling). Щоб результат можна було повторити, випадковий вибір закріплено числом `seed=42`.

У вибірці є статті з 2007 по 2026 рік. Найбільше статей у категоріях cs.CV (комп'ютерний зір, 507), cs.LG (машинне навчання, 474), hep-ph (фізика частинок, 470) і quant-ph (квантова фізика, 411). Для кожної статті збережено код на arXiv, назву, анотацію, авторів, рік і категорію. Рік береться з дати першої версії статті. Поле `update_date` для цього не годиться, бо статтю могли оновити через кілька років після публікації.

### 1.2. Pinecone, Qdrant і Chroma

Усі три програми зберігають вектори і шукають серед них найближчі. Відрізняються вони тим, де працюють і хто ними керує.

Pinecone працює лише як хмарний сервіс. Встановити його на свій сервер не можна, код закритий. Зате нічого не треба налаштовувати: створив індекс через сайт або код, і він працює, а коли даних стає більше, сервіс сам виділяє більше ресурсів. Безкоштовного тарифу вистачає для навчальних задач.

Qdrant має відкритий код (ліцензія Apache 2.0). Його можна запустити на своєму сервері або в Docker, а можна взяти платну хмарну версію. Він швидкий, добре фільтрує за додатковими полями і вміє стискати вектори, щоб вони займали менше пам'яті.

Chroma теж відкрита (Apache 2.0). Її найпростіше підключити: вона може працювати прямо всередині Python-програми, без окремого сервера. Тому її часто беруть для швидких дослідів. Для великих навантажень вона підходить гірше.

Я обрав Pinecone, бо для навчального завдання важливо швидко отримати робочий індекс і не піднімати власний сервер. Qdrant я взяв би для реального продукту, де дані мають лишатися на своїх серверах і потрібні складні фільтри. Chroma підійшла б для невеликого досліду на власному комп'ютері.

### 1.3. Чому specter2_base

Модель `all-MiniLM-L6-v2` навчена на звичайних реченнях з інтернету. Вона маленька і швидка (вектор із 384 чисел), але наукові тексти знає погано. Модель `allenai/specter2_base` навчали саме на наукових статтях: вона вчилася розпізнавати, які статті посилаються одна на одну, тобто пов'язані за змістом.

Цитати з картки моделі на Hugging Face (https://huggingface.co/allenai/specter2_base):

> "SPECTER2 has been trained on over 6M triplets of scientific paper citations"

> "Given the combination of title and abstract of a scientific paper or a short texual query, the model can be used to generate effective embeddings"

У картці також перелічено типи задач, на яких її навчали: Classification (розподіл за класами), Regression (передбачення числа), Proximity (Retrieval), тобто пошук схожих статей, і Adhoc Search, тобто пошук за коротким запитом.

Саме тому модель очікує на вході назву і анотацію статті, розділені токеном `[SEP]`. Для пошуку по arXiv це важливіше, ніж швидкість.

Є два обмеження, про які варто знати.

- Модель найкраще порівнює статтю зі статтею. Короткі запити на кілька слів вона розуміє гірше. Для них у картці є окремий додаток до моделі, `allenai/specter2_adhoc_query`, призначений, як там написано, для "short raw text queries for search tasks". Завдання вимагає саме базову модель, тому я його не підключав. Наслідок видно в частині 5: на запит "BERT fine-tuning" векторний пошук не знаходить статей про BERT.
- Бібліотека `sentence-transformers` не знає цієї моделі як готової. Тому вона рахує вектор як середнє з векторів усіх слів (про це попередження `No sentence-transformers model found ... mean pooling` у виводі скриптів). У прикладі коду з картки вектором береться вектор першого токена (`last_hidden_state[:, 0, :]`). Я перевірив обидва способи на тих самих запитах: видача майже однакова, тож на висновки це не впливає.

### 1.4. Метрика схожості

У картці моделі метрику схожості не названо взагалі. Там немає ні cosine, ні dot product, ні L2, і нічого не сказано про нормування векторів. Тому метрику я вибирав сам.

Я створив індекс Pinecone з `metric="cosine"`. Косинусна схожість дивиться лише на напрям вектора і не залежить від його довжини, тож це найбезпечніший вибір, коли невідомо, як модель розраховувала відстань. До того ж я нормую всі вектори (довжина кожного дорівнює 1). Для таких векторів cosine, dot product і L2 впорядковують результати однаково (доведення в 1.5 і 6.3).

Метрику треба обирати під час створення індексу, бо змінити її потім не можна. Pinecone одразу будує індекс під обрану метрику. Якщо метрика не відповідає тому, які вектори дає модель, пошук усе одно працюватиме, але ставитиме результати не в тому порядку, і помилки ніхто не помітить. Виправити це можна лише одним способом: створити індекс заново і знову завантажити всі вектори.

### 1.5. Cosine і dot product

Косинусна схожість двох векторів a і b дорівнює (a·b) / (|a|·|b|), де a·b означає скалярний добуток, а |a| і |b| довжини векторів. Якщо обидва вектори мають довжину 1, знаменник дорівнює 1·1 = 1, і лишається просто a·b, тобто скалярний добуток.

Скрипт `02_embed.py` нормує всі вектори статей (`normalize_embeddings=True`), а `04_search.py` так само нормує вектор запиту. Тому для наших даних обидві формули дають однакові числа. Це підтверджено на практиці: у `04_search.py` cosine рахується повною формулою з діленням на довжини, dot product без ділення, а топ-5 і самі числа збігаються (0.8601, 0.8502 і так далі).

## Частина 2. Завантаження даних і метадані

В індексі `arxiv-papers` 10 000 векторів по 768 чисел, метрика cosine. Завантаження йде порціями по 200 векторів. Разом із кожним вектором зберігаються додаткові поля: код статті на arXiv (`arxiv_id`), назва, анотація (перші 500 символів), автори (перші 200 символів), рік і категорія.

Анотацію обрізано тому, що Pinecone дозволяє зберігати разом з одним вектором не більше 40 КБ додаткових даних. Повна анотація лишається у файлі `data/arxiv_subset.parquet`. Після пошуку її можна знайти за номером статті: номер вектора `paper_123` означає рядок 123 у цьому файлі. Так і зроблено в `04_search.py`.

## Частина 3. Пошукові запити

### 3.1. Порівняння фільтрів

Обидва пошуки шукають за тим самим запитом "reinforcement learning" (навчання з підкріпленням), але з різними фільтрами.

Фільтр A залишає лише статті з категорії cs.LG за останні 5 років (2022–2026). У видачі лише такі статті: "Human-Inspired Framework to Accelerate Reinforcement Learning" (2023), стаття про розподіл радіочастот за допомогою навчання з підкріпленням (2022), "Hierarchical Control in Multi-Agent Games" (2026). Усі вони прямо про навчання з підкріпленням.

Фільтр B залишає лише статті до 2015 року з будь-якої категорії. Тут видача різноманітніша: "Safe Exploration ... in Reinforcement Learning" (cs.LG, 2014), стаття з математичної оптимізації про процеси Маркова (math.OC, 2008), стаття з теорії ігор про дилему в'язня (nlin.AO, 2004) і навіть короткий філософський есей (cs.AI, 2009).

Різниця пояснюється так. Фільтр A обмежує і рік, і тему, тому видача однорідна. Фільтр B обмежує лише рік, а статей про навчання з підкріпленням до 2015 року у вибірці мало. Тому пошук повертає найближчі за змістом статті з суміжних галузей: математики, теорії ігор, теорії керування. Оцінки схожості тут теж нижчі (0.80–0.83 проти 0.84–0.86), бо по-справжньому близьких статей серед дозволених немає. Pinecone шукає найближчі статті лише серед тих, що проходять фільтр.

### 3.2. Cosine і dot product

Так, топ-5 повністю збігаються, і числа однакові. Причина пояснена в 1.5: усі вектори мають довжину 1, а для таких векторів косинусна схожість і скалярний добуток дають те саме число.

### 3.3. L2-distance

Порядок статей для L2 той самий, а числа інші: відстані від 0.5289 до 0.5613 замість схожості від 0.8601 до 0.8425. Для векторів довжини 1 відстань і схожість пов'язані формулою L2 = √(2 − 2·cosine) (виведення в 6.3). Що більша схожість, то менша відстань. Тому, якщо сортувати за зростанням відстані, вийде той самий порядок, що й за спаданням схожості. Перевірка на першій статті: √(2 − 2·0.8601) = √0.2798 ≈ 0.529, що збігається з виводом.

### 3.4. Ненормалізовані ембеддинги

Якби вектори мали різну довжину, три метрики почали б давати різні результати.

- Cosine лишився б правильним, бо він сам ділить на довжини і дивиться лише на напрям.
- Dot product почав би віддавати перевагу довгим векторам. Стаття з довгим вектором могла б потрапити в топ, навіть якщо за змістом вона далі від запиту, ніж інші.
- L2 залежав би і від напряму, і від довжини. Стаття, близька за змістом, але з набагато довшим або коротшим вектором, опинилася б далеко від запиту.

Тобто топ-5 для трьох метрик розійшлися б, і dot product із L2 давали б гірші результати. У нашому коді вектори нормовані, тому такої проблеми немає.

## Частина 4. Chunking

Chunking означає розрізання довгого тексту на шматки (чанки). Для кожного шматка рахується окремий вектор. Я взяв 30 статей із найдовшими анотаціями (від 301 до 365 слів) і порізав їх двома способами:

- за кількістю слів: шматки по 100 слів, і кожен наступний шматок повторює останні 20 слів попереднього (це перекриття, англійською overlap);
- за реченнями: цілі речення додаються до шматка, доки в ньому не набереться 120 слів.

Перший спосіб дав 122 шматки, другий 97.

### 4.1. Яка стратегія краща

Осмисленіші шматки дає поділ за реченнями. Кожен такий шматок починається з початку речення і закінчується його кінцем, тож його можна прочитати як закінчену думку. При поділі за кількістю слів шматок починається й закінчується де завгодно.

На наших запитах обидва способи знаходять потрібні статті. На запит "Mars rotation and orientation angles" обидва повертають шматки зі статті "Mars orientation and rotation angles" на перших місцях. На запит про гамма-спалахи обидва повертають дві статті про гамма-спалахи. Різниця в тому, що бачить людина: шматок, розрізаний за реченнями, читається як нормальний текст, а шматок за кількістю слів часто починається з уривка.

### 4.2. Розрізані речення

Так, при поділі за кількістю слів розрізані речення є. У виводі `05_chunking.py` видно, що шматок №2 статті про Марс починається з "of Mars. In addition…", а шматок №3 статті про зорі типу Be починається з "velocity. However…". Перші слова тут залишки речення з попереднього шматка, і без початку їх неможливо зрозуміти.

Модель рахує вектор для всього шматка, тому такий уривок додає до вектора трохи шуму: слова без контексту. На коротких анотаціях це майже не впливає на видачу, бо уривок займає кілька слів зі ста. Але на довгих текстах, де речення довгі або шматки маленькі, частка таких уривків зростає, і вектори гірше передають зміст.

### 4.3. Вплив overlap

Я порахував, що буде, якщо змінити перекриття при шматках по 100 слів (для тих самих 30 статей, 9 359 слів):

| Перекриття | Шматків | Слів у шматках разом | У скільки разів більше, ніж у тексті |
| --- | --- | --- | --- |
| 0 слів | 120 | 9 359 | 1.00 |
| 10 слів | 120 | 10 259 | 1.10 |
| 20 слів (як у скрипті) | 122 | 11 199 | 1.20 |
| 50 слів | 181 | 16 909 | 1.81 |

Що більше перекриття, то більше шматків і то більше слів дублюється. При перекритті 50 слів кожне слово в середньому зберігається майже двічі, і векторів стає на половину більше. Це більше місця в базі і більше роботи при завантаженні.

Перевага перекриття в тому, що думка, яка опинилася на межі двох шматків, повністю потрапить хоча б в один із них. Без перекриття кінець думки може бути в одному шматку, а початок в іншому, і жоден із двох векторів не передасть її повністю. Перекриття 10–20% від розміру шматка зазвичай достатньо.

## Частина 5. Гібридний пошук (додатково)

Тут порівнюються три способи пошуку. BM25 це звичайний пошук за словами: він рахує, скільки слів запиту є в назві і анотації статті, і більше цінує рідкісні слова. Векторний пошук шукає за змістом через Pinecone. Гібридний пошук об'єднує обидва списки методом RRF (Reciprocal Rank Fusion). Кожна стаття отримує бал 1/(k + місце) з кожного списку, де вона є, і бали додаються. Стаття, яка високо в обох списках, отримує найбільше.

### 5.1. Який метод кращий

Відповідь залежить від запиту.

"BERT fine-tuning". Тут кращий BM25: він знаходить "Z-BERT-A" і "BinaryBERT", у назвах яких прямо є слово BERT. Векторний пошук повертає статті про навчання з підкріпленням і агентів на основі мовних моделей, а статей про BERT не знаходить зовсім. Причина в тому, що BERT це назва конкретної моделі, а specter2_base погано розуміє короткі запити (див. 1.3).

"Yann LeCun convolutional networks". У вибірці справді є стаття Яна Лекуна: "Convolutional Neural Networks Applied to House Numbers Digit Classification" (2012, автори Sermanet, Chintala, LeCun). Але BM25 шукає лише в назві й анотації, а імен авторів там немає. Тому ім'я в запиті BM25 не допомагає, і цю статтю він ставить на 4-те місце, як одну з багатьох про згорткові мережі. Векторний пошук ставить її на перше місце, але теж не через ім'я, а тому що вона найближча за змістом до "convolutional networks". Тобто жоден метод не шукає за автором. Для цього потрібен фільтр за полем `authors`.

"making computers understand human emotions from text". Тут кращий векторний пошук: він знаходить статті про розпізнавання емоцій, хоча запит сформульовано зовсім іншими словами. BM25 теж непогано справляється, бо в запиті є слово "emotions", але на 5-му місці в нього стаття про молекули (MolCA), яка просто має кілька спільних слів із запитом.

Гібридний пошук не найкращий на кожному окремому запиті, зате ніде не провалюється. На запиті про BERT він бере статті про BERT від BM25, на запиті про емоції бере статті від векторного пошуку.

### 5.2. Нові документи в гібридному топі

На наших трьох запитах таких документів немає: кожна стаття з гібридного топ-5 є в топ-5 BM25 або векторного пошуку.

Але так буває не завжди. Обидва методи повертають по 10 статей, а показуємо ми лише 5. Стаття, яка 6-та в обох списках, отримає 1/66 + 1/66 ≈ 0.0303 бала (при k=60). Стаття, яка перша лише в одному списку, отримає 1/61 ≈ 0.0164. Перша стаття не потрапила в топ-5 жодного методу, але в гібридний топ потрапить. Тобто RRF піднімає статті, з якими погоджуються обидва методи, навіть якщо жоден не поставив їх високо.

### 5.3. Параметр k у RRF

Від k залежить, наскільки важливе саме місце в списку.

При k=60 перше місце дає 1/61 ≈ 0.0164, а п'яте 1/65 ≈ 0.0154. Різниця маленька, тому головне, щоб стаття була в обох списках, а на якому місці, майже неважливо.

При k=1 перше місце дає 1/2 = 0.5, друге 1/3 ≈ 0.333, п'яте 1/6 ≈ 0.167. Тепер місце дуже важливе, і лідер одного списку може обігнати статтю, яка є в обох списках, але нижче.

Це видно на запиті про емоції. При k=60 на 3-му місці стаття "Continuous Emotion Recognition…", яка є в обох списках (4-та у векторному, 10-та в BM25), а "Arthur…", перша лише у векторному списку, на 4-му. При k=1 вони міняються місцями: "Arthur…" піднімається на 3-тє з балом 0.5, бо перше місце у векторному списку важить дуже багато.

На запиті про Лекуна стаття "Computational optimization of convolutional neural networks…" перша в обох варіантах. Вона перша в BM25 і друга у векторному пошуку, тому при k=1 отримує 1/2 + 1/3 ≈ 0.8333, а при k=60 1/61 + 1/62 ≈ 0.0325.

Виходить, що k=60 дає стабільнішу видачу, а k=1 більше довіряє лідеру кожного окремого методу. Тому зазвичай беруть k=60: так випадкова помилка одного методу менше псує загальний результат.

### 5.4. Порівняльна таблиця

У таблиці перші три статті кожного методу. Повна видача є в розділі "Виводи скриптів".

| Запит | BM25 | Векторний пошук | Гібридний RRF |
| --- | --- | --- | --- |
| BERT fine-tuning | 1. Question answering system of bridge design specification based on large language model<br>2. Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets<br>3. Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection | 1. Agentic Trading: When LLM Agents Meet Financial Markets<br>2. Utilization of Deep Reinforcement Learning for saccadic-based object visual search<br>3. A study of first-passage time minimization via Q-learning in heated gridworlds | 1. Question answering system of bridge design specification based on large language model<br>2. Agentic Trading: When LLM Agents Meet Financial Markets<br>3. Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets |
| Yann LeCun convolutional networks | 1. Computational optimization of convolutional neural networks using separated filters architecture<br>2. Spatial Bias for Attention-free Non-local Neural Networks<br>3. Dual Convexified Convolutional Neural Networks | 1. Convolutional Neural Networks Applied to House Numbers Digit Classification<br>2. Computational optimization of convolutional neural networks using separated filters architecture<br>3. ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis | 1. Computational optimization of convolutional neural networks using separated filters architecture<br>2. Convolutional Neural Networks Applied to House Numbers Digit Classification<br>3. ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis |
| making computers understand human emotions from text | 1. DepressionEmo: A novel dataset for multilabel classification of depression emotions<br>2. Deep learning for affective computing: text-based emotion recognition in decision support<br>3. Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments | 1. Arthur: a new ECA that uses Memory to improve Communication<br>2. Deep learning for affective computing: text-based emotion recognition in decision support<br>3. UniMEEC: Towards Unified Multimodal Emotion Recognition and Emotion Cause | 1. Deep learning for affective computing: text-based emotion recognition in decision support<br>2. DepressionEmo: A novel dataset for multilabel classification of depression emotions<br>3. Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor |

## Частина 6. Аналіз і висновки

### 6.1. Семантичний пошук і ключові слова

Пошук за змістом добре працює, коли людина описує ідею своїми словами. Запит "teaching machines to recognize objects in pictures" знаходить статті про розпізнавання об'єктів на зображеннях, хоча в них інші слова: "visual object recognition", "perception". Запит "making computers understand human emotions from text" знаходить статті про розпізнавання емоцій ("emotion recognition", "affective computing"), хоча сформульований зовсім інакше.

Пошук за словами (BM25) кращий, коли в запиті є точна назва, абревіатура або рідкісний термін. На запит "BERT fine-tuning" він знаходить статті з BERT у назві, а пошук за змістом їх пропускає. Модель не знає, що BERT це назва конкретної моделі, і шукає щось загальне "про навчання моделей".

Ні той, ні інший спосіб не знаходить статті за автором, якщо ім'я автора не включено в текст, за яким іде пошук. Приклад зі статтею Лекуна описаний у 5.1.

Загальне правило таке. Якщо людина описує, що їй треба, своїми словами, краще шукати за змістом. Якщо людина знає точну назву, термін чи абревіатуру, краще шукати за словами. Якщо невідомо, як шукатимуть, найнадійніше поєднати обидва способи, як у частині 5. А пошук за автором, роком чи категорією краще робити звичайним фільтром.

### 6.2. Розмір чанка

Якщо шматок дуже маленький (10–15 слів), у ньому лише частина думки. Його вектор описує кілька слів, а не зміст, тому пошук знаходить шматки, де просто трапляються схожі слова. До того ж шматків стає дуже багато, і поруч в одній видачі можуть опинитися кілька уривків з однієї статті.

Якщо шматок дуже великий (500 слів і більше), у ньому кілька різних тем, і вектор стає їх середнім. Запит про одну конкретну деталь буде схожим на такий шматок лише частково, і точність падає. Крім того, specter2_base читає не більше 512 токенів (приблизно 350–400 англійських слів), а решту тексту просто відкидає, тож кінець великого шматка вектор взагалі не враховує.

Одного правильного розміру немає. Для коротких анотацій, як у нас, 100–120 слів означає приблизно один абзац, і цього достатньо. Для довгих документів (статей, книжок, звітів) зазвичай беруть 200–500 слів із перекриттям. Розмір треба підбирати під довжину текстів, ліміт моделі і те, які запити ставитимуть люди: короткі питання краще шукати серед коротких шматків.

### 6.3. Метрика euclidean для нормалізованих векторів

Для будь-яких векторів a і b:

|a − b|² = |a|² + |b|² − 2·(a·b)

Якщо обидва вектори мають довжину 1, то |a|² = |b|² = 1, а a·b дорівнює cosine (див. 1.5). Отже:

|a − b|² = 1 + 1 − 2·cosine = 2 − 2·cosine

L2 = √(2 − 2·cosine)

Коли cosine росте, вираз під коренем зменшується, тому L2 зменшується. Найближча стаття за L2 завжди буде найбільш схожою за cosine, і навпаки. Тому, якби індекс Pinecone створили з метрикою euclidean, а модель повертала нормовані вектори, порядок результатів був би таким самим, як із cosine. Змінилися б лише самі числа: замість схожості 0.86 була б відстань 0.53. Це підтверджено в 3.3.

Проблема з'явилася б, якби вектори не були нормовані: тоді у формулі не можна замінити |a|² і |b|² на 1, і L2 почав би залежати від довжини векторів, а не лише від змісту.

### 6.4. Обмеження Pinecone Starter

Завдання каже, що безкоштовний тариф Starter дає один індекс. Зараз він дає більше: я створив три індекси (`arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic`), і Pinecone їх прийняв. На момент виконання Starter давав до 5 індексів, 2 ГБ місця, обмежену кількість операцій читання і запису на місяць і лише один регіон (AWS us-east-1).

Наші 10 000 векторів займають близько 30 МБ (10 000 × 768 чисел × 4 байти) плюс додаткові поля, тож у ліміт ми вкладаємось із великим запасом. Обмеження, на які можна натрапити:

- кількість індексів: кожна нова стратегія поділу на шматки вимагає окремого індексу;
- місячний ліміт операцій: його легко вичерпати, якщо багато разів перезавантажувати всі вектори або запускати тисячі запитів;
- один регіон: для користувачів далеко від США запити будуть повільнішими.

Для 10 мільйонів статей безкоштовного тарифу не вистачить. Лише самі вектори займуть 10 000 000 × 768 × 4 байти ≈ 30 ГБ. Я б зробив так:

1. Перейшов би на платний тариф Pinecone або запустив Qdrant на власних серверах.
2. Стиснув би вектори (наприклад, зберігав кожне число в 1 байті замість 4). Пошук стає трохи менш точним, але пам'яті треба в чотири рази менше.
3. Розділив би дані на частини, наприклад за категоріями чи роками (у Pinecone для цього є namespaces). Тоді запит з фільтром перевіряє лише свою частину.
4. Завантажував би вектори порціями з паузами, щоб не впертися в ліміти сервісу, а ембеддинги рахував би на кількох відеокартах паралельно.

### 6.5. Як це виглядає в робочому проєкті

Ту саму схему я застосував у робочому проєкті: пошук по внутрішній базі нотаток і розшифровок. Там теж BM25 і векторний пошук, злиті через RRF з k=60, а розшифровки порізані на шматки по репліках з перекриттям. Кілька речей довелося додати, бо без них пошук працював помітно гірше:

- словник варіантів назв: запит із назвою продукту чи абревіатурою розширюється всіма її написаннями. Це допомагає у випадках, схожих на «BERT fine-tuning» з частини 5, де все вирішує точна назва;
- reranker: окрема модель перечитує пари «запит + документ» з верху списку і переставляє їх. Це дало найбільший приріст точності з усього, що я пробував;
- вимірювання замість прикладів: точність рахується на кількох сотнях контрольних запитів, тож кожну зміну видно числом;
- окремий ліміт для шматків, щоб уривки сирого тексту не витісняли з видачі цілі документи.

Розмір шматка я теж порівнював (150, 250 і 400 слів), і різниця вийшла в межах кількох відсотків. Тобто в розумних межах розмір шматка важить менше, ніж те, як шматки потрапляють у видачу. Це доповнює висновок із 6.2, що одного правильного розміру немає.

### 6.6. Перевірка на власному проєкті

Висновок про гібридний пошук я бачив і на власному проєкті поза цим завданням (приватний корпус коротких текстів не англійською, близько 9 тисяч записів, локальна багатомовна модель bge-m3). На 5 351 запиті з відомою правильною відповіддю потрібний запис потрапляв у перші 30 результатів у 76% випадків для BM25, у 85% для векторного пошуку і у 88% для RRF. Тобто гібрид справді найнадійніший, але виграш над векторами там був 2–3 пункти, а не якісний стрибок. Ще одне спостереження звідти: векторний пошук плутав тексти, що відрізняються лише одним числом. Код і дані цього проєкту закриті, тому числа наводжу лише як спостереження.

## Виводи скриптів

### 01_prepare_data.py

```text
Завантажено статей: 10000
Розподіл за категоріями (топ-10):
category
cs.CV                507
cs.LG                474
hep-ph               470
quant-ph             411
hep-th               395
cs.CL                301
astro-ph             295
cond-mat.mtrl-sci    259
gr-qc                210
cond-mat.mes-hall    201
Name: count, dtype: int64
Розподіл за роками:
year
2017     412
2018     439
2019     429
2020     542
2021     578
2022     556
2023     611
2024     760
2025     884
2026    1029
Name: count, dtype: int64
Приклад запису:
{'id': '0705.0212', 'title': 'Attosecond electron pulses from interference of above-threshold de Broglie waves', 'abstract': 'It is shown that the the interference of above-threshold electron de Broglie waves, generated by an intense laser pulse at a metal surface yields attosecond electron pulses. This inerference is an analogon of the superposition of high harmonics generated from rare gas atoms, resulting in trains of attosecond light pulses.Owing to the inherent kinematic dispersion, the propagation of attosecond de Broglie waves in vacuum is very different from that of attosecond light pulses, which propagate without changing shape. Above the metal surface there are "collaps bands" and "revival layers" of the electron current even at macroscopic distances. In the range of parameters considered, the maximum value of the current densities of such ultrashort electron pulses has been estimated to be of order of couple of tenths of milliamps per square centimeters.', 'authors': 'Varro Sandor, Farkas Gyozo', 'year': 2007, 'category': 'physics.plasm-ph'}
Збережено в data/arxiv_subset.parquet
```

### 02_embed.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено в embeddings/embeddings.npy
```

### 03_load_to_pinecone.py

```text
Векторів в індексі arxiv-papers: 10000
```

### 04_search.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Семантичний пошук: teaching machines to recognize objects in pictures
  score=0.8602 | Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
    category=cs.CV year=2013
    abstract=This paper gives the definition of Transparent Neural Network "TNN" for the simulation of the globallocal vision and its application to the segmentation of administrative document image. We have devel...
  score=0.8502 | CITlab ARGUS for historical handwritten documents
    category=cs.CV year=2014
    abstract=We describe CITlab's recognition system for the HTRtS competition attached to the 14. International Conference on Frontiers in Handwriting Recognition, ICFHR 2014. The task comprises the recognition o...
  score=0.8472 | Simulating reaction time for Eureka effect in visual object recognition using artificial neural network
    category=q-bio.NC year=2022
    abstract=The human brain can recognize objects hidden in even severely degraded images after observing them for a while, which is known as a type of Eureka effect, possibly associated with human creativity. A ...
  score=0.8460 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    category=cs.CV year=2016
    abstract=The paper focuses on the problem of learning saccades enabling visual object search. The developed system combines reinforcement learning with a neural network for learning to predict the possible out...
  score=0.8424 | A Concept Learning Approach to Multisensory Object Perception
    category=cs.CV year=2014
    abstract=This paper presents a computational model of concept learning using Bayesian inference for a grammatically structured hypothesis space, and test the model on multisensory (visual and haptics) recognit...
Фільтр A: reinforcement learning, останні 5 років, cs.LG
  score=0.8633 | Human-Inspired Framework to Accelerate Reinforcement Learning
    category=cs.LG year=2023
    abstract=Reinforcement learning (RL) is crucial for data science decision-making but suffers from sample inefficiency, particularly in real-world scenarios with costly physical interactions. This paper introdu...
  score=0.8496 | Deep Reinforcement Learning for Distributed and Uncoordinated Cognitive Radios Resource Allocation
    category=cs.LG year=2022
    abstract=This paper presents a novel deep reinforcement learning-based resource allocation technique for the multi-agent environment presented by a cognitive radio network where the interactions of the agents ...
  score=0.8436 | Reinforcement Learning Agent Design and Optimization with Bandwidth Allocation Model
    category=cs.LG year=2022
    abstract=Reinforcement learning (RL) is currently used in various real-life applications. RL-based solutions have the potential to generically address problems, including the ones that are difficult to solve w...
  score=0.8425 | Hierarchical Control in Multi-Agent Games: LLM-based Planning and RL Execution
    category=cs.LG year=2026
    abstract=Reinforcement learning (RL) has achieved strong performance in sequential decision-making, yet scaling to complex multi-agent environments remains challenging due to sparse rewards, large state-action...
  score=0.8368 | Multi-Agent Learning of Numerical Methods for Hyperbolic PDEs with Factored Dec-MDP
    category=cs.LG year=2022
    abstract=Factored decentralized Markov decision process (Dec-MDP) is a framework for modeling sequential decision making problems in multi-agent systems. In this paper, we formalize the learning of numerical m...
Фільтр B: reinforcement learning, до 2015 року
  score=0.8287 | Safe Exploration of State and Action Spaces in Reinforcement Learning
    category=cs.LG year=2014
    abstract=In this paper, we consider the important problem of safe exploration in reinforcement learning. While reinforcement learning is well-suited to domains with complex transition dynamics and high-dimensi...
  score=0.8176 | Acceleration Operators in the Value Iteration Algorithms for Average Reward Markov Decision Processes
    category=math.OC year=2008
    abstract=One of the most widely used methods for solving average cost MDP problems is the value iteration method. This method, however, is often computationally impractical and restricted in size of solvable M...
  score=0.8080 | Cooperative equilibria in the finite iterated prisoner's dilemma
    category=nlin.AO year=2004
    abstract=Nash equilibria are defined using uncorrelated behavioural or mixed joint probability distributions effectively assuming that players of bounded rationality must discard information to locate equilibr...
  score=0.8059 | KL-learning: Online solution of Kullback-Leibler control problems
    category=math.OC year=2011
    abstract=We introduce a stochastic approximation method for the solution of an ergodic Kullback-Leibler control problem. A Kullback-Leibler control problem is a Markov decision process on a finite state space ...
  score=0.8024 | What Does Artificial Life Tell Us About Death?
    category=cs.AI year=2009
    abstract=Short philosophical essay...
Локальне порівняння метрик (топ-5):
  cosine:
    0.8601 | Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
    0.8502 | CITlab ARGUS for historical handwritten documents
    0.8472 | Simulating reaction time for Eureka effect in visual object recognition using artificial neural network
    0.8461 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    0.8425 | A Concept Learning Approach to Multisensory Object Perception
  dot product:
    0.8601 | Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
    0.8502 | CITlab ARGUS for historical handwritten documents
    0.8472 | Simulating reaction time for Eureka effect in visual object recognition using artificial neural network
    0.8461 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    0.8425 | A Concept Learning Approach to Multisensory Object Perception
  L2:
    0.5289 | Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
    0.5474 | CITlab ARGUS for historical handwritten documents
    0.5528 | Simulating reaction time for Eureka effect in visual object recognition using artificial neural network
    0.5548 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    0.5613 | A Concept Learning Approach to Multisensory Object Perception
Чи збігаються топ-5 cosine і dot product: True
Чи збігаються топ-5 cosine і L2: True
```

### 05_chunking.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
fixed: завантажено 122 чанків у arxiv-chunks-fixed
semantic: завантажено 97 чанків у arxiv-chunks-semantic
=== Запит: gamma-ray burst afterglow emission ===
fixed chunking
  score=0.8463 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #0: Measuring GRB properties in their rest-frame is crucial to understand the physics at work in gamma-ray bursts. This can only be done for GRBs with known redshift. Since redshifts are usually measured ...
  score=0.8233 | The 999th Swift gamma-ray burst: Some like it thermal
    chunk #0: We present a multiwavelength study of GRB 151027A. This is the 999th GRB detected by the Swift satellite and it has a densely sampled emission in the X-ray and optical band and has been observed and d...
  score=0.8180 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #1: optical GRB afterglows and the role of optical selection effects in the distribution of various intrinsic properties of GRBs and on the Epi - Eiso relation discovered by Amati et al. (2002). Our analy...
  score=0.8173 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #3: measurable. We conclude that the distributions of prompt GRB properties in the rest frame undergo selection effects due to the need to measure the redshift from the optical afterglow emission. These b...
  score=0.8150 | The 999th Swift gamma-ray burst: Some like it thermal
    chunk #3: of the luminosity in the 0.3-1000 keV band. The gamma-ray emission observed in Swift-BAT and Fermi-GBM anticipates and lasts less than the soft X-ray emission as observed by Swift-XRT, arguing against...
semantic chunking
  score=0.8420 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #0: Measuring GRB properties in their rest-frame is crucial to understand the physics at work in gamma-ray bursts. This can only be done for GRBs with known redshift. Since redshifts are usually measured ...
  score=0.8301 | The 999th Swift gamma-ray burst: Some like it thermal
    chunk #0: We present a multiwavelength study of GRB 151027A. This is the 999th GRB detected by the Swift satellite and it has a densely sampled emission in the X-ray and optical band and has been observed and d...
  score=0.8226 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #2: This optical selection effect favors the detection of GRBs with bright afterglows located below the best fit Epi - Eiso relation whose redshift is easily measurable. We conclude that the distributions...
  score=0.8200 | Connecting Prompt and Afterglow GRB emission I. Investigating the impact of optical selection effects in the Epi - Eiso plane
    chunk #1: Our analysis is based on a sample of 85 GRBs with good optical follow-up and well measured prompt emission. 71 of them have a measure of redshift and 14 have no redshift. We discuss the connection bet...
  score=0.8142 | The 999th Swift gamma-ray burst: Some like it thermal
    chunk #2: A remarkable feature of the prompt emission is the presence of a bright flare 100 s after the trigger, lasting 70 seconds in the soft X-ray band, which was simultaneously detected from the optical ban...
=== Запит: Mars rotation and orientation angles ===
fixed chunking
  score=0.8965 | Mars orientation and rotation angles
    chunk #3: Our transformation model and recommendations can be used to define the future IAU solution for the rotation and orientation of Mars using right ascension, declination, and prime meridian location. In ...
  score=0.8910 | Mars orientation and rotation angles
    chunk #2: of Mars. In addition, we present good practices to build an accurate Martian rotation model over a long time span (30 years around J2000) or over a shorter one (e.g. lifetime of a space mission). We r...
  score=0.8656 | Mars orientation and rotation angles
    chunk #1: (and physically sound) transformation from one set of angles to the other. The transformation formulas are provided and discussed in this paper. In particular, we point that the quadratic and Poisson ...
  score=0.8480 | Mars orientation and rotation angles
    chunk #0: The rotation and orientation of Mars is commonly described using two different sets of angles, namely the Euler angles wrt the Mars orbit plane and the right ascension, declination, and prime meridian...
  score=0.8103 | Centennial solar EUV irradiance from ionospheric currents: Varying sunspot-EUV irradiance relation and modified spot-facula ratio
    chunk #2: rY). Therefore, the rY index replaces F10.7 as the best long-term EUV proxy, and extends the MgII index by 90 years. We verify that all the four EUV proxies (rY, MgII, F30, F10.7) have an increasing t...
semantic chunking
  score=0.8898 | Mars orientation and rotation angles
    chunk #2: An accurate rotation model should make use of up-to-date models for the rigid and liquid nutations, relativistic corrections in rotation, and polar motion induced by the external torque. Our transform...
  score=0.8712 | Mars orientation and rotation angles
    chunk #1: In particular, we point that the quadratic and Poisson terms are key ingredients to reach a transformation precision of 0.1 mas, even 30 years away from the reference epoch of the rotation model (e.g....
  score=0.8496 | Mars orientation and rotation angles
    chunk #0: The rotation and orientation of Mars is commonly described using two different sets of angles, namely the Euler angles wrt the Mars orbit plane and the right ascension, declination, and prime meridian...
  score=0.8133 | Long-period oscillations of active region patterns: least-squares mapping on second-order curves
    chunk #0: Active regions (ARs) are the main sources of variety in solar dynamic events. Automated detection and identification tools need to be developed for solar features for a deeper understanding of the sol...
  score=0.8082 | Centennial solar EUV irradiance from ionospheric currents: Varying sunspot-EUV irradiance relation and modified spot-facula ratio
    chunk #0: Sunspots depict large variability during the last 100 years, a period called the Modern Maximum (MM). However, other variables are needed to study the long-term evolution, e.g., of weaker fields and d...
=== Запит: protoplanetary disk gravitational instabilities ===
fixed chunking
  score=0.8386 | Spectro-interferometric observations of a sample of Be stars. Setting limits to the geometry and kinematics of stable Be disks
    chunk #3: velocity. However, the centrifugal force and mass of the star defines an upper limit size for a stable disk configuration. For a given rotation, high-mass Be stars tend to have more compact disks than...
  score=0.8304 | Evolution of brown dwarf disks: A Spitzer survey in Upper Scorpius
    chunk #3: see disks in an advanced evolutionary state: Dust settling and grain growth are ubiquituous in circum-sub-stellar disks at ages of 5 Myr, arguing for planet forming processes in BD disks. For almost a...
  score=0.8154 | Spectro-interferometric observations of a sample of Be stars. Setting limits to the geometry and kinematics of stable Be disks
    chunk #0: Be stars are rapid rotators surrounded by a gaseous disk envelope whose origin is still under debate. This envelope is responsible for observed emission lines and large infrared excess. To progress in...
  score=0.8114 | Massive stellar triples on the edge: A numerical study of the evolution and final outcomes of destabilized massive triples
    chunk #3: km/s. If we assume that 20% of massive stars are runaway stars, then 0.1% of runaways originate from triple destabilization. Overall, our simulations show that triple instability affects approximately...
  score=0.8106 | Stellar Motion Induced by Gravitational Instabilities in Protoplanetary Disks
    chunk #4: observable and could be confused with stellar wobble due to the presence of one or more super-Jupiter mass protoplanets orbiting at 10's AU. We discuss why the excursions in our simulation are so much...
semantic chunking
  score=0.8262 | Spectro-interferometric observations of a sample of Be stars. Setting limits to the geometry and kinematics of stable Be disks
    chunk #2: We found that, on average, the Be stars of our combined sample do not rotate at their critical velocity. However, the centrifugal force and mass of the star defines an upper limit size for a stable di...
  score=0.8206 | Evolution of brown dwarf disks: A Spitzer survey in Upper Scorpius
    chunk #2: The silicate feature around 10\mu m is either absent or weak in our SEDs, arguing for a lack of hot, small dust grains. Compared with younger objects in Taurus, BD disks in UpSco show less flaring. Ta...
  score=0.8113 | Spectro-interferometric observations of a sample of Be stars. Setting limits to the geometry and kinematics of stable Be disks
    chunk #0: Be stars are rapid rotators surrounded by a gaseous disk envelope whose origin is still under debate. This envelope is responsible for observed emission lines and large infrared excess. To progress in...
  score=0.8096 | Massive stellar triples on the edge: A numerical study of the evolution and final outcomes of destabilized massive triples
    chunk #0: Massive stars reside predominantly in triples or higher-order multiples. Their lives can be significantly affected by three-body interactions, making it an important area of study in the context of ma...
  score=0.7987 | Massive stellar triples on the edge: A numerical study of the evolution and final outcomes of destabilized massive triples
    chunk #2: The ejected bodies have typical velocities of around 6 km/s, with a tail stretching to 102 km/s. If we assume that 20% of massive stars are runaway stars, then 0.1% of runaways originate from triple d...
```

### 06_hybrid_search.py (k=60)

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
=== Запит: BERT fine-tuning ===
BM25
  score=22.9032 | Question answering system of bridge design specification based on large language model
    category=cs.CL year=2024
  score=21.2943 | Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets
    category=cs.CL year=2021
  score=17.8801 | Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection
    category=cs.CL year=2022
  score=17.5923 | BinaryBERT: Pushing the Limit of BERT Quantization
    category=cs.CL year=2020
  score=16.6255 | Crowdsourcing with Enhanced Data Quality Assurance: An Efficient Approach to Mitigate Resource Scarcity Challenges in Training Large Language Models for Healthcare
    category=cs.CL year=2024
Векторний пошук
  score=0.8713 | Agentic Trading: When LLM Agents Meet Financial Markets
    category=cs.AI year=2026
  score=0.8641 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    category=cs.CV year=2016
  score=0.8631 | A study of first-passage time minimization via Q-learning in heated gridworlds
    category=math.OC year=2021
  score=0.8581 | Human-Inspired Framework to Accelerate Reinforcement Learning
    category=cs.LG year=2023
  score=0.8544 | A Survey of Test-Time Compute: From Intuitive Inference to Deliberate Reasoning
    category=cs.AI year=2025
Гібридний RRF (k=60)
  score=0.0164 | Question answering system of bridge design specification based on large language model
    category=cs.CL year=2024
  score=0.0164 | Agentic Trading: When LLM Agents Meet Financial Markets
    category=cs.AI year=2026
  score=0.0161 | Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets
    category=cs.CL year=2021
  score=0.0161 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    category=cs.CV year=2016
  score=0.0159 | Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection
    category=cs.CL year=2022
=== Запит: Yann LeCun convolutional networks ===
BM25
  score=12.8452 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=12.5098 | Spatial Bias for Attention-free Non-local Neural Networks
    category=cs.CV year=2023
  score=12.0612 | Dual Convexified Convolutional Neural Networks
    category=cs.LG year=2022
  score=11.6248 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=11.0400 | Comb Convolution for Efficient Convolutional Architecture
    category=cs.CV year=2019
Векторний пошук
  score=0.8934 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=0.8766 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=0.8725 | ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis
    category=cs.LG year=2020
  score=0.8716 | CITlab ARGUS for historical handwritten documents
    category=cs.CV year=2014
  score=0.8693 | Proceedings of ICML 2021 Workshop on Theoretic Foundation, Criticism, and Application Trend of Explainable AI
    category=cs.LG year=2021
Гібридний RRF (k=60)
  score=0.0325 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=0.0320 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=0.0310 | ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis
    category=cs.LG year=2020
  score=0.0161 | Spatial Bias for Attention-free Non-local Neural Networks
    category=cs.CV year=2023
  score=0.0159 | Dual Convexified Convolutional Neural Networks
    category=cs.LG year=2022
=== Запит: making computers understand human emotions from text ===
BM25
  score=20.0519 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
  score=18.8811 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=14.2752 | Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments
    category=cs.CL year=2022
  score=13.7075 | Embedded Emotions -- A Data Driven Approach to Learn Transferable Feature Representations from Raw Speech Input for Emotion Recognition
    category=eess.AS year=2020
  score=13.1753 | MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter
    category=cs.CL year=2023
Векторний пошук
  score=0.8734 | Arthur: a new ECA that uses Memory to improve Communication
    category=cs.HC year=2021
  score=0.8634 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=0.8625 | UniMEEC: Towards Unified Multimodal Emotion Recognition and Emotion Cause
    category=cs.CL year=2024
  score=0.8622 | Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor
    category=cs.CV year=2020
  score=0.8591 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
Гібридний RRF (k=60)
  score=0.0323 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=0.0318 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
  score=0.0299 | Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor
    category=cs.CV year=2020
  score=0.0164 | Arthur: a new ECA that uses Memory to improve Communication
    category=cs.HC year=2021
  score=0.0159 | Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments
    category=cs.CL year=2022
```

### 06_hybrid_search.py (k=1)

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
=== Запит: BERT fine-tuning ===
BM25
  score=22.9032 | Question answering system of bridge design specification based on large language model
    category=cs.CL year=2024
  score=21.2943 | Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets
    category=cs.CL year=2021
  score=17.8801 | Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection
    category=cs.CL year=2022
  score=17.5923 | BinaryBERT: Pushing the Limit of BERT Quantization
    category=cs.CL year=2020
  score=16.6255 | Crowdsourcing with Enhanced Data Quality Assurance: An Efficient Approach to Mitigate Resource Scarcity Challenges in Training Large Language Models for Healthcare
    category=cs.CL year=2024
Векторний пошук
  score=0.8713 | Agentic Trading: When LLM Agents Meet Financial Markets
    category=cs.AI year=2026
  score=0.8641 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    category=cs.CV year=2016
  score=0.8631 | A study of first-passage time minimization via Q-learning in heated gridworlds
    category=math.OC year=2021
  score=0.8581 | Human-Inspired Framework to Accelerate Reinforcement Learning
    category=cs.LG year=2023
  score=0.8544 | A Survey of Test-Time Compute: From Intuitive Inference to Deliberate Reasoning
    category=cs.AI year=2025
Гібридний RRF (k=1)
  score=0.5000 | Question answering system of bridge design specification based on large language model
    category=cs.CL year=2024
  score=0.5000 | Agentic Trading: When LLM Agents Meet Financial Markets
    category=cs.AI year=2026
  score=0.3333 | Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets
    category=cs.CL year=2021
  score=0.3333 | Utilization of Deep Reinforcement Learning for saccadic-based object visual search
    category=cs.CV year=2016
  score=0.2500 | Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection
    category=cs.CL year=2022
=== Запит: Yann LeCun convolutional networks ===
BM25
  score=12.8452 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=12.5098 | Spatial Bias for Attention-free Non-local Neural Networks
    category=cs.CV year=2023
  score=12.0612 | Dual Convexified Convolutional Neural Networks
    category=cs.LG year=2022
  score=11.6248 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=11.0400 | Comb Convolution for Efficient Convolutional Architecture
    category=cs.CV year=2019
Векторний пошук
  score=0.8934 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=0.8766 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=0.8725 | ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis
    category=cs.LG year=2020
  score=0.8716 | CITlab ARGUS for historical handwritten documents
    category=cs.CV year=2014
  score=0.8693 | Proceedings of ICML 2021 Workshop on Theoretic Foundation, Criticism, and Application Trend of Explainable AI
    category=cs.LG year=2021
Гібридний RRF (k=1)
  score=0.8333 | Computational optimization of convolutional neural networks using separated filters architecture
    category=cs.CV year=2020
  score=0.7000 | Convolutional Neural Networks Applied to House Numbers Digit Classification
    category=cs.CV year=2012
  score=0.3929 | ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis
    category=cs.LG year=2020
  score=0.3333 | Spatial Bias for Attention-free Non-local Neural Networks
    category=cs.CV year=2023
  score=0.2500 | Dual Convexified Convolutional Neural Networks
    category=cs.LG year=2022
=== Запит: making computers understand human emotions from text ===
BM25
  score=20.0519 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
  score=18.8811 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=14.2752 | Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments
    category=cs.CL year=2022
  score=13.7075 | Embedded Emotions -- A Data Driven Approach to Learn Transferable Feature Representations from Raw Speech Input for Emotion Recognition
    category=eess.AS year=2020
  score=13.1753 | MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter
    category=cs.CL year=2023
Векторний пошук
  score=0.8734 | Arthur: a new ECA that uses Memory to improve Communication
    category=cs.HC year=2021
  score=0.8634 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=0.8625 | UniMEEC: Towards Unified Multimodal Emotion Recognition and Emotion Cause
    category=cs.CL year=2024
  score=0.8622 | Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor
    category=cs.CV year=2020
  score=0.8591 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
Гібридний RRF (k=1)
  score=0.6667 | DepressionEmo: A novel dataset for multilabel classification of depression emotions
    category=cs.CL year=2024
  score=0.6667 | Deep learning for affective computing: text-based emotion recognition in decision support
    category=cs.CL year=2018
  score=0.5000 | Arthur: a new ECA that uses Memory to improve Communication
    category=cs.HC year=2021
  score=0.2909 | Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor
    category=cs.CV year=2020
  score=0.2500 | Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments
    category=cs.CL year=2022
```
