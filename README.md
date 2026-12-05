# nosql_2: семантичний пошук за науковими статтями

Репозиторій для завдання 2 курсу NoSQL. Пайплайн: підготовка даних arXiv, ембеддинги, завантаження в Pinecone, семантичний пошук, chunking і гібридний пошук.

## Структура

```text
.
├── .env                    # API-ключ Pinecone (не комітиться)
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

Зареєструйтеся на pinecone.io, створіть API-ключ і запишіть його у `.env` (шаблон — `.env.example`):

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

Я взяв 10 000 статей із повного arXiv-датасету (понад 2,7 млн записів). Щоб вибірка не була зміщена в один рік, скрипт робить випадкову вибірку по всьому файлу (reservoir sampling, seed=42), а не бере перші 10 000 рядків. Перші записи файлу — це статті 2007 року, тож без такого підходу фільтри за роками й категоріями не мали б сенсу. У підсумку в підмножині є статті 2007–2026 років, найбільше cs.CV (507), cs.LG (474), hep-ph (470), quant-ph (411). Кожний запис має id, title, abstract, authors, year, category. Рік береться з першої версії статті (versions[0].created), а не з update_date, бо остання може бути на роки пізнішою.

### 1.2. Pinecone, Qdrant і Chroma

Pinecone — повністю керований SaaS: serverless-індекси, закрита ліцензія, безкоштовний Starter (до 5 індексів, 2 ГБ, лише AWS us-east-1). Self-host немає, зате не треба адмініструвати інфраструктуру, масштабування автоматичне. Qdrant — open-source (Apache 2.0) на Rust, можна підняти у Docker/Kubernetes або взяти Qdrant Cloud; добре тримає навантаження, має потужні фільтри по payload і квантування. Chroma — теж open-source (Apache 2.0), орієнтована на швидкі прототипи й RAG: embedded-режим або клієнт-сервер, простий Python API, але для великих продакшен-навантажень слабша. Я обрав Pinecone, бо для навчального завдання важливо швидко отримати робочий індекс без власного сервера. Qdrant узяв би для продакшену з контролем даних і складними фільтрами, Chroma — для локального прототипу чи RAG-експерименту.

### 1.3. Чому specter2_base

all-MiniLM-L6-v2 — універсальна модель для загальних речень (384 виміри, швидка), але вона не спеціалізована на наукових текстах. allenai/specter2_base навчена саме на наукових документах: у картці моделі зазначено, що SPECTER2 тренується на завданні близькості (proximity) наукових статей і використовує citation-зв'язки, а базова модель призначена для генерації ембеддингів наукових текстів. Вона дає 768 вимірів і краще враховує структуру анотацій та термінологію. Для пошуку по arXiv це важливіше за швидкість універсальної моделі. Варто чесно зазначити: specter2_base навчена порівнювати статті між собою, тому короткі побутові запити вона розуміє гірше, ніж повні анотації. Це видно в частині 5 на запиті 'BERT fine-tuning'.

### 1.4. Метрика схожості

Для SPECTER2 рекомендована косинусна схожість (cosine). Ми створили індекс Pinecone саме з metric='cosine'. Це важливо, бо метрика індексу має збігатися з тією, на яку розрахована модель: якщо взяти euclidean або dotproduct для моделі, навченої на cosine, ранжування може погіршитися, особливо коли вектори не нормалізовані. У нашому випадку ембеддинги нормалізовані, тож cosine і dotproduct дають однаковий порядок, але cosine лишається безпечним вибором за замовчуванням.

### 1.5. Cosine і dot product

Косинусна схожість — це (a·b) / (||a||·||b||). Якщо обидва вектори одиничної довжини (||a||=||b||=1), знаменник дорівнює 1, і формула спрощується до a·b, тобто скалярного добутку. Ми нормалізуємо ембеддинги (normalize_embeddings=True) і запит, тому їхні норми дорівнюють 1. Саме тому в локальному порівнянні топ-5 для cosine і dot product повністю збігаються. У скрипті cosine рахується явно через ділення на норми, а dot — без нормування, і результат той самий, що й підтверджує теорію.

## Частина 2. Завантаження даних і метадані

Індекс arxiv-papers містить 10 000 векторів розмірності 768, метрика cosine. Для кожного вектора зберігаються метадані: arxiv_id, title, abstract (до 500 символів), authors (до 200 символів), year, category. Abstract обрізається, бо Pinecone обмежує сумарний розмір метаданих одного вектора до 40 КБ. Повний текст анотації лишається в parquet-файлі й підтягується за id після пошуку. Так ми економимо місце й трафік, не втрачаючи доступу до повного тексту.

## Частина 3. Пошукові запити

### 3.1. Порівняння фільтрів

Фільтр A (reinforcement learning, cs.LG, останні 5 років) повертає сучасні статті саме з cs.LG: Human-Inspired Framework (2023), Deep RL for Cognitive Radios (2022), Hierarchical Control in Multi-Agent Games (2026). Фільтр B (до 2015 року, будь-яка категорія) повертає старіші роботи, часто із суміжних категорій: Safe Exploration (cs.LG, 2014), Acceleration Operators (math.OC, 2008), Cooperative equilibria (nlin.AO, 2004). Різниця в тому, що A звужує і категорію, і час, даючи тематично однорідну видачу, а B лише обмежує рік, тому пропускає старі роботи з інших галузей, де RL згадується побічно. Фільтри застосовуються до метаданих під час пошуку, тож векторна близькість рахується лише серед дозволених документів.

### 3.2. Cosine і dot product

Так, топ-5 для cosine і dot product збігаються повністю. Це очікувано, бо всі ембеддинги нормалізовані (довжина 1), а запит теж нормалізується. За таких умов cosine = dot product, тому порядок однаковий. У скрипті cosine рахується явно через ділення на норми векторів, а dot — без нормування; результат той самий, що й підтверджує математичне пояснення з частини 1.

### 3.3. L2-distance

Порядок топ-5 для L2 теж збігається з cosine. Для одиничних векторів L2² = 2 − 2·cosine, тобто менша відстань відповідає більшій косинусній близькості. Тому ранжування за зростанням L2 дає той самий порядок, що за спаданням cosine. Самі числа відрізняються (відстані 0.52–0.56 проти схожості 0.84–0.86), але порядок той самий. Це видно у виводі скрипту: топ-5 L2 і топ-5 cosine ідентичні.

### 3.4. Ненормалізовані ембеддинги

Якби ембеддинги не були нормалізовані, dot product залежав би не лише від кута між векторами, а й від їхньої довжини: довші вектори отримували б перевагу, навіть якщо менш схожі за змістом. Cosine лишився б коректним, бо ділить на норми. L2 теж змінився б, бо відстань між векторами різної довжини не відображає лише кут. Тому для dot product і L2 нормування критичне, а cosine стійкий до масштабування. У нашому пайплайні нормування ввімкнене, тож усі три метрики дають узгоджений порядок.

## Частина 4. Chunking

### 4.1. Яка стратегія краща

Semantic chunking дає осмисленіші чанки, бо тримає цілі речення разом. Fixed-size ріже текст за кількістю слів і може розірвати речення посеред думки. На наших запитах обидві стратегії знаходять релевантні статті (GRB, Mars, protoplanetary disks), але semantic частіше повертає завершені фрагменти з поясненнями, тоді як fixed іноді дає уривки, що починаються з середини речення. Для наукових анотацій, де важлива логіка викладу, semantic переважніша. Кількість чанків теж різна: fixed — 122, semantic — 97 на 30 статей.

### 4.2. Розрізані речення

У fixed-size chunking є розрізані речення: наприклад, чанк може починатися з 'of Mars.' або 'velocity.' — це хвіст попереднього речення. Такий уривок втрачає контекст, і його ембеддинг гірше відображає зміст, бо модель бачить неповну думку. Semantic chunking цього уникає, бо додає речення цілими. На практиці розрізані чанки іноді все одно потрапляють у топ за збігом слів, але їхня релевантність менш стабільна. Це аргумент на користь semantic-стратегії для текстів, де важлива зв'язність.

### 4.3. Вплив overlap

Overlap збільшує кількість чанків і покриття тексту. У нас fixed-size: 100 слів, overlap 20 → 122 чанки на 30 статей; semantic: до 120 слів без overlap → 97 чанків. Більший overlap означає, що сусідні чанки ділять спільні слова, тож важлива думка на межі чанків не губиться, але зростає кількість векторів і вартість зберігання. Менший overlap економить місце, але підвищує ризик втратити контекст на стику. Для анотацій 20 слів — розумний компроміс між покриттям і обсягом.

## Частина 5. Гібридний пошук (додатково)

### 5.1. Який метод кращий

На точних термінах BM25 кращий: для 'BERT fine-tuning' він знаходить BinaryBERT, Z-BERT-A, Fine-Tuning Transformers, тоді як векторний пошук повертає статті про reinforcement learning і LLM-агентів, пропускаючи BERT. Для 'Yann LeCun convolutional networks' обидва методи знаходять convolutional-статті, але векторний краще ранжує за змістом. Для перефразування 'making computers understand human emotions from text' векторний пошук знаходить affective computing і emotion recognition, а BM25 теж непоганий, бо в тексті є слово emotion. Гібридний RRF бере найкраще з обох: для BERT він піднімає BM25-знахідки, для emotions — векторні. Загалом гібридний найстабільніший, бо не провалюється ні на точних термінах, ні на перефразуваннях.

### 5.2. Нові документи в гібридному топі

У наших трьох запитах топ-5 гібридного пошуку складається з документів, які вже є в топ-5 хоча б одного методу. Але це не загальне правило. RRF підсумовує внески обох списків: документ, який помірно високий в обох (наприклад, 6-й у BM25 і 6-й у векторному), може набрати більше, ніж документ, що дуже високий лише в одному. Такий 'компромісний' документ міг би не потрапити в топ-5 жодного окремого методу, але опинитися в гібридному топі. Саме тому гібрид іноді видає те, чого не видно в жодному списку окремо.

### 5.3. Параметр k у RRF

k керує тим, наскільки сильно відрізняються внески перших і наступних позицій. При k=60 внесок 1/(60+rank) майже плоский: різниця між 1-ю і 5-ю позицією мала, тому RRF більше цінує присутність документа в обох списках, ніж точну позицію. При k=1 внесок 1/(1+rank) різко падає: 1-ша позиція дає 0.5, 2-га 0.333, 3-тя 0.25. Тому k=1 сильно піднімає лідерів кожного списку і менше цінує 'середину'. У наших результатах для 'Yann LeCun convolutional networks' стаття Computational optimization при k=1 отримує 0.8333 (1-ша в обох списках), а при k=60 — 0.0325. Порядок топ-5 загалом схожий, але ваги й розриви різні: k=1 робить видачу жорсткішою до лідерів, k=60 — збалансованішою. Обидва запуски наведені у виводах скриптів.

### 5.4. Порівняльна таблиця

| Запит | BM25 | Векторний пошук | Гібридний RRF |
| --- | --- | --- | --- |
| BERT fine-tuning | 1. Question answering system of bridge design specification based on large language model<br>2. Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets<br>3. Z-BERT-A: a zero-shot Pipeline for Unknown Intent detection | 1. Agentic Trading: When LLM Agents Meet Financial Markets<br>2. Utilization of Deep Reinforcement Learning for saccadic-based object visual search<br>3. A study of first-passage time minimization via Q-learning in heated gridworlds | 1. Question answering system of bridge design specification based on large language model<br>2. Agentic Trading: When LLM Agents Meet Financial Markets<br>3. Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms of COVID-19 in Tweets |
| Yann LeCun convolutional networks | 1. Computational optimization of convolutional neural networks using separated filters architecture<br>2. Spatial Bias for Attention-free Non-local Neural Networks<br>3. Dual Convexified Convolutional Neural Networks | 1. Convolutional Neural Networks Applied to House Numbers Digit Classification<br>2. Computational optimization of convolutional neural networks using separated filters architecture<br>3. ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis | 1. Computational optimization of convolutional neural networks using separated filters architecture<br>2. Convolutional Neural Networks Applied to House Numbers Digit Classification<br>3. ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Analysis |
| making computers understand human emotions from text | 1. DepressionEmo: A novel dataset for multilabel classification of depression emotions<br>2. Deep learning for affective computing: text-based emotion recognition in decision support<br>3. Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Comments | 1. Arthur: a new ECA that uses Memory to improve Communication<br>2. Deep learning for affective computing: text-based emotion recognition in decision support<br>3. UniMEEC: Towards Unified Multimodal Emotion Recognition and Emotion Cause | 1. Deep learning for affective computing: text-based emotion recognition in decision support<br>2. DepressionEmo: A novel dataset for multilabel classification of depression emotions<br>3. Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector Regressor |

## Частина 6. Аналіз і висновки

### 6.1. Семантичний пошук і ключові слова

Семантичний пошук добре працює, коли запит перефразовано або описує ідею іншими словами: 'teaching machines to recognize objects in pictures' знаходить статті про visual recognition, хоча точні слова можуть не збігатися. Але він гірший на точних термінах, абревіатурах і іменах: 'BERT fine-tuning' векторний пошук пропускає BinaryBERT і Z-BERT-A, бо specter2_base навчена порівнювати наукові статті між собою, а не розуміти короткі запити з конкретними назвами. BM25 навпаки: точно знаходить за словом, але не розуміє перефразувань. Загальне правило: для ідей і синонімів — семантичний, для точних термінів, імен, абревіатур — BM25; найнадійніше — гібрид. Це підтверджується частиною 5: на BERT кращий BM25, на emotions — векторний, гібрид стабільний на обох.

### 6.2. Розмір чанка

Занадто маленький чанк (10–15 слів) втрачає контекст: ембеддинг відображає уривок, а не думку, тож пошук стає шумним і схожість падає. Занадто великий (500+ слів) усереднює багато тем в один вектор, і він перестає бути специфічним для конкретної ідеї — запит може збігатися із 'середнім' змістом, але не з потрібною деталлю. Оптимальний розмір залежить від задачі й моделі: для анотацій ми взяли 100–120 слів, що близько до одного-двох абзаців і вміщується в ліміт моделі. Для довгих документів (PDF, книги) зазвичай 200–500 слів з overlap. Універсального числа немає; треба підбирати під довжину текстів і тип запитів.

### 6.3. Метрика euclidean для нормалізованих векторів

Для одиничних векторів ||a−b||² = ||a||² + ||b||² − 2a·b = 1 + 1 − 2·cosine = 2 − 2·cosine. Отже L2 = sqrt(2 − 2·cosine). Це монотонно спадна функція cosine: більший cosine → менший L2. Тому ранжування за L2 (зростання) еквівалентне ранжуванню за cosine (спадання). Якби ми створили індекс з metric='euclidean', але вектори нормалізовані, порядок результатів був би той самий, що й для cosine. Числа відрізняються, але топ збігається — це підтверджується нашим локальним порівнянням. Однак якщо вектори не нормалізовані, euclidean уже не еквівалентний cosine, і видача розійдеться.

### 6.4. Обмеження Pinecone Starter

Безкоштовний Starter дає до 5 індексів, 2 ГБ сховища, 1 млн read units і 2 млн write units на місяць, лише AWS us-east-1. Ми використали 3 індекси (arxiv-papers + два chunk-індекси) і 10 000 векторів — це близько 30 МБ лише векторів плюс метадані, тож у 2 ГБ вкладаємось. Обмеження, з якими можна зіткнутися: read units при частих запитах, write units при масових завантаженнях, один регіон. Для 10 млн статей Starter не підійде: 10 млн × 768 × 4 байти ≈ 30 ГБ лише векторів, плюс метадані — це вже платний Standard/Enterprise або self-host Qdrant. Треба було б шардувати індекс, використовувати квантування (scalar/binary) для зменшення пам'яті, batch-завантаження з rate-limit і, ймовірно, окремий продакшен-кластер. Для пошуку — фільтри й namespaces, щоб не сканувати все.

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
Збережено в /home/lenovo/ZV/GoIT/NoSQL/task02/nosql_2/data/arxiv_subset.parquet
```

### 02_embed.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено в /home/lenovo/ZV/GoIT/NoSQL/task02/nosql_2/embeddings/embeddings.npy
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
