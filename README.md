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

Зареєструйтеся на pinecone.io, створіть API-ключ і запишіть його у `.env`:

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

_Коротко описати, скільки статей завантажено, які категорії та роки переважають._

### 1.2. Pinecone, Qdrant і Chroma

_Порівняти модель розгортання, ліцензію і продуктивність. Пояснити, у якому сценарії обрали б кожен варіант._

### 1.3. Чому specter2_base

_Пояснити вибір моделі та додати цитату з картки моделі на HuggingFace про задачі, для яких вона навчена._

### 1.4. Метрика схожості

_Написати, яку метрику рекомендує картка моделі та чому це важливо при створенні індексу._

### 1.5. Cosine і dot product

_Пояснити, чому для нормалізованих ембеддингів косинусна схожість еквівалентна скалярному добутку._

## Частина 2. Завантаження даних і метадані

_Вказати кількість векторів в індексі, перелік метаданих і причину обрізання abstract до 500 символів._

## Частина 3. Пошукові запити

### 3.1. Порівняння фільтрів

_Порівняти видачу для прикладів A і B та пояснити відмінності._

### 3.2. Cosine і dot product

_Чи збігаються топ-5 і чому?_

### 3.3. L2-distance

_Чи відрізняються результати і чому?_

### 3.4. Ненормалізовані ембеддинги

_Що змінилося б, якби ембеддинги не були нормалізовані?_

## Частина 4. Chunking

### 4.1. Яка стратегія краща

_Порівняти fixed-size і semantic chunking._

### 4.2. Розрізані речення

_Навести приклади і пояснити вплив на ембеддинги._

### 4.3. Вплив overlap

_Пояснити, як розмір overlap змінює кількість чанків і покриття тексту._

## Частина 5. Гібридний пошук (додатково)

### 5.1. Який метод кращий

_Порівняти BM25, векторний і гібридний пошук на трьох запитах._

### 5.2. Нові документи в гібридному топі

_Пояснити, чому в гібридному топ-5 можуть з'явитися документи, яких немає в топ-5 окремих методів._

### 5.3. Параметр k у RRF

_Порівняти k=60 і k=1._

### 5.4. Порівняльна таблиця

| Запит | BM25 | Векторний пошук | Гібридний RRF |
| --- | --- | --- | --- |
| BERT fine-tuning | Question answering system of bridge design specification based on large language model | Agentic Trading: When LLM Agents Meet Financial Markets | Question answering system of bridge design specification based on large language model |
| Yann LeCun convolutional networks | Computational optimization of convolutional neural networks using separated filters architecture | Convolutional Neural Networks Applied to House Numbers Digit Classification | Computational optimization of convolutional neural networks using separated filters architecture |
| making computers understand human emotions from text | DepressionEmo: A novel dataset for multilabel classification of depression emotions | Arthur: a new ECA that uses Memory to improve Communication | Deep learning for affective computing: text-based emotion recognition in decision support |

## Частина 6. Аналіз і висновки

### 6.1. Семантичний пошук і ключові слова

_Сформулювати загальне правило: для яких запитів кращий семантичний пошук, а для яких BM25._

### 6.2. Розмір чанка

_Порівняти занадто маленькі (10–15 слів) і занадто великі (500+ слів) чанки. Відповісти, чи є оптимальний розмір._

### 6.3. Метрика euclidean для нормалізованих векторів

_Вивести математичний зв'язок між L2 і cosine для одиничних векторів._

### 6.4. Обмеження Pinecone Starter

_Описати обмеження безкоштовного тіру і план для 10 мільйонів статей._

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
=== Запит: transformer attention mechanism ===
fixed chunking
  score=0.7738 | AffWild Net and Aff-Wild Database
    chunk #2: has as a standard the "Aff-wild" database, implement new deep learning models and evaluate the results. First, already existing databases and deep learning models are presented. Then, inspired by them...
  score=0.7662 | Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
    chunk #3: data shows that the invariances hold to rounding in a trained model, that a small instance routes on organization charts it has never seen well above lexical retrieval, and that, at equal compute, the...
  score=0.7553 | Signature of the presence of a third body orbiting around XB 1916-053
    chunk #1: mass transfer rate that is not easily justifiable. We extended the analysed data from 1978 to 2014, by spanning 37 years, to verify whether a larger sample of data can be fitted with a quadratic term ...
  score=0.7496 | AffWild Net and Aff-Wild Database
    chunk #1: which is useful in real life is the "in the wild" emotions recognition. "In the wild" means that the images analyzed for the recognition task, come from from real life sources(online videos, online ph...
  score=0.7461 | AffWild Net and Aff-Wild Database
    chunk #3: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
semantic chunking
  score=0.7679 | AffWild Net and Aff-Wild Database
    chunk #1: So, they introduce unpredictable situations in the images, that have to be modeled. The purpose of this project is to study the previous work that was done for the "in the wild" emotions recognition c...
  score=0.7522 | Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
    chunk #2: We describe training with proper scoring rules through a curriculum, calibration and abstention, decisions composed by rubrics, and a protocol that accepts or rejects the mechanism before held-out dat...
  score=0.7503 | Long-period oscillations of active region patterns: least-squares mapping on second-order curves
    chunk #0: Active regions (ARs) are the main sources of variety in solar dynamic events. Automated detection and identification tools need to be developed for solar features for a deeper understanding of the sol...
  score=0.7461 | AffWild Net and Aff-Wild Database
    chunk #2: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
  score=0.7457 | Signature of the presence of a third body orbiting around XB 1916-053
    chunk #1: We extended the analysed data from 1978 to 2014, by spanning 37 years, to verify whether a larger sample of data can be fitted with a quadratic term or a different scenario has to be considered. We ob...
=== Запит: reinforcement learning policy gradient ===
fixed chunking
  score=0.7867 | AffWild Net and Aff-Wild Database
    chunk #3: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
  score=0.7838 | AffWild Net and Aff-Wild Database
    chunk #2: has as a standard the "Aff-wild" database, implement new deep learning models and evaluate the results. First, already existing databases and deep learning models are presented. Then, inspired by them...
  score=0.7837 | A staggered pressure correction numerical scheme to compute a travelling reactive interface in a partially premixed mixture
    chunk #3: discrete total energy balance equation, with space and time discretizations which are unusual but consistent in the Lax-Wendroff sense. Finally, we observe numerically that the penalization procedure ...
  score=0.7794 | Enforcing Annual Emission Constraints in Short-Term Operation of Local Energy Systems
    chunk #1: model for designing the energy system of a Zero Emission Neighborhood (ZEN) is first presented and used to produce two designs for a campus in the South of Norway in the case where the amount of PV is...
  score=0.7740 | Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
    chunk #3: data shows that the invariances hold to rounding in a trained model, that a small instance routes on organization charts it has never seen well above lexical retrieval, and that, at equal compute, the...
semantic chunking
  score=0.7867 | AffWild Net and Aff-Wild Database
    chunk #2: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
  score=0.7805 | Enforcing Annual Emission Constraints in Short-Term Operation of Local Energy Systems
    chunk #3: We conclude that the best overall strategy is RH-MPC which maintains both the cost and the emission-compensation balance close to the reference case with perfect foresight....
  score=0.7728 | Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
    chunk #2: We describe training with proper scoring rules through a curriculum, calibration and abstention, decisions composed by rubrics, and a protocol that accepts or rejects the mechanism before held-out dat...
  score=0.7706 | Enforcing Annual Emission Constraints in Short-Term Operation of Local Energy Systems
    chunk #0: This paper presents new methods for ensuring that the energy system of a neighborhood that is designed with the objective of being zero emission is actually operated in a way that allows it to reach n...
  score=0.7687 | AffWild Net and Aff-Wild Database
    chunk #1: So, they introduce unpredictable situations in the images, that have to be modeled. The purpose of this project is to study the previous work that was done for the "in the wild" emotions recognition c...
=== Запит: graph neural networks ===
fixed chunking
  score=0.8019 | AffWild Net and Aff-Wild Database
    chunk #2: has as a standard the "Aff-wild" database, implement new deep learning models and evaluate the results. First, already existing databases and deep learning models are presented. Then, inspired by them...
  score=0.7867 | AffWild Net and Aff-Wild Database
    chunk #3: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
  score=0.7817 | First Families of Regular Polygons and their Mutations
    chunk #4: regions. The boundaries of these regions are separatrices which act as eigenstates in a matching Hamiltonian composed of C(N) twist maps....
  score=0.7779 | Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
    chunk #3: data shows that the invariances hold to rounding in a trained model, that a small instance routes on organization charts it has never seen well above lexical retrieval, and that, at equal compute, the...
  score=0.7777 | On the Complexity of Community-aware Network Sparsification
    chunk #2: number of vertices in $G$. The lower bound holds even in the restricted case when all communities have size at most 4, $G$ is a clique, and every edge has unit weight. For the connectivity property, t...
semantic chunking
  score=0.7867 | AffWild Net and Aff-Wild Database
    chunk #2: That is a Regression GAN which can execute unsupervised and supervised learning at the same time. More specifically, it keeps the main functionality of GANs, which is to produce fake images that look ...
  score=0.7860 | AffWild Net and Aff-Wild Database
    chunk #1: So, they introduce unpredictable situations in the images, that have to be modeled. The purpose of this project is to study the previous work that was done for the "in the wild" emotions recognition c...
  score=0.7825 | First Families of Regular Polygons and their Mutations
    chunk #3: The boundaries of these regions are separatrices which act as eigenstates in a matching Hamiltonian composed of C(N) twist maps....
  score=0.7805 | Long-period oscillations of active region patterns: least-squares mapping on second-order curves
    chunk #0: Active regions (ARs) are the main sources of variety in solar dynamic events. Automated detection and identification tools need to be developed for solar features for a deeper understanding of the sol...
  score=0.7635 | On the Complexity of Community-aware Network Sparsification
    chunk #0: Network sparsification is the task of reducing the number of edges of a given graph while preserving some crucial graph property. In community-aware network sparsification, the preserved property conc...
```

### 06_hybrid_search.py (додатково)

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
