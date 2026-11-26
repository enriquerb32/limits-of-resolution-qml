# Pasada de claridad y legibilidad: cambios (tarea B, C y D)

Base: commit `d5a8102` (diagnóstico en `writing_audit.md`). Líneas de `paper/main.tex` en la versión editada.

## Resumen en cifras

| | Antes | Después |
|---|---|---|
| Páginas de `main.pdf` | 30 | **27** |
| Páginas de `supp.pdf` | 46 | 46 |
| Palabras del cuerpo de `main.tex` (abstract a Conclusiones; recuento aproximado) | 7 957 | 7 972 (+0.2 %) |
| Longitud media de frase (palabras) | 27.0 | 24.0 |
| Frases de más de 40 palabras | 20 % | 11 % |
| Frases de más de 30 palabras | 34 % | 25 % |
| Abstract: palabras / cifras | 253 / 18 | 200 / 6 |
| Párrafos que empiezan con rótulo en negrita o cursiva | 37 | 12 (veredictos de §5.4, §5.5 y §5.8, las cuatro lecciones de §7.1 y "For the quantum results") |

Comprobaciones al terminar:
- `main.pdf` y `supp.pdf` compilan sin referencias indefinidas.
- `tests/manuscript`, `tests/unit`, `tests/regression` y los doctests pasan (243 correctos, 4 omitidos como antes).
- `build_traceability_v2.py` da 47/47.

**Ninguna cifra ha cambiado.** Un script compara los números del cuerpo antes y después:
- Las cifras que salieron del texto principal están todas en el suplemento: los rangos de hiperparámetros, los 26 000 parámetros, la probabilidad 0.8 de SEAS5, el 10⁻¹⁴ de la emulación y las versiones de software.
- Solo hay dos cifras "nuevas" en el texto principal, y las dos se derivan de cifras existentes: 0.010–0.039 es el rango conjunto de los dos MDE (0.010–0.027 y 0.016–0.039), y 51 es el mínimo de 51–89. El test de `test_refit_v3.py` comprueba el primero contra el archivo.

**Cambios solo tipográficos para llegar a 27 páginas:**
- La bibliografía va a espacio sencillo y en `\small` (el cuerpo sigue con interlineado 1.5).
- Se quitan los `\newpage` tras el abstract y antes de la bibliografía.
- El ancho de las Figuras 3, 4 y 5 baja a 0.82–0.88 del ancho de texto.

**Movido al suplemento (aprobado, lista (a)–(i) del diagnóstico):**
- (a) Rangos de la búsqueda del refit y la excepción declarada de Full Fourier-4 → S3, "Plan".
- (c) "What the circuit computes" → una cláusula en §5.2 que remite a S6.2–S6.3 (conserva la salvedad "is not evidence for or against a quantum contribution").
- (d) El primer diseño del benchmark externo → una cláusula que remite a S8.
- (e) Fórmula de las influence values dentro de estación y proyección de Hájek → S4.1 "Estimators".
- (f) Lista de funciones del paquete → S2.4 "The package".
- (h) El MDE de los incrementos de SEAS5 → S7.2 "Increments".
- (i) El párrafo de MSE/MAE → S10 "Regression errors".
- Las versiones de software del párrafo "Fitting sets" → ya estaban en la Tabla S7.

El punto (b), acortar "Two pipelines", y el (g), reducir el abstract y las Conclusiones, se hicieron dentro del texto principal.

**Tests modificados (solo cadenas de texto; ningún número esperado cambia).** En `test_floor_rule.py`, `test_mde_equivalence_brier_literature.py`, `test_panel2_seas5_clusters.py`, `test_refit_v3.py` y `test_v2_tables.py`:
- Las frases buscadas se sustituyen por su versión reescrita.
- Las cifras que el abstract ya no lleva (0.024, 0.935–0.975, 0.85, "4-qubit") se siguen comprobando, ahora en el cuerpo del texto.
- El límite de palabras del abstract en el test pasa de 260 a 200.
- Se añade la comprobación del rango 0.010–0.039 contra el archivo, y la del MDE de SEAS5 en el suplemento.

---

## 1. Comentarios del revisor

"Aplicado" significa que el pasaje se ha reescrito; "ya resuelto", que la versión diagnosticada ya no lo contenía.

| # | Comentario (resumen) | Acción | Línea actual |
|---|---|---|---|
| 1 | "The case study" demasiado brusco | Aplicado: abstract "We then apply it to a pre-registered case study forecasting…"; Introducción "We present a case study that forecasts…" | L68, L97 |
| 2 | "hybrids" → "quantum-classical hybrid models" | Aplicado (abstract y §5.2) | L68, L304 |
| 3 | "feeding" informal | Ya resuelto; además, "feed" eliminado en todo el texto | — |
| 4 | Abstract demasiado técnico; decir qué logra el protocolo | Aplicado: problema → protocolo → qué hace → prueba con verdad conocida → caso de estudio. 200 palabras y 6 cifras; sin CR2, DeLong, MDE ni influence values | L68 |
| 5 | Los párrafos con rótulo rompen el hilo | Aplicado: se pasa de 37 a 12 rótulos y cada párrafo abre con frase de transición o afirmación. Se conservan los de veredictos (§5.4, §5.5, §5.8) y las lecciones de §7.1, que sirven para saltar | todo |
| 6 | "a difference" ¿entre qué? | Aplicado: "a difference of a few hundredths of AUC between two models" | L80 |
| 7 | Empezar frase nueva | Aplicado: el primer párrafo pasa de 3 a 5 frases | L80 |
| 8 | Nota sobre "noise" fuera de contexto | Aplicado: al final del primer párrafo, precisando "not the hardware noise of quantum devices" | L80 |
| 9 | Injusto con la QML; mezcla resolución y ventaja | Aplicado (tarea C): (i) "Many such studies do not claim a quantum advantage"; (ii) la parte de resolución se aplica "whatever the model"; (iii) los controles en la interfaz solo "when a study attributes a gain to the quantum component" (párrafo propio). El mismo condicional va en el ítem 7, la lección de §7.1 y las Conclusiones. Se conserva la crítica | L84, L86, L179, L502, L525 |
| 10 | "this" ambiguo | Ya resuelto; la frase actual dice "a field where these limits matter" | L84 |
| 11 | "often" classically simulable → "can be" | Aplicado: "many trainable variational models can also be simulated classically" (ver dudas, punto 1) | L86 |
| 12 | "in small," | Aplicado (eliminado) | L97 |
| 13 | Enumerar las características | Aplicado (itemize de cuatro puntos) | L97–103 |
| 14 | "label that removes the base rates" | Ya resuelto (frase eliminada antes de esta pasada) | — |
| 15 | "that" ambiguo | Aplicado: "show this absence directly" | L104 |
| 16 | "feed" | Aplicado: "four angles, which are the input of a 4-qubit variational circuit" | L104 |
| 17 | "Its" ambiguo | Ya resuelto; la lista de contribuciones se introduce ahora con "The first two contributions are the tools; the other three test and apply them" | L88 |
| 18 | "real" test design | Aplicado: "simulations of the case study's test set" | L92 |
| 19 | "simulated on a design" | Aplicado: *design* se define en la lista de términos (L108) y se usa "simulations that reproduce the design of the test set" | L92, L107, L241 |
| 20 | Protocolo general, pero muy centrado en QML | Aplicado (aprobado): ítem 7 → "Component controls", regla general con el circuito como caso; pie de la Tabla 1 actualizado | L166, L179 |
| 21 | "buy" informal | Aplicado: "added rows help less" (texto y pie de la Figura 3) | L257 |
| 22 | El reanálisis como parte del paquete y del protocolo | Aplicado: la lista separa "the tools" (protocolo, paquete) de lo que "test and apply them" (validación, caso de estudio, reanálisis) | L88–95 |
| 23 | "interval" del procedimiento sin definir | Aplicado: lista de términos con *primary interval* definido antes de *resolved* | L109 |
| 24 | "true difference at the nominal rate in a simulation of the design" | Aplicado: *calibrated* definido en lenguaje llano, con *coverage* | L111 |
| 25 | Resultado dentro de "Terms" | Ya resuelto; la nueva lista no contiene resultados | — |
| 26 | "does not rank architectures" en Terms | Ya resuelto | — |
| 27 | "primary interval" (Fig. 1) | Aplicado: definido en L109, antes de la Figura 1 | L109, L160 |
| 28 | "primary families" (Fig. 1) | Aplicado: *Holm family* definida en la lista; el pie dice "declared families" | L113, L160 |
| 29 | Referencia a los datos | Aplicado: DOI de Zenodo del panel mensual procesado en §5.1 | L286 |
| 30 | "pooled 60th percentile of the 2,847 labelled station-months" | Aplicado: "one threshold for all stations: the 60th percentile of monthly precipitation over the 2,847 station-months up to 1996 that have a label, pooled across the four stations" | L288 |
| 31 | "It" (¿ventana?, ¿umbral?) | Aplicado: "Each window has 35 predictors" | L290 |
| 32 | Datos descritos en "Task" | Aplicado: tarea y etiqueta (L288) y predictores (L290) en párrafos separados | L288, L290 |
| 33 | "precipitation lags" | Aplicado: "the monthly precipitation of each of the 12 preceding months" | L290 |
| 34 | "wind" | Aplicado: "mean wind speed and gusts" (Tabla S3: `veloc_ms`, `ia_racha`) | L290 |
| 35 | "sunshine" | Aplicado: "relative sunshine duration" (Tabla S3: `iir`, n/N) | L290 |
| 36 | "The label" | Aplicado: *window* y *label* definidos ("Its label is 1 if…") | L288 |
| 37 | "later" / "three steps" | Ya resuelto (el pasaje "Lookahead" no existe); además, "looked ahead" → "its imputation of missing covariates used later data for 24 training and 2 validation windows" | L308 |

---

## 2. Glosario final (lista de términos de la Introducción, L106–117)

- **design**: layout of a test set: how many cases, how grouped, how many positive (here 533 station-months in 19 calendar years, at up to four stations). **cluster**: one such group, here a calendar year, whose cases may err together.
- **primary interval**: the 95 % interval of the one procedure fixed before the analysis (here CR2); others are reported for reference only.
- **resolved**: the primary interval excludes zero (in the case study, on both co-primary metrics with the same sign). **Not resolved** ≠ equal.
- **calibrated**: in simulations that reproduce the design with a known true difference, the 95 % intervals contain it in about 95 % of simulated test sets. **coverage**: that share.
- **MDE**: smallest true difference detected in 80 % of test sets at the 5 % level; a sensitivity of the test set, not a threshold.
- **Holm family**: group of comparisons declared in advance whose *p*-values are corrected together (Holm), so the chance of any false claim in the group stays at 5 %.
- **exploratory**: a resolved difference that fails a robustness check of Figure 1 (e.g. clusters of two consecutive years).
- **equivalence**: an interval inside a margin fixed in advance (±0.01 AUC).

Definidos donde se usan por primera vez:
- *estimand* (§3.1, L203);
- *influence value* (§3.2, L214);
- *cluster/iid ratio* (§3.2, L218, y Tabla 1, ítem 1);
- *seed share* (§3.3, L223);
- *metric-dependent* (§3.3, L225);
- *window* y *label* (§5.1, L288);
- *interface controls* (§5.2, L306);
- *planted signals* (§5.6, L396);
- *primary* y *archived pipeline* (Introducción, L104, y §5.2, L310).

---

## 3. Frases iniciales de cada párrafo, por sección, antes y después

(Generado a partir de `main.tex` en `d5a8102` y en la versión editada. Si un párrafo empieza con rótulo, se muestra el rótulo y la primera frase.)

### Abstract

**Antes**

- Small machine-learning benchmarks, including most quantum machine learning (QML) studies, rank models by AUC differences of a few hundredths without asking whether the test set can resolve them.

**Después**

- Small machine-learning benchmarks, including many in quantum machine learning (QML), rank models by AUC differences of a few hundredths on a few hundred test cases, often grouped by year or site.

### Introduction

**Antes**

- Many comparisons in machine learning are decided by a difference of a few hundredths of AUC on a few hundred test cases.
- Why it matters. A single training run confounds initialization luck with architectural merit [cit], and a test on one fixed test set ignores the variance of the training procedure [cit].
- Where it matters most. Quantum machine learning (QML), proposed among other uses for weather and climate modelling [cit], is a field where small benchmarks decide claims.
- Contribution. The contribution is a protocol plus software for ML-for-science benchmarks, validated where a truth is known, not a new estimator.
- \item A reporting protocol of ten items (Â§) that needs only test predictions, labels, cluster labels and seeds, and applies to any metric with per-case influence values (here the AUC, the within-station AUC and the Brier score).
- The case study and what it is for.
- Terms. A difference is resolved when the interval of the primary procedure excludes zero (Â§); in the case study, which has two co-primary metrics, it must do so on both.

**Después**

- Many comparisons in machine learning are decided by a difference of a few hundredths of AUC between two models, measured on a few hundred test cases.
- Two sources of uncertainty are routinely ignored. A single training run confounds initialization luck with architectural merit [cit], and a test on one fixed test set ignores the variance of the training procedure [cit].
- Quantum machine learning (QML), proposed among other uses for weather and climate modelling [cit], is a field where these limits matter, because its benchmarks are small and its comparisons close.
- A second point applies only when a study attributes a gain to the quantum component.
- Our contribution is a protocol plus software for benchmarks in ML for science, validated where a truth is known; it is not a new estimator.
- \item A reporting protocol of ten items (Â§).
- We present a case study that forecasts, one month ahead, whether a month will be wet at four Western Mediterranean stations.
- It is also a regime of low signal, in which every observed difference lies near the noise level, where a protocol for resolution matters most.
- Eight terms recur throughout: \begin{itemize} \item The design of a test set is its layout: how many cases it has, how they are grouped and how many are positive.

### The Protocol and the Software

**Antes**

- Â§ shows how a comparison between two models is decided, and Â§ lists the practices that the rest of the paper motivates and tests.

**Después**

- The protocol separates three questions, because each has its own source of uncertainty (Â§).

### Software

**Antes**

- qml_resolution depends only on NumPy and SciPy and is not specific to quantum models.

**Después**

- The package qml_resolution implements the statistical items of the protocol from archived predictions; it depends only on NumPy and SciPy and is not specific to quantum models.

### Statistical Framework

**Antes**

- (sin cambios de sección)

**Después**

- This section defines what is estimated, how its uncertainty is computed and how a difference is decided.

### Estimand

**Antes**

- For models $A$ and $B$ with test probabilities $p_{A,s}$, $p_{B,s}$ from seeds $s=1,\dots,S$ ($S=15$), the statistic is the difference between seed-averaged test AUCs, \begin{equation} \hat\Delta=\frac1S\sum_{s}\widehat{\mathrm{AUC}}(p_{A,s})-\frac1S\sum_{s}\widehat{\mathrm{AUC}}(p_{B,s}).
- Both models are scored on the same cases, so they are compared paired [cit].
- Two co-primary metrics. Because the threshold that defines a wet month is pooled across stations with different base rates, a pooled AUC partly rewards telling stations apart [cit].

**Después**

- The quantity to be estimated, the estimand, is the difference in AUC that two fitted models would show on new years at the same stations, averaged over training seeds.
- Both models are scored on the same cases, so they are compared paired [cit].
- The case study has two co-primary metrics. Because the threshold that defines a wet month is the same at stations with different base rates, a pooled AUC partly rewards telling stations apart [cit].

### Sampling Uncertainty

**Antes**

- The influence values of $\hat\Delta$ (the seed-averaged DeLong components, centred and divided by the number of positives or negatives) are summed within each calendar year $u$, giving $S_u$.
- Why CR2. Every candidate was calibrated on a simulation of the test design (Â§).
- When it fails. No procedure built on calendar-year clusters is calibrated when serial correlation between years combines with year$\times$station effects (coverage 0.87â€“0.91 for every one).

**Después**

- Because test cases of the same year can err together, the standard error of $\hat\Delta$ must allow for that dependence.
- CR2 was chosen because it is calibrated on a simulation of the test design (Â§).
- One regime defeats every procedure built on calendar-year clusters: serial correlation between years combined with year$\times$station effects (coverage 0.87â€“0.91 for every one).

### Seed Variability, Minimum Detectable Difference and Decisions

**Antes**

- For a model with seed standard deviation $\sigma_{\text{seed}}$ and sampling standard error $\text{SE}$ of one AUC, the seed share is $\sigma_{\text{seed}}^2/(\sigma_{\text{seed}}^2+\text{SE}^2)$.
- Decision rule of the case study (fixed in the deposited plan).
- Which interval decides which statement. The estimand conditions on the fitted models, so the CR2 interval decides statements about the models as trained.
- A floor for implausibly small cluster errors. CR2 is calibrated over replications, but not given a low cluster/iid ratio: among replications of this design with a ratio of 0.72 or less it covers at only 0.78â€“0.90 (Â§).

**Después**

- Three quantities turn the intervals into decisions: the seed share, the MDE and the decision rule.
- The decision rule of the case study was fixed in the deposited plan.
- Each interval decides a different kind of statement.
- A cluster-robust standard error can also be implausibly small.

### Validation of the Inference

**Antes**

- Before the protocol is applied, its central choices are tested where the truth is known: the calibration of the candidate procedures on the case-study design, the effect of clusters against rows, and the behaviour of the inference on an independent benchmark whose true differences were deposited in advance.

**Después**

- Before the protocol is applied, its central choices are tested where the truth is known: on simulations of the case-study design, on designs that trade clusters against rows, and on an independent benchmark whose true differences were deposited in advance.

### Calibration on the Test Design

**Antes**

- Â§ shows the calibration that selects the primary procedure: two binormal scorers on the station-months of the test set (or on variants with 10 or 38 years and two or four stations per year), with year, scorer-specific and year$\times$station effects, a prevalence dipole between stations and, in two scenarios, AR(1) years (design in Â§).

**Después**

- Simulations that reproduce the design of the test set show that CR2 is calibrated and DeLong is not (Â§).
- The case study also decides with the within-station AUC and with a rule that needs both metrics.

### Resolution: Clusters Against Rows

**Antes**

- The resolution of a design can be estimated before a benchmark is run.
- A simulation with known truth separates the two (Â§): the mechanisms of Â§ on designs with $K=10$ to 76 independent clusters of $m=12$ to 96 rows.
- The MDE is itself uncertain. It inherits the noise of a variance estimated from 19 clusters.

**Después**

- The resolution of a design can be estimated before a benchmark is run, but only if the clustering is counted.
- A simulation with known truth shows that independent information, not row count, sets the resolution (Â§).
- The MDE is itself uncertain, because it inherits the noise of a variance estimated from 19 clusters.

### External Benchmark with a Known Truth

**Antes**

- The case study has little signal, so we asked how the inference behaves when models do discriminate and the test units are clustered, on data unrelated to the case study.
- Semi-synthetic design with a deposited reference. A first design, recorded before any fit (audit/prediction_external.txt), drew its reference from the same cells as the small tests and was therefore conservative by construction (Â§).

**Después**

- An external benchmark checks the inference where models do discriminate and the test units are clustered, on data unrelated to the case study, which has little signal.
- A semi-synthetic version of this benchmark, whose labels are simulated so that the true differences are known, shows that inference treating rows as independent decides far too often, and CR2 much less so.

### Case Study: A Pre-Registered Quantum--Classical Benchmark

**Antes**

- (sin cambios de sección)

**Después**

- This section applies the protocol to a quantumâ€“classical benchmark refitted under a deposited plan: the data and models (Â§), what the test set can resolve (Â§), whether the circuit contributes anything (Â§), the references (Â§) and robustness (Â§).

### Data, Task and Split

**Antes**

- Data. Daily records of four AEMET stations on the Spanish Mediterranean coast, Alicante (8025), Barcelona Airport (0076), San Javier Airport (7031) and Valencia (8416) (Â§), a region where much of the monthly precipitation falls in a few convective episodes [cit], were obtained from datosclima.es under the AEMET Open Data framework (downloaded on 1 June 2026) and aggregated to calendar months per station.
- Task. Each window uses the 12 preceding months to predict whether the precipitation of the next month exceeds $P_{60}=\qty{29.9}{\milli\meter}$, the pooled 60th percentile of the 2,847 labelled station-months up to 1996.
- Causal pipeline and split. Every predictor of the window for target month $t$ uses data up to the end of $t-1$ only: a missing covariate is carried forward from the last observed month for at most two months, and every imputation statistic comes from the training years (Â§).

**Después**

- The data are daily records of four AEMET stations on the Spanish Mediterranean coast: Alicante (8025), Barcelona Airport (0076), San Javier Airport (7031) and Valencia (8416) (Â§).
- The task is to predict, one month ahead, whether a month will be wet at a station.
- Each window has 35 predictors (Â§): the monthly precipitation of each of the 12 preceding months; 17 physical indicators of the last preceding month, built from pressure, temperature, mean wind speed and gusts, relative sunshine duration and FAO-56 reference evapotranspiration [cit]; 2 cyclic terms for the calendar month; and 4 station indicators.
- Every predictor of a window uses only data available before its target month: for target month $t$, data up to the end of $t-1$.

### Models, Controls and the Refit Plan

**Antes**

- Models. Two references, a month$\times$station climatology fitted on the training partition and the ECMWF SEAS5 seasonal forecast (Â§), are compared with three classical models, Random Forest [cit], XGBoost and a standalone bidirectional LSTM, and with two hybrid quantumâ€“classical models simulated without noise in PennyLane (exact expectation values).
- Controls at the interface. The controls keep everything of LSTM+QNN except the map applied to the four angles, so that a difference between a control and the hybrid can only come from that map.
- The refit plan. An earlier analysis of this panel used a pipeline whose imputation looked ahead for 24 training and 2 validation windows, and trained the neural models with one hand-set configuration while the trees were tuned.
- Two pipelines. The paper refers to two pipelines only.
- Fitting sets and environment. All models use the same 2,332 training rows; the neural models and XGBoost use the 516 validation rows for early stopping and selection; all are scored on the same 533 test rows, with 15 seeds each.

**Después**

- The models compared are two references, three classical models and two hybrid quantumâ€“classical models.
- To test the circuit itself, interface controls keep everything of LSTM+QNN except the map applied to the four angles, so that a difference between a control and the hybrid can only come from that map.
- The benchmark was refitted under a plan deposited before the new runs (audit/refit_plan_v3.txt; doi:10.5281/zenodo.24466944).
- We call the refit the primary pipeline (533 test windows) and the earlier run the archived pipeline (529 test windows, all shared with the primary one).
- All models use the same 2,332 training rows; the neural models and XGBoost use the 516 validation rows for early stopping and selection; all are scored on the same 533 test rows, with 15 seeds each.

### The Noise Budget

**Antes**

- Two things make an AUC uncertain: which test months happen to be in the test set (sampling error) and which random seed was used for training (seed variability). Â§ puts both on the same scale.

**Después**

- Two things make an AUC uncertain: which test months happen to be in the test set (sampling error) and which random seed was used for training (seed variability). Â§ puts both on the same scale.

### What the Test Set Can Resolve

**Antes**

- Comparing two models on the same test months cancels much of the sampling error, because both models face the same easy and hard months. Â§ and Â§ show what remains for 15-seed means.
- One classical difference is resolved. Random Forest scores above XGBoost on both metrics ($+0.016$ pooled, $p<0.001$; $+0.015$ within stations, $p=0.020$), with clusters of two and three consecutive years as well; it passes the Holm step on the pooled AUC but not on the within-station AUC, so it is resolved before Holm and not after it.
- The hybrid against classical pipelines. Random Forest is above LSTM+QNN on the pooled AUC ($+0.023$, $p=0.021$) but not on the within-station AUC ($p=0.063$): the difference is metric-dependent, so not resolved under the plan.

**Después**

- Comparing two models on the same test months cancels much of the sampling error, because both models face the same easy and hard months. Â§ and Â§ show what remains for 15-seed means.
- One classical difference is resolved. Random Forest scores above XGBoost on both metrics ($+0.016$ pooled, $p<0.001$; $+0.015$ within stations, $p=0.020$), with clusters of two and three consecutive years as well; it passes the Holm step on the pooled AUC but not on the within-station AUC, so it is resolved before Holm and not after it.
- The hybrid against classical pipelines. Random Forest is above LSTM+QNN on the pooled AUC ($+0.023$, $p=0.021$) but not on the within-station AUC ($p=0.063$): the difference is metric-dependent, so not resolved under the plan.

### Does the Circuit Contribute Anything?

**Antes**

- The question of this section is not which model is best, which the test set cannot resolve, but whether the circuit contributes anything that a classical map at the same place in the model could not.
- Against controls at the interface. No interface control is resolved against LSTM+QNN on both metrics (Â§; Â§).
- Equivalence. Not resolved is not equal.
- Does training the circuit help? With the searched budget, the trained circuit is not distinguished from the same circuit with frozen random weights ($-0.001$ pooled, $p=0.74$; equivalent within $\pm0.01$ on the pooled AUC, $p=0.012$).
- What the circuit computes. Each readout is a trigonometric polynomial with frequencies up to 4 per angle, so its values on a grid of $9^4$ angles determine it exactly: the reconstructed polynomials reproduce the logits of the trained circuits to $3\times10^{-14}$ and the AUC exactly (Â§).

**Después**

- This section asks not which model is best, which the test set cannot resolve, but whether the circuit contributes anything that a classical map at the same place could not.
- Against controls at the interface. No interface control is resolved against LSTM+QNN on both metrics (Â§; Â§).
- Equivalence. A difference that is not resolved need not be zero, so equivalence needs its own test.
- Does training the circuit help? With the searched budget, the trained circuit is not distinguished from the same circuit with frozen random weights ($-0.001$ pooled, $p=0.74$; equivalent within $\pm0.01$ on the pooled AUC, $p=0.012$).

### Would the Controls Detect a Circuit Contribution?

**Antes**

- With nothing to learn beyond the base rates, no circuit advantage could appear on the panel, so the plan includes planted signals: labels generated by "teacher" circuits with the architecture of LSTM+QNN and fixed random weights, at oracle test AUCs of 0.70 and 0.85, for four teachers, a second label draw of the selected one and two nulls (10 distinct signal configurations; Â§).
- Â§ gives the result. No head recovers any teacher, the circuit included, although every teacher is exactly representable by the circuit.

**Después**

- On the panel, with nothing to learn beyond the base rates, no circuit advantage could appear.
- No head recovers any teacher, the circuit included, although every teacher is exactly representable by the circuit (Â§).

### References: Climatology, Base Rates and SEAS5

**Antes**

- Climatology. A month$\times$station climatology fitted on the training partition reaches AUC 0.685 (within-station 0.668).
- Base rates. Every learned model loses 0.020â€“0.030 AUC when only pairs from the same station are counted (Â§), and the climatology keeps the highest value.
- An operational reference. ECMWF SEAS5 [cit] enters as a further model, compared with the models of the archived pipeline, which the plan did not refit for this purpose (Â§).

**Después**

- No learned model reaches a month$\times$station climatology on either metric.

### Robustness: The Archived Pipeline and a Second Panel

**Antes**

- What the refit changed. On the 529 test windows the two pipelines share, the 15-seed mean AUC of every model moved by less than 0.006 between the archived pipeline and the refit, except the frozen random circuit, which rose by 0.015 when its classical layers were trained with the searched budget (Â§).
- Second panel. The protocol was also repeated on a second Western Mediterranean panel (Palma de Mallorca airport, Tortosa, Alcantarilla and Almería airport; 884 test station-months, 19 years) with the archived pipeline (Â§).

**Después**

- What the refit changed. The refit moved four verdicts, all of differences near the MDE, and both verdicts that the protocol had flagged as exploratory were among them.
- Second panel. On a second panel the null results replicated and the ranking did not.

### Summary of the Verdicts

**Antes**

- Â§ separates the statements that the evidence supports from those that remain unresolved.

**Después**

- Â§ separates the statements that the evidence supports from those that remain unresolved.

### The Resolution of Published QML Comparisons

**Antes**

- The same question can be asked of published work with only the numbers a paper prints.
- The weather and climate studies of the Introduction report regression errors (MSE, MAE) and could not be reanalysed from their printed numbers.

**Después**

- The same question can be asked of published work, using only the numbers a paper prints.
- The weather and climate studies of the Introduction report regression errors (MSE, MAE) and could not be reanalysed from their printed numbers; the protocol applies to such errors unchanged, and reporting the per-case predictions, or at least the standard deviation of the paired loss differences, would make them checkable (Â§).

### What a Benchmark of This Size Can Conclude

**Antes**

- The case study has low signal: no learned model beats the climatology, and the differences between models lie at or near the resolution of the design (Â§).
- Test sampling dominates, but seeds matter. Test-sampling variability exceeds seed variability for every model, yet for neural and variational models the seed share (10â€“23 \
- The inference is an assumption about the data.
- Verdicts near the MDE are fragile, and the protocol says which.
- A pooled metric can reward base rates. With a pooled threshold, every learned model lost 0.020â€“0.030 AUC when only pairs of the same station were counted.
- Nothing in the protocol is specific to precipitation or to quantum models: it uses predictions, labels and cluster labels, and the external benchmark shows the same failure of iid inference with spatial clusters; its settings, such as the floor trigger, come from a calibration that has to be repeated on each design.
- For the quantum results. With the same declared search for the circuit and its controls, the hybrid is not distinguished from any classical map of its four angles, training the circuit weights adds nothing detectable, and on planted circuit signals that the circuit can represent exactly it is never better than a Fourier control and always behind the 81-function tensor map.

**Después**

- The case study has low signal: no learned model beats the climatology, and the differences between models lie at or near the resolution of the design (Â§).
- Test sampling dominates, but seeds matter. Test-sampling variability exceeds seed variability for every model, yet for neural and variational models the seed share (10â€“23 \
- The inference is an assumption about the data.
- Verdicts near the MDE are fragile, and the protocol says which.
- A pooled metric can reward base rates. With a pooled threshold, every learned model lost 0.020â€“0.030 AUC when only pairs of the same station were counted.
- Nothing in the protocol is specific to precipitation or to quantum models.
- For the quantum results. With the same declared search for the circuit and its controls, the hybrid is not distinguished from any classical map of its four angles, and training the circuit weights adds nothing detectable.

### Implications for Benchmark Design

**Antes**

- Test sizes should be planned for a smallest difference of interest fixed in advance, not for the observed gaps.

**Después**

- Test sizes should be planned for a smallest difference of interest fixed in advance, not for the observed gaps.
- The validation partition has the same limit: on its 516 rows (36.6 \

### Limitations

**Antes**

- The cluster procedures rely on 19 calendar years, only four of which contain all four stations, and the MDE is uncertain by a factor of about two.

**Después**

- The cluster procedures rely on 19 calendar years, only four of which contain all four stations, and the MDE is uncertain by a factor of about two.

### Conclusions

**Antes**

- A small benchmark with clustered test cases can resolve far less than its row count suggests, and which differences it resolves depends on the inference as much as on the data.
- Applied to a quantumâ€“classical benchmark refitted under a deposited plan, with a causal pipeline and one declared search for every neural model, the protocol estimates that 533 test station-months in 19 years give 15-seed means an MDE of 0.010â€“0.027 AUC on the pooled metric and 0.016â€“0.039 within stations.
- For QML and for any small benchmark with dependent test cases, the consequence is practical: state the estimand, calibrate the inference on the design before the analysis, report seed and sampling error separately, compute the MDE of the procedure that decides, compare against base-rate references and against classical controls at the circuit's interface, state an equivalence margin before claiming similarity, and decide whether a difference is resolved from its interval, not from its size.

**Después**

- A small benchmark with clustered test cases can resolve far less than its row count suggests, and which differences it resolves depends on the inference as much as on the data.
- Applied to a pre-registered quantumâ€“classical benchmark, the protocol shows what such a test set can and cannot say.
- For QML and for any small benchmark with dependent test cases, the consequence is practical.


---

## 4. Frases en las que dudé si la reescritura cambiaba el significado (para que decidas)

1. **L86, simulabilidad clásica.** Antes: "trainable variational models are often classically simulable". Ahora: "many trainable variational models can also be simulated classically" (comentario 11). "Many" es algo más débil que "often" aplicado a los modelos en general.
2. **L84, reconocimiento (tarea C).** "Many such studies do not claim a quantum advantage." Es una afirmación nueva sobre la literatura. La pediste explícitamente, pero el paper no la cuantifica. Al principio escribí "Most" y lo bajé a "Many".
3. **Abstract, alcance sobre la QML.** "including most quantum machine learning (QML) studies" → "including many in quantum machine learning (QML)". Es más débil.
4. **Abstract, resultados cuánticos.** Antes: "no hybrid was resolved above any classical control at the circuit's interface, on the panel or on planted circuit signals". Ahora: "on the panel the circuit is not resolved above any classical control at its interface". Lo acoté al panel porque, con señales plantadas, el circuito queda **por encima** del control Linear-4D en 4 de 10 configuraciones (Tabla 4). Por eso la frase antigua, leída al pie de la letra, era ambigua. Lo de las señales plantadas está ahora en las Conclusiones ("never above a Fourier map").
5. **Abstract, frase quitada.** "Both earlier verdicts the protocol flagged as exploratory changed in the refit, as did two that followed design changes." Sigue en §5.8, §7.1 y las Conclusiones.
6. **L114, definición de *exploratory*.** Antes: "A verdict is exploratory when…". Ahora: "A resolved difference is exploratory when…". En el paper solo se marcan así diferencias resueltas, pero la definición antigua era más general.
7. **L113, definición de *Holm family*.** "so that the chance of any false claim within the group stays at 5 %". Esto es cierto **por métrica**. Para las afirmaciones conjuntas (las dos métricas) la cota es 2α, como dice §3.3. ¿Añado "on each metric"?
8. **L218, interpretación añadida del *cluster/iid ratio*.** "values above 1 mean that cases of the same year tend to err together". Es una lectura de la definición, no estaba antes.
9. **L273, frase inicial nueva de §4.3.** "inference treating rows as independent decides far too often, and CR2 much less so". Resume los resultados (DeLong: hasta 21.5 % de signo erróneo y 42 % de detecciones dentro del margen; CR2: ≤ 1.9 % y ≤ 5 %).
10. **Conclusiones, primer párrafo, síntesis nueva.** "Intervals that treat test cases as independent, the default in machine learning, decide too often when the cases are grouped; an interval chosen by simulating the design of the test set decides wrongly far less often", y "even a planned MDE corrected for the clustering tends to be optimistic". "The default in machine learning" es una caracterización nueva.
11. **Conclusiones, segundo párrafo.** "At a resolution of one to four hundredths of AUC" resume los MDE de 0.010–0.039.
12. **L308, plan del refit.** "looked ahead" → "its imputation of missing covariates used later data" (comentario 37). Es el mismo hecho dicho de forma explícita.
13. **§5.6, limitación agrupada.** "Other optimisers, initialisations, budgets, selection by validation cross-entropy and tuning on the planted labels were not tested". Une en una sola frase dos que antes estaban separadas.
14. **L389, equivalencia.** "Not resolved is not equal." → "A difference that is not resolved need not be zero, so equivalence needs its own test." Mismo sentido.
15. **§5.7, orden de las frases sobre tasas base.** La frase "consistent with the models reproducing the seasonal and geographic base rates" pasa a ser la inicial. Su fuerza no cambia.
16. **§5.2.** La salvedad de "What the circuit computes" se conserva como cláusula: "this checks the implementation and is not evidence for or against a quantum contribution".

---

## 5. Decisiones del autor sobre la sección 4 (26-11-2026)

- **Aplicados con micro-matiz:**
  - Punto 7: "stays at most 5 % on each metric".
  - Punto 9: "decides wrongly far too often".
  - Punto 10: "decide wrongly too often" y "can remain optimistic".
- **Se mantienen tal como están:** los puntos 1–6, 8 y 11–16.
- **Errata de sincronización corregida en la plantilla del plan de pre-análisis** (S10, punto 6 "Resolution"). La fórmula pasa a $\sqrt{1+((1+\mathrm{CV}^2)\bar m-1)\rho}$, la misma que `qml_resolution.design_effect`, con remisión a la Tabla S47.
  - La expresión $1+(m-1)\rho$ se conserva donde describe lo que hizo el registro depositado del benchmark externo: aclaración (v) y descomposición de la Tabla S47.
  - También se conserva en la derivación de la correlación intraclase implícita de S4.4.