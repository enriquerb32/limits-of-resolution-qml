# Diagnóstico de redacción de `main.tex` (tarea A, sin editar)

Versión diagnosticada: commit `08b2293` (26-11-2026). `main.pdf`: **30 páginas** (objetivo ≤ 27); `supp.pdf`: 46.
Números de línea de `paper/main.tex` en esa versión.

## Resumen

El problema no está en las frases sueltas, sino en el **orden de las ideas**. Antes de la página 6 se usan veinte términos técnicos que no se definen hasta las §3–§5. El protocolo (§2, Tabla 1) emplea *cluster/iid*, *floor*, *MDE uncertainty*, *interface controls* y *Holm family* una sección antes de explicarlos. En 42 de unos 65 párrafos la frase inicial es un rótulo en negrita o en cursiva, no una afirmación, así que la lectura "de frase inicial en frase inicial" se corta en casi todas las secciones. Los resultados aparecen tres veces (abstract, §5, Conclusiones) con la misma densidad de cifras. El abstract (253 palabras) lleva 18 cifras.

Hay tres decisiones que no puedo tomar solo (§6 al final): la reformulación del ítem 7 del protocolo, las partes que pasarían al suplemento para bajar de 30 a 27 páginas y el resumen de los rangos de búsqueda del refit.

---

## 1. Frases iniciales por sección

Se muestra la frase inicial de cada párrafo. Si empieza con rótulo en negrita, se da el rótulo y la primera frase real.

### Abstract (L69)
- «Small machine-learning benchmarks, including most quantum machine learning (QML) studies, rank models by AUC differences of a few hundredths without asking whether the test set can resolve them.»

**Juicio:** el problema está bien planteado. Pero "including most QML studies" generaliza sin apoyo (comentario 9), y "resolve" se usa en sentido técnico sin definir. Después vienen 18 cifras (coberturas, MDE, rangos), y el lector no sabe qué demuestra el protocolo (comentario 4).

### 1 Introduction
- L82: «Many comparisons in machine learning are decided by a difference of a few hundredths of AUC on a few hundred test cases.»
- L84: **Why it matters.** «A single training run confounds initialization luck with architectural merit…»
- L86: **Where it matters most.** «Quantum machine learning (QML)… is a field where small benchmarks decide claims.»
- L88: **Contribution.** «The contribution is a protocol plus software for ML-for-science benchmarks, validated where a truth is known, not a new estimator.»
- L97: **The case study and what it is for.** «A panel of four Western Mediterranean stations is used to forecast one month ahead whether a month will be wet.»
- L99: **Terms.** «A difference is resolved when the interval of the primary procedure excludes zero…»

**Juicio:** sin los rótulos, la secuencia casi funciona (problema → por qué → QML → contribución → caso → términos). Falla en tres sitios:
- L84 abre con una frase sobre semillas, pero el párrafo trata del error de muestreo y la agrupación. Su afirmación central ("una inferencia que trata las filas como independientes puede equivocarse con confianza") llega en la tercera frase.
- L86 presenta la QML como el campo donde "small benchmarks decide claims" y después mezcla dos críticas distintas: resolución y atribución a lo cuántico (comentario 9).
- "Terms" llega al final, después de que la introducción ya haya usado *resolve*, *calibrated*, *co-primary decision rule*, *test mask*, *interface controls*, *planted signals* e *influence values*.

La línea "noise means statistical variability" está al final de L84, fuera de contexto (comentario 8).

### 2 The Protocol and the Software
- L106: «Figure 1 shows how a comparison between two models is decided, and Table 1 lists the practices that the rest of the paper motivates and tests.»
- L174 (Software): «qml_resolution depends only on NumPy and SciPy and is not specific to quantum models.»

**Juicio:** la sección abre con un puntero a la figura, no con una afirmación. La Tabla 1 usa *cluster/iid ratio*, *floored*, *5th percentile 0.71*, *Bell–McCaffrey*, *intraclass correlation*, *interface* y *planted signals*: el lector aún no tiene ninguno. La frase inicial de Software habla de dependencias, no de qué hace el paquete.

### 3 Statistical Framework
- 3.1 L184: «For models A and B with test probabilities… the statistic is the difference between seed-averaged test AUCs,» [ecuación]
- L188: «Both models are scored on the same cases, so they are compared paired.»
- L190: **Two co-primary metrics.** «Because the threshold that defines a wet month is pooled across stations with different base rates, a pooled AUC partly rewards telling stations apart.»
- 3.2 L195: «The influence values of Δ̂ (the seed-averaged DeLong components, centred and divided by the number of positives or negatives) are summed within each calendar year u, giving S_u.»
- L197: **Why CR2.** «Every candidate was calibrated on a simulation of the test design.»
- L199: **When it fails.** «No procedure built on calendar-year clusters is calibrated when serial correlation between years combines with year×station effects.»
- 3.3 L204: «For a model with seed standard deviation σ_seed and sampling standard error SE of one AUC, the seed share is…»
- L206: **Decision rule of the case study (fixed in the deposited plan).** «A difference is resolved only if the CR2 intervals of both co-primary metrics exclude zero with the same sign…»
- L208: **Which interval decides which statement.** «The estimand conditions on the fitted models, so the CR2 interval decides statements about the models as trained.»
- L210: **A floor for implausibly small cluster errors.** «CR2 is calibrated over replications, but not given a low cluster/iid ratio…»

**Juicio:** es la sección con peor secuencia de frases iniciales:
- §3.1 empieza con una fórmula, no con la pregunta ("¿qué cantidad queremos conocer?"). La palabra *estimand* se define de pasada en la tercera frase.
- §3.2 empieza con el detalle técnico (las *influence values*) antes de decir la idea: "casos del mismo año pueden fallar juntos, así que el error estándar debe permitirlo".
- "Why CR2" depende de §4.1, que todavía no se ha leído.
- §3.3 empieza por la *seed share*, que es lo menos importante de la sección. Lo principal (qué es el MDE y cómo se decide) va en la segunda frase y en el párrafo siguiente.

### 4 Validation of the Inference
- L217: «Before the protocol is applied, its central choices are tested where the truth is known: …»
- 4.1 L222: «Figure 2 shows the calibration that selects the primary procedure: two binormal scorers on the station-months of the test set (or on variants…), with year, scorer-specific and year×station effects, a prevalence dipole … and, in two scenarios, AR(1) years.»
- 4.2 L234: «The resolution of a design can be estimated before a benchmark is run.»
- L236: «A simulation with known truth separates the two: …»
- L238: **The MDE is itself uncertain.** «It inherits the noise of a variance estimated from 19 clusters.»
- 4.3 L250: «The case study has little signal, so we asked how the inference behaves when models do discriminate and the test units are clustered, on data unrelated to the case study.»
- L252: **Semi-synthetic design with a deposited reference.** «A first design … drew its reference from the same cells as the small tests and was therefore conservative by construction.»

**Juicio:** la introducción de la sección (L217) es buena. En §4.1 la frase inicial es un catálogo de mecanismos de 54 palabras: el resultado ("CR2 cubre bien; DeLong no") está en la frase 2. En §4.3 la frase inicial del segundo párrafo habla del diseño *descartado*, no del que se usa.

### 5 Case Study
- 5.1 L263: **Data.** «Daily records of four AEMET stations … were obtained from datosclima.es … and aggregated to calendar months per station.» (61 palabras)
- L265: **Task.** «Each window uses the 12 preceding months to predict whether the precipitation of the next month exceeds P60 = 29.9 mm, the pooled 60th percentile of the 2,847 labelled station-months up to 1996.»
- L267: **Causal pipeline and split.** «Every predictor of the window for target month t uses data up to the end of t−1 only: …»
- 5.2 L279: **Models.** «Two references, … are compared with three classical models, … and with two hybrid quantum–classical models simulated without noise in PennyLane.»
- L281: **Controls at the interface.** «The controls keep everything of LSTM+QNN except the map applied to the four angles…»
- L283: **The refit plan.** «An earlier analysis of this panel used a pipeline whose imputation looked ahead for 24 training and 2 validation windows, and trained the neural models with one hand-set configuration while the trees were tuned.»
- L285: **Two pipelines.** «The paper refers to two pipelines only.»
- L287: **Fitting sets and environment.** «All models use the same 2,332 training rows; …»
- 5.3 L292: «Two things make an AUC uncertain: which test months happen to be in the test set (sampling error) and which random seed was used for training (seed variability).»
- 5.4 L316: «Comparing two models on the same test months cancels much of the sampling error, because both models face the same easy and hard months.»
- L353: **One classical difference is resolved.** «Random Forest scores above XGBoost on both metrics…»
- L355: **The hybrid against classical pipelines.** «Random Forest is above LSTM+QNN on the pooled AUC (…) but not on the within-station AUC (…): the difference is metric-dependent, so not resolved under the plan.»
- 5.5 L360: «The question of this section is not which model is best, which the test set cannot resolve, but whether the circuit contributes anything that a classical map at the same place in the model could not.»
- L362: **Against controls at the interface.** «No interface control is resolved against LSTM+QNN on both metrics.»
- L364: **Equivalence.** «Not resolved is not equal.»
- L366: **Does training the circuit help?** «With the searched budget, the trained circuit is not distinguished from the same circuit with frozen random weights…»
- L368: **What the circuit computes.** «Each readout is a trigonometric polynomial…»
- 5.6 L373: «With nothing to learn beyond the base rates, no circuit advantage could appear on the panel, so the plan includes planted signals: …» (63 palabras)
- L403: «Table 4 gives the result.»
- 5.7 L408: **Climatology.** «A month×station climatology fitted on the training partition reaches AUC 0.685 (within-station 0.668).»
- L410: **Base rates.** «Every learned model loses 0.020–0.030 AUC when only pairs from the same station are counted…»
- L412: **An operational reference.** «ECMWF SEAS5 enters as a further model, compared with the models of the archived pipeline, which the plan did not refit for this purpose.»
- 5.8 L418: **What the refit changed.** «On the 529 test windows the two pipelines share, the 15-seed mean AUC of every model moved by less than 0.006…»
- L420: **Second panel.** «The protocol was also repeated on a second Western Mediterranean panel…»
- 5.9 L425: «Table 5 separates the statements that the evidence supports from those that remain unresolved.»

**Juicio:**
- Las frases iniciales de §5.3–5.5 y de los veredictos (L353, L355, L362, L366) son buenas: afirman el resultado. Aquí los rótulos sí ayudan a saltar y conviene conservarlos.
- §5.1 falla: el párrafo "Data" abre con 61 palabras de identificadores; "Task" define a la vez ventana, umbral y predictores (comentarios 30–36), y la descripción de los predictores está en "Task" (comentario 32).
- §5.2 mezcla modelos, controles, la historia del refit y el entorno de cálculo. "The refit plan" abre con el *problema del análisis anterior*, no con lo que hace el plan.
- L403 ("Table 4 gives the result.") es una frase inicial vacía: la afirmación ("ninguna cabeza recupera ningún teacher") está en la segunda.
- §5.7: "Climatology" abre con un número, no con la afirmación ("ningún modelo aprendido supera a la climatología").
- §5.8: "What the refit changed" abre con lo que *no* cambió.

### 6 The Resolution of Published QML Comparisons
- L457: «The same question can be asked of published work with only the numbers a paper prints.»
- L459: «The weather and climate studies of the Introduction report regression errors (MSE, MAE) and could not be reanalysed from their printed numbers.»

**Juicio:** es coherente. Falta, al principio, el matiz del comentario 9: muchos estudios no afirman ventaja.

### 7 Discussion
- 7.1 L467: «The case study has low signal: no learned model beats the climatology, and the differences between models lie at or near the resolution of the design.»
- L469: *Test sampling dominates, but seeds matter.* / L471: *The inference is an assumption about the data.* / L473: *Verdicts near the MDE are fragile, and the protocol says which.* / L475: *A pooled metric can reward base rates.*
- L477: «Nothing in the protocol is specific to precipitation or to quantum models: …» (52 palabras)
- L479: **For the quantum results.** «With the same declared search for the circuit and its controls, the hybrid is not distinguished from any classical map of its four angles, …» (57 palabras)
- 7.2 L484: «Test sizes should be planned for a smallest difference of interest fixed in advance, not for the observed gaps.»
- 7.3 L489: «The cluster procedures rely on 19 calendar years, only four of which contain all four stations, and the MDE is uncertain by a factor of about two.»

**Juicio:** es la mejor sección. Las cuatro "lecciones" en cursiva funcionan como frases iniciales y forman un resumen. L477 contradice en parte la percepción del revisor (comentario 20): conviene decirlo antes, en la Introducción. §7.2 es un solo párrafo de unas 290 palabras con cinco ideas.

### 8 Conclusions
- L496: «A small benchmark with clustered test cases can resolve far less than its row count suggests, and which differences it resolves depends on the inference as much as on the data.»
- L498: «Applied to a quantum–classical benchmark refitted under a deposited plan, …, the protocol estimates that 533 test station-months in 19 years give 15-seed means an MDE of 0.010–0.027 AUC…»
- L500: «For QML and for any small benchmark with dependent test cases, the consequence is practical: state the estimand, … » (74 palabras)

**Juicio:** la primera frase es buena. El resto repite cifras de los Resultados (principio 11). Las frases tienen de media unas 53 palabras, y una pasa de 110.

---

## 2. Inventario de términos técnicos

"1.ª aparición" es la primera línea donde aparece el término; "definido" es dónde se define (o "no"). La definición propuesta va en inglés porque es texto del paper.

| Término | 1.ª aparición | Definido | Definición propuesta en lenguaje llano |
|---|---|---|---|
| *resolve / resolved* | L69 (abstract) | L99 (Terms), en función de "interval of the primary procedure", todavía sin definir | "A difference is *resolved* when the 95 % interval chosen in advance to decide (the primary interval) excludes zero, so the test set can tell which model is better." |
| *test design / design* | L69 | no | "The *design* of a test set is its layout: how many cases it has, how they group (here 533 station-months in 19 calendar years, at up to four stations) and how many are positive." Sustituir "simulated on the design" por "simulated with the same layout as our test set" (comentario 19). |
| *estimand* | L69 | L188, a medias | "The *estimand* is the quantity the comparison is meant to estimate: here, the difference in AUC that the two fitted models would show on new years at the same stations." |
| *calibrate / calibrated* | L69 | L99, en función de "nominal rate" y "simulation of the design" (comentario 24) | "A procedure is *calibrated* when, in simulations with the layout of our test set and a known true difference, its 95 % intervals contain that difference in about 95 % of simulated test sets." |
| *coverage / covers at* | L69 ("covers at 0.935–0.975") | no | "*Coverage* is that share: an interval that covers at 0.85 misses the true difference in 15 % of test sets instead of 5 %." |
| *MDE* | L69 | L204, en notación | "The *minimum detectable difference* (MDE) is the smallest true difference that the comparison would detect in 80 % of test sets at the 5 % level; it describes the test set, not the result." |
| *CR2 / Bell–McCaffrey* | L69 / L126 (Fig. 1) | L195, solo con fórmula | "*CR2* is a standard error for clustered data that allows cases of the same cluster (here the same calendar year) to err together and corrects its small-sample bias; its *t* reference uses Bell–McCaffrey degrees of freedom." |
| *DeLong* | L69 | L195 ("reference under independence") | "The *DeLong* test is the usual test for the difference of two AUCs; it assumes that test cases are independent." |
| *cluster* | L69 | no (implícito: años) | "A *cluster* is a group of test cases whose errors may be correlated; here a calendar year, because all stations share that year's weather." |
| *influence values* | L69, L90 | L195, con jerga | "Each test case's *influence value* is its contribution to the AUC difference; cluster-robust errors add these contributions within each cluster." Quitarlo del abstract. |
| *primary procedure / primary interval* | L99 / L126 | L195 ("The primary procedure is…") | "The *primary procedure* is the single interval method fixed before the analysis to decide (here CR2); others are reported for reference only." Unificar: "primary interval" = "interval of the primary procedure". |
| *Holm / Holm families* | L91 | L206 | "A *Holm family* is a declared group of comparisons whose *p*-values are corrected together for multiple testing (Holm's method), so that the chance of any false claim in the group stays at 5 %." |
| *co-primary* | L88 | L190 | "The case study uses two *co-primary* metrics; a difference counts only if both agree." |
| *within-station AUC* | L88 | L190 (bien) | Ya está bien definida; adelantar una frase a la Introducción. |
| *exploratory* | L69 | L99, en función de Fig. 1 | "A verdict is *exploratory* when it does not survive the robustness checks of Figure 1, such as clusters of two consecutive years or leaving one year out." |
| *metric-dependent* | L206 | L206 (bien) | Se mantiene (término del plan). |
| *interface controls* | L69 ("classical control at the circuit's interface") | L281 | "*Interface controls* keep the hybrid model unchanged except for the circuit, which they replace with a classical map of the same four angles." |
| *planted signals / teacher* | L69 | L373 | "*Planted signals* are labels generated by a circuit with fixed weights (a *teacher*), so that the circuit is known to be able to represent them." |
| *climatology* | L69 | L279 | "The *climatology* predicts, for each station and calendar month, the training-period frequency of wet months; a model must beat it to show skill beyond the seasonal cycle." |
| *base rate* | L97 | no | "The *base rate* is the share of wet months at a station or in a season." |
| *equivalence / margin / TOST* | L88 / L94 / L364 | L99 (equivalence), TOST no | "*Equivalence* is claimed when the interval lies entirely within ±0.01 AUC, the margin fixed in the plan (two one-sided tests, TOST)." |
| *design effect / intraclass correlation* | L88 / L157 | L236 (fórmula), ICC no | "The *design effect* is the factor by which grouping inflates the variance compared with independent cases; it grows with the cluster size and the *intraclass correlation*, the share of variance that cases of a cluster share." |
| *cluster/iid ratio* | L132 (Fig. 1), L156 (Tabla 1) | L199 | "the ratio of the cluster-robust to the independence-based standard error". |
| *floor* | L132, L156 | L210 | Definir en la Tabla 1 en una cláusula; en Fig. 1 basta "CR2 never below DeLong when…". |
| *window* | L222 | L265, implícito | "Each example, a *window*, is one station and one target month, with predictors from the 12 preceding months." |
| *label* | L90 | L265 | "The *label* of a window is 1 if the target month is wet (precipitation above P60) and 0 otherwise." |
| *station-month* | L69 | no | Se entiende; definir con *window*. |
| *P60 / threshold* | L265 | L265, de forma confusa (comentario 30) | "P60 = 29.9 mm, the 60th percentile of monthly precipitation over the 2,847 station-months before 1997 that have a label, pooled across the four stations." |
| *refit / primary / archived pipeline / causal* | L69 / L285 / L222 / L93 | L283–285 | Hoy se usan *archived pipeline* (L222) y *causal pipeline* (L93) antes de definirse. Definir en la Introducción con una frase y luego solo en L285. |
| *test mask* | L88 | no | Sustituir por "test set". |
| *semi-synthetic / Monte Carlo reference* | L69 | L252 | "a benchmark with real covariates and simulated labels, whose true differences were computed on 80,000 extra cells and deposited before testing". |
| *years×seeds* frente a *clusters×seeds* | L128 (Fig. 1) "clusters×seeds", L199 "years×seeds" | — | **Inconsistente.** Usar "clusters×seeds" en general y "(here years×seeds)" una vez. |
| *seed share* | L204 | L204 (fórmula) | "the share of the variance of one AUC that comes from the training seed". |
| *spectrum / bottleneck / containment control* | L86 / L97 / L281 | L281 (containment, bien) | "spectrum": "the frequencies the circuit can compute". |
| *iid* | L132 | no | "independent" en el texto; "iid" solo en *cluster/iid*. |

**Inconsistencias de nombre:**
- "primary interval" frente a "primary procedure".
- "years×seeds" frente a "clusters×seeds".
- "test design", "design of the study", "design of the case study" y "the design".
- "earlier verdicts" en el abstract frente a "archived analysis".

---

## 3. Las 15 frases más difíciles, con reescritura propuesta

Ninguna reescritura cambia números ni veredictos. Las marcadas con ⚠ mueven detalle o cambian el alcance; están en §6.

**1. L283 (164 palabras, 14 paréntesis o punto y coma), plan del refit.** ⚠ Propongo dividirla en siete frases y llevar los rangos de hiperparámetros al suplemento (S-app:refit ya los recoge):
> The plan fixed six points in advance. (i) The causal pipeline above is primary. (ii) The run starts in a clean worktree with empty result, log and checkpoint folders, and after each phase an audit checks that every output was written after the run started and that no archived file was read. (iii) Every neural model, the circuit and its controls included, gets the same declared search: 30 Optuna trials selected by validation AUC over the same ranges (\Cref{S-app:refit}); the best three trials are re-evaluated with three further seeds before one is selected. (iv) Each of the 15 final seeds of every model is the best of three random starts. (v) The trees are re-tuned on the causal pipeline (50 trials each). (vi) The decision rules of \Cref{sec:multiplicity} and the planted-signal test of \Cref{sec:teacher} are fixed in advance.

**2. L484 (76 palabras), planificar el MDE:**
> Before any model is trained, the MDE of a planned comparison follows from the test size, the prevalence, and an assumed AUC and correlation between the two models (\Cref{S-tab:hm_mde}). For grouped test cases this MDE must be multiplied by the square root of the design effect, $\sqrt{1+((1+\mathrm{CV}^2)\bar m-1)\rho}$, where $\bar m$ is the mean cluster size, CV its coefficient of variation and $\rho$ the intraclass correlation from earlier data or a pilot (\texttt{qml\_resolution.design\_effect}). Without that factor, $N^{-1/2}$ scaling underpredicted the resolution on the second panel.

**3. L206 (74 palabras), Holm conjunto:**
> Holm applied to each metric separately bounds the family-wise error of these joint claims only by $2\alpha$. We therefore add a sensitivity analysis that is not in the plan (\path{exp70_joint_holm.py}): Holm within each family on the joint $p$-value of each contrast, $\max(p_\text{pooled},p_\text{within})$, set to 1 when the two estimates differ in sign. This joint test is valid for the null that a difference is not positive on both metrics, and it keeps the family-wise error at $\alpha$.

**4. L500 (74 palabras), Conclusiones.** ⚠ La frase sobre los controles de interfaz pasa a ser condicional (tarea C):
> For QML and for any small benchmark with dependent test cases, the consequence is practical. Before the analysis, state the estimand, calibrate the inference on the test design and fix an equivalence margin. In the report, give seed and sampling error separately and the MDE of the procedure that decides, and compare against a base-rate reference. When a gain is attributed to the quantum component, compare against classical controls at the circuit's interface. Decide whether a difference is resolved from its interval, not from its size.

**5. L403 (72 palabras), selección de modelos:**
> Model selection is a further candidate. Early stopping already used a proper scoring rule, the validation cross-entropy, with the best-loss weights restored. The setting among the 30 trials and the best of three starts, however, were chosen by validation AUC, which on 516 rows resolves only differences of about 0.030--0.048 (\Cref{sec:design_implications}). Each head also took the setting selected on the panel, where little beyond the base rates can be learned, not one tuned on the planted labels.

**6. L484 (70 palabras), optimismo del MDE a priori:**
> Even with the design effect, the prediction was optimistic on the benchmark with a deposited reference: the a priori MDE was 0.51--0.93 of the empirical one with the median cell size, and 0.65--1.01 with unequal sizes where $\rho>0$. The main reason was that $\rho$, estimated on few validation clusters, was too small. A plan should therefore take $\rho$ from the upper end of its plausible range, or size the test for a difference well below the smallest of interest.

**7. L496 (66 palabras, tres ideas con punto y coma), Conclusiones:**
> On the design of the case study, small-sample cluster-robust inference (CR2) is calibrated and independence-based DeLong intervals are not. Beyond a number of rows per cluster set by the dependence, added rows give diminishing returns; only added clusters keep improving the resolution. On a semi-synthetic benchmark with a deposited Monte Carlo reference, DeLong covered the true difference of the declared contrasts in 51--89\,\% of small test sets and CR2 in 90--98\,\%, although an a priori MDE corrected for the design effect remained optimistic.

**8. L373 (63 palabras), señales plantadas:**
> On the panel, where nothing beyond the base rates can be learned, no circuit advantage could appear. The plan therefore includes planted signals: labels generated by ``teacher'' circuits that have the architecture of \texttt{LSTM+QNN} and fixed random weights, so that the circuit can represent them exactly. Four teachers are set to oracle test AUCs of 0.70 and 0.85; with a second label draw of the selected teacher and two nulls, this gives 10 distinct signal configurations (\Cref{S-app:teacher}).

**9. L489 (63 palabras), limitaciones del entrenamiento:**
> For most neural models the selected settings lie at an end of the epoch range (200 epochs, or 25 for Full Fourier-1 and -4), although early stopping ended the circuit's training well before its limit. Whether other optimisers, longer schedules or selection by validation cross-entropy would let the circuit recover the planted signals was not tested, and the plan opens no further round.

**10. L252 (62 palabras), benchmark semisintético:**
> A corrected, semi-synthetic design was recorded and deposited before any model was fitted (doi:…24459864). Its labels are simulated from a frozen generator with cell effects of three strengths. Its true differences, a Monte Carlo reference computed on 80{,}000 independent cells of the same population as the small tests (standard error at most 0.001), were deposited before any small test was drawn (doi:…24461908).

**11. L263 (61 palabras, 6 paréntesis), datos.** Añade el enlace pedido en el comentario 29 (es el DOI que ya se cita en Data and Code Availability):
> The data are daily records of four AEMET stations on the Spanish Mediterranean coast: Alicante (8025), Barcelona Airport (0076), San Javier Airport (7031) and Valencia (8416) (\Cref{S-tab:station_coverage}). Much of the monthly precipitation in this region falls in a few convective episodes \citep{romero1999,nieto2005}. The records were obtained from \textit{datosclima.es} under the AEMET Open Data framework (downloaded on 1 June 2026) and aggregated to calendar months per station; the processed monthly panel is archived on Zenodo (doi:10.5281/zenodo.24451522).

**12. L106 (60 palabras), las tres preguntas:**
> The protocol answers three questions separately, because each has its own source of uncertainty. Which test cases happen to be in the test set? That sampling error is handled by a cluster-robust interval. Which random seed was used? That seed variability is handled by a bootstrap over clusters and seeds. Could the test set have detected a difference of interest at all? That is the MDE.

**13. L236 (58 palabras; contiene "buy", comentario 21):**
> With dependence within a cluster, added rows help less. Fitting $\operatorname{Var}(\hat\Delta)=a/(Km)+b/K$ across designs with $K$ clusters of $m$ rows, the two terms are equal at $a/b$ rows per cluster: about 110 with year$\times$station effects and 290--460 with scorer-specific or serially correlated year effects. Beyond that point added rows give diminishing returns, while added independent clusters keep lowering the between-cluster component.

**14. L97 (54 palabras; "in small", "feed"; comentarios 1, 12, 13, 16):**
> We present a case study chosen not because it represents meteorology but because it has the features that make benchmark comparisons hard to read:
> \begin{itemize}
> \item a few hundred test cases grouped in 19 calendar years;
> \item base rates that differ across sites and seasons;
> \item a test composition that changes over time;
> \item differences between models of a few hundredths of AUC.
> \end{itemize}
> … a classical network compresses the inputs to four angles, which are the inputs of a 4-qubit variational circuit simulated without noise.

**15. L265 (Task; comentarios 30–36).** Propongo dos párrafos: "Task and label" y "Predictors".
> The task is to predict, one month ahead, whether a month will be wet at a station. Each example, which we call a *window*, is one station and one target month. Its *label* is 1 if the precipitation of the target month exceeds $P_{60}=\qty{29.9}{\milli\meter}$ and 0 otherwise. $P_{60}$ is a single threshold for all stations: the 60th percentile of monthly precipitation over the 2{,}847 station-months up to 1996 that have a label, pooled across the four stations. A month has a label only if at most 3 of its days are missing, and every label used here comes from a complete record.
>
> Each window has 35 predictors (\Cref{S-app:pipeline}): the monthly precipitation of each of the 12 preceding months; 17 physical indicators of the last preceding month, built from pressure, temperature, mean wind speed and gusts, relative sunshine duration and FAO-56 reference evapotranspiration \citep{allen1998}; 2 cyclic terms for the calendar month; and 4 station indicators.

(Las ventanas con predictores incompletos ya se tratan en "Causal pipeline and split", y "Lookahead" del comentario 37 se explica allí. Ver la tabla de comentarios.)

---

## 4. Salvedades reflejas repetidas

Recuento en el cuerpo de `main.tex`:

| Salvedad | Veces | Dónde | Propuesta |
|---|---|---|---|
| "not resolved is not equal" (y variantes "not that they are equal", "not equality") | 4 | L99, Fig. 1, L364 | Una vez en las definiciones; en L364, la frase de transición ("Equivalence needs its own test") en vez de repetirla. |
| "MDE … not a threshold / not a significance threshold" | 3 | L204, Fig. 1, Tabla 1 ítem 2 | Una vez en la definición (§3.3) y una en la Tabla 1. Fig. 1 puede decir "design sensitivity". |
| "was not tested / not tested" (recuperación de las señales plantadas por el circuito) | 4 | L403 ×2, L479, L489 | Una en §5.6 y otra en Limitaciones; en L479 basta con remitir. |
| "not a blind confirmation" | 2 | L283, L489 | El test exige la de L489; en L283 basta con "the results of the earlier pipeline were known when it was written". |
| "calibrated on the design / calibrate the inference on the (test) design / on the design of" | 6 | abstract, L92, L222, Fig. 1, L496, L500 | Es un término; definirlo una vez y luego decir "calibrated". |
| "factor of about two" (incertidumbre del MDE) | 2 | L238, L489 | Se mantiene (son sitios distintos: resultado y limitación). |
| "illustrative / not systematic" (reanálisis) | 3 | L94, L457 ×2 | Una vez en §6 ("an illustrative, not systematic, reanalysis"); en la lista de contribuciones basta con "a reanalysis". |
| "SEAS5 / second panel / external benchmark not refitted" | 3 | L285, L412, L489 | En L285 y en Limitaciones; quitar de L412 ("which the plan did not refit for this purpose"). |
| "\,\%" | 52 | — | No es salvedad; se cita para mostrar la densidad numérica. Solo el abstract tiene 18 cifras. |
| "here" | 47 | — | Muchos son "en este caso de estudio" en definiciones generales. No es salvedad; se revisarán uno a uno al editar. |

Salvedades de **contenido** que se mantienen siempre: "before Holm", "on the pooled AUC only", "metric-dependent", "conditional on the fitted models / as trained", "secondary and unadjusted", "not in the plan", "added in revision", "post hoc", "exploratory", los rangos de cobertura y todas las limitaciones de §7.3.

---

## 5. Comentarios del revisor frente al texto actual (avance de la tarea B)

| # | Estado en la versión actual | Línea |
|---|---|---|
| 1 "The case study" en el abstract | Sigue: "The case study forecasts…" | L69 |
| 2 "hybrids" | Sigue: "hybrids built on a 4-qubit circuit" | L69 |
| 3 "feeding" | Resuelto en el abstract ("built on") | L69 |
| 4 abstract demasiado técnico | Sigue, y es peor: 18 cifras | L69 |
| 5 los párrafos rompen el hilo | Sigue: 42 párrafos con rótulo | todo |
| 6 "a difference" ¿entre qué? | Sigue | L82 |
| 7 empezar frase nueva | Sigue (frase de L82 con ";") | L82 |
| 8 nota sobre "noise" fuera de contexto | Sigue | L84 |
| 9 injusto con la QML | Sigue: L86 mezcla resolución y atribución | L86 |
| 10 "this" | Resuelto ("a field where small benchmarks decide claims") | L86 |
| 11 "often" classically simulable | Sigue | L86 |
| 12 "in small," | Sigue | L97 |
| 13 enumerar | Sigue | L97 |
| 14 "with a label that removes the base rates none discriminates" | Resuelto (frase eliminada de la Introducción) | — |
| 15 "that" | Sigue: "the quantum case therefore tests whether the protocol and its controls show that directly" | L97 |
| 16 "feed" | Sigue | L97 |
| 17 "Its" | Resuelto ("Specifically:") | L88 |
| 18 "real" test design | Sigue | L92 |
| 19 "simulated on a design" | Sigue: "calibration … on the real test design"; "simulation of the design" | L92, L99 |
| 20 protocolo general frente a QML | Sigue: ítem 7 de la Tabla 1 | L162 |
| 21 "buy" | Sigue | L236 |
| 22 el reanálisis como parte del paquete y del protocolo | Parcialmente resuelto: ahora es una contribución, no un componente. Conviene separar visualmente "protocol + package" de "validation, case study, reanalysis". | L88–95 |
| 23 "interval" del procedimiento | Sigue | L99 |
| 24 "true difference at the nominal rate in a simulation of the design" | Sigue | L99 |
| 25 resultado dentro de "Terms" | Resuelto (eliminado de Terms) | — |
| 26 "does not rank architectures" en Terms | Resuelto | — |
| 27 "primary interval" (Fig. 1) | Sigue | L126, L143 |
| 28 "primary families" (Fig. 1) | Parcialmente: ahora "declared families", igual de opaco | L143 |
| 29 referencia a los datos | Sigue: no hay enlace en §5.1 | L263 |
| 30 percentil 60 agrupado | Sigue | L265 |
| 31 "It" | Sigue: "It has 35 features" | L265 |
| 32 datos dentro de "Task" | Sigue | L265 |
| 33 "precipitation lags" | Sigue | L265 |
| 34 "wind" | Sigue (es velocidad media y rachas, según Tabla S3) | L265 |
| 35 "sunshine" | Sigue (es insolación relativa n/N) | L265 |
| 36 "The label" | Sigue | L265 |
| 37 "later" / "three steps" | Resuelto en parte: el pasaje "Lookahead" ya no existe; el párrafo "Causal pipeline" describe solo el pipeline primario. Hay que comprobar que el lector entiende "imputation looked ahead" en L283. | L267, L283 |

---

## 6. Decisiones que necesito antes de la tarea B

1. **Ítem 7 del protocolo (comentarios 20 y 9).** Propongo reformularlo como regla general con la QML como caso: *"Component controls. When a gain is attributed to one component of a model (here the quantum circuit), compare with controls that replace only that component, and check with planted signals which controls the design can distinguish."* Las especificaciones de los controles cuánticos (Fourier, contención, pesos congelados) pasarían a una segunda frase "For a quantum circuit: …". **Cambia el alcance del ítem** (de "quantum models" a "any attributed component"), así que necesito tu visto bueno.

2. **Páginas: de 30 a ≤ 27.** Reescribir para dar claridad no basta para bajar tres páginas; hay que mover contenido al suplemento. Candidatos, sin tocar resultados:
   - (a) los rangos de hiperparámetros y el detalle de auditoría del plan del refit (L283) → S-app:refit, ≈ 0.3 p.;
   - (b) el párrafo "Two pipelines" acortado a dos frases, ≈ 0.1 p.;
   - (c) "What the circuit computes" (L368) → suplemento, ≈ 0.15 p.;
   - (d) el detalle del diseño semisintético descartado (primer diseño, L252) → suplemento, ≈ 0.1 p.;
   - (e) la fórmula de las influence values dentro de estación y el párrafo de la proyección de Hájek (L195) → suplemento, dejando una frase, ≈ 0.25 p.;
   - (f) "Software": la lista de funciones → README/suplemento, ≈ 0.15 p.;
   - (g) el abstract de 253 a 200 palabras y las Conclusiones de unas 370 a unas 200, ≈ 0.4 p.;
   - (h) SEAS5 (L412) reducido a dos frases, ≈ 0.1 p.;
   - (i) el párrafo de MSE/MAE añadido hoy en §6 → suplemento, ≈ 0.15 p.

   En total unas 1.7 páginas. El resto saldría de acortar frases (unas 600 palabras ≈ 1.2 p.). ¿Apruebas mover (a)–(i)? Alguno de ellos (e, i) es texto que se añadió hoy en respuesta al revisor anterior.

3. **Definiciones.** Propongo sustituir el párrafo "Terms" por una lista corta (itemize, sin tabla nueva) con ocho términos: *design*, *resolved*, *primary interval*, *calibrated*, *MDE*, *Holm family*, *exploratory*, *equivalence*. Iría al final de la Introducción, antes de que la Tabla 1 los use. La alternativa es mover la §2 (protocolo) detrás de la §4 (validación), que es un cambio de estructura mayor. Recomiendo la lista.
