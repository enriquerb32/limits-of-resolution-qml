# Comentarios del revisor (PDF anotado)

Versión anotada: borrador ANTERIOR al refit (título "…Calibrated Inference for Clustered Test Sets"; abstract con las cifras del benchmark v1). Los comentarios cubren las páginas 1–5. Cada comentario indica la página del PDF anotado, el texto resaltado y el comentario. Al aplicarlos, localizar el pasaje equivalente en la versión actual; algunos pueden haber quedado obsoletos.

## 1. Página 1

**Texto resaltado:** «The case study»

**Comentario:** Suggestion: I understand that it's the authors case study. If so, introduce it softer:

We present a case study, which ...

## 2. Página 1

**Texto resaltado:** «hybrids»

**Comentario:** Nitpick: quantum-classical hybrid models

## 3. Página 1

**Texto resaltado:** «feeding»

**Comentario:** Nitpick: Informal

## 4. Página 1

**Texto resaltado:** «Under CR2 inference calibrated on the design, the MDE of 15-seed means is 0.018–0.025 AUC (0.022–0.032 AUC under independence): independent information, not row count, sets the resolution. On an external benchmark with clustered units, DeLong intervals covered a fixed reference difference in 55–63 % of draws, CR2 in 94–99.8 %. No learned model resolvably beat climatology; no circuit advantage over interface controls was detected, nor equivalence of LSTM+QNN established. Published QML claims of similarity, reanalysed illustratively, imply unstated margins up to ±0.04 AUC. The protocol needs only archived predictions, applies to any metric with per-case influence values, and is implemented in qml_resolution.»

**Comentario:** In my opinion this is waaaay to technical for the abstract.

Since the focus of the manuscript is the protocol, describe how the protocol managed to reach the goals it was designed for.

## 5. Página 2

**Texto resaltado:** «Introduction»

**Comentario:** (I'm writing this after reading the whole section.)

Nitpick: Using paragraphs makes the whole paper structurally well organized, but they absolutely destroy the flow (of thought). The separations between each sections are very hard.

## 6. Página 2

**Texto resaltado:** «a difference»

**Comentario:** "a difference" between what?

## 7. Página 2

**Texto resaltado:** «,»

**Comentario:** Suggestion: Start a new sentence here. It will be easier to follow.

## 8. Página 2

**Texto resaltado:** «Throughout, “noise” means statistical variability, not hardware noise.»

**Comentario:** nitpick: I'd suggest placing this notation remark in the first paragraph. Here it looks completely out of context.

## 9. Página 2

**Texto resaltado:** «The gap.»

**Comentario:** (I'm making this comment after reading the whole paragraph.)

I'm not sure if I understand what exactly the gap is. When you started with Marchisio's study, I was under the impression that you attack the problem of underpowered comparison in the QML studies. If so, that seems correct and in line with the paper's topic.

However, reading on, you start with quantum advantage using QML and how (I'm making a leap here) the QML models could probably either be dequantized or checked against classical. While all that you wrote is true, I believe you are unjust toward QML models.

In most of the QML application studies, there are no claims of quantum advantage --- i. e. the authors say that (at it's extreme) the QML model results SUGGEST or HINT that PERHAPS there MIGHT be advantage. This is a very weak claim. Given that, I claim that advantage is rarely a point of a standard QML paper.

You're saying that QML models could be easily compared against Fourier. I agree. Then again, why should they? The papers are not claiming quantum advantage, only perhaps that they found a model (possibly quantum) that seems to perform somehow better in a given problem than it's classical counter part. Ablation study, while interesting, is never the point, because you don't need to claim that it was the quantum part that actually does the work. Same goes for classical simulability of a given QML model. I don't think the point of the paper is to discern whether quantum is the reason for the performance of a model, but rather to report that the quantum model behaves such and such.

So, in conclusion, unless a paper claims quantum advantage using the QML model (which I don't think is reasonable), mentioning classical simulability or a lack of ablation study as a gap is misguided.

## 10. Página 2

**Texto resaltado:** «this»

**Comentario:** this -> this problem? this approach?

## 11. Página 2

**Texto resaltado:** «often»

**Comentario:** often -> can be?

## 12. Página 2

**Texto resaltado:** «in small,»

**Comentario:** ?

Suggestion: Remove

## 13. Página 2

**Texto resaltado:** «a few hundred test cases grouped in calendar years, base rates that differ across sites and seasons, a test composition that changes over time, and differences between models of a few hundredths.»

**Comentario:** Nitpick: If you're not constrained by page limits, I'd suggest using enumeration or itemization.

## 14. Página 3

**Texto resaltado:** «and with a label that removes the base rates none discriminates»

**Comentario:** I don't understand that, but perhaps I will after S4.5.

## 15. Página 3

**Texto resaltado:** «that»

**Comentario:** "that" meaning what? The closeness of the difference to noise?

## 16. Página 3

**Texto resaltado:** «feed»

**Comentario:** nitpick: informal

## 17. Página 3

**Texto resaltado:** «Its»

**Comentario:** Meaning what? The protocols or the package?

## 18. Página 3

**Texto resaltado:** «real»

**Comentario:** nitpick: as opposed to what? Imaginary one? :P

## 19. Página 3

**Texto resaltado:** «design»

**Comentario:** how can something be simulated on a design?

## 20. Página 3

**Texto resaltado:** «Controls at the circuit’s interface, checked with planted signals»

**Comentario:** My understanding was that the protocol is general and this seems very QML-centered.

## 21. Página 3

**Texto resaltado:** «buy»

**Comentario:** nitpick: informal

## 22. Página 3

**Texto resaltado:** «An illustrative reanalysis of published QML comparisons:»

**Comentario:** That's a bizarre thing to have as a part of both software package and a protocol.

## 23. Página 3

**Texto resaltado:** «interval»

**Comentario:** I have no idea what the interval of the procedure mean, so basically none of the definitions makes any sense to me atm.

## 24. Página 3

**Texto resaltado:** «true difference at the nominal rate in a simulation of the design»

**Comentario:** I have no idea what that means.

## 25. Página 3

**Texto resaltado:** «Under these terms the two differences that the unfloored CR2 interval resolves in the primary families, Random Forest against the LSTM and against LSTM+QNN, are exploratory, and the first is not resolved in the sensitivity check with the floor proposed in the protocol (Sections 3.3 and 4.1);»

**Comentario:** This seems like a result, for which the reader has absolutely no context at this point.

## 26. Página 3

**Texto resaltado:** «the paper does not rank architectures: no learned model is resolvably better than a month×station climatology»

**Comentario:** How is it relevant to "Terms"?

## 27. Página 4

**Texto resaltado:** «primary interval»

**Comentario:** It's still not clear to me what that is.

## 28. Página 4

**Texto resaltado:** «primary families,»

**Comentario:** I have no idea what those are.

## 29. Página 4

**Texto resaltado:** «station»

**Comentario:** Ref to data? Perhaps Zenodo link to processed data?

## 30. Página 4

**Texto resaltado:** «the pooled 60th percentile of the 2,847 labelled station-months up to 1996»

**Comentario:** I don't understand what you mean.

## 31. Página 4

**Texto resaltado:** «It»

**Comentario:** What is it? The window? The threshold?

Be crystal clear --- assume the reader wants to understand your writing in the most misinterpreted way possible.

## 32. Página 4

**Texto resaltado:** «features:»

**Comentario:** Why do you describe the data in the "Task." paragraph?

## 33. Página 4

**Texto resaltado:** «precipitation lags»

**Comentario:** which are?

## 34. Página 4

**Texto resaltado:** «wind»

**Comentario:** I doubt wind is a feature. Perhaps its speed or even velocity?

## 35. Página 4

**Texto resaltado:** «sunshine»

**Comentario:** Which is?

## 36. Página 4

**Texto resaltado:** «The label»

**Comentario:** What label? The label of the station-month?

## 37. Página 5

**Texto resaltado:** «later»

**Comentario:** Later than what? What three steps? What are the steps even.
