# Member 2 – Acoustic Feature Analysis

**Dataset:** 100 recordings (50 Human, 50 AI). There are no missing values.
**Features:** `spec_bandwidth_mean`, `syllable_rate`, `pause_max`, `silence_speech_ratio`

## 1. Results table

| Feature | Human median | AI median | AUC | Youden threshold (AI if ≥) | Sens. / Spec. | U (AI vs Human) | p-value | BH-adjusted p | Cliff's δ |
|---|---|---|---|---|---|---|---|---|---|
| Spectral bandwidth mean (Hz) | 1387.1 | 1601.5 | **0.815** | 1476.0 Hz | 0.90 / 0.64 | 2037.0 | 5.89 × 10⁻⁸ | 1.68 × 10⁻⁷ | **0.630** |
| Syllable rate (syll/s) | 4.15 | 4.62 | **0.815** | 4.53 syll/s | 0.66 / 0.86 | 2036.5 | 6.01 × 10⁻⁸ | 1.68 × 10⁻⁷ | **0.629** |
| Longest pause (s) | 0.320 | 0.496 | 0.772 | 0.384 s | 0.86 / 0.58 | 1930.0 | 2.53 × 10⁻⁶ | 5.05 × 10⁻⁶ | 0.544 |
| Silence/speech ratio | 0.055 | 0.146 | 0.764 | 0.061 | 0.96 / 0.52 | 1910.0 | 5.06 × 10⁻⁶ | 8.86 × 10⁻⁶ | 0.528 |

- For all four features, **AI values are higher than Human values**.
- All four p-values stay significant after Benjamini-Hochberg correction across the 14 features (BH p < 0.001).
- All four Cliff's δ values exceed 0.474, which counts as a **large** effect under the Romano et al. thresholds.
- How AUC, U and δ relate: AUC = U / (50 × 50) and δ = 2·AUC − 1. For example, 2037 / 2500 = 0.815 and 2(0.815) − 1 = 0.630. AUC is the probability that a randomly chosen AI clip scores higher than a randomly chosen Human clip.

## 2. Box plots: what they show

| Feature | Medians | Spread (IQR) | Outliers | Overlap |
|---|---|---|---|---|
| Spectral bandwidth | AI is about 215 Hz higher | Human IQR 312 Hz vs AI 157 Hz. **The AI spread is half the Human spread** | None | The AI box (1512–1669 Hz) sits above the Human median. The overlap comes from the top quarter of Human clips |
| Syllable rate | AI is about 0.46 syll/s faster | Human IQR 0.59 vs AI 0.44. AI is tighter | One slow Human clip (2.95 syll/s) | No AI clip is below 4.09. Human clips below about 4.1 (roughly half of them) are clearly human |
| Longest pause | AI 0.50 s vs Human 0.32 s | Human IQR 0.48 vs AI 0.26 | One Human clip with a 1.54 s pause | **19 of 50 Human clips have no pause at all (0 s)**. The other 31 Human clips fall inside the AI range |
| Silence/speech ratio | AI 0.146 vs Human 0.055 | Human IQR 0.127 vs AI 0.064 | AI has high outliers at about 0.27–0.31 | **The same 19 Human clips sit at 0**. The non-zero Human values overlap heavily with AI |

**Overall pattern:** the AI voices are **more consistent** than the humans, with an IQR roughly half the human IQR on every feature. They speak **faster**, have a **wider, more uniform spectrum**, and insert **regular, measurable pauses**. Human speech varies a lot more.

## 3. ROC curves: why bandwidth and syllable rate beat the pause features

1. **Continuous vs zero-inflated distributions.** Spectral bandwidth and syllable rate are continuous values averaged over the whole clip, and every recording gets a meaningful value. The pause features are **zero-inflated**: 38% of Human clips (19/50) score exactly 0, and the remaining Human clips look like AI clips.
   - The zeros are easy to reject. This is why both pause ROC curves reach TPR = 1.0 at FPR ≈ 0.52–0.58.
   - The other Human clips are hard to separate from AI. As a result, the pause curves rise slowly in the useful low-false-positive region (left side of the plot).
2. **Coarse, tied values.** Pause durations come in steps of the analysis frame (multiples of about 0.032 s, e.g. 0.256, 0.384). Many clips share identical values, which produces the diagonal segments in the `pause_max` ROC. Tied values cannot be ranked against each other, so the AUC goes down.
3. **Rare events are noisy.** The longest pause depends on one event per clip, and the silence ratio depends on a few short gaps. A single breath or hesitation changes them a lot. Bandwidth and syllable rate average over every frame or syllable, so they are more stable.
4. **Operating points differ.**
   - The pause features only reach high sensitivity (0.86–0.96) at weak specificity (0.52–0.58), which means they flag many humans as AI.
   - Syllable rate gives the best specificity (0.86): when it says "AI", it is usually right.
   - Spectral bandwidth gives high sensitivity (0.90) and better specificity (0.64) than the pause features.

## 4. What each feature measures and why it might reveal synthetic speech

- **Spectral bandwidth mean.** This is the average spread of frequencies around the spectral centroid in each frame, in Hz. A higher value means energy is spread over a wider frequency range. Neural vocoders tend to generate clean, full-band audio with steady high-frequency energy. Human recordings vary with the microphone, room, noise and speaker, so their bandwidth is lower on average and much more variable.
- **Syllable rate.** This is syllables per second, a measure of speaking tempo. TTS systems read at a steady and fairly fast default rate with no hesitations, restarts or slowing down. Humans vary between speakers and within a single sentence.
- **Longest pause.** This is the duration of the longest silent gap in the clip. TTS systems insert planned pauses at punctuation, so every AI clip has at least one gap of about 0.26 s or more. Many humans spoke the short clip in one continuous stretch, with no gap long enough to be detected.
- **Silence/speech ratio.** This is total silence time divided by total speech time. It captures how much of the clip is pause. The reasoning is the same as for longest pause: AI pausing is regular and predictable.

**Note on direction:** it may seem surprising that AI pauses *more* than humans here. This reflects how these particular AI clips were generated (pauses placed at punctuation) and how the human clips were recorded. It is not a universal rule.

## 5. Conclusion and limitations

Spectral bandwidth mean and syllable rate are the strongest of my four features (AUC ≈ 0.815, Cliff's δ ≈ 0.63). Both pause features are also significant with large effects (AUC ≈ 0.77). They are weaker because many Human clips contain no pause at all, and the remaining Human clips overlap with AI. My features are weaker than the top cepstral features (`lfcc1_std` AUC 0.968), but they measure different properties (tempo, timing, spectral shape). That makes them useful candidates to **combine** with other features in a multivariate model.

**Limitations:**
- The results are in-sample. The thresholds were chosen with Youden's J on these same 100 clips, so they have not been validated.
- The AI clips appear to come from a single generator (Gemini). The features may not generalise to other TTS systems.
- Differences in recording channel (microphone, noise, trimming of leading and trailing silence) could explain part of the bandwidth and pause differences. We should check that both classes used the same scripts, durations and preprocessing.
- The next step is to test on a speaker-disjoint and prompt-disjoint hold-out set that includes unseen synthetic voices.
