# SignalQueue PRD: from consumer complaints to a ranked product action queue

Author: Yuxuan Ji. Status: v1.0 (course project, STAT GR5293). Data: CFPB Consumer
Complaint Database narrative archive, complaints received May 2021 - August 2026.

## 1. Problem

Fintech and bank product teams receive thousands of complaints a week through the CFPB
portal, app reviews and support tickets. The CFPB's own `product` / `issue` menu tells a
team *where* a complaint belongs, but not *what new problem is growing*, *how much harm it
does*, or *which item to work on first*. Today this triage is manual: an analyst reads a
few hundred narratives, a PM picks the loudest theme, and fast-growing but smaller harms
(frozen funds, unauthorized transfers) are found late.

## 2. Target users

1. Fintech product manager: owns a roadmap and needs a short, defensible list of problems
   to fix, each with evidence.
2. Customer experience (CX) lead: needs to know which themes are rising this week so
   agents and help-center content can be updated.
3. Risk and compliance analyst: needs early warning on themes that involve money loss,
   fraud or frozen accounts, and on themes concentrated in one company or vendor.

## 3. Pain points

1. Volume hides severity: credit-reporting complaints are about two thirds of all
   narratives, so ranking by count always puts the same theme first.
2. The issue menu is coarse and changes over time (product categories were renamed in
   2017, 2022 and 2024); the real theme is in the free-text narrative.
3. No baseline: a PM cannot tell whether 400 complaints this week is normal for a theme.
4. Evidence is scattered: a ranked item without representative complaints is not
   accepted in a roadmap review.

## 4. What SignalQueue does

1. Routing classifier: predicts the product group of a new narrative (for intake systems
   whose complaints arrive without a category, for example app-store reviews or chat).
2. Themes: topic clustering of narratives inside each product group (TF-IDF, SVD,
   k-means), named by c-TF-IDF terms.
3. Spike detection: weekly count per theme compared with its own 12-week baseline using a
   robust z score (median and MAD).
4. Priority score: volume, growth, severity and company-response gap, each as a
   percentile rank, combined with fixed weights (0.30 / 0.25 / 0.30 / 0.15).
5. Action queue and evidence cards: ranked themes, each with an action (investigate now /
   roadmap candidate / monitor), a suggested owner, statistics, top companies and issues,
   and three representative narratives from three different companies.

## 5. Success metrics

Offline (measured in this repository, see README):

1. Routing: test macro-F1 of the chosen model above the majority-class baseline by at least
   0.5, with a 95% company-bootstrap interval reported.
2. Themes: purity against the CFPB issue weak label at least the majority-issue baseline,
   and NMI reported per product group.
3. Spikes: detection rate of an injected doubling of a theme's weekly count of at least
   90%, with an alert rate under 2% of theme-weeks (initial target; see decision 13).
4. Queue: every ranked theme has at least `min_complaints` complaints and every card has
   representative narratives.

Online (if deployed; not measurable with public data):

1. Time from first spike week to a ticket opened by the owner team.
2. Share of queue items accepted into the roadmap or CX backlog.
3. Complaint volume of a theme 8 weeks after its fix ships.

Status of the offline metrics in v1 (details in README section 2):

1. Routing: met. Logistic regression test macro-F1 0.748 [0.700, 0.769] vs 0.085 for the
   majority class.
2. Themes: met. Purity at or above the majority-issue baseline in all nine groups.
3. Spikes: partly met. A 3x jump is detected 98% of the time, a 2x jump 70%; the alert rate
   is 3.0% of theme-weeks (decision 13).
4. Queue: met. Every ranked theme has at least 30 complaints; every card has narratives.

## 6. Non-goals

1. Not a legal or compliance determination: a complaint is an allegation, not a verified
   fact, and the CFPB does not verify narratives.
2. Not a company league table: counts depend on company size and are not normalised by
   customers, so the queue must not be read as "company X is worse than company Y".
3. Not real time: the CFPB publishes complaints with a lag, and published narratives
   stopped in August 2026.
4. No personal data: only CFPB-redacted, consumer-consented narratives are used.
5. No automatic customer contact or remediation.

## 7. Requirements and constraints

1. A theme needs at least `min_complaints` (30) complaints in the 12-week window to be
   ranked; smaller themes are listed as "not ranked".
2. A theme where one company has more than 60% of the complaints is flagged as
   concentrated (probably one firm's or one vendor's problem, routed to account
   management instead of the market-wide roadmap).
3. Every number on a card must be reproducible from the code and data in this repository
   (`make pipeline`).
4. Parameters live in `configs/config.yaml`, not in code.

## 8. Validation plan

1. Routing classifier: temporal split (train before 2024-07-01, validation 2024-07-01 to
   2025-06-30, test from 2025-07-01) so the test period is genuinely later than training;
   macro-F1 with a company-cluster bootstrap interval.
2. Themes: NMI, ARI and purity against `issue` as a weak label. High agreement is not the
   goal; the value of a theme is what the menu does not show.
3. Spikes: injection backtest (detection rate at 1.5x, 2x, 3x the baseline median) and the
   false alarm rate on real data.
4. Optional, not done in v1: interrupted time series around dated enforcement actions.

## 9. Decision log

1. **Data source: FOIA narrative archive instead of the live CSV.** The CFPB ceased
   publishing narratives in August 2026 and the current `complaints.csv.zip` no longer has a
   narrative column. The narrative archive (exports 1-21) keeps them. We use exports 3-21
   (May 2021 - August 2026, about 15.5 million complaints, 3.1 million with a narrative) to
   keep the download near 1 GB while covering five years.
2. **End of the analysis window is chosen by rule, not by hand.** Narrative publication
   fell from late 2025. `spikes.resolve_as_of` ends the analysis at the last week whose
   narrative count is at least half its 26-week trailing median, so the queue is not built
   on an incomplete week.
3. **Product groups instead of raw products.** The CFPB renamed product categories several
   times; nine stable groups (`preprocess.PRODUCT_MAP`) keep labels comparable over time.
4. **Temporal split for the classifier.** Complaint language and products drift (for
   example new payment apps); a random split would overstate accuracy.
5. **Macro-F1 as the primary metric.** Credit reporting is about 70% of training
   narratives; accuracy would reward ignoring small groups such as student loans.
6. **Company-cluster bootstrap.** Complaints about the same company share wording, so
   resampling companies gives an honest interval.
7. **TF-IDF + SVD + k-means for themes in v1.** Fast on 3.1 million narratives on a laptop
   CPU and explainable through c-TF-IDF terms. Sentence embeddings are an optional
   upgrade (notebook 04).
8. **Robust z with a Poisson floor for spikes.** Median and MAD are not inflated by earlier
   spikes; the floor sqrt(median) stops a flat baseline (MAD = 0) from turning random
   noise into infinite z scores.
9. **Percentile ranks before weighting.** Volume, z scores and shares have different units;
   percentile ranks put them on one 0-1 scale so the weights mean what they say.
10. **Severity from explicit narrative terms.** Rule-based patterns (money lost, frozen
    account, fraud or identity theft, foreclosure / repossession / garnishment) are
    transparent and auditable; a learned severity model needs labelled harm data we do
    not have.
11. **Response gap without "consumer disputed".** The CFPB retired the dispute field in
    2017, so the response measure uses late answers and closures without relief.
12. **Evidence: one narrative per company.** Prevents one large firm from filling a card
    and hiding that a theme is market-wide.
13. **Spike threshold stays at z = 3.5; target revised.** The initial target (detect 90% of
    2x jumps with under 2% alerts) is not reachable with weekly counts: z = 2.5 detects 84%
    of 2x jumps but alerts on 6.4% of theme-weeks (about 6 alerts a week). At 3.5 the list
    is about 3 alerts a week, short enough for a weekly triage meeting, and 98% of 3x jumps
    are caught. Revised target: detect 95% of 3x jumps with an alert rate under 5%.
14. **Repeated text is flagged, not removed.** 38% of narratives are word-for-word copies
    (template dispute letters, coordinated campaigns such as the January 2025 Cash App /
    Zelle letters). Removing them would hide organised consumer action; counting them as
    independent would overstate it. v1 shows the share on every card and flags themes above
    50%; counting near-duplicates once is a next step.
