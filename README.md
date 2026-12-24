# FIELD: How Much Does the Field of Study Shape University GPA Rankings?

*FIELD: Field Influence on Evaluation Levels across Degrees.*

Machine Learning & Communication Skills project, Bachelor in Applied Mathematics, IE University (2026-27).
Group: Adam Bajer, Pablo Torres, Ignacio Gimeno.

## Question

How much of a student's position in a university-wide GPA ranking depends on their field of study, and how would ranking students within their degree change who is selected for a fixed number of places?

## Data

| File | Source | Used for |
|---|---|---|
| `data/raw/data.csv` | UCI "Predict Students' Dropout and Academic Success" (dataset 697), 4,424 students of a Portuguese polytechnic | Individual-level check with entry grades |
| `data/raw/ministerio/Nota_Expediente_Grado_Univ.csv` | Spanish Ministry of Universities (SIIU): mean, quartiles and maximum final grade of graduates by university, field and year | Main dataset |
| `data/raw/ministerio/Abandono_Grado_Univ.csv` | SIIU: dropout rates by university and field | Confounder |
| `data/raw/ministerio/px_estu_grado_egre_edad_ambito_univ.csv` | SIIU: graduates by university and field | Weights and size |
| `data/raw/ministerio/px_estu_grado_ni_media_*.csv` | SIIU: admission grades of new entrants (by university and branch; by field) | Confounder |

Sources: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success and https://estadisticas.ciencia.gob.es

## Run

```
pip install -r requirements.txt
python src/load_data.py     # data checks and per-degree summary (Portuguese records)
python src/analysis.py      # proposal: degree effects and selection simulation
python src/ministry.py      # proposal: field effects across Spanish universities
python src/model_eval.py    # proposal: model comparison with a held-out test set
python src/progress.py      # progress report: decomposition, temporal validation, confounders, clustering
python src/mixed_model.py   # mixed-effects model and university-field profiles
python src/normal_check.py  # normal approximation checks and selection sensitivity
python src/ranking_rules.py   # comparison of four ranking rules (Portuguese records)
python src/background.py      # student background by degree (Portuguese records)
python src/adjusted_mark.py   # adjusted marks (mark minus field deviation) and selection
python src/model_selection.py # prediction models: temporal tuning and test errors (about 3 minutes)
python src/final_figures.py   # nine figures of the Final Report, written to figures/final/
```

## FIELD-II (extension, branch `field-ii`)

FIELD showed that field of study shapes GPA rankings, and left a question open: are low-grade fields
graded more strictly, or are their students less prepared? It also asked which ranking rule should
replace raw GPA. FIELD-II takes both questions to student records from two more university systems
and to simulation. Results are reported whether or not they support the hypotheses.

```
python src/normality.py       # study 1: are within-degree GPAs normal, and does it matter?
python src/selection_rules.py # study 2: selection rules when the truth is known (simulation, about 2 minutes)
python src/upv_entry.py       # study 3: how much do entrance marks explain? (UPV, Spain)
python src/shared_courses.py  # study 4: who does better in the same class? (MIDFIELD, US, about 2 minutes)
python src/means_only.py      # study 5: when should the programme mean be subtracted? (about 1 minute; uses the data of 3 and 4)
python src/ie_university.py   # study 6: the FIELD models applied to IE University (public Ministry tables)
python src/level_bound.py     # study 7: how much weaker would an intake have to be? (uses the results of study 3)
python src/spain_entry_grades.py # study 8: entrance marks and final grades, Mathematics and Business (public Ministry tables)
python src/entry_or_degree.py # study 9: does the degree still predict grades once the entry level is known? (about 3 minutes; uses the data of 3)
python src/same_student.py   # study 10: when the same student changes degree, does the grade follow the degree? (uses the data of 3)
```

| Question | Answer |
|---|---|
| Does preparation explain why some degrees have lower grades? | Only a small part at UPV: 87-88% of the between-degree variance remains (95% intervals from 54% and 59% upwards) |
| Do fields differ in grading once the same students are compared in the same courses? | Yes. Engineering, biology, physical sciences, computing and mathematics are the strictest; arts the most lenient |
| Do percentiles or z-scores fix raw GPA? | They equalise access, but predict who does better in a shared class worse than raw GPA |
| What works best? | GPA calibrated on shared courses. One published offset per programme keeps about half of its gain |
| And if programmes share no courses? | Subtracting the programme mean beats raw GPA only if about 60% or more of the differences come from grading; subtracting half of it needs about a third |
| Does FIELD's result hold inside IE University? | Partly. Field means differ in a stable way, but less than at most Spanish universities, and FIELD predicts them well only for fields with a history at IE |
| How much weaker would an intake have to be to explain a low mean? | It depends mostly on the assumptions: for a gap of 1 SD of grades, between 1.0 and 3.1 SDs of prior level |
| In Spanish public universities, do Mathematics students enter with higher marks than Business students, and graduate with lower ones? | They enter with much higher marks and graduate with only slightly higher ones: less than the relation inside UPV degrees predicts. If that relation holds for Spain, and the students do not differ in other ways, Mathematics is the more demanding of the two. With FIELD's own, lower coefficient the result reverses |
| Does the degree still predict a student's grades once a model knows the entrance mark? | Yes, at UPV: it adds about three times as much as the entrance mark. For the same mark, the predicted chance of the top 20% goes from 2% to 66% depending on the degree. Across Ministry fields, entry marks do not settle whether Mathematics is more demanding than Business |
| When the same student changes degree, does the grade follow the degree? | Partly. Students who move between UPV degrees meet about 30% of the gap between the two means (95% CI 2% to 56%). So the degree matters for the same student, but most of the gap probably comes from who studies there |

### Data to download (not committed)

- Study 3: the three zip files of https://doi.org/10.5281/zenodo.17239943 (CC BY 4.0) into `data/raw/upv/`.
- Study 4: `course.rda`, `term.rda` and `student.rda` from the `data/` folder of
  https://github.com/MIDFIELDR/midfielddata (CC0) into `data/raw/midfield/`.

### Study 1: normality

Within-degree GPA departs from normality in 9 of 15 Portuguese degrees (Shapiro-Wilk, Bonferroni).
The z-score and the percentile rule still select almost the same students (Jaccard 0.93).
Results: `results/normality_stats.json`, `figures/normality_qq.pdf`.

### Study 2: rules under a known truth

200 synthetic universities per scenario, 11 fields each, with the grade effects FIELD estimated for
Spain. Share of the selected 20% who truly belong there (standard errors below 0.006):

| rule | all grading | all ability | mix | no effect |
|---|---|---|---|---|
| Raw GPA | 0.785 | 0.875 | 0.741 | 0.864 |
| Discipline factor (x1.17, x1.11, x1.05) | 0.708 | 0.687 | 0.670 | 0.659 |
| Rank within programme | 0.825 | 0.747 | 0.752 | 0.824 |
| z-score within programme | 0.831 | 0.753 | 0.757 | 0.832 |
| GPA minus programme mean | 0.861 | 0.767 | 0.773 | 0.859 |
| Aalto index within programme | 0.825 | 0.747 | 0.751 | 0.824 |
| Adjusted GPA, one step | 0.800 | 0.877 | 0.765 | 0.866 |
| Adjusted GPA, iterated (calibrated) | **0.868** | **0.879** | **0.874** | **0.868** |

- Within-programme rules beat raw GPA if field effects are grading, and lose if they are ability.
  Their value therefore depends on the question studies 3 and 4 address.
- Only the calibrated GPA is accurate in every scenario. Fixed discipline factors are the least
  accurate rule in all of them, and widen the gap between degrees in the Portuguese records.
- H3 is not supported: rank is about as noisy as raw GPA for programmes of 10 or 20 students.
- This is version 2 of the design. Version 1 used hand-picked parameters, and its results prompted the
  change; the docstring lists what changed.

Results: `results/selection_rules_*`, `figures/selection_rules.pdf`.

### Study 3: preparation and grades at a Spanish university

23,338 students in 45 degrees with an entrance mark (EvAU) and at least five passed courses.

- **H1 (preparation explains most of the differences) is not supported.** After adjusting for the entrance
  mark, 88% of the between-degree variance in GPA remains (95% CI 59% to over 100%). Crediting to
  preparation everything that varies linearly with it between degrees still leaves 87% (54-100%).
  With failed grades included, the figures are 71% for both (from 41% and 39%).
- **H2 is rejected.** Among the 15 degrees with the highest entrance marks, a raw GPA ranking selects
  between 5% and 76% of the students.
- The remainder is not a measure of strictness: motivation, subject-specific preparation and
  course design are also in it. Study 10 follows the same students across degrees and suggests that much of it comes from the
  students. Degrees are anonymous, so fields cannot be named.
- Raw GPA selects students with slightly higher entrance marks (11.27) than percentile (10.96).

Results: `results/upv_entry_stats.json`, `results/upv_degrees_*.csv`, `figures/upv_entry.pdf`.

### Study 4: the same class, different majors

81,091 students in 180 majors at three US universities. 20% of the classes are hidden; each rule ranks
the students with the rest, and is scored by how often it names the student who got the higher
grade in a hidden class, over 172,158 pairs of students of different majors. The pairs come from four random pairings of the same
classes, so some may repeat; the intervals resample whole classes.

| rule | accuracy | gain over raw GPA, points (95% CI) | gain in the forward test |
|---|---|---|---|
| Calibrated GPA | 77.4% | +1.7 (1.5 to 1.9) | +1.3 |
| GPA + one offset per major, from shared courses | 76.5% | +0.8 (0.7 to 0.9) | +0.5 |
| Raw GPA | 75.7% | | |
| GPA + offset from averages (mean GPA and mean SAT) | 74.6% | -1.1 (-1.3 to -0.9) | -1.2 |
| z-score within major | 74.4% | -1.3 (-1.5 to -1.2) | -1.5 |
| GPA minus major mean | 74.4% | -1.4 (-1.5 to -1.2) | -1.5 |
| Percentile within major | 74.2% | -1.5 (-1.7 to -1.3) | -1.6 |

The forward test ranks students on their first four terms and scores later classes. Conclusions are
the same in the two universities that record class sections, and in courses where no student's own
major dominates.

- **H1 is supported.** Relative to their institution, engineering (-0.18 GPA points), biology (-0.13),
  physical sciences (-0.12), computing (-0.11) and mathematics (-0.09) are graded more strictly;
  business is near zero (-0.01) and arts the most lenient (+0.18). Mathematics is below business
  in all three universities. The calibration has a small penalty that shrinks these differences. Without it they keep
  their sign and most are larger: engineering -0.25, mathematics -0.13, business -0.02, arts +0.25.
- **H2 is supported.** An outside measure agrees: the correlation between a major's mean SAT and its mean
  GPA is 0.25 with raw GPA and 0.67 with calibrated GPA.
- **H3 is rejected.** Rules that look only inside a major assume all majors are equally strong.
- **H4 is partly supported.** The offset keeps about half of the gain. It is one number per programme,
  computed once from course records; an offset built from published averages alone does not work.
- In a top-20% selection, raw GPA picks 21% of engineering and 25% of arts students; calibrated GPA
  picks 33% and 12%.

Limitations: the authors of midfielddata state that it is a **sample for practice, not for research**
on programmes or students, so the field estimates need the full MIDFIELD database. The gains are
small in points, although they change one selected student in five. Majors choose their courses,
and calibration assumes the same leniency for everyone in a class. The order of fields is not universal:
in FIELD's national Spanish data, business administration (-0.38) has lower grades than mathematics
(-0.26) after adjusting for entry marks. Results: `results/shared_courses_*`, `figures/shared_courses.pdf`.

### Study 5: only programme means are known

Without shared courses, study 4's best rules cannot be computed. Raw GPA then treats every difference
between programme means as ability, and GPA minus mean treats it as grading. The simulation varies the
grading share s, the size of the differences (in within-programme SDs) and the size of programmes.

| programme sizes | share s needed for GPA minus mean to beat raw GPA | for GPA minus half the mean (added afterwards) |
|---|---|---|
| 20 to 280 students | 57-66% | 31-35% |
| all 400 | 55-66% | 30-32% |
| all 20 | 61-96% | 29-49% |

Ranges cover differences of 0.25 to 1.5 SDs. At 0.1 SD, subtracting the full mean helps only
if programmes are large: from s = 64-65% with 400 students, and almost never in the other two cases.

- **H1 is only roughly supported:** the break-even point is above one half in every case.
- **H2 is supported for small programmes and small differences**, but the point also rises again for very large
  differences, which we did not predict.
- **H3 is supported.** At 1 SD the wrong choice between the two rules costs up to 0.34 in precision.
- **H4 is supported.** Subtracting half is never the worst rule (0 of 396 settings), and its largest loss is
  about half that of the others at 1 SD (0.15 vs 0.30 raw and 0.34 minus mean).
- **H5 is supported, against subtracting means.** In the US records s is 8% (95% CI -8% to 20%; 5% if the calibration has no
  penalty), and accuracy
  falls steadily with the part of the mean subtracted: -0.5 points for half, -1.5 for all of it.
  Fields there do differ in leniency, but strictly graded majors have stronger students, so the
  two cancel out and the visible differences in mean GPA are mostly not grading.
- At UPV, 73-84% of the differences are not associated with entrance marks. This is an upper bound for s,
  not an estimate: other differences between students are in it too. Study 10 gives a direct estimate for students who change
  degree: 29% (95% CI 2% to 56%).

The grading share is specific to each university and cannot be learnt from means alone. Results:
`results/means_only_*`, `figures/means_only.pdf`.

### Study 6: FIELD's models inside IE University

IE University is in the public Ministry tables that FIELD pooled, so the same models can be applied to it alone.
All figures are for graduates, by Ministry field. FIELD's 89 "universities" include six Ministry totals (such as
"Universidades Públicas"). Study 6 excludes them and compares IE with the 83 real universities; FIELD's common field
share is 65% either way.

- **Field means differ in a stable way, but less than elsewhere.** Within a year, the field explains 76% of the
  variation between IE's field means (71% adjusted for the number of fields; F = 13.5, p < 0.001, 35 field-years).
  The comparable figure for all universities is 93%, not FIELD's 65%, which counts only the part common to all of them.
  With the same adjusted measure for every university, IE has 80% against a median of 92% (60th of 76).
  Fields with a single year (Architecture, Arts, Economics) are left out of the 76%. The test treats years as
  independent, so the p-value is optimistic.
- **Prediction works for fields with a history at IE, not in general.** FIELD's shrunk profile, trained on 2015-2021,
  predicts the 2022-2023 differences with an RMSE of 0.170, against 0.213 if all fields were equal (14 field-years).
  About half of the squared differences come from one row, Architecture in 2022. Without it the profile is worse than
  assuming equal fields (0.175 against 0.144). For the 11 rows whose field
  appears in the training years it is better, with or without Architecture (0.098 against 0.167, and 0.098 against 0.150).
  The pattern common to all
  Spanish universities does about as well as IE's own profile (0.174).
- **They change selection.** In a simulated top 20% by raw grade (2021-2023), the share selected is 18% of
  Business administration, 21% of Law and 31% of Audiovisual & media. Architecture has 4%, from one year with 30 graduates.
- **They are a small part of the differences between students:** about 3% of the variance of individual grades at
  IE, against a median of 21% at 79 universities. In 2021 the differences between fields are not significant (p = 0.12).
- **IE is among the less unequal universities:** 72nd of 76 by the spread of its field means, and 62nd of 67
  using only the fields that IE teaches. Part of this may come from missing marks: the Ministry leaves out the marks of many
  small fields, and IE's lowest field, Architecture, has one only in 2022. That year the spread is 0.30 with it and
  0.14 without it.

All these shares refer to differences between field means, except the 3%, which is between students.
The Ministry gives no mathematics mark for IE (there were 16 graduates in 2021-22), so this study says nothing about it.
Ministry fields group several degrees, and the differences are associations, not proof of stricter grading. The individual
shares use FIELD's normal approximation from quartiles. Results: `results/ie_*`, `figures/ie_university.pdf`.

### Study 7: how much weaker would the intake have to be?

Means cannot separate strict grading from student level, and neither does this study. It asks how far below the others a
programme's intake would have to be to produce its lower mean with no difference in grading. The distance is in standard
deviations (SDs) of prior level within a programme, not in marks of one school system, because students may come from
the IB, A-levels or national exams. In a linear model the answer is the gap divided by r times the SD of grades, where r
is the correlation between prior level and grades within a programme.

| correlation r | source | needed for a gap of 1 SD of grades | for half of it |
|---|---|---|---|
| 0.32 | UPV, entrance mark, within degrees (study 3) | 3.1 | 1.5 |
| 0.42 | the same, if the mark has a reliability of 0.6 | 2.4 | 1.2 |
| 0.60 | 113 IB graduates at a Dutch university college ([Vulperhorst et al. 2018](https://doi.org/10.1080/02602938.2017.1353586), Table 3) | 1.7 | 0.8 |
| 0.77 | the same, with a reliability of 0.6 | 1.3 | 0.6 |
| 1 | limit: grades follow prior level exactly | 1.0 | 0.5 |

- **For large gaps the result depends on the assumptions.** We call a difference ordinary if at least 10% of the 45 UPV degrees have a
  mean entrance mark that far below the others. For a whole gap of 0.75 SD of grades or more, the answer is yes with high
  correlations and no with low ones, so the bound is not evidence for either explanation.
- **For small gaps it goes against the grading explanation.** Level alone could explain a gap of 0.5 SD, or half of a gap of
  1 SD, under every correlation tried. The margin is thin: 5 of 45 degrees in the least favourable case.
- **Measurement error lowers the bound.** School results measure level with error, so the correlation with real level is higher
  than the observed one. For A-levels, McManus et al. ([2013](https://doi.org/10.1186/1741-7015-11-243)) estimate 0.81 (95% CI
  0.50 to 0.94) across all applicants to UK medical schools. It is not in the table because its SDs are those of applicants.
- **The lower limit is not absolute.** It assumes one slope and one SD of grades for all programmes. A steeper relation between
  programmes than inside them, or a larger SD in the low programme, would lower it. The mean of a small programme
  also carries sampling error.
- UPV admits by entrance mark, so its degrees may differ more than those of other universities.
- What prior level does not explain is not proof of strict grading: subject difficulty, effort and type of assessment
  are in it too.

Results: `results/level_bound*`, `figures/level_bound.pdf`.

### Study 8: Mathematics and Business administration in Spain

Two public Ministry tables, read with the slope of study 3: mean entrance mark (0-14) of new students and mean final grade
(0-10) of the graduates of public universities, for the 29 fields.

| | Mathematics & statistics | Business administration | difference |
|---|---|---|---|
| Entrance mark, 2019-20 | 11.51 | 8.57 | +2.94 |
| Final grade, graduates of 2023-24 | 7.20 | 6.97 | +0.23 |
| Final grade difference expected from the entrance marks, with the slope inside UPV degrees | | | +0.53 |
| Observed minus expected | | | **-0.30** (95% CI -0.38 to -0.22, slope only) |

**Conclusion: in Spanish public universities, Mathematics is more demanding than Business administration, if the relation between entrance
marks and grades inside UPV degrees holds for the country, and if the two groups of students do not differ in ways the entrance mark misses**
(motivation, subject-specific preparation, who drops out). "Demanding" covers subject difficulty, type of assessment and strict grading, which
these data cannot separate.

- **Why the slope inside degrees.** Students of the same degree face the same demands, so it shows how much of an entry advantage is normally
  kept: 0.18 grade points per entry point at UPV (study 3, 95% CI 0.15 to 0.21). Some narrowing is therefore normal, and only what exceeds
  it counts. Mathematics keeps 44% of the expected advantage.
- **It holds in the 18 pairs with a graduation course 3 to 6 courses after the entry course** (3 is on time in a four-year degree). The entry
  difference goes from +1.72 to +3.00, the final one from +0.17 to +0.23, and the shortfall from -0.08 to -0.31. The part kept goes from 43% to
  74%, with the highest values for the oldest entry courses.
- **Where they stand among the 29 fields.** After subtracting 0.18 points per entry point, Mathematics has the lowest grades (between
  1st and 7th lowest in the 18 pairs) and Business the 8th lowest (8th to 10th).
- **Measurement error would increase the shortfall:** to -0.43 if the entrance mark has a reliability of 0.8, and to -0.65 with 0.6.
- **Same direction in US practice data.** Study 4 compares the same students in shared courses, and finds Mathematics graded more strictly than
  Business in all three universities. Its data are for practice, not research, and it warns that the order of fields may differ in Spain.

**Against it:**

- **The conclusion depends on the slope.** It needs more than 0.08 grade points per entry point (0.13 for the oldest entry courses). FIELD's own coefficient for Spain is lower, 0.05
  (95% CI 0.04 to 0.06, with conventional errors, so probably too narrow). With it the sign reverses, to +0.08: Business would be the more
  demanding. FIELD's adjusted effects also put Business (-0.38) below Mathematics (-0.26). That
  coefficient compares universities, not students, and gives every field the mean entrance mark of its whole branch, which may make it
  too low. We prefer the slope between students of the same degree, but it comes from one university.
- **Changes over time do not follow the UPV slope.** Between the entry courses of 2015-16 and 2020-21, with the same 3 courses to graduation, the entry
  difference grew by 1.28 points and the final one by 0.06; the UPV slope predicts 0.23. Either Mathematics became more demanding compared with
  Business, or the slope is too high for these national differences, or entrance marks rose for other reasons.
- **A line across the 29 fields does not show it either.** Its slope is 0.05 (r = 0.18, p = 0.34), and Business is 0.08 points further below it than
  Mathematics (95% CI -0.25 to 0.40; 0.02 to 0.12 in the 18 pairs, always with zero inside the interval). That line would hide
  the effect if fields with higher entrance marks are more demanding in general, but the data cannot tell whether they are.
  Without the four health fields the relation disappears (r between -0.04 and 0.08) and Business is 0.15 to 0.26 further below; the interval
  still includes zero in every pair.
- **The prediction models of study 9 do not settle it.** Some put Mathematics further below its predicted grades than Business, others do not.
- **Private universities are not in the comparison**, because there are no entrance marks for them. The difference in final grades there was
  +0.70, +0.29 and +0.01 in 2021-22 to 2023-24, the only years with a mark for Mathematics. For all universities together it was +0.09 in 2023-24.
- **Checks.** Counting only on-site public universities changes the shortfall by 0.01 at most.

Limits: the UPV slope comes from students with at least five passed courses who entered with the EvAU, and it is applied to graduates of all
admission routes; the two marks are on different scales; the optional part of the entrance exam raises entrance marks; dropout selects who
graduates; the tables do not follow the same people; and the pairs of courses overlap, so they are not independent tests. The table of
entrance marks by field does not say which universities it covers. Its totals are equal to those of the table by university, which lists only
public ones and not UNED, the distance university, so it probably covers public on-site universities. The final grades in the table include UNED;
without it the difference in final grades is the same. The interval of the shortfall only counts the uncertainty of the UPV slope, so the real one is wider.
Results: `results/spain_entry_grades.*`.

### Study 9: entry level or degree?

FIELD's models predict with the name of the field. This study asks what they lose if they know the students' entry level instead, as
FIELD's first model comparison (`src/model_eval.py`) did with the Portuguese records. All errors are for data not used in training.

**Students (UPV): 18,672 to train, 4,666 to test, 45 degrees.** Share of the variance of GPA explained in new students:

| the model knows | ridge | gradient boosting | AUC for the top 20% by raw GPA (logistic regression) |
|---|---|---|---|
| entrance mark | 10% | 11% | 0.68 |
| degree | 33% | 33% | 0.80 |
| both | 39% | 41% | 0.83 |

- **The degree matters after the entrance mark is known.** Adding it lowers the error of boosting from 0.91 to 0.74 points
  (change -0.17, 95% CI -0.25 to -0.09, resampling degrees). Averaging the two orders in which they can enter, the degree explains 32% of the variance and the
  entrance mark 10% (difference 7 to 34 points).
- **Same mark, different degree.** For students with the median entrance mark (10.5), the predicted chance of being in the top 20% goes from
  2% to 66%. In the middle half of the degrees it goes from 10% to 28%. One more SD of entrance mark multiplies it by 2.3 in the median degree.
- **What the degree adds is not strict grading alone.** It includes everything that differs between degrees and the entrance mark misses: motivation,
  subject-specific preparation, course design, and the error of the mark itself. Degrees are anonymous, and it is one university.

**Fields (Ministry): 47 public universities, trained on graduates of 2018-2021 and tested on 2022-2023 (1,789 field-years).** Error of the predicted
deviation of each field:

| model | RMSE | variance explained |
|---|---|---|
| all fields equal | 0.396 | 0% |
| entry level, ridge (field never seen) | 0.372 | 12% |
| entry level, boosting (field never seen) | 0.409 | -6% |
| field (FIELD's common effect) | 0.203 | 74% |
| field and entry level, ridge | 0.204 | 73% |
| field at each university (FIELD's shrunk profile) | 0.117 | 91% |

- **Entry marks predict the grades of a new field poorly.** Neither entry model is reliably better than assuming equal fields (the 95% intervals of the
  difference include zero). The field models have an advantage, since they have seen the field in earlier years. Adding the entry level to the field
  changes nothing (+0.001), but that says little: the marks by field are national, so the name of the field already contains them.
- **Mathematics and Business: unresolved.** Observed minus predicted grade, Mathematics minus Business (negative: Mathematics is more demanding), in models that never
  saw either field when predicting it:

| ridge, entry marks used | all fields (95% CI) | without the four health fields (95% CI) |
|---|---|---|
| mean of the field | +0.01 (-0.19 to 0.31) | +0.22 (not informative) |
| first and third quartiles | -0.20 (-0.63 to 0.05) | -0.54 (-0.96 to -0.22) |
| mean, quartiles and branch (the model planned) | -0.23 (-0.62 to 0.02) | -0.49 (-0.92 to -0.17) |

  The intervals resample the fields used in training. The models with quartiles predict better than the ones with the mean only, whose errors are above those of assuming equal fields; without
  health the latter predict almost nothing, so they return the raw difference. This favours the reading that Mathematics is more demanding. Against it, boosting with all the marks finds no difference (-0.03),
  the main interval includes zero, and the mean and the quartiles are almost the same variable (correlations of 0.95 and 0.96), so the result rests on small differences in the shape of the
  distribution. This table was added after seeing the first results.
- The entrance marks are those of three courses before graduation, which is not the same cohort in degrees of five or six years, such as Medicine or Architecture.

Results: `results/entry_or_degree_*`, `figures/entry_or_degree.pdf`.

### Study 10: the same student in two degrees

The studies above with Spanish data compare different students, so a low mean can always come from weaker students. Some UPV students have grades in
two degrees. Comparing each of them with themselves removes everything about the student that does not change. The question is how
much of the gap between the means of two degrees (b) the same student meets when moving from one to the other: all of it (b = 1) if the
gap goes with the degree, none (b = 0) if it goes with the students. The degree means come from students who did not move.

240 students with at least three passed courses in each of two degrees, 39 degrees, 100 different pairs:

| | b | 95% CI |
|---|---|---|
| **Main result** (permutation test: p = 0.004) | **0.29** | **0.02 to 0.56** |
| Separate intercepts for upward and downward moves | 0.37 | 0.01 to 0.72 |
| At least 1 passed course in each degree (350 students) | 0.33 | 0.04 to 0.62 |
| At least 5 passed courses (186 students) | 0.28 | -0.03 to 0.58 |
| Failed grades included, at least 5 courses (338 students) | 0.34 | -0.11 to 0.79 |
| Transferred students included (246 students) | 0.29 | 0.03 to 0.56 |
| Means of the courses each student took, not of the whole degree | 0.67 | 0.50 to 0.84 |
| Added afterwards: entrance marks of the two degrees held fixed | 0.58 | 0.32 to 0.84 |
| Added afterwards: position of the courses taken inside each degree held fixed | 0.35 | 0.08 to 0.62 |

- **The degree matters for the same student.** By the rules fixed before seeing these grades, the result is "part of the gap goes with the
  degree, its size is uncertain". The gap is not only who studies there.
- **Most of the gap probably goes with the students.** The estimate is below one half, and b = 1 is far outside the interval. This limits what
  studies 3 and 9 can show: the part of the differences that the entrance mark does not explain is not all due to the degree.
- **The result is fragile.** Leaving out one degree at a time, b goes from 0.13 to 0.35, and in 6 of the 39 cases the interval includes zero. It also
  includes zero in two of the checks.
- **Between degrees with similar entrance marks the part is larger** (0.58), as is the part of the difference between the courses actually
  taken (0.67). The first was computed after seeing the main result.
- **Prediction agrees.** To predict the GPA in the second degree from the first, applying half of the gap between means gives an error of 0.794,
  ignoring it 0.814 and applying all of it 0.858. These differences are within the margin of error. A ridge that weighs both means freely does
  better than one with the first GPA alone (0.706 against 0.740; change -0.033, 95% CI -0.063 to -0.003).
- **What b includes.** Subject difficulty, type of assessment and how well the student fits the degree, besides strict grading. People who
  change degree are few and not typical, and they are seen in three academic years only. It is one university, and its
  degrees are anonymous.

The rules were written when only the number of these students was known. The first choice of interval was replaced before seeing the grades,
because on simulated grades it covered the true value 84% of the time instead of 95%. Results: `results/same_student_*`, `figures/same_student.pdf`.

### Official rules that treat grades or fields differently

Context on existing practice, not a recommendation.

- **FPU 2026 doctoral grants** ([procedure, in Spanish](https://www.aei.gob.es/sites/default/files/convocatory_info/assistants/2026-09/01_2_PROCEDIMIENTO%20%20NOTA%20MEDIA%20PONDERADA.pdf)).
  Half of the difference between the national mean of a field (ISCED code) and the mean of that field at the applicant's university is added to
  the applicant's mean grade, with a maximum effect of 0.5 points up or down. For Spanish degrees the means come from SIIU, the source
  used here. If the detailed code cannot be used, broader codes are, and finally the whole university. The rule is designed to correct
  differences between universities within a field, **not differences between fields**.
- **Ministry of Education scholarships** ([requirements, in Spanish](https://www.becaseducacion.gob.es/becas-y-ayudas/universidad-grado-master/que-necesitas.html)).
  From the second year of a degree, students must have passed at least 65% of the credits of the previous year in engineering, architecture and
  sciences, 80% in health sciences, and 90% in social sciences, law, arts and humanities. The page gives no reason for the difference.

Studies 2 to 4 and 6 to 9 are exploratory: pilots on the same data came before the final scripts of 2 to 4, the table of IE
means had been seen before the questions of study 6 were fixed, study 7 reuses results of study 3, and the
headline figures of study 8 had been computed before its script was written. Its comparison with the UPV slope was added after
seeing the first results. The rules of study 9 were fixed before running it, but with the results of studies 3 and 8 on the same data known, and its part on
fields was corrected after a review. The rules of study 10 were fixed before seeing any of its outcomes, although the degree means were
known from study 3; its last two checks were added afterwards.

`src/final_figures.py` must run last. It also needs `src/us_replication.py` to have been run first (see "US replication" below), because Figure 5 reads its tables in `data/processed/`; without the US data, `python src/final_figures.py fig1 fig2 fig3 fig4 fig6 fig7 fig8 fig9` remakes the other figures. Notes for each figure caption are in `figures/final/CAPTIONS.md`.

All scripts use fixed random seeds (42) and write their numbers to `results/` and their figures to `figures/`.

## Layout

- `src/` analysis code
- `data/raw/` original data, never modified
- `data/processed/` tidy tables written by the scripts
- `results/` tables and JSON files with every number reported
- `figures/` figures as PDF (for LaTeX) and PNG
- `reports/` LaTeX sources of the submitted reports

## Project log

- 11 Oct 2026: Project Proposal (Portuguese records and Spanish Ministry data; degree effects, held-out evaluation, selection simulation).
- 25 Oct 2026: Progress Report (variance decomposition, temporal validation, confounders, clustering, ranking rules). Repository created on this date; earlier work was developed locally and added in the commits below.

## US replication (Adam)

The US replication checks whether the Spanish field patterns also appear in
Jeong, Weiss, Leung and Leeds (2024), **Course Grades from 33 Public Universities**.
Dataset: https://www.kaggle.com/datasets/hyunjeong2023/edm-grading-dataset
Paper: https://www.educationaldatamining.org/edm2024/proceedings/2024.EDM-posters.67/

### Download and run

1. Open the Kaggle link, sign in if required, and select **Download**.
2. Extract the archive. Copy the **33 CSVs** from `Grade_datasets/` and
   `dept_name_code_field_mapping.xlsx` into `data/raw/us33/`.
   Keep the original university filenames. The workbook must be directly inside
   `us33/`; the CSVs can be there or in a subfolder. Approximately 274 MB is
   required for the extracted files. Do not commit these files: the entire
   `data/raw/us33/` folder is ignored by Git.
3. From the repository root:

```bash
pip install -r requirements.txt
python src/us_replication.py
python -m unittest discover -s tests -v
```

The script reads all 33 CSVs and runs the analysis. It also writes the tidy
section/course table to `data/processed/us_sections.csv.gz`, which is ignored.
No Kaggle API key is required when downloading through the website.

### Grade calculation and model

For each source row, compute `GPA = sum(grade_percentage * grade_points) /
sum(numeric_grade_percentages)`. We follow the paper's mapping:
A+=4.30, A=4, A-=3.67, B+=3.33, B=3, B-=2.67, C+=2.33, C=2,
C-=1.67, D+=1.33, D=1, D-=0.67, F=0. Pass, pass/fail Fail, W and Other
are excluded from this calculation. F remains a zero grade. Blank numeric-grade
categories are treated as zero; rows with no numeric grades are excluded.
Negative or >100 category percentages, nonnumeric values, or numeric-grade
percentages summing to >101 are rejected; the one-point tolerance permits
small rounding errors. Exact duplicate rows are removed. The audit gives
counts by institution. These are section **or course** observations according
to the source, not individual student GPAs.

Within each university–broad-area–year cell, section/course GPAs are weighted
by reported total enrolment. Four institutions have no enrolment counts and
are excluded from this weighted analysis, but enter the equal-section-weight
sensitivity analysis. We do not invent their enrolments. Total enrolment
weighting follows the paper; it is not weighting by credit hours or by the
estimated number of numeric grades.

The regression uses the same specification as `src/ministry.py`:

```text
mean ~ C(field, Sum) + C(univ) + C(year)
```

Each university–area–year cell receives equal weight in OLS, as in the Spanish
model. Enrolment weighting happens when constructing US cell means, not as
regression weights. Field effects sum to zero across the included areas.
`src/us_model.py` implements this design with NumPy/SciPy and checks that it is
identified. Its detailed-field Spanish coefficients and standard errors match
the committed `spain_field_effects.csv` at the file's three-decimal precision.
Standard errors use conventional OLS, matching `ministry.py`; they are not
clustered. Existing Spanish code and outputs are unchanged.

### Department mapping

We use **ten common broad areas**, rather than claiming exact equivalence
between US departments and all 29 Spanish fields:

| Broad area | Spanish fields combined |
|---|---|
| Education | Early childhood teaching; Primary teaching; Other education |
| Arts, media & architecture | Arts; Audiovisual & media; Architecture |
| Humanities & languages | Humanities; Languages |
| Social sciences & law | Psychology; Economics; Other social sciences; Journalism; Law; Social work |
| Business | Business administration; Other business |
| Science, mathematics & computing | Life sciences; Physical sciences; Mathematics & statistics; Computer science |
| Engineering | Engineering |
| Agriculture | Agriculture |
| Health & veterinary | Medicine; Nursing; Other health; Veterinary |
| Sports, tourism & services | Sports; Tourism; Other services |

`data/mappings/us_department_to_area.csv` records the university, department
code/name, authors' original category, chosen broad area, and rule/exclusion
reason. The starting point is the authors' Excel workbook; ordered name rules
in `src/us_mapping.py` separate education, agriculture, health and services
from mixed source categories. Ambiguous general programmes, military studies
and unmatched departments are excluded. Missing department codes are resolved
only through a unique exact department-name match within that university
(needed for UC Irvine). Codes are never assumed to have the same meaning at
different institutions.

The crosswalk is transparent and editable, but remains a substantive modelling
choice for review, particularly mixed departments and the services category.
Edit the CSV to revise individual assignments; ordinary runs preserve edits.
`python src/us_replication.py --rebuild-mapping` deliberately regenerates it
from the workbook and rules, replacing manual edits.

`data/mappings/spain_field_to_area.csv` maps every original Spanish label to
its English field and broad area. Spanish original field means are averaged
equally within each university–area–year cell because the Ministry grade table
does not contain enrolments. Both country models are refitted on the same
common broad areas; we do not correlate broad US coefficients with unmatched
29-field Spanish coefficients.

### Outputs and interpretation

- `results/us_spain_field_comparison.csv`: both countries' adjusted effects and SEs.
- `figures/us_spain_field_effects.png` and `.pdf`: comparison scatterplot.
- `results/us_replication_stats.json`: correlations, model statistics, sensitivity
  checks, omitted institutions, coverage and input checksums.
- `results/us_data_audit.csv`: row counts and exclusions by institution (audit
  flags overlap and should not be added together).
- `results/us_mapping_coverage.csv`: observed department coverage, including exclusions.
- `results/us_leave_one_university_out.csv`: sensitivity to each US university.
- `reports/us_replication/FINDINGS.md`: findings and limitations.

The checks compare equal-section weights across all 33 institutions, A+ capped
at 4.0, common years only, and leaving each weighted-sample university out.
US course grades and Spanish graduates' final grades measure different things;
course levels, subject composition and selection remain potential confounders.
US years are the reported source years; Spanish years are the start of the
academic year, following ministry.py. These are not identical time windows.
The Spanish sample follows `ministry.py` and includes its full university
sample, not only public universities. Correlations across ten areas are
**descriptive evidence of partial replication**, not proof of causal grading
bias or confirmation of every detailed-field result.
