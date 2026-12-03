# Task 1 · General Questions

---

## 1. What is your preferred language when building predictive models and why?

**Python.** It is the language of every data and modelling project I have delivered:

- **AUO (AOI engineering)** – deep-learning defect classification to filter AOI over-kill images, an Auto-encoder for unsupervised broken-glass detection, particle detection and counting, and a defect-image generator to make up for rare samples (Keras / TensorFlow, PyTorch, OpenCV).
- **Vanguard International Semiconductor (VIS)** – a YOLOv3 safety-detection system built from images exported from the fab's CCTV recorders, plus the web-based relabel-and-retrain platform around it.
- **Academic Accelerator** – crawlers, data cleaning, PostgreSQL and the Django back end.
- **Personal project (last year)** – a Taiwan-stock data system that receives tick data from a broker API, builds 1-minute bars, runs back-tests and is guarded by several hundred automated tests.

Why Python:

1. **One language from raw data to a running model.** Extraction, cleaning, feature engineering, training, evaluation and the service that runs the model can all live in one code base, which removes hand-off bugs between tools.
2. **The ecosystem.** PyTorch, scikit-learn, LightGBM / XGBoost / CatBoost, pandas, OpenCV and ONNX Runtime cover almost every modelling need, and new research is usually released in Python first, so papers can be tried quickly.
3. **Testability.** I rely heavily on automated tests (e.g. "the incremental daily computation must equal a full recomputation row by row"); Python makes this kind of test cheap to write and run.

I am not tied to it: I worked with **PostgreSQL** through Django, and at VIS I built an image-classification tool for engineers in **C#** (Training / Testing / Dashboard screens) because that was what the users' environment needed.

---

## 2. Provide an example of when you used SQL to extract data.

At **Academic Accelerator**, a journal-metrics website, the data was stored in **PostgreSQL**, spread over many tables. I mostly extracted it through **Django models** (the ORM, which generates the SQL) and used the results to draw the charts on the website.

To illustrate with generic names, this gets the data for a chart of one journal's metric by year:

```python
JournalMetric.objects.filter(journal_id=123).order_by("year").values("journal__title", "year", "metric_value")
```

Django turns it into SQL like this:

```sql
SELECT  j.title, m.year, m.metric_value
FROM    journal_metrics m
JOIN    journals j ON j.id = m.journal_id
WHERE   m.journal_id = 123
ORDER BY m.year;
```

---

## 3. Give an example of a situation where you disagreed upon an idea or solution design with a co-worker. How did you handle the case?

My rule is simple: **the goal is to solve the problem, so I argue about the issue, not the person**, and I bring the discussion back to data that everyone can look at.

**Situation.** At VIS, our YOLOv3 safety-detection model was running on the plant's CCTV images, and wrong alarms had to be fixed. The existing process was to collect the misjudged images, ask experts to re-annotate them, and then ask the developers to retrain. I thought this was too slow to keep up with daily alarms.

**What I did.**

1. **Looked at the data instead of arguing about opinions.** I went through the misjudged images and found two main kinds of error: a person wearing a helmet judged as "no helmet", and something that is not a head judged as a head. In both cases the box was right and only the class was wrong.
2. **Proposed a smaller change based on that.** Operators tick the wrong ones on a web page, the system keeps the original box and corrects the class, and the ERC supervisor reviews them on the same page before the data goes back for retraining.
3. **Kept what the old process was protecting.** Label quality still matters, so nothing goes into training without the supervisor's review.

**Result.** Fixing a wrong alarm became a tick on a web page instead of a round trip between teams, and the same platform can be reused for other image-recognition tasks.

---

## 4. What are your greatest strengths and weaknesses and how will these affect your performance here?

**Strengths**

1. **Defining the problem clearly, then verifying step by step until it works on site.** The VIS relabel-and-retrain platform came from looking at the actual error images first. In this assignment the same habit shows up as a fixed hold-out set scored once, label-permutation and parameter-plateau checks in Task 2, and multi-seed experiments with mean ± std in Task 3.
2. **Working across teams.** At VIS I built the safety-detection system together with facility engineers, the manufacturing department and the ERC (Emergency Response Center); a model is only useful when the people who use it trust it and can feed back its mistakes.

**Weaknesses**

1. **High attention to detail can cost time.** I tend to verify results thoroughly.
   *How I manage it:* I agree on a deadline and acceptance criteria up front; key data is checked exhaustively, the rest by sampling.
2. **I like to dig into a problem by myself before asking.**
   *How I manage it:* if I am stuck for more than half a day, I ask a colleague or report the status, so the team is never surprised.

**Effect on this role.** A Senior Data Scientist's results are used to make decisions on the production line, so the verification habit is mostly a strength here: numbers that are reported should hold up when the line uses them. The two habits above keep it from slowing the team down.
