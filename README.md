# ניקוד יינות ויינות ששווים את מחירם · wine-crew

מערכת של סוכני AI (CrewAI) שחוזה את ניקוד היין לפי מחיר, מקור, זן ובציר, ומוצאת יינות שקיבלו ניקוד גבוה ממה שהמחיר שלהם צפוי לתת.

**האתר החי:** https://wine-crew.streamlit.app/

**הצוות:** אלי ומתנאל. אנחנו עובדים יחד מאותו מחשב ומאותו חשבון GitHub, ולכן כל ה-commits רשומים על חשבון אחד.

![צילום מסך של האתר: הפתיחה במסך מלא, "יין מצוין, במחיר שלא מצפים לו", על צילום של מרתף יין, וכרמי מרים כוס מעל הכותרת](docs/images/site.jpg)

**תוכן:** [הבעיה](#הבעיה-והשאלות) · [התוצאות](#התוצאות) · [הארכיטקטורה](#הארכיטקטורה) · [העיקרון](#העיקרון-הסוכנים-כותבים-python-מחשב) · [האתר](#האתר) · [איך מריצים](#איך-מריצים) · [עלויות](#עלויות-ושקיפות) · [מבנה התיקיות](#מבנה-התיקיות) · [מגבלות](#מגבלות) · [העבודה עם AI](#העבודה-עם-ai) · [קישורים](#קישורים)

## הבעיה והשאלות

קניין של רשת יין צריך להחליט אילו יינות לקנות לפני שטעם אותם. השאלה המרכזית: **איזה ניקוד (`points`) צפוי ליין, ואילו יינות קיבלו ניקוד גבוה ממה שהמחיר שלהם צפוי לתת?**

הניתוח עונה גם על שלוש שאלות:

1. באיזה טווח מחיר העלייה בניקוד מאטה?
2. אילו מדינות וזנים נותנים ניקוד גבוה במחיר נמוך?
3. היכן הנתונים מוטים?

הנתונים הם ביקורות WineEnthusiast מ-[Kaggle](https://www.kaggle.com/datasets/zynicide/wine-reviews) (רישיון CC BY-NC-SA 4.0).

<!-- auto:data -->

בקובץ הגולמי 129,971 ביקורות. אחרי הניקוי נשארו 111,537 יינות: 89,229 לאימון ו-22,308 לבדיקה.

<!-- /auto:data -->

**דליפת מידע:** הטקסט של הביקורת (`description`) ושם הטועם (`taster_name`) קיימים רק אחרי הטעימה. לכן [חוזה הנתונים](docs/dataset_contract.json) אוסר להכניס אותם למודל. האפיון המלא: [`docs/spec.md`](docs/spec.md).

## התוצאות

המספרים בפרק הזה מועתקים מהתוצרים בעזרת [`scripts/update_readme.py`](scripts/update_readme.py), ולא נכתבים ידנית.

### המודלים

השווינו שלושה מודלים: **baseline** מנחש את הממוצע, **v1** הוא Ridge, ו-**v2** הוא HistGradientBoosting שמקבל גם את האזור (`region_1`). ‏MAE הוא השגיאה הממוצעת בנקודות, והוא המדד הראשי. מקור: [`metrics.json`](artifacts/scientist/metrics.json).

<!-- auto:metrics -->

<div dir="rtl">

| מודל | CV MAE | MAE (test) | RMSE (test) | R² (test) |
| --- | --- | --- | --- | --- |
| baseline | 2.54 | 2.54 | 3.10 | 0.00 |
| v1 | 1.83 | 1.82 | 2.30 | 0.45 |
| v2 | 1.70 | 1.69 | 2.15 | 0.52 |

</div>

המודל שנבחר הוא **v2**, לפי ה-MAE הממוצע ב-CV. ה-MAE שלו על קבוצת הבדיקה נמוך ב-33% מזה של ה-baseline.

<!-- /auto:metrics -->

### הממצאים מהנתונים

מקור: [`insights.md`](artifacts/analyst/insights.md). שם נמצאות גם ההמלצות לקנייה.

<!-- auto:insights -->

**באיזה טווח מחיר העלייה בניקוד מאטה?**

- הניקוד עולה עם המחיר, אבל ככל שהמחיר גבוה יותר העלייה קטנה.
- החל מ-$500, כל הכפלה של המחיר מוסיפה רק 0.74 נקודות ניקוד.

**אילו מדינות וזנים נותנים ניקוד גבוה במחיר נמוך?**

נכללו מדינות וזנים שהניקוד החציוני שלהם הוא 88 ומעלה והמחיר החציוני שלהם הוא $25 ומטה. אלה הניקוד החציוני והמחיר החציוני של כלל היינות.

*מדינות:*

- ‏**Austria**: ניקוד חציוני 90, מחיר חציוני $25
- ‏**Australia**: ניקוד חציוני 89, מחיר חציוני $21
- ‏**France**: ניקוד חציוני 89, מחיר חציוני $25
- ‏**Israel**: ניקוד חציוני 89, מחיר חציוני $25
- ‏**Portugal**: ניקוד חציוני 88, מחיר חציוני $17
- ‏**New Zealand**: ניקוד חציוני 88, מחיר חציוני $20

*זנים:*

- ‏**Riesling**: ניקוד חציוני 90, מחיר חציוני $22
- ‏**Portuguese Red**: ניקוד חציוני 89, מחיר חציוני $17
- ‏**Malbec**: ניקוד חציוני 88, מחיר חציוני $22

**היכן הנתונים מוטים?**

- 45% מהיינות בנתונים הם מ-US, ו-74% מגיעים משלוש המדינות המובילות: US, France ו-Italy.
- ערכים חסרים: ל-16% מהיינות חסרים נתוני אזור, ול-29% חסר שם הסדרה/היין.

<!-- /auto:insights -->

### היינות השווים ביותר למחירם

ציון השווי הוא הניקוד בפועל פחות הניקוד שהמודל צפה. התחזית לכל יין מגיעה ממודל שלא ראה אותו באימון (out-of-fold), אחרת המודל "זוכר" את היין והציון מתכווץ. הדירוג המלא: [`value_ranking.csv`](artifacts/scientist/value_ranking.csv).

<!-- auto:ranking -->

<div dir="rtl">

| דירוג | יין | מדינה | מחיר | ניקוד | ניקוד צפוי | ציון שווי |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Donkey & Goat 2010 Fenaughty Vineyard Syrah (El Dorado) | US | $35 | 97 | 87.92 | 9.08 |
| 2 | Failla 2010 Estate Vineyard Chardonnay (Sonoma Coast) | US | $44 | 99 | 90.12 | 8.88 |
| 3 | Mt. Brave 2008 Merlot (Mount Veeder) | US | $60 | 98 | 89.30 | 8.70 |
| 4 | EOS 2006 Tears of Dew Late Harvest Moscato (Paso Robles) | US | $22 | 95 | 86.36 | 8.64 |
| 5 | Au Bon Climat 2007 Los Alamos Vineyard Chardonnay (Santa Barbara County) | US | $25 | 95 | 86.67 | 8.33 |

</div>

<!-- /auto:ranking -->

## הארכיטקטורה

תהליך אחד (`WineFlow`, Flow של CrewAI, ב-[`flow.py`](src/wine_crew/flow.py)) מריץ שני crews בשרשרת. בין השלבים יש שערים ב-Python, שקוראים את הקבצים עצמם ולא סומכים על הדיווח של הסוכנים.

```mermaid
flowchart TD
    raw[("קובץ גולמי")] --> pre("בדיקה מקדימה")
    pre -->|עבר| c1["Crew 1: Data Analyst"]
    c1 --> g1("שער 1: חוזה")
    g1 -->|עבר| c2["Crew 2: Data Scientist"]
    c2 --> g2("שער 2: עמודות המודל")
    g2 -->|עבר| g3("שער 3: מודל")
    g3 -->|עבר| out["קידום התוצרים"]
    pre -.->|נכשל| stop["עצירה מבוקרת"]
    g1 -.->|נכשל| stop
    g2 -.->|נכשל| stop
    g3 -.->|נכשל| stop
```

**הסוכנים ב-Crew 1, Data Analyst** ([קוד](src/wine_crew/crews/analyst/crew.py), [סוכנים](src/wine_crew/crews/analyst/agents.yaml), [משימות](src/wine_crew/crews/analyst/tasks.yaml)):

<div dir="rtl">

| סוכן | מה הוא עושה | כלים | תוצר |
| --- | --- | --- | --- |
| Data Cleaner | טוען את הקובץ הגולמי ומנקה לפי כללים קבועים | `load_raw`, `clean_data` | `clean_data.csv` |
| EDA Analyst | מפיק סטטיסטיקות, גרפים ודוח | `eda_summary`, `make_charts`, `build_html_report` | `eda_summary.json`, `eda_report.html` |
| Insights Writer | כותב תובנות עסקיות מהמספרים | `read_eda_summary` | `insights.md` |
| Contract Author | בונה את חוזה הנתונים ובודק אותו | `build_contract`, `validate_contract` | `dataset_contract.json` |

</div>

**הסוכנים ב-Crew 2, Data Scientist** ([קוד](src/wine_crew/crews/scientist/crew.py), [סוכנים](src/wine_crew/crews/scientist/agents.yaml), [משימות](src/wine_crew/crews/scientist/tasks.yaml)):

<div dir="rtl">

| סוכן | מה הוא עושה | כלים | תוצר |
| --- | --- | --- | --- |
| Contract Validator | מוודא שהנתונים עומדים בחוזה לפני שנוגעים בהם | `validate_contract` | `contract_check.json` |
| Feature Engineer | בונה features רק מעמודות שהחוזה מתיר | `build_features` | `features.csv` |
| Model Trainer | מאמן, מעריך, בוחר מודל ומדרג יינות | `train_models` | `model.pkl`, `metrics.json`, `evaluation_report.md`, `value_ranking.csv` |
| Model Card Writer | כותב את כרטיס המודל מהמדדים | `read_metrics` | `model_card.md` |

</div>

**השערים** ([`checks.py`](src/wine_crew/checks.py)):

<div dir="rtl">

| שער | מה נבדק |
| --- | --- |
| בדיקה מקדימה | הקובץ הגולמי קיים, וה-sha256 שלו נרשם |
| שער 1: חוזה | עמודות, טיפוסים, טווחים, מספר שורות, כפילויות וערכים חסרים |
| שער 2: features | כל ה-features קיימים, אין עמודת דליפה, אין ערכים חסרים מעבר למה שהחוזה מתיר, ומספר השורות תואם |
| שער 3: מודל | ה-MAE נמוך מה-baseline, `model.pkl` נטען וחוזה, והדירוג כולל את כל היינות |

</div>

קידום התוצרים הוא העברה מהתיקייה הזמנית ל-`artifacts`. עצירה מבוקרת היא הודעת שגיאה ברורה ו-exit code 1, בלי שינוי ב-`artifacts`.

האימון נעשה בתוך Crew 2, ושערים 2 ו-3 רצים אחריו. בדיקת ה-features רצה גם כ-guardrail בתוך Crew 2, כך ש-features פסולים נעצרים עוד לפני האימון.

## העיקרון: הסוכנים כותבים, Python מחשב

הסוכנים מחליטים, קוראים לכלים ומתעדים. **כל חישוב נעשה בפונקציות Python דטרמיניסטיות** ([`tools`](src/wine_crew/tools)), וה-LLM כותב טקסט רק ממה שהכלים החזירו.

- **שחזוריות:** seed אחד (42) לכל פיצול, CV ומודל, טמפרטורה 0 וגרסאות נעולות. שתי ריצות על אותו קובץ נותנות אותן שורות, אותם מדדים ואותו דירוג. רק ניסוח הטקסט יכול להשתנות.
- **הגדרות במקום אחד:** נתיבים, ספים ופרמטרים נמצאים ב-[`config.yaml`](config.yaml).
- ‏**Guardrails על כל משימה.** משימה שנכשלת לא מתקדמת:
  - **קבצים:** הכלים באמת יצרו את התוצרים.
  - **מספרים:** כל מספר ב-`insights.md` ובכרטיס המודל מופיע בנתונים ([`number_check.py`](src/wine_crew/number_check.py)).
  - **סגנון:** כותרות, מונחים ומשפטי תבנית קבועים.
  - **חוזה ו-features:** כישלון עוצר את Crew 2 מיד, בלי ניסיון חוזר.
- **ריצה בטוחה:** כל ריצה כותבת לתיקייה זמנית משלה תחת `build/runs`, והתוצרים עוברים ל-`artifacts` רק אם כל השערים עברו. כשריצה נכשלת, `artifacts` נשאר בדיוק כמו שהיה, הסיכום הכושל נשמר ב-`logs/run_<ts>_summary.json`, והתיקייה הזמנית נשארת לבדיקה.
- **תיעוד:** לכל ריצה יש לוג ב-`logs` (זמנים, שורות, תוצאת כל שער, טוקנים ועלות) וסיכום ב-[`run_summary.json`](artifacts/run_summary.json).

## האתר

האתר (Streamlit, בעברית) רק קורא את `artifacts` ואת `model.pkl`. הוא לא מריץ את ה-Flow.

### הדף, מלמעלה למטה

הדף מסביר קודם ומראה תוצאה אחר כך ([`landing.py`](app/landing.py)). כל מספר בו מגיע מהתוצרים, ומספר שחסר בהם לא מוצג.

<div dir="rtl">

| מקטע | מה יש בו |
| --- | --- |
| פתיחה | צילום במסך מלא, הבטחה במשפט אחד, וכפתור "בואו נתחיל" |
| איך זה עובד | שלושה צעדים: תקציב, ציון צפוי, והיינות שקיבלו יותר |
| נבחרי המרתף | היינות עם ציון השווי הגבוה ביותר בכל הנתונים, וכפתור "חפשו יין בעצמכם" |
| במספרים | כמה יינות, כמה מדינות, ובכמה המודל טועה בממוצע |
| שאלו את כרמי | כפתור שפותח את עוזר השיחה |
| הכלים | ארבע הלשוניות |

</div>

<div dir="rtl">

| לשונית | מה יש בה |
| --- | --- |
| מצא יין שווה | חיפוש לפי תקציב, מדינה, צבע וזן, ודירוג לפי ציון שווי |
| בדוק יין | ציון צפוי ליין לפי מקור, זן, מחיר ובציר, ויינות דומים |
| מה למדנו | הממצאים והגרפים |
| איך זה עובד | שלבי ה-Flow, תוצאות השערים ודיוק המודלים |

</div>

- **המילים:** באתר כתוב "ציון המבקרים" (מה שהמבקרים נתנו) ו"ציון צפוי" (מה שהמודל צופה), כי "ניקוד" לא ברור למי שלא מכיר יין. טקסט מהתוצרים מוחלף רק בהצגה (`display_terms` ב-[`app_data.py`](src/wine_crew/app_data.py)); הקבצים ב-`artifacts`, וגם המסמך הזה, נשארים עם "ניקוד".
- **חיפוש לפי צבע:** בנתונים אין צבע. [`wine_colors.py`](src/wine_crew/wine_colors.py) קובע אותו לפי הזן, מתוך ידע כללי על זנים ולא מהתוצרים. יין שהצבע שלו לא ברור (מבעבע, מחוזק, זן לא מוכר) לא נכלל בחיפוש לפי צבע. הטופס וכרמי משתמשים באותה טבלה.
- **מסך רחב וטלפון:** במסך רחב טבלה, ובמסך צר כרטיסים שנפתחים במקום.
- **"כרמי חושב":** חיווי המתנה, רק כשבאמת מחכים: בטעינה הראשונה, בצ'אט, ובחיזוי שנמשך יותר מחצי שנייה. עם prefers-reduced-motion מוצגים תמונה וטקסט בלי תנועה.

### כרמי, עוזר השיחה

כרמי ([`sommelier.py`](src/wine_crew/sommelier.py), [`karmi.py`](app/karmi.py)) עונה בצ'אט רק מתוך נתוני האתר:

- **כלים:** שישה כלים (function calling של OpenAI, בלי CrewAI): `predict_score`, `find_value_wines`, `similar_wines`, `get_findings`, `ask_choice` ו-`explain_term`. כולם קוראים רק לנתונים של האתר.
- **בדיקת מספרים:** תשובה עם מספר שלא הגיע מהכלים או מהשאלה לא מוצגת. יש ניסיון חוזר אחד, ואחריו הודעה קבועה. זו אותה בדיקה של ה-crews.
- **צבע:** לבקשה כמו "יין אדום מצרפת" החיפוש רץ לפי צבע, גם אם המודל שלח משהו אחר: הקוד מוסיף את הצבע ומסיר זנים שהמשתמש לא ביקש. השורה "בנתונים אין צבע מפורש" מופיעה רק אחרי חיפוש כזה.
- **אותו מספר בטקסט ובכרטיס:** הכלי מחזיר את הציון הצפוי מעוגל, כמו בכרטיס.
- **מטמון:** תשובה לשאלה ראשונה בשיחה נשמרת בזיכרון, והמפתח כולל את טביעת האצבע של התוצרים. שאלה חוזרת לא עולה כסף.
- **מגבלות:** עד 20 שאלות בסשן, והשיחות לא נשמרות.
- **עלות:** בין $0.000325 ל-$0.000749 לשאלה, בארבע מדידות ידניות עם `gpt-4o-mini` ב-[PR #19](https://github.com/eliknzek/wine-crew/pull/19). זו מדידה ידנית, ולא מתוצרי הריצה.
- **מצבי פיתוח:** `WINE_CREW_SOMMELIER_DEMO=1` מפעיל לקוח מזויף לצילומי מסך, ו-`WINE_CREW_SOMMELIER_LOG_USAGE=1` מדפיס את מספרי הטוקנים לטרמינל.

### פריסה

האתר פרוס מ-`main` ב-Streamlit Community Cloud, וכל merge מעדכן אותו.

- **קובץ הכניסה:** [`app/streamlit_app.py`](app/streamlit_app.py), עם Python 3.13 (נבחר ב-Advanced settings).
- **תלויות:** [`app/requirements.txt`](app/requirements.txt), בגרסאות זהות לקובץ הראשי ובלי crewai.
- **סוד:** `OPENAI_API_KEY` ב-Settings → Secrets, רק בשביל כרמי. בלי מפתח כרמי מציג הודעה, ושאר האתר עובד כרגיל.
- **אחרי merge:** הקוד והתוצרים נטענים מחדש לבד ([`code_reload.py`](app/code_reload.py)). אם מוצגת גרסה ישנה, עושים Reboot app.

## איך מריצים

**1. התקנה** (Python 3.13, כי חלק מהתלויות של crewai עוד לא תומכות ב-3.14):

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
cp .env.example .env   # fill in OPENAI_API_KEY
```

**2. נתונים** (כ-50MB, לא נשמרים ב-repo). צריך להתחבר קודם ל-Kaggle. פרטי ההתחברות לא נלקחים מקובץ ה-env:

```bash
# Kaggle login: `kaggle auth login`, KAGGLE_API_TOKEN, ~/.kaggle/access_token or ~/.kaggle/kaggle.json
python scripts/download_data.py          # skips if the file exists; prints the sha256
python scripts/download_data.py --force  # download again
```

**3. הרצת ה-Flow** (קורא ל-LLM, צריך מפתח):

```bash
python -m wine_crew.main   # exit code 1 if a gate stops the run
```

**אחרי ריצה מכוונת של ה-Flow** מעדכנים את המספרים ב-README, ומכניסים את ה-README לאותו commit עם התוצרים והלוג של הריצה:

```bash
python scripts/update_readme.py
git add README.md artifacts
git add -f logs/run_<timestamp>.log
```

התוצרים נכנסים ל-Git רק מריצות מלאות מכוונות, ולא אחרי כל ריצה.

**4. הדגמת כשל מבוקר**, בלי לגעת ב-`artifacts`:

```bash
python -m wine_crew.main --raw /tmp/missing.csv   # preflight fails at once, no LLM
python -m wine_crew.main --demo-fail contract     # Crew 1 runs, gate 1 fails
python -m wine_crew.main --demo-fail features     # both crews run, gate 2 fails
python -m wine_crew.main --demo-fail model        # both crews run, gate 3 fails
```

הדגל demo-fail משבש קובץ בתיקייה הזמנית בלבד, ונרשם בלוג כ-`DEMO`. הדגל raw מריץ על קובץ גולמי אחר, למשל קובץ קטוע, ואז שער 1 נכשל על מספר השורות.

**5. האתר** (להרצת האתר לבד מספיק `uv pip install -r app/requirements.txt`):

```bash
streamlit run app/streamlit_app.py
```

**6. טסטים:**

```bash
pytest                          # everything except llm
pytest -m real_data             # on the real raw file (skipped if it is missing)
pytest -m llm                   # calls the real LLM and costs money
python scripts/update_readme.py --check   # README matches artifacts/
```

## עלויות ושקיפות

<!-- auto:cost -->

בריצה האחרונה (`20261119-112625-1902bf`, 61 שניות), עם `gpt-4o-mini`:

<div dir="rtl">

| שלב | בקשות | טוקני קלט | מהם מהמטמון | טוקני פלט | עלות |
| --- | --- | --- | --- | --- | --- |
| Crew 1 | 6 | 10,413 | 1,408 | 1,175 | $0.0022 |
| Crew 2 | 5 | 4,978 | 1,408 | 1,074 | $0.0013 |
| **סה"כ** | 11 | 15,391 | 2,816 | 2,249 | $0.0034 |

</div>

<!-- /auto:cost -->

הטוקנים נספרים מהנתונים ש-OpenAI מחזיר בכל קריאה, והעלות מחושבת בקוד לפי המחירון ב-[`config.yaml`](config.yaml). אם CrewAI מדווח על מספר בקשות אחר, נכתבת אזהרה בלוג.

**באג ספירה שמצאנו ותיקנו:** עד [PR #12](https://github.com/eliknzek/wine-crew/pull/12) ארבעת הסוכנים בכל crew השתמשו באותו אובייקט LLM, ו-CrewAI ספר את השימוש בו פעם אחת לכל סוכן. לכן הטוקנים והעלות שדווחו היו גבוהים פי 4.

<!-- auto:cost_bug -->

<div dir="rtl">

| לוג [`run_20261119-103451.log`](logs/run_20261119-103451.log) | טוקני קלט | מהם מהמטמון | טוקני פלט | עלות |
| --- | --- | --- | --- | --- |
| כפי שדווח בלוג | 77,884 | 17,408 | 10,344 | $0.0166 |
| חלקי 4 | 19,471 | 4,352 | 2,586 | $0.0041 |

</div>

<!-- /auto:cost_bug -->

**איך זה אומת:** ב-Usage של OpenAI נרשמו לאותה ריצה בדיוק המספרים שבשורה השנייה (מתועד ב-PR #12). עכשיו לכל סוכן יש אובייקט LLM משלו, וטסטים בודקים את הספירה ([`test_request_counting.py`](tests/test_request_counting.py)). הלוגים הישנים ותיאורי ה-PR שלפני התיקון עדיין מציגים את המספרים המנופחים.

## מבנה התיקיות

<div dir="rtl">

| נתיב | תוכן |
| --- | --- |
| [`config.yaml`](config.yaml) | seed, נתיבים, ספים, מודל LLM ומחירון |
| [`src/wine_crew/tools`](src/wine_crew/tools) | כלים דטרמיניסטיים: ניקוי, EDA, חוזה, מודלים |
| [`src/wine_crew/crews`](src/wine_crew/crews) | שני ה-crews: `analyst` ו-`scientist` |
| [`src/wine_crew/flow.py`](src/wine_crew/flow.py), [`checks.py`](src/wine_crew/checks.py) | ה-Flow והשערים |
| [`app`](app) | אפליקציית Streamlit |
| [`artifacts`](artifacts) | תוצרי הריצה האחרונה |
| [`logs`](logs) | לוגים של ריצות |
| [`scripts`](scripts) | הורדת הנתונים ועדכון ה-README |
| [`docs`](docs) | האפיון, תבנית החוזה והצילום |
| [`tests`](tests) | בדיקות pytest |

</div>

## מגבלות

מתוך [כרטיס המודל](artifacts/scientist/model_card.md), שם נמצאים גם ההיבטים האתיים:

<!-- auto:limitations -->

- הנתונים נאספו ב-2017 ממקור אחד (WineEnthusiast), ולכן ייתכן שאינם מייצגים מבקרים או שווקים אחרים.
- 45% מהיינות מארה"ב אחרי ניקוי, ולכן התחזיות למדינות אחרות מבוססות על פחות נתונים.
- נכללו רק יינות שקיבלו 80 נקודות ומעלה, ולכן המודל לא יודע לחזות יינות חלשים יותר.
- הניקוד ניתן ע"י טועמים ולכן הוא סובייקטיבי: המודל חוזה את דעת המבקרים, לא איכות אובייקטיבית.
- הוחרגו עמודות של דליפת מידע: description ו-taster_name, שקיימות רק אחרי הטעימה.
- vintage (בציר) נשאר כ-feature כי הוא ידוע לפני הטעימה.
- ב-region_1 (נתוני אזור) המודל משתמש לכל היותר ב-255 קטגוריות, והשאר מקובצות יחד.
- בדיקת המספרים האוטומטית מוודאת שכל מספר במסמך מגיע מהנתונים, אבל לא שהוא משויך לטענה הנכונה.

<!-- /auto:limitations -->

## העבודה עם AI

הקורס מתיר שימוש ב-AI. הפרויקט נבנה עם Claude Code: כל שלב התחיל בתוכנית, נבדק ואושר על ידינו, וכל שינוי נכנס ל-`main` דרך Pull Request שמתאר מה השתנה ואיך זה נבדק. ה-commits מסומנים ב-`Co-Authored-By`.

## קישורים

- [האתר החי](https://wine-crew.streamlit.app/)
- [כל ה-Pull Requests](https://github.com/eliknzek/wine-crew/pulls?q=is%3Apr)
- [האפיון](docs/spec.md) · [תבנית החוזה](docs/dataset_contract.json) · [החוזה של הריצה](artifacts/analyst/dataset_contract.json)
- [כרטיס המודל](artifacts/scientist/model_card.md) · [דוח ההערכה](artifacts/scientist/evaluation_report.md)
- [התובנות](artifacts/analyst/insights.md) · [דוח ה-EDA](artifacts/analyst/eda_report.html) (HTML, לפתוח אחרי הורדה)
